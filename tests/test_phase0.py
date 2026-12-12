"""Regression tests for the paired evaluation and policy training protocol."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from clausewitz.cl.methods import reset_dormant_ffn_neurons
from clausewitz.elo import Competitor, run_tournament
from clausewitz.game import WargameEnv
from clausewitz.llm.baseline import replay_game
from clausewitz.llm.commander import HierarchicalStaffAgent, RuleBasedStaffBackend
from clausewitz.llm.evaluation import checkpoint_info, evaluate_staff_on_theater
from clausewitz.llm.grpo_cl import score_group, score_order_completion
from clausewitz.llm.policy_gradient import validate_training
from clausewitz.llm.vision import MLXVLMStaffBackend, VisionStaffAgent, VISION_SYSTEM_PROMPT
from clausewitz.obs import encode_observation
from clausewitz.rl.models import HexPolicyNet


def test_vlm_public_temperature_and_prompt_parity(monkeypatch, tmp_path):
    calls = []
    def generate(*args, **kwargs):
        calls.append((args[-1], kwargs))
        return SimpleNamespace(text=RuleBasedStaffBackend().generate("", ""))

    monkeypatch.setitem(sys.modules, "mlx_vlm", SimpleNamespace(generate=generate))
    backend = MLXVLMStaffBackend.__new__(MLXVLMStaffBackend)
    backend.model = backend.processor = None
    backend.format_prompt = lambda system, user, count: (system, user, count)
    backend.use_vision = True
    agent = VisionStaffAgent(backend, temperature=0.7, render_dir=tmp_path)
    env = WargameEnv(seed=42)
    agent.issue_turn_order(env, 0)
    agent.use_vision = False
    agent.issue_turn_order(env, 0)
    assert calls[0][0][:2] == calls[1][0][:2]
    assert calls[0][0][0] == VISION_SYSTEM_PROMPT
    assert calls[0][0][2] == 1 and calls[1][0][2] == 0
    for _, kwargs in calls:
        assert kwargs["temperature"] == 0.7 and "temp" not in kwargs
        assert kwargs["top_k"] == 0 and kwargs["top_p"] == 1.0


def test_duplicate_decisions_are_paired_and_do_not_consume_agent_rng(monkeypatch):
    agent = HierarchicalStaffAgent(RuleBasedStaffBackend())
    env = WargameEnv(seed=51)
    raw = agent.backend.generate("", "")
    other = raw.replace("EAST", "WEST")
    states = (agent._rng.bit_generator.state, agent._fallback_bot.rng.bit_generator.state)
    calls = []
    def record(*args, **kwargs):
        calls.append(args[2])
        return score_order_completion(*args, **kwargs)
    monkeypatch.setattr("clausewitz.llm.grpo_cl.score_order_completion", record)
    samples, n = score_group(env, 0, [raw, other, raw[raw.index("<order>"):], "bad"], agent, 67, 1, 2)
    assert len(calls) == 3 and n == 2
    assert samples[0] == samples[2] and samples[3]["reward"] < -1
    assert samples[0]["reward"] == score_order_completion(env, 0, raw, agent, 67, 1, 2)[0]
    assert env.turn == 1 and env.n_decisions == 0
    assert states == (agent._rng.bit_generator.state, agent._fallback_bot.rng.bit_generator.state)


@pytest.mark.parametrize("side", [0, 1])
def test_full_rollout_intervenes_for_one_friendly_turn(monkeypatch, side):
    agent = HierarchicalStaffAgent(RuleBasedStaffBackend())
    env = WargameEnv(seed=13)
    env.setup_scenario([(u.owner, u.utype, u.pos) for u in env.units], current_player=side)
    strengths = {}
    original = HierarchicalStaffAgent.act_with_order

    def record(self, world, order):
        strengths.setdefault(world.turn, set()).add(self.bias_strength)
        return original(self, world, order)

    monkeypatch.setattr(HierarchicalStaffAgent, "act_with_order", record)
    reward, info = score_order_completion(
        env, side, agent.backend.generate("", ""), agent, seed=42, lookahead_turns=0
    )
    assert reward == info["outcomes"][0] == info["terminal"]
    assert strengths.pop(1) == {agent.bias_strength}
    assert strengths and all(bias == {0} for bias in strengths.values())


def test_evaluation_pairs_world_opponent_and_executor():
    agent = HierarchicalStaffAgent(RuleBasedStaffBackend())
    result = evaluate_staff_on_theater(agent, "schwerpunkt", 2, 9, "random")
    assert result == evaluate_staff_on_theater(agent, "schwerpunkt", 2, 9, "random")
    a, b = result["games"]
    for key in ("theater", "world_seed", "executor_seed", "opponent_seed", "site"):
        assert a[key] == b[key]
    assert [a["side"], b["side"]] == [0, 1]
    assert a["orders"] and b["orders"] and agent._last_turn_key is None
    replay_game(agent, a)
    replay_game(agent, b)
    with pytest.raises(ValueError, match="Missing decision"):
        replay_game(agent, dict(a, orders=a["orders"][1:]))
    with pytest.raises(ValueError, match="diverged"):
        replay_game(agent, dict(b, score=b["score"] + 1))
    assert agent.temperature == 0.5
    with pytest.raises(ValueError):
        evaluate_staff_on_theater(agent, "schwerpunkt", 3)
    with pytest.raises(FileNotFoundError):
        checkpoint_info(Path("/nonexistent/executor.pt"))


def test_tournament_seat_swaps_use_identical_world(monkeypatch, tmp_path):
    def fake_match(a, b, theater, board_shape, seed):
        return 1.0
    monkeypatch.setattr("clausewitz.elo.play_match", fake_match)
    agents = [Competitor(k, k, "heuristic", lambda seed: seed) for k in ("a", "b", "c")]
    out = tmp_path / "results.json"
    report = run_tournament(agents, output_json=out, figure_path=None)
    games = json.loads(out.read_text())["games"]
    assert len(games) == report["total_games"] == 24
    assert len(set(g["theater"] for g in games[:8])) == 4
    for first, second in zip(games[::2], games[1::2]):
        assert first["seed"] == second["seed"] and first["theater"] == second["theater"]
        assert first["a_side"] == 0 and second["a_side"] == 1
        assert first["score_a"] == 1 and second["score_a"] == 0
    with pytest.raises(ValueError):
        run_tournament(agents, games_per_pair=3, output_json=out, figure_path=None)


def test_dormant_reset_writes_through_and_resets_selected_adam_moments():
    model = HexPolicyNet(d_model=32, n_transformer_layers=1, n_heads=2)
    block = model.blocks[0]
    opt = torch.optim.Adam(model.parameters())
    params = (block.ff1.weight, block.ff1.bias, block.ff2.weight)
    for p in params:
        opt.state[p]["exp_avg"] = torch.ones_like(p)
        opt.state[p]["step"] = torch.tensor(42.)
    with torch.no_grad():
        block.ff1.weight.zero_()
        block.ff1.bias.fill_(1)
        block.ff1.bias[0] = -1
    kept = block.ff2.weight[:, 1:].clone()
    obs = encode_observation(WargameEnv(seed=17))
    inputs = [torch.from_numpy(x[None]) for x in (obs.grid, obs.globals, obs.doctrine)]
    assert reset_dormant_ffn_neurons(model, *inputs, optimizer=opt) == 1
    assert block.ff1.weight[0].count_nonzero() > 0
    assert block.ff1.bias[0] == 0 and block.ff2.weight[:, 0].count_nonzero() == 0
    assert torch.equal(kept, block.ff2.weight[:, 1:])
    for p in params:
        moment = opt.state[p]["exp_avg"]
        if p is block.ff2.weight:
            moment = moment.T
        assert moment[0].count_nonzero() == 0 and moment[1:].min() == 1
        assert opt.state[p]["step"] == 42


@pytest.mark.parametrize("args", [(0, 2, 2, 4, 10, 2), (1, 1, 2, 4, 10, 2),
                                  (1, 2, 3, 4, 10, 2), (1, 2, 2, 0, 10, 2)])
def test_invalid_grpo_configs(args):
    with pytest.raises(ValueError):
        validate_training(*args)


def test_controlled_pairs_only_change_river_tiles():
    import numpy as np

    from clausewitz.doctrine import THEATER_ORDER, Terrain
    from clausewitz.hexgrid import COLS
    from clausewitz.llm.visual_probe import make_pair, paired_benefit

    for i, theater in enumerate(THEATER_ORDER):
        for side in (0, 1):
            split, center = make_pair(theater, 77120 + 2 * i + side, side).values()
            assert split.current_player == center.current_player == side
            assert split.units == center.units
            assert split.layout.hq == center.layout.hq
            assert split.layout.supply_nodes == center.layout.supply_nodes
            assert np.array_equal(split.visible_units(side), center.visible_units(side))
            changed = np.flatnonzero(split.terrain != center.terrain)
            assert len(changed) == 16 and set(changed // COLS) == {5, 6}
            for world, cols in [(split, [2, 3, 8, 9]), (center, [4, 5, 6, 7])]:
                assert np.array_equal(world.terrain != Terrain.VOID, world.layout.playable)
                assert np.array_equal(world.terrain, world.layout.terrain)
                assert np.flatnonzero(world.layout.playable.reshape(-1, COLS)[5]).tolist() == cols
                assert (world.occ[changed] < 0).all()
    assert paired_benefit({"split": {"split": .7, "center": .4},
                           "center": {"split": .45, "center": .65}}) == pytest.approx(.25)


def test_pilot_null_control_and_invalid_exclusion():
    from clausewitz.llm.visual_probe import probe_pair

    class Fixed(RuleBasedStaffBackend):
        def generate_with_image(self, system, user, image, **kwargs):
            return self.generate(system, user)

    agent = VisionStaffAgent(Fixed())
    result = probe_pair(agent, "kleinkrieg", 12, 0, 1)
    assert result["benefit"] == 0
    assert result["orders"]["split"] == result["orders"]["blind"]
    agent.backend.generate = lambda *args, **kwargs: "bad"
    assert probe_pair(agent, "kleinkrieg", 12, 0, 1)["excluded"] == "invalid_order"
