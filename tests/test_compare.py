"""Pairing invariants for the local API and the three published examples."""

import json
from pathlib import Path

import pytest
import torch

from clausewitz.compare import paired_runs
from clausewitz.game import HOLD
from clausewitz.rl.models import HexPolicyNet
from clausewitz.server import AgentRegistry, ArenaManager


@pytest.fixture()
def manager(tmp_path):
    model = HexPolicyNet(d_model=32, n_transformer_layers=1)
    torch.save({"state_dict": model.state_dict(), "d_model": 32, "n_transformer_layers": 1},
               tmp_path / "test.pt")
    return ArenaManager(AgentRegistry(checkpoints_dir=tmp_path))


def test_live_evaluation_shares_red_observation_and_preserves_game(manager, monkeypatch):
    match = manager.create_game(p0_agent="human", p1_agent="human", seed=42)
    game, st = match["game_id"], match["state"]
    while st["current_player"] == 0:
        st = manager.submit_human_action(game, HOLD)
    calls = []
    from clausewitz.replay import PolicyAgent
    evaluate = PolicyAgent.evaluate

    def observe(self, obs):
        calls.append(obs)
        return evaluate(self, obs)

    monkeypatch.setattr(PolicyAgent, "evaluate", observe)
    body = dict(a="ckpt:test", b="ckpt:test", game=game, decision=st["research"]["n_decisions"])
    frame = manager.compare(body)["frozen"]
    assert len(calls) == 2 and calls[0] is calls[1]
    assert frame["side"] == 1 and frame["origin"] == st["active_pos"]
    assert set(frame["actions"]) == {HOLD, *st["legal_moves"], *(a["hex"] for a in st["legal_attacks"])}
    assert frame["policies"][0] == frame["policies"][1]
    assert manager.get_state(game) == st
    manager.submit_human_action(game, HOLD)
    with pytest.raises(ValueError, match="advanced"):
        manager.compare(body)


def test_same_weights_keep_runs_identical(manager):
    agent = manager.registry.get("ckpt:test").factory(1, True)
    pair = paired_runs((agent, agent), "schwerpunkt", "waterloo", 8)
    assert pair["split"] is None
    assert pair["runs"][0] == pair["runs"][1]
    assert agent.last_telemetry is None


def test_compare_rejects_non_checkpoint_and_unknown_sites(manager):
    with pytest.raises(ValueError, match="checkpoint"):
        manager.compare(dict(a="tactical", b="ckpt:test"))
    with pytest.raises(ValueError, match="site"):
        manager.compare(dict(a="ckpt:test", b="ckpt:test", site="missing", theater="schwerpunkt", seed=1))


@pytest.mark.parametrize("preset", ["replay", "ewc", "stages"])
def test_published_pairs(preset):
    path = Path(__file__).parents[1] / "docs" / "data" / f"compare-{preset}.json"
    data = json.loads(path.read_text())
    a, b = data["runs"]
    split = data["split"]
    assert a[:split+1] == b[:split+1]
    assert all(f["policies"][0]["chosen"] == f["policies"][1]["chosen"] for f in a[:split])
    assert a[split]["policies"][0]["chosen"] != b[split]["policies"][1]["chosen"]
    for run in (a, b):
        assert run[-1]["reason"] and not run[-1]["policies"]
        for frame in run[:-1]:
            assert frame["side"] == 0
            assert frame["origin"] in [u["pos"] for u in frame["units"] if u["owner"] == 0]
            assert len(frame["policies"]) == 2
            for p in frame["policies"]:
                assert len(p["prob"]) == len(frame["actions"])
                assert sum(p["prob"]) == pytest.approx(1, abs=2e-6)
                assert p["prob"][frame["actions"].index(p["chosen"])] == max(p["prob"])
