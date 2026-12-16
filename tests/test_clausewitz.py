"""Unit and integration tests for clausewitz-rl (On War mechanics, PPO, and Continual RL)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from clausewitz.cl.methods import (
    CL_METHODS,
    EWCAnchor,
    PolicyKLAnchor,
    apply_shrink_and_perturb,
    reset_dormant_ffn_neurons,
)
from clausewitz.cl.metrics import compute_cl_metrics
from clausewitz.doctrine import DOCTRINE_DIM, THEATER_ORDER, DoctrineConfig, Terrain, UnitType
from clausewitz.game import HOLD, N_ACTIONS, WargameEnv
from clausewitz.hexgrid import DISTANCE, N_HEX, NEIGHBORS, rotate_180, to_index
from clausewitz.obs import (
    GLOBAL_DIM,
    OBS_CHANNELS,
    encode_observation,
    from_canonical_action,
    to_canonical_action,
)
from clausewitz.opponents import RandomBot, TacticalBot
from clausewitz.rl.models import HexPolicyNet
from clausewitz.rl.ppo import PPOConfig, collect_rollout, evaluate_on_theater, ppo_update


def test_hexgrid_symmetry_and_distances():
    assert DISTANCE.shape == (N_HEX, N_HEX)
    assert np.array_equal(DISTANCE, DISTANCE.T)
    assert np.all(np.diag(DISTANCE) == 0)
    for i in (0, 17, 71, 72, 143):
        assert rotate_180(rotate_180(i)) == i
        for nb in NEIGHBORS[i]:
            assert DISTANCE[rotate_180(i), rotate_180(nb)] == 1


@pytest.mark.parametrize("campaign", THEATER_ORDER)
def test_map_symmetry_and_full_campaign_completion(campaign: str):
    env = WargameEnv(doctrine=campaign, seed=123)
    for h in range(N_HEX):
        assert env.terrain[h] == env.terrain[rotate_180(h)]
    assert env.layout.hq[0] == rotate_180(env.layout.hq[1])

    bot0 = TacticalBot(seed=1)
    bot1 = RandomBot(seed=2)
    steps = 0
    while not env.done and steps < 2500:
        act = bot0.act(env) if env.current_player == 0 else bot1.act(env)
        assert env.action_mask()[act]
        env.step(act)
        steps += 1
    assert env.done
    assert env.end_reason is not None


def test_fog_of_war_cover_and_hussar_vedette_scouting():
    env = WargameEnv(doctrine="nebel_vedettes", seed=7)
    p0_inf = to_index(6, 4)
    p1_inf = to_index(6, 6)
    assert DISTANCE[p0_inf, p1_inf] == 2
    env.setup_scenario(
        [(0, UnitType.INFANTRY, p0_inf), (1, UnitType.INFANTRY, p1_inf)],
        terrain_overrides={p1_inf: Terrain.COVER},
    )
    assert env.visible_units(0)[0] and not env.visible_units(0)[1]

    p0_hus = to_index(5, 5)
    env.setup_scenario(
        [(0, UnitType.INFANTRY, p0_inf), (0, UnitType.HUSSAR, p0_hus), (1, UnitType.INFANTRY, p1_inf)],
        terrain_overrides={p1_inf: Terrain.COVER},
    )
    assert env.visible_units(0)[2], "Hussar vedette within 2 hexes should spot covered enemy"


def test_infantry_square_triangle_and_morale_pursuit():
    env = WargameEnv(doctrine="schwerpunkt", seed=5)
    h_inf = to_index(6, 5)
    h_cav = NEIGHBORS[h_inf][0]
    h_art = to_index(6, 8)
    env.setup_scenario(
        [(0, UnitType.INFANTRY, h_inf), (1, UnitType.CAVALRY, h_cav), (1, UnitType.ARTILLERY, h_art)],
        terrain_overrides={h_inf: Terrain.OPEN, h_cav: Terrain.OPEN, h_art: Terrain.OPEN},
    )
    inf, cav, art = env.units[0], env.units[1], env.units[2]
    cav_dmg_open = env.expected_damage(cav, inf)
    art_dmg_open = env.expected_damage(art, inf)

    # Infantry holds -> forms Square (Le Carré): halves cavalry shock, vulnerable to artillery!
    env.step(HOLD)
    assert inf.in_square
    assert env.expected_damage(cav, inf) < cav_dmg_open * 0.55
    assert env.expected_damage(art, inf) > art_dmg_open * 1.35

    # Morale shock & Cavalry Pursuit: Shaken unit suffers heavy cavalry pursuit bonus
    inf.entrenched = False
    inf.morale = 0.20
    assert inf.is_shaken
    assert env.expected_damage(cav, inf) > cav_dmg_open * 1.35


def test_culminating_point_and_distance_friction():
    env = WargameEnv(doctrine="kulminationspunkt", seed=11)
    hq0 = env.layout.hq[0]
    near_hex = NEIGHBORS[hq0][0]
    far_hex = to_index(0, 0)
    assert DISTANCE[hq0, far_hex] > env.doctrine.supply_range
    env.setup_scenario(
        [(0, UnitType.INFANTRY, near_hex), (0, UnitType.CAVALRY, far_hex), (1, UnitType.INFANTRY, to_index(0, 11))]
    )
    near_u, far_u = env.units[0], env.units[1]
    assert near_u.in_supply and not far_u.in_supply
    assert env.culmination_factor(near_u) > env.culmination_factor(far_u)
    assert env.command_friction_prob(far_u) > env.command_friction_prob(near_u)


def test_hq_requires_one_full_turn_hold():
    env = WargameEnv(doctrine="schwerpunkt", seed=3)
    hq1 = env.layout.hq[1]
    adj = NEIGHBORS[hq1][0]
    p1_far = to_index(6, 6)
    env.setup_scenario([(0, UnitType.INFANTRY, adj), (1, UnitType.INFANTRY, p1_far)])
    env.step(hq1)
    assert not env.done
    env.step(HOLD)
    assert env.done
    assert env.winner == 0
    assert env.end_reason == "hq_captured"


def test_artillery_spotting_tirailleur_range_and_rally():
    env = WargameEnv(doctrine="schwerpunkt", seed=9)
    art_pos = to_index(6, 3)
    target_pos = to_index(6, 6)
    assert DISTANCE[art_pos, target_pos] == 3
    env.setup_scenario([(0, UnitType.ARTILLERY, art_pos), (1, UnitType.INFANTRY, target_pos)])
    dmg_unspotted = env.expected_damage(env.units[0], env.units[1])
    env.setup_scenario(
        [(0, UnitType.ARTILLERY, art_pos), (0, UnitType.HUSSAR, to_index(5, 5)), (1, UnitType.INFANTRY, target_pos)]
    )
    assert env.expected_damage(env.units[0], env.units[2]) > dmg_unspotted * 1.6

    # Tirailleur fires at range 2 from cover
    tir_pos = to_index(6, 4)
    env.setup_scenario(
        [(0, UnitType.TIRAILLEUR, tir_pos), (1, UnitType.INFANTRY, target_pos)],
        terrain_overrides={tir_pos: Terrain.COVER, target_pos: Terrain.OPEN},
    )
    _, atk_mask = env.legal_masks()
    assert atk_mask[target_pos]

    # Holding on friendly HQ rallies morale and repairs HP
    hq0 = env.layout.hq[0]
    env.setup_scenario([(0, UnitType.INFANTRY, hq0), (1, UnitType.INFANTRY, to_index(5, 5))])
    env.units[0].hp = 5.0
    env.units[0].morale = 0.25
    env.step(HOLD)
    assert env.units[0].hp > 5.0
    assert env.units[0].morale > 0.25


def test_canonical_observation_and_action_roundtrip():
    env = WargameEnv(doctrine="schwerpunkt", seed=5)
    for player in (0, 1):
        obs = encode_observation(env, player=player)
        assert obs.grid.shape == (OBS_CHANNELS, 12, 12)
        assert obs.globals.shape == (GLOBAL_DIM,)
        assert obs.doctrine.shape == (DOCTRINE_DIM,)
        assert obs.action_mask.shape == (N_ACTIONS,)
        assert obs.action_mask[HOLD]
        for a in (0, 42, 143, HOLD):
            assert from_canonical_action(to_canonical_action(a, player), player) == a


def test_policy_net_masking_conditioning_and_plasticity():
    env = WargameEnv(doctrine="kleinkrieg", seed=19)
    obs = encode_observation(env, player=0)
    g = torch.from_numpy(obs.grid).unsqueeze(0).repeat(4, 1, 1, 1)
    gv = torch.from_numpy(obs.globals).unsqueeze(0).repeat(4, 1)
    d = torch.from_numpy(obs.doctrine).unsqueeze(0).repeat(4, 1)
    m = torch.from_numpy(obs.action_mask).unsqueeze(0).repeat(4, 1)

    for cond in (False, True):
        net = HexPolicyNet(d_model=32, n_transformer_layers=1, n_heads=4, condition_on_doctrine=cond)
        logits, val, pooled = net(g, gv, m, d)
        assert logits.shape == (4, N_ACTIONS)
        assert val.shape == (4,)
        assert pooled.shape == (4, 64)
        illegal = ~m
        if illegal.any():
            assert torch.all(logits[illegal] <= -1e3)
        act, lp, _ = net.act(g, gv, m, d)
        for i in range(4):
            assert obs.action_mask[int(act[i].item())]
            assert torch.isfinite(lp[i])
        plast = net.measure_plasticity(g, gv, d)
        assert 0.0 <= plast["dormant_neuron_ratio"] <= 1.0
        assert plast["effective_rank"] >= 0.0


def test_ppo_update_and_all_cl_mechanisms():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    device = torch.device("cpu")
    net = HexPolicyNet(d_model=32, n_transformer_layers=1, n_heads=4, condition_on_doctrine=True)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4)

    batch = collect_rollout(
        model=net,
        theater="schwerpunkt",
        prior_theaters=[],
        replay_prob=0.0,
        rollout_steps=64,
        gamma=0.99,
        gae_lambda=0.95,
        shaping_coef=0.25,
        device=device,
        rng=rng,
        opponent_kind="random",
    )
    assert batch.grids.shape[0] == 64

    ewc = EWCAnchor()
    kl_anchor = PolicyKLAnchor(max_per_theater=32)
    ewc.consolidate(net, batch.grids, batch.globals_v, batch.masks, batch.doctrines, batch_size=32)
    kl_anchor.record_theater(net, batch.grids, batch.globals_v, batch.masks, batch.doctrines)

    stats = ppo_update(
        model=net,
        optimizer=opt,
        batch=batch,
        cfg=PPOConfig(rollout_steps=64, ppo_epochs=2, minibatch_size=32),
        cl_cfg=CL_METHODS["ewc_kl_ppo"],
        ewc_anchor=ewc,
        kl_anchor=kl_anchor,
        update_step=1,
    )
    assert np.isfinite(stats["pg_loss"])
    assert stats["ewc_loss"] >= 0.0
    assert stats["anchor_kl"] >= 0.0

    apply_shrink_and_perturb(net, shrink=0.95, perturb=0.02)
    reset_dormant_ffn_neurons(net, batch.grids, batch.globals_v, batch.doctrines)

    ev = evaluate_on_theater(net, "schwerpunkt", n_games=2, device=device, seed=0, opponent_kind="random")
    assert 0.0 <= ev["win_rate"] <= 1.0


def test_vectorized_rollout_eval_and_kl_cache():
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    device = torch.device("cpu")
    net = HexPolicyNet(d_model=32, n_transformer_layers=1, n_heads=4, condition_on_doctrine=True)

    # Non-divisible rollout_steps with num_envs > 1 should return exact length and finite GAE
    batch = collect_rollout(
        model=net,
        theater="kleinkrieg",
        prior_theaters=["schwerpunkt"],
        replay_prob=0.25,
        rollout_steps=50,
        gamma=0.99,
        gae_lambda=0.95,
        shaping_coef=0.25,
        device=device,
        rng=rng,
        opponent_kind="random",
        num_envs=8,
    )
    assert batch.grids.shape == (50, OBS_CHANNELS, 12, 12)
    assert batch.actions.shape == (50,)
    assert torch.isfinite(batch.advantages).all()
    assert torch.isfinite(batch.returns).all()

    # Verify KL anchor device cache refreshes cleanly after recording a second theater
    kl_anchor = PolicyKLAnchor(max_per_theater=16)
    kl_anchor.record_theater(net, batch.grids, batch.globals_v, batch.masks, batch.doctrines)
    kl1 = kl_anchor.kl_loss(net, device=device, batch_size=16)
    assert torch.isfinite(kl1)
    assert kl_anchor._dev_grids is not None and kl_anchor._dev_grids.shape[0] == 16

    kl_anchor.record_theater(net, batch.grids, batch.globals_v, batch.masks, batch.doctrines)
    kl2 = kl_anchor.kl_loss(net, device=device, batch_size=32)
    assert torch.isfinite(kl2)
    assert kl_anchor._dev_grids is not None and kl_anchor._dev_grids.shape[0] == 32

    ev = evaluate_on_theater(
        net, "kleinkrieg", n_games=6, device=device, seed=3, opponent_kind="random", eval_batch_size=4
    )
    assert ev["wins"] + ev["draws"] + ev["losses"] == 6
    assert 0.0 <= ev["win_rate"] <= 1.0


def test_cl_metrics_math():
    mat = np.array(
        [
            [0.80, 0.20, 0.15, 0.10],
            [0.60, 0.85, 0.30, 0.20],
            [0.50, 0.70, 0.90, 0.35],
            [0.40, 0.65, 0.80, 0.90],
        ]
    )
    untrained = np.array([0.10, 0.10, 0.10, 0.10])
    m = compute_cl_metrics(mat, untrained)
    assert m["final_avg_win_rate"] == pytest.approx(0.6875)
    assert m["backward_transfer"] == pytest.approx(-0.2333, abs=1e-4)
    assert m["forward_transfer"] == pytest.approx(0.1833, abs=1e-4)


def test_benchmark_aggregation_plotting_and_checkpoint_replay(tmp_path):
    import json
    from clausewitz.benchmark import aggregate_reports, generate_figures, load_reports
    from clausewitz.replay import PolicyAgent, record_match

    # Build two synthetic reports across two methods and verify aggregation + PNG plots
    for method, boost in (("naive_ppo", 0.0), ("doctrine_conditioned_ppo", 0.2)):
        for seed in (42, 43):
            mat = [
                [0.6 + boost, 0.2, 0.2, 0.1],
                [0.4 + boost, 0.65 + boost, 0.25, 0.15],
                [0.35 + boost, 0.5 + boost, 0.7 + boost, 0.2],
                [0.3 + boost, 0.45 + boost, 0.6 + boost, 0.7 + boost],
            ]
            rep = {
                "method": method,
                "seed": seed,
                "updates_per_theater": 2,
                "win_matrix": mat,
                "cl_metrics": compute_cl_metrics(np.asarray(mat), np.array([0.1, 0.1, 0.1, 0.1])),
                "plasticity": [
                    {"stage": s, "theater": th, "dormant_neuron_ratio": 0.1 + 0.02 * s, "effective_rank": 12.0 - s}
                    for s, th in enumerate(THEATER_ORDER)
                ],
                "elapsed_sec": 12.3,
                "history": [{"update": u, "rollout_wr": min(1.0, 0.1 * u)} for u in range(1, 9)],
            }
            (tmp_path / f"run_{method}_seed{seed}.json").write_text(json.dumps(rep))

    loaded = load_reports(tmp_path)
    assert set(loaded) == {"naive_ppo", "doctrine_conditioned_ppo"}
    summary = aggregate_reports(loaded)
    assert summary["methods"]["doctrine_conditioned_ppo"]["n_seeds"] == 2
    figs = generate_figures(loaded, summary, tmp_path / "figures")
    assert len(figs) == 3
    for p in figs:
        assert p.exists() and p.stat().st_size > 1000

    # Save a tiny HexPolicyNet checkpoint and replay it via PolicyAgent
    net = HexPolicyNet(d_model=32, n_transformer_layers=2, n_heads=4, condition_on_doctrine=True)
    ckpt_path = tmp_path / "test_ckpt.pt"
    torch.save(
        {
            "method": "doctrine_conditioned_ppo",
            "d_model": 32,
            "condition_on_doctrine": True,
            "state_dict": net.state_dict(),
        },
        ckpt_path,
    )
    agent = PolicyAgent(ckpt_path, deterministic=True)
    match = record_match("schwerpunkt", seed=5, max_steps=40, agent0=agent, p0_label=agent.method)
    assert match["p0_label"] == "doctrine_conditioned_ppo"
    assert len(match["frames"]) >= 1


def test_arena_manager_human_vs_ai_and_ai_vs_ai(tmp_path):
    from clausewitz.server import AgentRegistry, ArenaManager

    net = HexPolicyNet(d_model=32, n_transformer_layers=2, n_heads=4, condition_on_doctrine=True)
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    torch.save(
        {
            "method": "doctrine_conditioned_ppo",
            "d_model": 32,
            "condition_on_doctrine": True,
            "state_dict": net.state_dict(),
        },
        ckpt_dir / "doctrine_conditioned_ppo_seed42.pt",
    )

    registry = AgentRegistry(checkpoints_dir=ckpt_dir)
    manager = ArenaManager(registry=registry)
    meta = manager.list_meta()
    agent_ids = {a["id"] for a in meta["agents"]}
    assert {"human", "tactical", "random", "ckpt:doctrine_conditioned_ppo_seed42"} <= agent_ids

    # 1. Human (Blue) vs Checkpoint AI (Red)
    created = manager.create_game(
        theater="schwerpunkt",
        p0_agent="human",
        p1_agent="ckpt:doctrine_conditioned_ppo_seed42",
        seed=11,
        deterministic=True,
    )
    gid = created["game_id"]
    st = created["state"]
    assert st["awaiting_human"] is True
    assert st["current_player"] == 0
    assert len(st["legal_moves"]) > 0

    # Illegal action should be rejected cleanly
    illegal_hex = next(h for h in range(144) if h not in st["legal_moves"] and all(a["hex"] != h for a in st["legal_attacks"]))
    with pytest.raises(ValueError):
        manager.submit_human_action(gid, illegal_hex)

    # Legal human move + HOLD through Blue's turn, then step Red AI back to Blue
    st = manager.submit_human_action(gid, st["legal_moves"][0])
    while st["awaiting_human"] and not st["done"]:
        st = manager.submit_human_action(gid, HOLD)
    if not st["done"]:
        assert st["current_player"] == 1
        st = manager.step_ai(gid, until_human=True)
        assert st["steps_executed"] >= 1
        assert st["done"] or st["awaiting_human"]

    # 2. AI vs AI spectate mode (Checkpoint vs TacticalBot)
    ai_match = manager.create_game(
        theater="kleinkrieg",
        p0_agent="ckpt:doctrine_conditioned_ppo_seed42",
        p1_agent="tactical",
        seed=12,
    )
    ai_gid = ai_match["game_id"]
    assert ai_match["state"]["awaiting_human"] is False
    st_ai = manager.step_ai(ai_gid, steps=5)
    assert st_ai["steps_executed"] == 5
    assert len(st_ai["events"]) >= 1


def test_ten_historical_board_shapes_symmetry_connectivity_and_playability():
    from collections import deque
    from clausewitz.hexgrid import NEIGHBORS
    from clausewitz.maps import BOARD_SHAPE_ORDER, board_shape_mask

    assert len(BOARD_SHAPE_ORDER) == 10
    for idx, shape in enumerate(BOARD_SHAPE_ORDER):
        mask = board_shape_mask(shape)
        # Exact 180-degree point symmetry
        for h in range(N_HEX):
            assert bool(mask[h]) == bool(mask[rotate_180(h)]), f"Asymmetry on {shape} hex {h}"

        # Single connected component across all playable hexes
        playable = [h for h in range(N_HEX) if mask[h]]
        seen = {playable[0]}
        q = deque([playable[0]])
        while q:
            cur = q.popleft()
            for nb in NEIGHBORS[cur]:
                if mask[nb] and nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        assert len(seen) == len(playable), f"Disconnected board shape: {shape}"

        # Valid deployment, symmetry, and zero VOID landings across a real match
        env = WargameEnv(doctrine=THEATER_ORDER[idx % len(THEATER_ORDER)], seed=100 + idx, board_shape=shape)
        for h in range(N_HEX):
            assert env.terrain[h] == env.terrain[rotate_180(h)]
        for u in env.units:
            assert env.terrain[u.pos] != Terrain.VOID
        b0, b1 = TacticalBot(seed=idx + 1), TacticalBot(seed=idx + 2)
        for _ in range(120):
            if env.done:
                break
            act = b0.act(env) if env.current_player == 0 else b1.act(env)
            if act != HOLD:
                assert env.terrain[act] != Terrain.VOID
            env.step(act)
        obs = encode_observation(env, player=0)
        assert obs.grid.shape == (OBS_CHANNELS, 12, 12)


def test_llm_general_staff_briefing_parsing_and_grpo_scoring(tmp_path):
    from clausewitz.llm.commander import HierarchicalStaffAgent, RuleBasedStaffBackend
    from clausewitz.llm.grpo_cl import compute_group_advantages, sample_battle_snapshot, score_order_completion
    from clausewitz.llm.prompting import parse_operational_order, serialize_staff_briefing

    env = WargameEnv(doctrine="kulminationspunkt", seed=21, board_shape="aspern_essling", record_history=True)
    briefing = serialize_staff_briefing(env, player=0)
    assert "Aspern-Essling" in briefing
    assert "Kulminationspunkt" in briefing

    good = '<think>Hold bridges with guns and raid eastern depot.</think><order>{"posture": "MAGAZINE_RAID", "sector": "EAST", "priority": "HUSSAR"}</order>'
    parsed = parse_operational_order(good)
    assert parsed.valid_format is True
    assert parsed.posture == "MAGAZINE_RAID"
    assert parsed.sector == "EAST"
    assert parsed.priority == "HUSSAR"

    bad = parse_operational_order("nonsense without tags")
    assert bad.valid_format is False

    # Save a tiny HexPolicyNet corps checkpoint and test HierarchicalStaffAgent + GRPO rollout scoring
    net = HexPolicyNet(d_model=32, n_transformer_layers=2, n_heads=4, condition_on_doctrine=True)
    ckpt = tmp_path / "corps.pt"
    torch.save(
        {"method": "doctrine_conditioned_ppo", "d_model": 32, "condition_on_doctrine": True, "state_dict": net.state_dict()},
        ckpt,
    )
    agent = HierarchicalStaffAgent(backend=RuleBasedStaffBackend(), corps_checkpoint=ckpt, seed=5)
    act = agent.act(env)
    assert env.action_mask()[act]
    assert any(e.get("type") == "staff_order" for e in env.history)

    rng = np.random.default_rng(9)
    snap, side = sample_battle_snapshot("schwerpunkt", "berezina", rng, agent, warmup_turns=2)
    r_good, m_good = score_order_completion(snap, side, good, agent, seed=3, lookahead_turns=1)
    r_bad, m_bad = score_order_completion(snap, side, "invalid output", agent, seed=3, lookahead_turns=1)
    assert m_good["valid_format"] is True
    assert m_bad["valid_format"] is False
    assert np.isfinite(r_good) and np.isfinite(r_bad)

    adv = compute_group_advantages([r_good, r_bad, r_good + 0.1, r_bad - 0.1])
    assert adv.shape == (4,)
    assert abs(float(adv.mean())) < 1e-5


def test_vision_map_renderer_and_llm_benchmark_plot(tmp_path):
    from clausewitz.llm.commander import RuleBasedStaffBackend
    from clausewitz.llm.grpo_cl import plot_llm_benchmark
    from clausewitz.llm.vision import VisionStaffAgent, render_tactical_map

    env = WargameEnv(doctrine="schwerpunkt", seed=42, board_shape="aspern_essling", record_history=True)
    img_path = render_tactical_map(env, player=0, out_path=tmp_path / "aspern_fow.png", show_fog=True)
    assert img_path.exists() and img_path.stat().st_size > 5000

    class MockVLMBackend(RuleBasedStaffBackend):
        def __init__(self):
            super().__init__()
            self.seen_images = []

        def generate_with_image(self, system_prompt, user_prompt, image_path=None, max_tokens=200, temperature=0.5):
            self.seen_images.append(image_path)
            return self.generate(system_prompt, user_prompt, max_tokens=max_tokens, temperature=temperature)

    vlm = MockVLMBackend()
    agent = VisionStaffAgent(backend=vlm, use_vision=True, render_dir=tmp_path / "renders", seed=7)
    act = agent.act(env)
    assert env.action_mask()[act]
    assert len(vlm.seen_images) == 1 and vlm.seen_images[0] is not None and vlm.seen_images[0].exists()

    # Verify LLM Continual RL figure plotting
    sample_reports = [
        {
            "model_id": "mlx-community/Qwen3-1.7B-4bit",
            "method": m,
            "board_shape": "random",
            "win_matrix": [[0.5, 0.4, 0.3, 0.5], [0.5, 0.6, 0.4, 0.5], [0.4, 0.5, 0.6, 0.5], [0.6, 0.5, 0.5, 0.7]],
            "cl_metrics": compute_cl_metrics(
                np.array([[0.5, 0.4, 0.3, 0.5], [0.5, 0.6, 0.4, 0.5], [0.4, 0.5, 0.6, 0.5], [0.6, 0.5, 0.5, 0.7]]),
                np.array([0.3, 0.3, 0.3, 0.3]),
            ),
            "history": [{"mean_reward": -0.2 + 0.1 * k} for k in range(8)],
        }
        for m in ("naive_grpo", "kl_anchored_grpo")
    ]
    fig = plot_llm_benchmark(sample_reports, tmp_path / "llm_bench.png")
    assert fig.exists() and fig.stat().st_size > 5000


def test_12x12_strict_fog_concealed_unit_invariance():
    """Halving concealed enemy HP/morale must not change any obs tensor or strict staff briefing."""
    from clausewitz.llm.prompting import serialize_staff_briefing

    env = WargameEnv(seed=42)
    p = env.current_player
    vis_u = env.visible_units(p)
    concealed = next(u for u in env.alive_units(1 - p) if not vis_u[u.uid])
    obs_before = encode_observation(env, p, strict_fog=True)
    brief_before = serialize_staff_briefing(env, p, strict_fog=True)
    concealed.hp *= 0.5
    concealed.morale *= 0.5
    obs_after = encode_observation(env, p, strict_fog=True)
    brief_after = serialize_staff_briefing(env, p, strict_fog=True)
    assert np.array_equal(obs_before.grid, obs_after.grid)
    assert np.array_equal(obs_before.globals, obs_after.globals)
    assert np.array_equal(obs_before.action_mask, obs_after.action_mask)
    assert brief_before == brief_after


def test_arena_concealed_unit_on_visible_terrain_and_seeded_policy(tmp_path):
    """Arena state must send per-seat unit visibility and honor checkpoint agent seeds."""
    from clausewitz.doctrine import Terrain
    from clausewitz.server import AgentRegistry, ArenaManager

    # Find or construct a concealed enemy unit sitting on a visible cover hex
    env = WargameEnv(seed=42)
    p0_vis = env.visibility_map(0)
    vis_u0 = env.visible_units(0)
    enemy = next(u for u in env.alive_units(1) if not vis_u0[u.uid])
    # Place enemy in a visible COVER tile at distance >= 3 from all player 0 units so tile is visible but unit is concealed
    from clausewitz.hexgrid import DISTANCE
    p0_positions = [u.pos for u in env.alive_units(0)]
    target_hex = next(
        h for h in range(144)
        if p0_vis[h] and env.unit_at(h) is None and min(DISTANCE[h, p] for p in p0_positions) >= 3
    )
    env.terrain[target_hex] = int(Terrain.COVER)
    enemy.pos = target_hex
    env._cache.clear()
    assert env.visibility_map(0)[enemy.pos]
    assert not env.visible_units(0)[enemy.uid]

    reg = AgentRegistry(checkpoints_dir=tmp_path)
    # Save a tiny dummy checkpoint and verify AgentRegistry passes `seed` into PolicyAgent.generator
    net = HexPolicyNet(d_model=32, n_transformer_layers=1, n_heads=4, condition_on_doctrine=False)
    ckpt = tmp_path / "naive_ppo_seed42.pt"
    torch.save(
        dict(method="naive_ppo", d_model=32, n_transformer_layers=1, n_heads=4, condition_on_doctrine=False, state_dict=net.state_dict()),
        ckpt,
    )
    reg2 = AgentRegistry(checkpoints_dir=tmp_path)
    spec = reg2.get("ckpt:naive_ppo_seed42")
    a1 = spec.factory(101, False)
    a2 = spec.factory(202, False)
    assert a1.generator is not None and a2.generator is not None
    assert a1.generator.initial_seed() == 101 and a2.generator.initial_seed() == 202

    mgr = ArenaManager(registry=reg)
    st = mgr.create_game(theater="schwerpunkt", seed=42, p0_agent="human", p1_agent="random")
    match = mgr._games[st["game_id"]]
    match.env = env
    out = mgr._serialize(match)
    assert enemy.uid not in out["vis_units0"]
    assert out["vis0"][enemy.pos] == 1


def test_benchmark_load_reports_filters_exact_seeds_and_config(tmp_path):
    import json
    from clausewitz.benchmark import load_reports

    for sd, upd in ((42, 60), (43, 60)):
        (tmp_path / f"run_naive_ppo_seed{sd}.json").write_text(
            json.dumps(dict(method="naive_ppo", seed=sd, config=dict(updates_per_theater=upd)))
        )
    loaded = load_reports(tmp_path, methods=["naive_ppo"], seeds=[42], expected_config=dict(updates_per_theater=60))
    assert [r["seed"] for r in loaded["naive_ppo"]] == [42]
    with pytest.raises(ValueError, match="Config mismatch"):
        load_reports(tmp_path, methods=["naive_ppo"], seeds=[42], expected_config=dict(updates_per_theater=99))


def test_ewc_per_example_fisher_independent_of_batch_size():
    """Analytical check: opposing per-example gradients must not cancel in EWC Fisher."""

    class ToyLinearPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, grids, globals_vec, masks, doctrines):
            # grids[:, 0, 0, 0] is +1 or -1; logit0 = w*x, logit1 = 0 -> at w=0, p=(0.5, 0.5)
            # For either sampled action a in {0, 1}, d/dw log p(a|x) = +/- 0.5 * x -> squared = 0.25 * x^2 = 0.25!
            x = grids[:, 0, 0, 0]
            logits = torch.stack([self.w * x, torch.zeros_like(x)], dim=-1)
            return logits, torch.zeros_like(x), logits

    grids = torch.zeros((2, 1, 1, 1))
    grids[0, 0, 0, 0] = 1.0
    grids[1, 0, 0, 0] = -1.0
    dummy = torch.zeros((2, 1))

    e1 = EWCAnchor()
    e1.consolidate(ToyLinearPolicy(), grids, dummy, dummy, dummy, batch_size=1)
    e2 = EWCAnchor()
    e2.consolidate(ToyLinearPolicy(), grids, dummy, dummy, dummy, batch_size=2)
    # Exact analytical Fisher for Bernoulli(0.5) with |x|=1 is 0.25 regardless of batch_size!
    assert np.isclose(float(e1.fisher["w"].item()), 0.25, atol=1e-5)
    assert np.isclose(float(e2.fisher["w"].item()), 0.25, atol=1e-5)
