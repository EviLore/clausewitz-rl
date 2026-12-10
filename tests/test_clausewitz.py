"""Unit and integration tests for clausewitz-rl hex wargame, PPO, and Continual RL."""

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
from clausewitz.doctrine import DOCTRINE_DIM, THEATER_ORDER, THEATERS, Terrain, UnitType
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
    # 180-degree rotation is an involution preserving distances
    for i in (0, 17, 71, 72, 143):
        assert rotate_180(rotate_180(i)) == i
        for nb in NEIGHBORS[i]:
            assert DISTANCE[rotate_180(i), rotate_180(nb)] == 1


@pytest.mark.parametrize("theater", THEATER_ORDER)
def test_map_symmetry_and_full_game_completion(theater: str):
    env = WargameEnv(doctrine=theater, seed=123)
    # Terrain must be exactly 180-degree symmetric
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


def test_fog_of_war_cover_concealment_and_ew_jamming():
    env = WargameEnv(doctrine="drone_ew", seed=7)
    # Place P0 infantry at (6, 4), P1 infantry in COVER at distance 2: concealed unless adjacent or drone
    p0_inf = to_index(6, 4)
    p1_inf = to_index(6, 6)
    assert DISTANCE[p0_inf, p1_inf] == 2
    env.setup_scenario(
        [(0, UnitType.INFANTRY, p0_inf), (1, UnitType.INFANTRY, p1_inf)],
        terrain_overrides={p1_inf: Terrain.COVER},
    )
    vis = env.visible_units(0)
    assert vis[0] and not vis[1], "Ground unit in COVER at distance 2 should be concealed from infantry"

    # Now add a P0 drone nearby (within vision) -> reveals covered unit
    p0_drone = to_index(5, 5)
    env.setup_scenario(
        [(0, UnitType.INFANTRY, p0_inf), (0, UnitType.DRONE, p0_drone), (1, UnitType.INFANTRY, p1_inf)],
        terrain_overrides={p1_inf: Terrain.COVER},
    )
    assert env.visible_units(0)[2], "ISR drone should spot concealed enemy unit in cover"

    # Enemy ADA within ew_radius jams drone vision
    p1_ada = to_index(4, 5)
    env.setup_scenario(
        [(0, UnitType.DRONE, p0_drone), (1, UnitType.AIR_DEFENSE, p1_ada)],
    )
    assert env.vision_range(env.units[0]) < env.doctrine.drone_vision


def test_bfs_supply_interdiction():
    env = WargameEnv(doctrine="contested_logistics", seed=11)
    hq0 = env.layout.hq[0]
    # Place P0 infantry far from HQ (beyond supply_range=5) with no intermediate depots
    far_hex = to_index(0, 0)
    assert DISTANCE[hq0, far_hex] > env.doctrine.supply_range
    env.setup_scenario([(0, UnitType.INFANTRY, far_hex), (1, UnitType.INFANTRY, to_index(0, 11))])
    assert not env.units[0].in_supply


def test_canonical_observation_and_action_roundtrip():
    env = WargameEnv(doctrine="open_maneuver", seed=5)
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
    env = WargameEnv(doctrine="urban_asymmetric", seed=19)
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
        # Illegal actions must be masked to -1e4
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
        theater="open_maneuver",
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

    ev = evaluate_on_theater(net, "open_maneuver", n_games=2, device=device, seed=0, opponent_kind="random")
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
    # BWT = mean((0.40-0.80), (0.65-0.85), (0.80-0.90)) = mean(-0.4, -0.2, -0.1) = -0.2333
    assert m["backward_transfer"] == pytest.approx(-0.2333, abs=1e-4)
    # FWT = mean((0.20-0.10), (0.30-0.10), (0.35-0.10)) = mean(0.10, 0.20, 0.25) = 0.1833
    assert m["forward_transfer"] == pytest.approx(0.1833, abs=1e-4)


def test_hq_requires_one_full_turn_hold():
    env = WargameEnv(doctrine="open_maneuver", seed=3)
    hq1 = env.layout.hq[1]
    adj = NEIGHBORS[hq1][0]
    p1_far = to_index(6, 6)
    env.setup_scenario([(0, UnitType.INFANTRY, adj), (1, UnitType.INFANTRY, p1_far)])
    # Stepping onto enemy HQ contests it without ending the game immediately
    env.step(hq1)
    assert not env.done
    # After P1's turn completes without killing the occupying unit, P0 wins on next turn start
    env.step(HOLD)
    assert env.done
    assert env.winner == 0
    assert env.end_reason == "hq_captured"


def test_artillery_forward_observer_and_supply_hold_repair():
    env = WargameEnv(doctrine="open_maneuver", seed=9)
    art_pos = to_index(6, 3)
    target_pos = to_index(6, 6)
    assert DISTANCE[art_pos, target_pos] == 3
    # Unspotted long-range artillery
    env.setup_scenario([(0, UnitType.ARTILLERY, art_pos), (1, UnitType.INFANTRY, target_pos)])
    dmg_unspotted = env.expected_damage(env.units[0], env.units[1])
    # Spotted by ISR drone
    env.setup_scenario(
        [(0, UnitType.ARTILLERY, art_pos), (0, UnitType.DRONE, to_index(5, 5)), (1, UnitType.INFANTRY, target_pos)]
    )
    dmg_spotted = env.expected_damage(env.units[0], env.units[2])
    assert dmg_spotted > dmg_unspotted * 1.6

    # Damaged in-supply unit holding on friendly HQ recovers HP
    hq0 = env.layout.hq[0]
    env.setup_scenario([(0, UnitType.INFANTRY, hq0), (1, UnitType.INFANTRY, env.layout.hq[1])])
    env.units[0].hp = 5.0
    env.step(HOLD)
    assert env.units[0].hp > 5.0

