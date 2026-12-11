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
