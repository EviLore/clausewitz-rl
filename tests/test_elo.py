"""Tests for the Bradley-Terry Elo tournament solver and Self-Play League opponent."""

from __future__ import annotations

import numpy as np

from clausewitz.elo import fit_bradley_terry_elo
from clausewitz.game import WargameEnv
from clausewitz.rl.models import HexPolicyNet
from clausewitz.rl.ppo import FrozenPolicyOpponent


def test_bradley_terry_elo_ordering_and_anchor() -> None:
    ids = ["strong", "tactical", "weak"]
    results = []
    # strong beats tactical 8-2, tactical beats weak 9-1, strong beats weak 10-0
    results += [("strong", "tactical", 1.0)] * 8 + [("strong", "tactical", 0.0)] * 2
    results += [("tactical", "weak", 1.0)] * 9 + [("tactical", "weak", 0.0)] * 1
    results += [("strong", "weak", 1.0)] * 10

    elos = fit_bradley_terry_elo(ids, results, anchor_id="tactical", anchor_elo=1000.0)
    assert elos["tactical"] == 1000.0
    assert elos["strong"] > elos["tactical"] + 150.0
    assert elos["weak"] < elos["tactical"] - 200.0


def test_frozen_policy_opponent_produces_legal_actions() -> None:
    model = HexPolicyNet(d_model=32, n_transformer_layers=1, n_heads=2, condition_on_doctrine=True)
    opp = FrozenPolicyOpponent(model, deterministic=False)
    env = WargameEnv(doctrine="schwerpunkt", seed=7, board_shape="aspern_essling")
    act = opp.act(env)
    mask = env.action_mask()
    assert 0 <= act < len(mask)
    assert bool(mask[act])
