"""Waterloo group assignments, matched handoffs and archive checks."""

import copy
import gzip
import json

import pytest

from research.grand_ppo.v3 import validate_seed
from research.grand_ppo.v5_openings import (
    ARCHIVE,
    DEFENSE,
    FARM,
    FOLLOWUP_SEEDS,
    OPENINGS,
    SEEDS,
    allocate,
    scripted_orders,
)
from research.grand_ppo.v5_openings_report import paired, report, validate
from research.independent_v2.scenarios import (
    DEV_EVAL_SEEDS,
    LOCKED_TEST_SEEDS,
    assert_disjoint_panels,
)


def view(t):
    corps = [
        {
            "number": n,
            "id": n + 10,
            "pending": None,
            "order": {"mode": "press" if n in FARM else "march"},
        }
        for n in range(8)
    ]
    goals = [{}, {"name": "La Haye Sainte", "i": 55}, {}, {}, {"name": "Plancenoit", "i": 60}]
    return {"corps": corps, "goals": goals, "turn": t}, {"corps": dict.fromkeys(range(8))}


def test_two_turn_factorial_is_disjoint_and_within_budget():
    expected = {"stop": set(), "farm": set(FARM), "defense": set(DEFENSE), "both": set(range(8))}
    for op in OPENINGS:
        assert scripted_orders(*view(1), op, "cycle") == []
        orders = [scripted_orders(*view(t), op, "cycle") for t in (2, 3)]
        assert max(map(len, orders)) <= 4
        ids = [o["c"] - 10 for group in orders for o in group]
        assert len(set(ids)) == len(ids) and set(ids) == expected[op]
        for group in orders:
            for o in group:
                assert (o["mode"], o["target"]) == (
                    ("press", 55) if o["c"] - 10 in FARM else ("march", 60)
                )


def test_hybrid_reserves_group_and_gives_schedule_priority():
    proposals = [{"c": 10 + i, "mode": "rally"} for i in (0, 1, 2, 3)]
    assert allocate(*view(4), proposals, FARM) == proposals[1:]
    assert allocate(*view(10), proposals, FARM) == [
        {"c": 10, "mode": "hold"},
        {"c": 15, "mode": "hold"},
        *proposals[1:3],
    ]
    assert len(allocate(*view(12), proposals, DEFENSE)) == 4
    obs, enc = view(29)
    obs["corps"][0]["order"]["mode"] = "hold"
    obs["corps"][5]["pending"] = {"at": 30}
    assert allocate(obs, enc, [], FARM) == [{"c": 10, "mode": "press", "target": 55}]
    assert scripted_orders(*view(34), "both", "cycle", FARM) == [
        {"c": 10, "mode": "hold"},
        {"c": 15, "mode": "hold"},
    ]


def test_archived_games_have_matched_states_and_separate_training_panels():
    assert_disjoint_panels(
        main=SEEDS, followup=FOLLOWUP_SEEDS, dev=DEV_EVAL_SEEDS, locked=LOCKED_TEST_SEEDS
    )
    for sd in SEEDS + FOLLOWUP_SEEDS:
        validate_seed(sd, training=True)
    data = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    summary = report(data)
    assert summary["games"] == 256
    assert summary["followup"]["games"] == 112
    grid = validate(data)
    for name in ("v5_42", "v5_137"):
        assert summary["primary"][name]["score"]["mean"] == 0
        assert paired(grid[name]["both"], grid[name]["stop"]) == summary["primary"][name]
    with pytest.raises(ValueError, match="Unpaired"):
        paired(grid["cycle"]["both"], grid["persist"]["both"][::-1])
    for followup in (True, False):
        for key, value in (
            ("handoff", "0" * 64),
            ("start", "0" * 64),
            ("seed", 1),
            ("opening_orders", 99),
        ):
            bad = copy.deepcopy(data)
            bad["followup" if followup else "runs"]["cycle"]["games"][0][key] = value
            with pytest.raises(ValueError):
                validate(bad, followup)
