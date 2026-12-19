"""Validate every v6 arm before starting a long matched run."""

import hashlib
import json
from pathlib import Path

import pytest

from research.grand_ppo import v6_protocol as v6
from research.grand_ppo.v3 import validate_seed


def test_v6_training_blocks_are_legal_and_disjoint():
    panels = v6.factorial_panels((42, 137), 45)
    assert panels[42] == range(114001, 114091)
    assert panels[137] == range(114201, 114291)
    assert set(panels[42]).isdisjoint(panels[137])
    with pytest.raises(ValueError, match="reserved"):
        v6.factorial_panels((42,), 101)
    with pytest.raises(ValueError, match="distinct"):
        v6.factorial_panels((42, 42), 45)
    with pytest.raises(ValueError):
        validate_seed(115001, training=True)

    start = v6.TRACK_B_START
    v6.validate_waterloo_panels([start], [start + 100], [start + 200], [82001])
    with pytest.raises(ValueError, match="overlap"):
        v6.validate_waterloo_panels([panels[137][0]], [start + 100], [start + 200], [82001])


def test_v6_preflight_and_reuse_of_completed_arms(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for sd in (42, 137):
        ckpt = Path("results/grand_ppo_v5") / f"exit_v5_pure_s{sd}" / "best_val_stoch.pt"
        ckpt.parent.mkdir(parents=True)
        ckpt.write_bytes(b"initial")
        if sd == 42:
            with pytest.raises(FileNotFoundError, match="s137"):
                v6.initial_checkpoints((42, 137))
    assert v6.initial_checkpoints((42, 137))[137] == ckpt
    folder = tmp_path / "run"
    expected = {"seed": 42, "updates": 45}
    assert v6.completed_arm(folder, expected) is None
    folder.mkdir()
    for file in ("best_val.pt", "best_val_det.pt", "final.pt"):
        (folder / file).write_bytes(b"model")
    with pytest.raises(FileExistsError, match="incomplete or active"):
        v6.completed_arm(folder, expected)
    digest = hashlib.sha256(b"model").hexdigest()
    saved = {
        "config": expected,
        "engine_sha256": v6.engine_sha256(),
        "weights_sha256": digest,
        "best_val_weights_sha256": digest,
    }
    (folder / "summary.json").write_text(json.dumps(saved))
    assert v6.completed_arm(folder, expected) == saved
    with pytest.raises(ValueError, match="updates"):
        v6.completed_arm(folder, {**expected, "updates": 44})
    (folder / "final.pt").write_bytes(b"different")
    with pytest.raises(ValueError, match="Checkpoint mismatch"):
        v6.completed_arm(folder, expected)


def test_v6_waterloo_activity_preserves_score_for_orderless_games():
    from research.grand_ppo.v6_protocol import HOLDOUT_SEEDS, staff_summary

    rows = [
        {
            "site": "waterloo",
            "side": 0,
            "seed": seed,
            "turns": 3,
            "orders": 2 if i else 0,
            "order_counts": [0, 2 if i else 0, 0],
            "reward": 0 if i else -1,
            "collapsed": False,
        }
        for i, seed in enumerate(HOLDOUT_SEEDS)
    ]
    ev = {"score": 0.25, "per_game": [*rows, {"site": "waterloo", "side": 1}]}
    compact = staff_summary(ev)
    assert compact["score"] == ev["score"]
    assert "per_game" not in compact and "per_game" in ev
    activity = compact["waterloo_france_activity"]
    assert activity["orderless_games"] == 1
    idle, acted = activity["games"][:2]
    assert idle["first_order_turn_index"] is None and idle["points"] == 0 and not idle["collapsed"]
    assert acted["first_order_turn_index"] == 1 and acted["points"] == 0.5
    with pytest.raises(ValueError, match="one Waterloo France game"):
        staff_summary({"per_game": rows[1:]})
    rows[1]["orders"] = 0
    with pytest.raises(ValueError, match="order counts"):
        staff_summary(ev)
