"""Check the pressure design, archived evaluation and paired comparisons."""

import subprocess
from collections import Counter
from copy import deepcopy

import numpy as np
import pytest

from research.grand_ppo import v5_adapt_grid as grid
from research.grand_ppo import v5_adapt_report as study


@pytest.fixture(scope="module")
def data():
    return grid.load(grid.ARCHIVE)


def test_replay_against_prior_pressure_study():
    subprocess.run(["node", "--test", str(grid.HERE / "v5_adapt_game.test.cjs")], check=True)


def test_real_transfer_panel_replays_both_draws(data):
    jobs = [
        (row["seed"], row["futureSeed"], grid.plans("transfer", 0), grid.clock())
        for row in data["transfer"][:2]
    ]
    assert grid.run_jobs(jobs, 1, grid.GAME) == data["transfer"][:2]


def test_frozen_choices_and_training_labels_are_bound(data, monkeypatch):
    monkeypatch.setattr(study, "streams", lambda: data["frozen"]["design"]["jobs"])
    changed = deepcopy(data["frozen"])
    changed["fits"]["a"]["fixed"] = "farm"
    with pytest.raises(ValueError, match="Frozen"):
        study.verify({**data, "frozen": changed})
    swapped = {"a": data["training"]["b"], "b": data["training"]["a"]}
    with pytest.raises(ValueError, match="Unpaired"):
        study.verify({**data, "training": swapped})


def test_balanced_pressure_and_unseen_dates_and_corps(data):
    panel = data["frozen"]["design"]["plans"]
    assert panel["a"] == panel["b"]
    for split, designs in panel.items():
        for i in range(3):
            pairs = Counter()
            for d in designs:
                attack, release = d[f"s{i}"], d[f"t{i}"]
                assert attack == {**release, "until": None}
                pairs[release["from"], release["until"]] += 1
            assert sorted(pairs.values()) == ([7] * 9 if split == "transfer" else [15] * 4)

    def values(split, field):
        entries = (d[name][field] for d in panel[split] for name in grid.NAMES[2::2])
        return {tuple(v) if field == "corps" else v for v in entries}

    for field in ("from", "until", "corps"):
        assert values("a", field).isdisjoint(values("transfer", field))


def test_reject_aliased_draws_and_low_seeds(data):
    jobs = data["frozen"]["design"]["jobs"]
    grid.check_streams(jobs)
    for mutation in (
        {"futureSeed": jobs[0]["seed"]},
        {"seed": jobs[1]["seed"]},
        {"futureSeed": 999999},
        {"draw": 0},
    ):
        with pytest.raises(ValueError):
            grid.check_streams([*jobs[:-1], {**jobs[-1], **mutation}])


def test_reject_unpaired_and_impossible_records(data):
    jobs = data["frozen"]["design"]["jobs"]
    rows = list(data["transfer"])

    def reject(message):
        with pytest.raises(ValueError, match=message):
            grid.validate(rows, jobs, "transfer")
        rows[1] = deepcopy(data["transfer"][1])

    rows[1] = deepcopy(rows[1])
    rows[1]["futureSeed"] = rows[0]["futureSeed"]
    reject("Unpaired")
    for b in rows[1]["branches"].values():
        b["history"][28][0] += 1
    reject("before continuation")
    rows[1]["branches"]["t0"]["history"][39][0] += 1
    reject("before attack")
    rows[1]["branches"]["t0"]["history"][49][0] += 1
    reject("before release")
    rows[1]["branches"]["s0"]["returned"] = [3]
    reject("intervention")
    rows[1]["branches"]["quiet"]["handoff"] = "z" * 64
    reject("report series")
    rows[1]["branches"]["quiet"]["farm"]["turns"] = 55
    reject("budget")
    rows[1]["branches"]["quiet"]["clock"]["orders"] = 433
    reject("budget")


def test_shuffle_preserves_current_report_and_each_games_past():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(10, 56, 10))
    y = study.scramble(x, rng)
    assert np.array_equal(x[:, -1], y[:, -1])
    assert not np.array_equal(x, y)
    for before, after in zip(x, y, strict=True):
        assert sorted(map(tuple, before)) == sorted(map(tuple, after))


def test_paired_bootstrap_never_splits_opponents_or_draws():
    # Within each opening, any change in one draw is cancelled by the other.
    x = np.arange(21).reshape(3, 1, 7) * np.array([1, -1])[None, :, None]
    idx = np.random.default_rng(41).integers(3, size=(50, 3))
    for names in study.PANELS.values():
        means = study.block_values(x, names, 3, 2)
        assert study.contrast(means, np.zeros(3), idx) == {"mean": 0, "ci95": [0, 0]}
    # A nonzero effect in just one opening still contributes a full block.
    x[0] = 1
    assert study.block_values(x, ["s0"], 3, 2).tolist() == [1, 0, 0]


def test_shared_ceiling_and_strict_reversals_exclude_ties():
    # First pair splits, second has a tie, last favors farm in both games.
    scores = np.array([[0, 0, 1, 0, 0, 0, 0], [0, 1, 0, 0, 1, 1, 1], [0] * 7])
    q = {k: np.zeros(7) for k in ("fixed", "rule", "current", "quadratic", "history", "two", "repeat")}
    q["history"] = scores[1]
    r = study.reversals(scores, q, np.zeros((20, 1), dtype=int))
    assert r["strict_reversals"] == 1 and r["pairs"] == 3
    # Shared choices earn 1, 1 and 2 points respectively. The tied game scores zero.
    assert r["shared_ceiling"] == pytest.approx(4 / 6)
    assert r["decisions"]["fixed"]["both_correct_on_reversals"] == 0
    history = r["decisions"]["history"]
    assert history["both_correct_on_reversals"] == 1
    assert history["switches_all_pairs"] == 2
    assert history["vs_shared_ceiling"]["mean"] == pytest.approx(1 / 6)


def test_frozen_transfer_reproduces_both_decisions(data):
    r = study.report(data)
    assert r["adaptive"] is True and r["memory"] is False
    assert r["cost"]["transfer"] == {
        "streams": 126,
        "decisions": 882,
        "terminal_games": 2646,
        "steps": 181314,
    }
    assert sum(x["any_returned"] for x in r["transfer_audit"].values()) == 329
    assert r["transfer_visibility"] == {
        "same_history": 49,
        "same_current": 50,
        "no_return_same_history_and_endings": 49,
        "reversals_same_current": 0,
    }
    for k, (current, history) in {"a": (782.5, 800), "b": (790.5, 805.5)}.items():
        fit = r["fits"][k]
        assert fit["train_fixed"] == "ridge"
        scores = fit["transfer"]["full"]["scores"]
        assert scores["fixed"] == scores["ridge"] == pytest.approx(673 / 882)
        assert scores["current"] == pytest.approx(current / 882)
        assert scores["history"] == pytest.approx(history / 882)
        assert fit["reversals"]["strict_reversals"] == 65
        assert fit["reversals"]["shared_ceiling"] == pytest.approx(671 / 756)
