"""Controlled continuation experiments, matched schedules and public replay records."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from research.credit.analysis import CROSS, LAST, STAGES, crossed, interaction, memory
from research.credit.learn import schedule
from research.credit.panel import DEPTHS, SIZES, adjust, fit_link, task
from research.credit.paths import action
from research.credit.publish import files


def test_paired_starts_and_independent_seed_blocks():
    seeds = set()
    for split, size in SIZES.items():
        for k in range(0, size, 2):
            t = task(split, k)
            assert t == task(split, k + 1)
            assert t["seed"] not in seeds
            seeds.add(t["seed"])
    assert len({task("arena", k)["site"] for k in range(SIZES["arena"])}) == 2
    assert len({task("test", k)["site"] for k in range(SIZES["test"])}) == 4


def test_bad_follower_is_not_an_interaction():
    assert np.isclose(interaction(0.5, 0.75, 0.25, 0.50), 0)
    assert np.isclose(interaction(0.5, 0.75, 0.5, 0.25), -0.50)
    picks = {name: np.ones(32) for name in ("guided", LAST)}
    scores = {n: np.full(32, v) for n, v in zip(CROSS, [0.5, 0.5, 0.25, 0.25], strict=True)}
    assert crossed(scores, picks)["follow"] == [-0.25] * 3
    scores[LAST][0] = 0
    with pytest.raises(ValueError, match="Identical moves"):
        crossed(scores, picks)


def test_immediate_vs_later_loss():
    scores = {"guided": np.full(32, 0.5)}
    for st, name in enumerate(STAGES):
        scores[name] = np.full(32, 0.5)
        scores[name][8 * st : 8 * st + 8] = 0.75
    data = memory(scores)
    assert data["immediate_change"] == [0.25] * 3
    assert data["final_own"] == [-0.25] * 3
    assert data["final_parent"] == [0.0] * 3


def test_value_removal_and_monotone_link():
    row = dict(actions=[17, 63], values=[0.99, 0.01], logits=[0.98, -0.78], pick=17)
    assert action(row, "raw", None) == 17
    assert action(row, "disabled", None) == 63
    assert action(row, "calibrated", [0, 1]) == 17
    assert action(row, "calibrated", [0, 0]) == 63
    x = np.array([0.0, 0.1, 0.5, 0.9, 1.0])
    assert np.isfinite(adjust(x, [0, 1])).all()
    fit = fit_link(x, 1 - x)
    assert fit[1] == 0 and np.allclose(adjust(x, fit), 0.5)


def test_equal_replay_and_no_future_access():
    records = {k: k != 21 for k in range(SIZES["train"])}
    for st in range(len(DEPTHS)):
        plan = schedule(records, st)
        assert plan == schedule({k: v for k, v in records.items() if k // 8 <= st}, st)
        assert len(plan) == 6
        ids = [k for batch in plan for k in batch]
        assert len(ids) == 12 and 21 not in ids
        assert sum(k // 8 < st for k in ids) == (4 if st else 0)
        assert {k for k, v in records.items() if v and k // 8 == st} <= set(ids)


def test_public_cases_and_primary_outcome_match_archive():
    data = json.loads(
        Path("docs/data/credit.js").read_text().removeprefix("const credit = ").removesuffix(";\n")
    )
    report = data["report"]
    with ZipFile("research/data/credit.zip") as z:
        assert z.namelist() == [p.as_posix() for p in files(Path("credit"))]
        assert json.loads(z.read("credit/summary.json")) == report
        for k, row in enumerate(data["cases"]):
            for n, out in zip(CROSS, row["outcomes"], strict=True):
                games = json.loads(z.read(f"credit/endings/{n}/{k:03}.json"))
                assert [g["score"] for g in games] == out
        for name, rec in report["arena"]["players"].items():
            values = [
                json.loads(z.read(f"credit/matches/{name}/{k:03}.json"))["score"]
                for k in range(SIZES["arena"])
            ]
            assert values == rec["values"]
            assert np.mean(values) == rec["score"][0]
    matrix = np.array([[np.mean(x) for x in r["outcomes"]] for r in data["cases"]])
    repeats = np.array([r["repeats"] for r in data["cases"]])
    fresh = interaction(*repeats.mean(axis=1).T)
    assert len(matrix) == SIZES["test"]
    assert np.isclose(np.mean(fresh), report["repeats"]["fresh"]["interaction"][0])
    assert np.isclose(
        (np.mean(interaction(*matrix.T)) + 3 * np.mean(fresh)) / 4,
        report["repeats"]["pooled"]["interaction"][0],
    )
    assert np.mean(interaction(*matrix.T)) == report["cross"]["interaction"][0]
    assert sum(len(r["cells"]) for r in data["cases"]) == report["calibration"]["count"]
    assert len(data["examples"]) == sum(r["boards"] for r in report["training"])
    players = report["arena"]["players"]
    assert (
        report["arena"]["primary"][0]
        == players["qwen_target"]["score"][0] - players["champion_target"]["score"][0]
    )
