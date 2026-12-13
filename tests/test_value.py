"""Invariants for counterfactual supervision and continual evaluation."""

from copy import deepcopy

import numpy as np
import pytest

from clausewitz.battlefields import BATTLES
from clausewitz.hexgrid import NEIGHBORS
from clausewitz.maps import ALL_SITES, board_shape_mask
from research.direct.games import legal, world
from research.value.analysis import changes
from research.value.games import ARMS, STAGES, N, task
from research.value.play import VARIANTS, arena, cases
from research.value.policy import validate
from research.value.sample import candidates, finalists, priority, schedule


def test_independent_seeds_and_new_footprints():
    all_tasks = [
        task(split, k) for split in ("train", "probe") for k in range(N * len(STAGES))
    ] + cases()
    assert len({t["seed"] for t in all_tasks}) == 112
    assert all(task("train", k)["greedy"] == (k >= 5 * N) for k in range(N * len(STAGES)))
    footprints = {board_shape_mask(key).tobytes() for key in ALL_SITES}
    old = BATTLES.copy()
    for k, t in enumerate(cases()):
        env = arena(t)
        mask = env.layout.playable
        assert BATTLES == old
        assert np.array_equal(mask, mask[::-1])
        assert np.array_equal(env.terrain, env.terrain[::-1])
        if k < len(VARIANTS):
            assert mask.tobytes() not in footprints
            footprints.add(mask.tobytes())
        pending = [env.layout.hq[0]]
        seen = set(pending)
        while pending:
            for h in NEIGHBORS[pending.pop()]:
                if mask[h] and h not in seen:
                    pending.append(h)
                    seen.add(h)
        assert len(seen) == mask.sum()
        assert all(mask[u.pos] for u in env.units)


def test_counterfactual_budget_and_uncertainty():
    env = world(task("train", 0))
    actions = legal(env)
    row = dict(logits=list(range(len(actions))))
    ids = candidates(env, 0, row, [1] + [0] * (len(actions) - 1))
    assert ids[:2] == [len(actions) - 1, 0]
    assert len(set(ids)) == len(ids) == min(6, len(actions))
    assert candidates(env, 0, row, [1] + [0] * (len(actions) - 1)) == ids
    games = [
        [dict(score=s) for s in r]
        for r in ((1, 1, 1), (0.5, 0.5, 0.5), (0, 0.5, 1), (1, 1, 0), (0, 0, 0))
    ]
    assert finalists(games) == [0, 3, 2]
    assert finalists(games[:1]) == [0]


def test_no_future_examples_and_priority():
    def record(reward):
        return dict(
            label=dict(games=[[dict(score=0)], [dict(score=reward)]]), decision=dict(logits=[2.0, 1.0])
        )

    recs = {i: record(float(i % 2)) for i in range(3 * N)}
    assert 0 < priority(recs[1]) < 1
    assert priority(recs[0]) == 0
    recs[2]["label"] = None
    for arm in ARMS:
        plan = schedule(recs, 1, arm)
        assert len(plan) == 6
        ids = [k for pair in plan for k in pair]
        assert set(range(N, 2 * N)) <= set(ids)
        assert max(ids) < 2 * N
        assert sorted(k for k in ids if k < N) == ([1, 3, 5, 7] if arm in ("combined", "replay") else [])
        before = schedule(recs, 0, arm)
        assert all(k < N and k != 2 for pair in before for k in pair)


def test_forward_transfer_and_forgetting_sign():
    data = changes([0.5, 0.5, 0.5], [[0.75, 0.6, 0.5], [0.5, 0.7, 0.4], [0.375, 0.8, 0.6]])
    assert data["learning"] == pytest.approx((0.25 + 0.1 + 0.2) / 3)
    assert data["forgetting"] == pytest.approx((0.375 - 0.1) / 2)
    assert data["forward"] == pytest.approx(0)
    assert data["final"] == pytest.approx((0.375 + 0.8 + 0.6) / 3)


def test_validate_rejects_nonfinite_values_and_wrong_moves():
    from research.transfer.learn import signature, view

    env = world(task("train", 3))
    actions = legal(env)
    row = dict(
        logits=list(range(len(actions))),
        values=[0.5] * len(actions),
        actions=actions,
        inputs=signature(env, view(env, "guided")),
        pick=actions[-1],
    )
    validate(env, row)
    for key, value in (
        ("values", [float("nan")] * len(actions)),
        ("pick", actions[0]),
        ("actions", actions[:-1]),
        ("inputs", "private"),
    ):
        bad = deepcopy(row)
        bad[key] = value
        with pytest.raises(ValueError):
            validate(env, bad)


def test_probe_contrast_uses_within_stage_pairing():
    from research.value.analysis import probe_interval

    assert probe_interval([0] * 48) == [0, 0, 0]
    assert probe_interval([1] * 24 + [-1] * 24) == [0, 0, 0]


def test_course_matches_archived_choices_and_rewards():
    import json
    from pathlib import Path
    from zipfile import ZipFile

    from research.value.publish import files

    data = json.loads(
        Path("docs/data/value.js").read_text().removeprefix("const study = ").removesuffix(";\n")
    )
    with ZipFile("research/data/value.zip") as archive:

        def get(path):
            return json.loads(archive.read("value/" + path))

        assert sorted(archive.namelist()) == sorted(str(p) for p in files(Path("value")))
        assert get("summary.json") == data["summary"]
        assert len(data["boards"]) == 48
        for arm in ARMS:
            for row in data["examples"][arm]:
                rec = get(f"{arm}/examples/{row['k']:03}.json")
                assert row["outcomes"] == [[g["score"] for g in r] for r in rec["label"]["games"]]
                assert row["ids"][0] == row["pick"]
                assert len(row["cells"]) == len(row["probs"]) == len(row["values"])
                assert np.isclose(sum(row["probs"]), 1)
            for st in range(6):
                rows = get(f"predictions/{arm}/{st + 1:03}.json")["rows"]
                assert data["snapshots"][arm][st] == [
                    r["actions"].index(r["pick"]) if r else None for r in rows
                ]
        for k, r in enumerate(data["boards"]):
            record = get(f"probe/{k:03}.json")
            if not r:
                assert not record["actions"]
                continue
            assert len(r["cells"]) == len(r["logits"]) == len(r["values"]) == len(r["results"])
            assert r["results"] == [[g["score"] for g in trials] for trials in record["trials"]]
        assert len(data["differences"]) == 32
        for k, diff in enumerate(data["differences"]):
            a, b = [get(f"matches/{name}/{k:03}.json") for name in ("guided", "combined")]
            if not diff:
                assert a["moves"] == b["moves"]
                continue
            idx = diff["n"] - 1
            left, right = a["choices"][idx], b["choices"][idx]
            assert left["inputs"] == right["inputs"]
            assert left["actions"][diff["prior"]] == left["pick"]
            assert right["actions"][diff["pick"]] == right["pick"]
            assert left["pick"] != right["pick"]
            for name in ("guided", "combined", "champion"):
                handoff = get(f"handoff/{name}/{k:03}.json")
                assert [r["horizon"] for r in handoff] == [1, 3, 10, 30]
                assert all(r["decisions"] <= r["horizon"] for r in handoff)
