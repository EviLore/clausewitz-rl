"""Rebuild the transfer comparisons from saved choices and game endings."""

import argparse
from pathlib import Path

import numpy as np

from clausewitz.game import HOLD
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.direct.arena import file
from research.direct.games import THEATER_ORDER, initialize, legal, path, position
from research.direct.learn import check
from research.direct.policy import BETA, LR
from research.intervention.skills import digest
from research.transfer.games import PANELS, opening, tasks
from research.transfer.learn import (
    ARMS,
    COEF,
    OUT,
    PREVIOUS,
    schedule,
    signature,
    teacher,
    view,
)
from research.transfer.play import match


def interval(values):
    """Equal map weights. Keep both seats and paired differences together."""
    a = np.array(values, dtype=float).reshape(len(THEATER_ORDER), -1, 2).mean(axis=2)
    idx = np.random.default_rng(2026).integers(a.shape[1], size=(20000, *a.shape))
    sims = a[np.arange(len(a))[None, :, None], idx].mean(axis=(1, 2))
    return [float(a.mean()), *np.quantile(sims, [0.025, 0.975]).tolist()]


def layout_interval(by_site, other):
    """Exploratory robustness check. Resample entire layouts across campaigns and seeds."""
    diff = np.array([row["guided"] - row[other] for row in by_site.values()])
    sims = np.random.default_rng(2026).choice(diff, size=(20000, len(diff))).mean(axis=1)
    return [float(diff.mean()), *np.quantile(sims, [0.025, 0.975]).tolist()]


def training(root, previous, with_teacher=False):
    check(previous, "replay")
    for arm in ARMS[1:]:
        base = root / arm
        info = read(base / "lock.json")
        if (
            info["arm"] != arm
            or info["steps"] != digest(base / "steps.json")
            or info["coef"] != (COEF if arm == "guided" else 0.0)
            or info["source"] != digest(previous / "replay" / "steps.json")
            or len(info["stages"]) != 4
        ):
            raise ValueError("Unmatched weights or training record")
        for item in info["stages"]:
            if set(item["changed"]) != set(LR) or min(item["changed"].values()) <= 0:
                raise ValueError("Frozen group")
        for step, (st, pair, flips) in zip(read(base / "steps.json"), schedule(previous), strict=True):
            if step["stage"] != st or set(step["norms"]) != set(LR):
                raise ValueError("Bad stage")
            for k, flip, row, metrics in zip(
                pair, flips, step["examples"], step["metrics"], strict=True
            ):
                env = position(read(path(previous, k)))
                swap = bool(flip) and arm != "goals"
                loss, value, kl = metrics
                if (
                    row["swap"] != swap
                    or row["k"] != k
                    or row["inputs"] != signature(env, view(env, arm, swap))
                    or not np.isfinite(metrics).all()
                    or ("teacher" in row) != (arm == "guided")
                ):
                    raise ValueError("Different training example")
                if arm == "guided":
                    p = row["teacher"]
                    if len(p) != len(legal(env)) or min(p) < 0 or not np.isclose(sum(p), 1):
                        raise ValueError("Bad teacher")
                    if with_teacher:
                        np.testing.assert_allclose(p, teacher(env), atol=1e-6)
                    if loss < BETA * kl - value - 1e-6:
                        raise ValueError("Negative cross entropy")
                else:
                    np.testing.assert_allclose(loss, BETA * kl - value, atol=1e-6)


def compare(root, split):
    _, sites, _, arms = PANELS[split]
    folder = root / split
    panel = tasks(split)
    names = ("champion", *arms)
    scores = {a: [] for a in names}
    metrics = {
        a: dict(agreement=0, occupied=0, switched=0, goals=0, decisions=0, options=0, continuations=0)
        for a in names
    }
    # Exploratory split using only the common start, before any intervention.
    groups = {}
    eligible = available = 0
    for k in range(2 * len(panel)):
        saved = read(file(folder, "starts", k))
        env = opening(folder, k, panel[k // 2], k % 2, saved)
        if not env.done:
            eligible += 1
            occupied = env.legal_masks()[1]
            available += int(occupied.any())
            ref = legal(env)[int(np.argmax(saved["teacher"]))]
            key = "unavailable"
            if occupied.any():
                key = "preferred" if ref != HOLD and occupied[ref] else "alternative"
            group = groups.setdefault(
                key, dict(n=0, occupied=dict.fromkeys(names, 0), scores=dict.fromkeys(names, 0.0))
            )
            group["n"] += 1
        for name in names:
            runs = read(file(folder, name, k))
            games = runs["games"]
            scores[name].append(float(np.mean([g["score"] for g in games])))
            m = metrics[name]
            m["goals"] += sum(g["score"] == 1 and g["reason"] == "hq_captured" for g in games)
            m["continuations"] += len(games)
            m["decisions"] += len(runs["moves"])
            if env.done:
                continue
            pick = runs["moves"][0]
            m["agreement"] += int(pick == ref)
            selected = int(pick != HOLD and occupied[pick])
            m["occupied"] += selected
            group["occupied"][name] += selected
            group["scores"][name] += scores[name][-1]
            if name != "champion":
                answers = read(file(folder / "answers", name, k))
                m["options"] += sum(len(r["actions"]) for r in answers["rows"])
                if split == "new":
                    m["switched"] += int(pick != answers["swapped"]["pick"])
    for entry in groups.values():
        entry["scores"] = {a: total / entry["n"] for a, total in entry["scores"].items()}
    by_site = {}
    for site in sites:
        mask = np.repeat([t["site"] == site for t in panel], 2)
        by_site[site] = {a: float(np.mean(np.array(v)[mask])) for a, v in scores.items()}
    return dict(
        eligible=eligible,
        available=available,
        metrics=metrics,
        exploratory=groups,
        sites=by_site,
        by_layout={a: layout_interval(by_site, a) for a in ("original", "champion")},
        scores={a: interval(v) for a, v in scores.items()},
        differences={
            a: interval(np.subtract(scores["guided"], v)) for a, v in scores.items() if a != "guided"
        },
    )


def summarize(root, previous, with_teacher=False):
    training(root, previous, with_teacher)
    sha = read(root / "guided" / "lock.json")["stages"][-1]["hash"]
    full = []
    for k in range(8):
        saved = read(file(root, "exhibition", k))
        if match(None, sha, k, saved) != saved:
            raise ValueError("Bad exhibition")
        full.append(
            dict(
                site=saved["task"]["site"],
                side=k % 2,
                score=saved["score"],
                reason=saved["reason"],
                decisions=len(saved["choices"]),
            )
        )
    return dict(full=full, **{split: compare(root, split) for split in PANELS})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--previous", type=Path, default=PREVIOUS)
    cli.add_argument("--with-teacher", action="store_true")
    args = cli.parse_args()
    initialize()
    data = summarize(args.root, args.previous, args.with_teacher)
    write(args.root / "summary.json", data)
    print(data["new"]["scores"], data["new"]["differences"])
