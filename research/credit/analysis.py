"""Paired diagnostics, replay checks and autonomous scores for the follow-up study."""

import argparse
from pathlib import Path

import numpy as np

from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.credit.arena import identity, match
from research.credit.diagnose import CONTROLS, FROZEN, STAGES
from research.credit.learn import ANCHOR, RATES, TEACHER, N, branch, reference, schedule
from research.credit.panel import ARMS, DEPTHS, OUT, PLAYERS, SIZES, adjust
from research.credit.paths import score
from research.credit.repeat import CROSS, LAST, verify
from research.direct.arena import file
from research.intervention.skills import digest
from research.transfer.analysis import interval
from research.value.games import means
from research.value.policy import PARENT

TEST = range(SIZES["test"])


def interaction(a, b, c, d):
    """Rows are followers. Columns are Guided and Combined picks respectively."""
    return (d - c) - (b - a)


def crossed(scores, picks):
    a, b, c, d = (scores[name] for name in CROSS)
    same = picks["guided"] == picks[LAST]
    if np.any((a != b) & same) or np.any((c != d) & same):
        raise ValueError("Identical moves led to different outcomes")
    return dict(
        same=int(same.sum()),
        champion_gap=interval(b - a),
        combined_gap=interval(d - c),
        interaction=interval(interaction(a, b, c, d)),
        follow=interval(((c - a) + (d - b)) / 2),
        guided_follow=interval(c - a),
        combined_follow=interval(d - b),
        reversals=int(((b > a) & (d < c)).sum()),
        opposite=int(((b < a) & (d > c)).sum()),
    )


def calibration(root, paths, picks, scores):
    fit = read(root / "calibration.json")
    forecasts, actual = [], []
    losses = {n: [] for n in ("raw", "calibrated", "constant")}
    single = {n: [] for n in picks}
    for k in TEST:
        row = read(file(root, "test", k))
        y = np.array([[g["score"] for g in games] for games in row["trials"]])
        start = paths[LAST][k]["choices"][0]
        if any(paths[n][k]["choices"][0] != start for n in ("disabled", "calibrated")):
            raise ValueError("Ablations must begin with the same logits")
        x = np.array(start["values"])
        forecasts.extend(x.tolist())
        actual.extend(y.mean(axis=1).tolist())
        for name, pred in zip(
            losses, (x, adjust(x, fit["coefficients"]), np.full_like(x, 0.5)), strict=True
        ):
            losses[name].append(float(np.mean((pred[:, None] - y) ** 2)))
        for name in single:
            single[name].append(float(y[row["actions"].index(picks[name][k])].mean()))
    diff = np.array(losses["calibrated"]) - losses["raw"]
    return dict(
        fit=fit,
        count=len(actual),
        observed=float(np.mean(actual)),
        raw=float(np.mean(forecasts)),
        calibrated=float(adjust(forecasts, fit["coefficients"]).mean()),
        mse={n: interval(v) for n, v in losses.items()},
        mse_delta=interval(diff),
        one={n: interval(v) for n, v in single.items()},
        one_gap=interval(np.subtract(single[LAST], single["guided"])),
        changes={n: int((picks[n] != picks[LAST]).sum()) for n in ("disabled", "calibrated")},
        gains={n: interval(scores[n] - scores[LAST]) for n in ("disabled", "calibrated")},
    )


def memory(scores):
    names = ("guided", *STAGES)
    matrix = np.array([scores[n] for n in names]).reshape(len(names), 4, -1)
    own = np.concatenate([matrix[j + 1, j] for j in range(4)])
    before = np.concatenate([matrix[j, j] for j in range(4)])
    return dict(
        matrix=matrix.mean(axis=2).tolist(),
        own=interval(own),
        immediate_change=interval(own - before),
        own_parent=interval(own - scores["guided"]),
        final_own=interval(scores[LAST] - own),
        final_parent=interval(scores[LAST] - scores["guided"]),
    )


def diagnostics(root):
    names = (*FROZEN, *CONTROLS)
    paths = {n: [read(file(root / "paths", n, k))["path"] for k in TEST] for n in names}
    scores = {n: np.array([score(read(file(root / "endings", n, k))) for k in TEST]) for n in names}
    picks = {
        n: np.array([p["moves"][0] for p in paths[n]])
        for n in ("guided", *STAGES, "disabled", "calibrated")
    }
    return dict(
        scores={n: interval(v) for n, v in scores.items()},
        cross=crossed(scores, picks),
        calibration=calibration(root, paths, picks, scores),
        memory=memory(scores),
    )


def verify_arm(root, arm, refs):
    folder = root / arm
    info = read(folder / "lock.json")
    steps = read(folder / "steps.json")
    if (
        info["arm"] != arm
        or info["parent"] != PARENT
        or info["steps"] != digest(folder / "steps.json")
        or info["rates"] != RATES
        or info["anchor"] != ANCHOR
        or info["teacher"] != TEACHER
    ):
        raise ValueError("Training settings changed")
    records = {}
    for k, ref in enumerate(refs):
        records[k] = read(file(folder, "examples", k))
        for i, rec in zip(ref["ids"] if ref else [], records[k], strict=True):
            move = ref["base"]["actions"][i]
            if rec != branch(root, arm, k, move, rec["path"], rec["games"]):
                raise ValueError("Changed branch")
    plan = []
    for st, (depth, stage) in enumerate(zip(DEPTHS, info["stages"], strict=True)):
        if (
            stage["depth"] != depth
            or set(stage["changed"]) != set(RATES)
            or min(stage["changed"].values()) <= 0
        ):
            raise ValueError("Unmatched or frozen group")
        plan.extend((st, pair) for pair in schedule(records, st))
    for step, (st, pair) in zip(steps, plan, strict=True):
        if (
            step["stage"] != st
            or step["pair"] != pair
            or set(step["norms"]) != set(RATES)
            or np.shape(step["metrics"]) != (2, 3)
            or not np.isfinite(step["metrics"]).all()
            or not np.isfinite(list(step["norms"].values())).all()
        ):
            raise ValueError("Unmatched update")
    return records


def training(root):
    refs = [reference(root, k) for k in range(SIZES["train"])]
    records = [verify_arm(root, arm, refs) for arm in ARMS]
    waves = []
    for st, depth in enumerate(DEPTHS):
        keys = [k for k, r in enumerate(refs) if k // N == st and r]
        a, b = [np.array([means([x["games"] for x in rec[k]]) for k in keys]) for rec in records]
        best_a, best_b = (v == v.max(axis=1, keepdims=True) for v in (a, b))
        waves.append(
            dict(
                depth=depth,
                boards=len(keys),
                candidates=int(a.size),
                changed=int((a != b).sum()),
                disjoint=int((~(best_a & best_b).any(axis=1)).sum()),
                flat=[int((np.ptp(x, axis=1) == 0).sum()) for x in (a, b)],
                decisions=[sum(r["path"]["count"] for k in keys for r in rec[k]) for rec in records],
                endings=[sum(len(r["games"]) for k in keys for r in rec[k]) for rec in records],
            )
        )
    return waves


def arena(root):
    scores, rows = {}, {}
    for name in PLAYERS:
        sha = identity(root, name)
        games = []
        for k in range(SIZES["arena"]):
            rec = read(file(root / "matches", name, k))
            if match(None, name, k, sha, rec) != rec:
                raise ValueError("Autonomous replay mismatch")
            games.append(rec)
        x = scores[name] = np.array([g["score"] for g in games])
        rows[name] = dict(
            wdl=[int((x == v).sum()) for v in (1, 0.5, 0)],
            score=interval(x),
            decisions=sum(len(g["choices"]) for g in games),
            values=x.tolist(),
        )
    for name in ARMS:
        rows[name]["champion"] = interval(scores[name] - scores["champion"])
        rows[name]["guided"] = interval(scores[name] - scores["guided"])
        rows[name]["superior"] = rows[name]["champion"][1] > 0 and rows[name]["score"][1] > 0.5
    delta = scores[ARMS[1]] - scores[ARMS[0]]
    return dict(
        players=rows,
        primary=interval(delta),
        better=int((delta > 0).sum()),
        worse=int((delta < 0).sum()),
    )


def repeat_summary(root):
    draws = verify(root)
    primary = np.array([[score(read(file(root / "endings", n, k))) for k in TEST] for n in CROSS])

    def effects(x):
        a, b, c, d = x
        return dict(
            cells=x.mean(axis=1).tolist(),
            champion_gap=interval(b - a),
            combined_gap=interval(d - c),
            follow=interval(((d - b) + (c - a)) / 2),
            interaction=interval(interaction(*x)),
        )

    return dict(
        by_draw=[effects(x) for x in draws],
        fresh=effects(draws.mean(axis=0)),
        pooled=effects(np.concatenate((primary[None], draws)).mean(axis=0)),
    )


def summary(root):
    return dict(
        **diagnostics(root), training=training(root), arena=arena(root), repeats=repeat_summary(root)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    report = summary(args.root)
    dest = args.root / "summary.json"
    if args.verify:
        if read(dest) != report:
            raise ValueError("Report changed")
    else:
        write(dest, report)
    print(report["arena"]["primary"])
