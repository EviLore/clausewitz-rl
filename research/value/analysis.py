"""Reconstruct the six-by-six learning curves, calibration and matched full games."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from clausewitz.game import HOLD
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.direct.arena import file
from research.direct.games import CHAMPION, initialize, result
from research.intervention.skills import digest
from research.transfer.analysis import interval
from research.value.games import (
    ARMS,
    OUT,
    STAGES,
    N,
    means,
    start,
    task,
)
from research.value.handoff import summarize as handoffs
from research.value.play import PLAYERS, cases, match
from research.value.policy import PARENT, RATES, VALUE_SCALE, softmax, validate
from research.value.sample import label, priority, schedule


def verify_training(root, arm, resimulate=False):
    folder = root / arm
    lock = read(folder / "lock.json")
    steps = read(folder / "steps.json")
    if (
        lock["parent"] != PARENT
        or lock["arm"] != arm
        or lock["rates"] != RATES
        or lock["steps"] != digest(folder / "steps.json")
        or len(lock["stages"]) != len(STAGES)
    ):
        raise ValueError("Training metadata changed")
    records = {}
    for k in range(N * len(STAGES)):
        rec = read(file(folder, "examples", k))
        records[k] = rec
        saved = rec["label"]
        if rec["k"] != k or label((root, rec, None if resimulate else saved)) != saved:
            raise ValueError("Different reward sample")
        if saved:
            base = rec["base"]
            if (
                len(base) != len(rec["decision"]["actions"])
                or min(base) < 0
                or not np.isclose(sum(base), 1)
            ):
                raise ValueError("Invalid anchoring distribution")
            if k < N:
                np.testing.assert_allclose(base, softmax(rec["decision"]["logits"]))
    replay = []
    plan = []
    for st, stage in enumerate(lock["stages"]):
        if set(stage["changed"]) != set(RATES) or min(stage["changed"].values()) <= 0:
            raise ValueError("Frozen group")
        for pair in schedule(records, st, arm):
            plan.append((st, pair))
            replay.extend(k for k in pair if k // N < st)
    for (st, pair), step in zip(plan, steps, strict=True):
        if (
            step["stage"] != st
            or step["pair"] != pair
            or set(step["norms"]) != set(RATES)
            or np.shape(step["metrics"]) != (2, 3)
            or not np.isfinite(step["metrics"]).all()
        ):
            raise ValueError("Schedule changed")
    used = [r for r in records.values() if r["label"]]
    return dict(
        steps=len(plan),
        examples=len(used),
        rollin=sum(len(r["rows"]) for r in records.values()),
        flat=int(sum(np.ptp(means(r["label"]["games"])) == 0 for r in used)),
        games=sum(len(t) for r in used for t in r["label"]["games"]),
        actions=sum(len(r["label"]["ids"]) for r in used),
        replay=replay,
        priorities={str(r["k"]): priority(r) for r in used},
    )


def weights(root, name, st=-1):
    if name == "guided":
        return PARENT
    if name == "champion":
        return CHAMPION
    return read(root / name / "lock.json")["stages"][st]["hash"]


def probes(root):
    panel = []
    for k in range(N * len(STAGES)):
        record = read(file(root, "probe", k))
        _, env = start(task("probe", k), k % 2, record["start"])
        panel.append((env, record))
    return panel


def evaluate(root, panel, arm, st):
    pred = read(file(root / "predictions", arm, st + 1))
    if pred["stage"] != st or pred["arm"] != arm or pred["weights"] != weights(root, arm, st):
        raise ValueError("Checkpoint mismatch")
    scores, errors = [], []
    available = chosen = 0
    value_scores = []
    for k, ((env, record), row) in enumerate(zip(panel, pred["rows"], strict=True)):
        if env.done:
            if row is not None:
                raise ValueError("Decision after game end")
            scores.append(result(env, k % 2)["score"])
            continue
        validate(env, row)
        if record["actions"] != row["actions"]:
            raise ValueError("Action ordering changed")
        q = means(record["trials"])
        scores.append(float(q[row["actions"].index(row["pick"])]))
        occupied = env.legal_masks()[1]
        available += int(occupied.any())
        chosen += int(row["pick"] != HOLD and occupied[row["pick"]])
        value_scores.append(float(q[int(np.argmax(row["values"]))]))
        outcomes = np.array([[g["score"] for g in games] for games in record["trials"]])
        errors.append(np.mean((np.array(row["values"])[:, None] - outcomes) ** 2))
    return dict(
        scores=np.array(scores).reshape(len(STAGES), N).mean(axis=1).tolist(),
        mse=float(np.mean(errors)),
        mean=float(np.mean(scores)),
        available=available,
        occupied=chosen,
        value_only=float(np.mean(value_scores)) if arm != "guided" else None,
    )


def changes(parent, matrix):
    grid = np.asarray(matrix)
    diag = grid.diagonal()
    before = np.r_[parent[0], grid.diagonal(offset=1)]
    return dict(
        learning=float(np.mean(diag - before)),
        forgetting=float(np.mean(diag[:-1] - grid[-1, :-1])),
        forward=float(np.mean(before[1:] - parent[1:])),
        final=float(grid[-1].mean()),
    )


def probe_interval(deltas):
    """Exploratory contrast. Resample common starts independently within each stage."""
    strata = np.array(deltas).reshape(len(STAGES), N)
    draws = np.random.default_rng(2026).integers(N, size=(20000, *strata.shape))
    sims = strata[np.arange(len(STAGES))[None, :, None], draws].mean(axis=(1, 2))
    return [float(strata.mean()), *np.quantile(sims, [0.025, 0.975]).tolist()]


def audit(root, panel):
    """Post hoc. Remove the value term at inference with all trained weights fixed."""
    base = read(file(root / "predictions", "guided", 0))["rows"]
    final = read(file(root / "predictions", "combined", len(STAGES)))["rows"]
    values, targets, rows = [], [], []
    for k, ((env, record), before, after) in enumerate(zip(panel, base, final, strict=True)):
        if env.done:
            rows.append([result(env, k % 2)["score"]] * 3)
            continue
        v = np.array(after["values"])
        q = means(record["trials"])
        h = np.array(after["logits"]) - VALUE_SCALE * (v - 0.5)
        rows.append([q[np.argmax(before["logits"])], q[np.argmax(after["logits"])], q[np.argmax(h)]])
        values.extend(v)
        targets.extend(q)
    guided, combined, without = np.array(rows).T
    return dict(
        vs_guided=probe_interval(combined - guided),
        vs_without=probe_interval(combined - without),
        without=float(without.mean()),
        predicted=float(np.mean(values)),
        actual=float(np.mean(targets)),
        extreme=int(sum(x < 0.05 or x > 0.95 for x in values)),
        better=int(sum(combined > guided)),
        worse=int(sum(combined < guided)),
    )


def curves(root):
    panel = probes(root)
    base = evaluate(root, panel, "guided", -1)
    runs = {}
    for arm in ARMS:
        rows = [evaluate(root, panel, arm, st) for st in range(len(STAGES))]
        runs[arm] = dict(rows=rows, **changes(base["scores"], [r["scores"] for r in rows]))
    return dict(
        base=base,
        audit=audit(root, panel),
        runs=runs,
        eligible=sum(not e.done for e, _ in panel),
        options=sum(len(r["actions"]) for _, r in panel),
    )


def full(root):
    scores = {}
    stats = {}
    for name in PLAYERS:
        scores[name] = []
        decisions = 0
        sha = weights(root, name)
        for k in range(2 * len(cases())):
            data = read(file(root / "matches", name, k))
            if data != match(None, name, k, sha, data):
                raise ValueError("Different match outcome")
            scores[name].append(data["score"])
            decisions += len(data["choices"])
        stats[name] = dict(
            interval=interval(scores[name]),
            decisions=decisions,
            wdl=[scores[name].count(s) for s in (1, 0.5, 0)],
            scores=scores[name],
        )
    diff = {
        name: interval(np.subtract(scores["combined"], scores[name])) for name in ("guided", "champion")
    }
    return dict(
        players=stats,
        differences=diff,
        superior=bool(stats["combined"]["interval"][1] > 0.5 and diff["champion"][1] > 0),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--resimulate", action="store_true")
    args = cli.parse_args()
    initialize()
    with ProcessPoolExecutor(max_workers=len(ARMS), initializer=initialize) as pool:
        futures = {arm: pool.submit(verify_training, args.root, arm, args.resimulate) for arm in ARMS}
        training = {arm: f.result() for arm, f in futures.items()}
    data = dict(
        training=training, probes=curves(args.root), arena=full(args.root), handoffs=handoffs(args.root)
    )
    write(args.root / "summary.json", data)
    print(data["arena"])
