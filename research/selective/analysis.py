"""Verify the selection lock, refit no parameters, and compare paired outcomes on CPU."""

import argparse
from pathlib import Path

import numpy as np

from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.analysis import check as check_numeric
from research.intervention.retention import validate
from research.intervention.skills import PROJECTOR
from research.roadmap.analysis import ci
from research.selective.learn import BETA, config
from research.selective.panel import MEMORY, METHODS, MODES, OUT, SEEDS, curriculum
from research.selective.retrieve import margins, selectors
from research.selective.score import checkpoints, panels

GROUPS = ("bottom_left", "bottom_right", "top_left", "top_right")


def verify_steps(folder, parent, plan, mode, prefix=None):
    done, steps = [read(folder / f"{name}.json") for name in ("done", "steps")]
    cfg = dict(parent=parent, plan=plan)
    if prefix is not None:
        cfg["prefix"] = prefix
    if (done["config"] != cfg
            or [s["key"] for s in steps] != plan or len(done["hash"]) != 64):
        raise ValueError("Branch does not match the selected plan")
    names = {"vision_tower"} if mode == "projector" else {"vision_tower", "language_model"}
    if set(done["delta"]) != names or not all(np.isfinite(x) and x > 0 for x in done["delta"].values()):
        raise ValueError("Wrong parameter updates")
    for r in steps:
        if (not names <= r.keys() or not np.isfinite(list(r.values())).all()
                or not 0 <= r["expected"] <= 1.000001
                or not np.isclose(r["loss"], BETA*r["kl"] - r["expected"], atol=2e-6)):
            raise ValueError("Invalid step")
    return done["hash"]


def rank(values):
    a = np.array(values)
    return (a[:, None] > a).sum(axis=1) + .5*(a[:, None] == a).sum(axis=1)


def association(a, b):
    x, y = rank(a), rank(b)
    if x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def diagnose(before, after, plans, risk, members):
    which = np.arange(len(MEMORY)), np.array(members)
    observed = before[which] - after[which]
    changes = {k: float(observed[[MEMORY.index(x) for x in ids]].mean())
               for k, ids in plans.items()}
    return dict(interference_rho=association(risk, observed),
                uncertainty_rho=association(-abs(before[which]), observed),
                observed_drop=observed.tolist(), selected_drop=changes,
                prediction_mae=float(np.abs(observed - risk).mean()),
                zero_mae=float(np.abs(observed).mean()),
                all_drop=float(observed.mean()), lost=int(((before > 0) & (after < 0)).sum()))


def audit(root, mode, keys, data):
    folder = root / mode
    cfg = read(folder / "config.json")
    expected = config(mode, keys, data)
    # Inference package versions belong to the run, not the verifying machine.
    expected["versions"] = cfg["versions"]
    if cfg != expected:
        raise ValueError("Training inputs or parameters changed")
    rows = read(folder / "reference.json")
    validate(rows, MEMORY + keys["new"], data)
    before = margins(rows)
    record = read(folder / "retrieval.json")
    members = np.abs(before).argmin(axis=1).tolist()
    if members != record["members"]:
        raise ValueError("Wrong candidates for differentiation")
    reference = np.asarray(record["training_margins"])
    if reference.shape != (len(MEMORY),) or not np.isfinite(reference).all():
        raise ValueError("Invalid differentiable reference")
    diag = {}
    for seed in SEEDS:
        sub = folder / str(seed)
        h = verify_steps(sub / "none", PROJECTOR, curriculum(keys["new"], seed), mode)
        info = record["streams"][str(seed)]
        plans = selectors(seed, before, info["scores"])
        if info["parent"] != h or plans != info["plans"]:
            raise ValueError("Selection mismatch")
        for method, plan in plans.items():
            verify_steps(sub / method, h, plan, mode)
        post = read(sub / "diagnostic.json")
        validate(post, MEMORY, data)
        diag[str(seed)] = diagnose(before, margins(post), plans, info["scores"], members)
    error = abs(reference - before[np.arange(len(MEMORY)), members])
    return diag, dict(mean=float(error.mean()), maximum=float(error.max()))


def evaluate(folder, sha, keys, items):
    result = {}
    for task, ids in keys.items():
        record = read(folder / f"{task}.json")
        if record["hash"] != sha:
            raise ValueError("Checkpoint identity changed")
        result[task] = validate(record["rows"], ids, items)
    return result


def units(scores, task):
    # Within a single family, keep every prompt and both image layouts together.
    return scores.reshape(4, 2, 4).mean(axis=-1) if task == "route" else scores.reshape(4, 4)


def summarize(streams):
    result = {}
    for task, x in streams.items():
        mean = x.mean(axis=0)
        stats = {name: ci(units(mean[:, i], task)) for i, name in enumerate(
            ("accuracy", "both", "probability"))}
        stats["per_stream"] = x[:, :, 0].mean(axis=1).tolist()
        if task == "route":
            groups = mean[:, 0].reshape(8, 4).mean(axis=0)
            stats["groups"] = dict(zip(GROUPS, groups.tolist(), strict=True))
            stats["worst"] = float(groups.min())
        result[task] = stats
    return result


def contrast(a, b):
    result = {}
    for task in a:
        diff = a[task] - b[task]
        result[task] = dict(accuracy=ci(units(diff[:, :, 0].mean(axis=0), task)),
                            probability=ci(units(diff[:, :, 2].mean(axis=0), task)),
                            per_stream=diff[:, :, 0].mean(axis=1).tolist())
    return result


def passes(primary):
    return (primary["route"]["accuracy"][1] > 0 and primary["ring"]["accuracy"][0] >= 0
            and sum(x > 0 for x in primary["route"]["per_stream"]) >= 2)


def check(actual, expected):
    """Rank correlations are undefined if every memory has the same score."""
    if isinstance(actual, dict):
        if actual.keys() != expected.keys():
            raise ValueError("Different analysis keys")
        for k, value in actual.items():
            check(value, expected[k])
    elif actual is None or expected is None:
        if actual is not expected:
            raise ValueError("Changed undefined statistic")
    else:
        check_numeric(actual, expected)


def ring_discovery(root, lock):
    """Identify baseline errors that persist across every fitted checkpoint."""
    from research.intervention.games import restore_world
    from research.selective.panel import case

    cols = {}
    for i, logs in enumerate(read(root / "worlds.json")["slots"]):
        c, j = divmod(i, 10)
        if j < 6:
            continue
        t = case(c, j, len(logs)-1)
        env = restore_world(t, logs[-1]["history"])
        for m in (0, 1):
            unit = min((u for u in env.alive_units(t.side) if u.pos % 12 // 6 == m),
                       key=lambda u: u.uid)
            cols[t.seed, m] = 1 + unit.pos % 12

    def errors(name):
        return {(r["seed"], r["member"]) for r in read(root / name / "ring.json")["rows"]
                if r["choice"] != r["member"]}

    start = errors("projector")
    mistakes = [errors(p) for p in lock]
    common = start.intersection(*mistakes)
    return dict(baseline=len(start), persistent=len(common), total_distinct=len(set.union(*mistakes)),
                cols=sorted(cols[k] for k in common), col7=sum(v == 7 for v in cols.values()),
                corrections=[len(start - e) for e in mistakes])


def report(root):
    lock = read(root / "lock.json")
    if lock != checkpoints(root):
        raise ValueError("Evaluation lock changed")
    keys, train, held, items = panels(root)
    results, all_scores = {}, {}
    for mode in MODES:
        folder = root / mode
        diag, discrepancy = audit(root, mode, keys, train)
        start = evaluate(folder, PROJECTOR, held, items)
        scores = {"initial": {k: x[None] for k, x in start.items()}}
        for m in METHODS:
            paths = [f"{mode}/{s}/{m}" for s in SEEDS]
            rows = [evaluate(root / p, lock[p], held, items) for p in paths]
            scores[m] = {k: np.stack([d[k] for d in rows]) for k in held}
        all_scores[mode] = scores
        results[mode] = dict(metrics={k: summarize(x) for k, x in scores.items()},
                             diagnostic=diag, path_discrepancy=discrepancy,
                             contrasts={f"{x}_vs_{y}": contrast(scores[x], scores[y])
                                        for y in ("initial", "none", "random")
                                        for x in METHODS if y != x})
    results["joint_minus_projector"] = {m: contrast(all_scores["joint"][m], all_scores["projector"][m])
                                        for m in METHODS}
    results["discovery"] = ring_discovery(root, lock)
    results["recommend"] = passes(results["projector"]["contrasts"]["interference_vs_random"])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = report(args.root)
    output = args.root / "summary.json"
    if args.verify:
        check(result, read(output))
    else:
        write(output, result)
    for mode in MODES:
        print(mode, result[mode]["contrasts"]["interference_vs_random"])
    print("Meets recommendation criteria", result["recommend"])
