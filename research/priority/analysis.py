"""Paired retention on unseen maps and an independent audit of retained choices."""

import argparse
from pathlib import Path

import numpy as np

from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.analysis import check
from research.intervention.skills import digest
from research.midgame.analysis import decisions, measure, per_map
from research.midgame.learn import CAPACITY, SEEDS, dataset, key
from research.priority.games import AUDIT, OPTIONS, OUT, PER, PRIOR, audit_path, cases, panel
from research.priority.learn import METHODS, ORDERS, Admission, checkpoint, data
from research.selector.analysis import REPEATS, interval, resamples


def audit_targets(root, ok):
    result = np.zeros(len(ok))
    for i, t in enumerate(cases("train")):
        record = read(audit_path(root, t))
        if (record["case"] != t or record["draws"] != list(AUDIT)
                or record["options"] != list(OPTIONS) or len(record["rows"]) != 2):
            raise ValueError("Wrong audit configuration")
        for s, pairs in enumerate(record["rows"]):
            j = 2*i+s
            if (pairs is not None) != ok[j]:
                raise ValueError("Mismatched eligibility")
            if pairs is not None:
                q = np.array([[trial["score"] for trial in pair] for pair in pairs])
                if q.shape != (len(AUDIT), 2) or not np.isin(q, (0., .5, 1.)).all():
                    raise ValueError("Bad audit pair")
                result[j] = (q[:, 1]-q[:, 0]).mean()
    return result


def tape(root, x, legal):
    lock = read(root / "lock.json")
    choices, history = [], []
    for i, _ in enumerate(ORDERS):
        path = checkpoint(root, i)
        if digest(path) != lock["checkpoints"][i]:
            raise ValueError("Policy changed after training")
        with np.load(path, allow_pickle=False) as model:
            choices.append([decisions(model, "run", m, x, legal) for m in METHODS])
            history.append([[[model[key("run", m, s, j)+"/memory"] for j in range(4)]
                             for s in SEEDS] for m in METHODS])
    return np.stack(choices), np.array(history)


def validate_buffers(scores, history):
    n = len(scores)//8
    for i, order in enumerate(ORDERS):
        for j, m in enumerate(METHODS):
            for k, seed in enumerate(SEEDS):
                chooser = Admission(m)
                u = np.random.default_rng([seed, 17]).random(n*4)
                memory = np.empty(0, dtype=int)
                for stage, task in enumerate(order):
                    ids = task*n+np.arange(n)
                    memory = chooser.update(memory, ids, u[ids], scores[2*task*n:2*(task+1)*n])
                    np.testing.assert_array_equal(memory, history[i, j, k, stage])


def evidence(target, fresh, memory):
    """Map scores average both seats, with ties and early terminals contributing zero."""
    ids = memory[..., :3, :].ravel()
    apparent = per_map(np.abs(target))
    heldout = per_map(np.sign(target)*fresh)
    return dict(apparent=float(apparent[ids].mean()), fresh=float(heldout[ids].mean()),
                counts=np.bincount(ids, minlength=len(apparent)).tolist())


def compare(actions, q, legal):
    """Return per-map estimands. Collapse all policies and orders before any bootstrap."""
    rows, totals = [], {}
    for i, order in enumerate(ORDERS):
        row = {}
        for j, name in enumerate(METHODS):
            stats, final, change = measure(actions[i, j], q, legal, order)
            old = final.reshape(4, -1).copy()
            old[order[-1]] = 0.
            old = old.ravel()*(4/3)
            row[name] = dict(acquired=stats["acquired"], retention=float(change.mean()),
                             score=float(final.mean()), drift=stats["drift"])
            np.testing.assert_allclose((old-change).mean(), stats["acquired"])
            for metric, v in (("score", final), ("retention", change),
                              ("earlier", old), ("acquired", old-change)):
                totals.setdefault(name+"_"+metric, []).append(v)
        rows.append(dict(order=list(order), methods=row))
    vals = {name: np.mean(v, axis=0) for name, v in totals.items()}
    vals["center"] = per_map(q[:, 0])
    vals["greedy"] = per_map(q[:, 1])
    for method in METHODS:
        for metric in ("score", "retention"):
            name = method+"_"+metric
            vals["forward_"+name] = totals[name][0]
    for other in ("uniform", "magnitude"):
        for metric in ("score", "retention", "earlier", "acquired"):
            a = "agreement_"+metric
            b = other+"_"+metric
            vals[metric+"_vs_"+other] = vals[a]-vals[b]
            if metric in ("score", "retention"):
                vals["forward_"+metric+"_vs_"+other] = totals[a][0]-totals[b][0]
    for fixed in ("center", "greedy"):
        vals["score_vs_"+fixed] = vals["agreement_score"]-vals[fixed]
    return rows, vals


def bootstrap(vals, repeats=REPEATS):
    table = np.column_stack(list(vals.values()))
    samples = np.concatenate([w @ table / len(table) for w in resamples(repeats, n=PER)])
    return {name: interval(v.mean(), samples[:, j]) for j, (name, v) in enumerate(vals.items())}


def report(root, previous, verify=False, rebuild=False):
    _, r, ok, images, sha = data(previous)
    if read(root / "lock.json")["training"] != sha:
        raise ValueError("Training inputs changed")
    x, scores, legal, test_images = dataset(root, "test", panel())
    prior_test = read(previous / "test.json")["images"]
    if (set(test_images) & set(images+prior_test)) - {None}:
        raise ValueError("Old board in fresh panel")
    dest = root / "predictions.npz"
    if not verify or rebuild:
        actions, buffers = tape(root, x, legal)
        if not verify:
            np.savez_compressed(dest, actions=actions, buffers=buffers)
    with np.load(dest, allow_pickle=False) as saved:
        if rebuild:
            np.testing.assert_array_equal(saved["actions"], actions)
            np.testing.assert_array_equal(saved["buffers"], buffers)
        actions, buffers = saved["actions"], saved["buffers"]
    dims = (len(ORDERS), len(METHODS), len(SEEDS), 4)
    if (actions.shape != (*dims, len(x)) or actions.dtype != bool or actions[..., ~legal].any()
            or buffers.shape != (*dims, CAPACITY)):
        raise ValueError("Unexpected predictions")
    np.testing.assert_array_equal(actions[:, :, :, 0], np.repeat(actions[:, :1, :, 0], 3, axis=1))
    validate_buffers(r, buffers)
    target = (r[:, :, 1]-r[:, :, 0]).mean(axis=1)
    audit = audit_targets(root, ok)
    memory = {m: evidence(target, audit, buffers[:, i]) for i, m in enumerate(METHODS)}
    rows, vals = compare(actions, scores.mean(axis=1), legal)
    summary = dict(orders=rows, estimates=bootstrap(vals), memory=memory,
                   test_eligible=int(legal.sum()), train_eligible=int(ok.sum()), repeats=REPEATS)
    path = root / "summary.json"
    if verify:
        check(summary, read(path))
    else:
        write(path, summary)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--previous", type=Path, default=PRIOR)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--rebuild", action="store_true")
    args = cli.parse_args()
    output = report(args.root, args.previous, args.verify, args.rebuild)
    print(output["test_eligible"], output["estimates"])
    for m, v in output["memory"].items():
        print(m, v["apparent"], v["fresh"])
