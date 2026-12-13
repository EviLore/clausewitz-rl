"""Rank old pairs before seeing their post-task logits, then fork matched recovery runs."""

import argparse
import time
from pathlib import Path

import numpy as np

from clausewitz.llm.route_learning import restore
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.skills import evaluate, inputs
from research.selective.learn import config, load_base, model, run
from research.selective.panel import MEMORY, METHODS, MODES, OUT, SEEDS, dataset


def margins(rows):
    raw = np.array([r["margins"] for r in rows[:2*len(MEMORY)]])
    if raw.shape != (2*len(MEMORY), 2) or not np.isfinite(raw).all():
        raise ValueError("Missing old logits")
    return ((raw[:, 0]-raw[:, 1])*.5).reshape(-1, 2) * [1., -1.]


def selectors(seed, before, risk):
    if (before.shape != (16, 2) or np.shape(risk) != (16,)
            or not np.isfinite(before).all() or not np.isfinite(risk).all()):
        raise ValueError("Invalid selection scores")
    rng = np.random.default_rng(seed + 1000)
    choices = dict(random=rng.choice(16, size=4, replace=False),
                   uncertainty=np.argsort(np.abs(before).min(axis=1), kind="stable")[:4],
                   balanced=4*np.arange(4) + rng.permutation(4),
                   interference=np.argsort(-np.asarray(risk), kind="stable")[:4])
    order = np.random.default_rng(seed + 2000).permutation(16)
    return {name: [MEMORY[j] for j in order if j in idx] for name, idx in choices.items()}


def rank(policy, initial, folder, items, before):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    policy.model.eval()
    restore(policy.model, initial)
    streams = [load_base(folder / str(seed) / "none") for seed in SEEDS]
    changes = [{k: weights[k].astype(mx.float32)-v.astype(mx.float32)
                for k, v in initial.items()} for weights, _ in streams]
    for delta in changes:
        mx.eval(delta)
    values = []

    def correct(net, batch, sign):
        return sign * .5 * (policy.margin(net, batch[0])-policy.margin(net, batch[1]))

    fn = nn.value_and_grad(policy.model, correct)
    started = time.monotonic()
    for i, key in enumerate(MEMORY):
        member = int(np.abs(before[i]).argmin())
        batch = inputs(policy, items[key][member])
        value, g = fn(policy.model, batch, 1-2*member)
        mx.eval(value, g)
        grad = dict(tree_flatten(g))
        if set(grad) != set(initial) or not np.isclose(value.item(), before[i, member], atol=1e-5):
            raise ValueError("Gradient is not at the starting model")
        dots = [-sum(mx.sum(grad[k].astype(mx.float32)*d[k]) for k in grad) for d in changes]
        mx.eval(*dots)
        scores = [float(x.item()) for x in dots]
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite sensitivity")
        values.append(scores)
        print("Gradient", key, member, scores, flush=True)
    risks = np.array(values).T
    return dict(seconds=time.monotonic()-started, members=np.abs(before).argmin(axis=1).tolist(),
                streams={str(s): dict(parent=streams[i][1], scores=risks[i].tolist(),
                                      plans=selectors(s, before, risks[i]))
                         for i, s in enumerate(SEEDS)})


def rehearse(root, mode):
    keys, items = dataset(root)
    folder = root / mode
    if config(mode, keys, items) != read(folder / "config.json"):
        raise ValueError("Changed configuration")
    rows = read(folder / "reference.json")
    before = margins(rows)
    policy, initial = model(mode)
    lock = folder / "retrieval.json"
    if not lock.exists():
        write(lock, rank(policy, initial, folder, items, before))
    record = read(lock)
    for seed in SEEDS:
        base = folder / str(seed)
        params, parent = load_base(base / "none")
        entry = record["streams"][str(seed)]
        plans = selectors(seed, before, entry["scores"])
        if entry["parent"] != parent or entry["plans"] != plans:
            raise ValueError("Invalid retrieval lock")
        path = base / "diagnostic.json"
        if not path.exists():
            restore(policy.model, params)
            write(path, evaluate(policy, MEMORY, items))
        for method in METHODS[1:]:
            run(policy, params, base / method, plans[method], items, rows, parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--root", type=Path, default=OUT)
    args = parser.parse_args()
    rehearse(args.root, args.mode)
