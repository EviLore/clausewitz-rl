"""Continual full-feedback policy gradients on frozen Qwen representations."""

import argparse
from pathlib import Path

import numpy as np

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.decisions.perception import PROJECTOR
from research.intervention.games import OPTIONS, OUT, SITES, cases, metadata
from research.intervention.vision import MODELS, VLM, boards, fingerprint

SEEDS = tuple(range(41, 46))
METHODS = ("replay", "sequential", "cumulative", "joint", "base", "context")
ORDERS = {"forward": tuple(range(4)), "reverse": tuple(reversed(range(4)))}
RATE, ENTROPY, STEPS, CAPACITY = 2., .02, 64, 4


def outcomes(root, split):
    records = []
    for t in cases(split):
        record = read(root / split / f"{t.seed}.json")
        if record["config"] != metadata(t):
            raise ValueError("Simulator configuration changed")
        rows = record["results"]
        if len(rows) != len(t.streams()) or any(len(row) != len(OPTIONS) for row in rows):
            raise ValueError("Missing simulator branch")
        records.append(record)
    q = np.array([[[b["score"] for b in row] for row in r["results"]] for r in records])
    if not np.isin(q, [0., .5, 1.]).all():
        raise ValueError("Invalid terminal reward")
    return q, records


def features(root, split):
    folder = root / "features"
    meta = read(folder / f"{split}.json")
    if meta["model"] != VLM.name or meta["projector"] != PROJECTOR:
        raise ValueError("Unexpected model")
    hashes = [fingerprint(t, img) for t, _, img in boards(root, split)]
    if hashes != meta["hashes"]:
        raise ValueError("Wrong observations")
    context = []
    for t in cases(split):
        context.append(np.r_[1., np.eye(4)[THEATER_ORDER.index(t.campaign)] / np.sqrt(3),
                             np.eye(4)[SITES.index(t.site)] / np.sqrt(3),
                             np.eye(2)[t.side] / np.sqrt(3)])
    result = {"context": np.array(context)}
    for name in MODELS:
        with np.load(folder / f"{name}_{split}.npz", allow_pickle=False) as data:
            a, b = data["states"], data["blanks"]
            if a.shape != (len(context), 2560) or a.shape != b.shape:
                raise ValueError("Wrong representation dimensions")
            n = len(context) // 32
            if not np.all(b.reshape(32, n, -1) == b[::n, None, :]):
                raise ValueError("Gray input varies within a matched stratum")
            diff = a.astype(np.float64) - b
            x = np.sign(diff) * np.sqrt(abs(diff))
            norms = np.linalg.norm(x, axis=1, keepdims=True)
            if not np.isfinite(norms).all() or np.any(norms == 0):
                raise ValueError("Invalid visual features")
            result[name] = np.column_stack([context, x / norms])
    return result


def batches(method, order, seed, per=32):
    """Identical current examples for replay and controls, up to the replay slots."""
    rng = np.random.default_rng(seed)
    draw = np.random.default_rng(seed + 1000)
    store = np.random.default_rng(seed + 2000)
    pool, seen = [], []
    for stage, campaign in enumerate(order):
        current = np.arange(per) + per * campaign
        seen.extend(current)
        recent = rng.choice(current, (STEPS, 8))
        if method == "joint":
            recent = rng.integers(len(order)*per, size=(STEPS, 8))
        elif method == "cumulative":
            recent = rng.choice(seen, (STEPS, 8))
        elif method != "sequential" and stage:
            recent[:, -2:] = draw.choice(pool, (STEPS, 2))
        yield recent, list(pool)
        pool.extend(store.choice(current, CAPACITY, replace=False).tolist())


def gradient(logits, rewards):
    """Exact derivative of expected return plus entropy for each example."""
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    target = rewards - ENTROPY * z
    return p * (target - (p * target).sum(axis=1, keepdims=True))


def fit(x, q, method, order, seed):
    weights = np.zeros((x.shape[1], q.shape[1]))
    for batch, pool in batches(method, order, seed):
        for idx in batch:
            obs = x[idx]
            delta = gradient(obs @ weights, q[idx])
            weights += (RATE / len(idx)) * (obs.T @ delta)
        if not np.isfinite(weights).all():
            raise ValueError("Nonfinite policy")
        yield weights.copy(), pool


def train(root):
    """The learner can only open training observations and scores."""
    q = outcomes(root, "train")[0].mean(axis=1)
    x = features(root, "train")
    policy = {}
    for way, order in ORDERS.items():
        for method in METHODS:
            kind = method if method in ("base", "context") else "projector"
            for seed in SEEDS:
                key = f"{way}_{method}_{seed}"
                policy[key] = np.stack([w for w, _ in fit(x[kind], q, method, order, seed)])
    cfg = dict(seeds=list(SEEDS), rate=RATE, entropy=ENTROPY, steps=STEPS, capacity=CAPACITY,
               train_means=q.mean(axis=0).tolist(), fixed=int(q.mean(axis=0).argmax()))
    return cfg, policy


def lock(root, verify=False):
    config, weights = train(root)
    path, file = root / "lock.json", root / "policies.npz"
    if verify or path.exists():
        if read(path) != config:
            raise ValueError("Training lock changed")
        with np.load(file, allow_pickle=False) as data:
            if set(data.files) != set(weights) or any(
                    not np.allclose(w, data[k], rtol=1e-9, atol=1e-10) for k, w in weights.items()):
                raise ValueError("Refit disagrees with saved weights")
    else:
        np.savez_compressed(file, **weights)
        write(path, config)
    print("Fixed policy", OPTIONS[config["fixed"]], config["train_means"], flush=True)
    return config, weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    lock(args.root, args.verify)
