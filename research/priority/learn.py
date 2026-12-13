"""Equal-budget weighted replay with campaign-local reward evidence."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from pathlib import Path
from time import perf_counter

import numpy as np

from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.skills import digest
from research.midgame.learn import (BETA, CAPACITY, RATE, SEEDS, STEPS, TEMP, THRESHOLD,
                                     dataset, initialize, key, stream, training_hash)
from research.priority.games import OUT, PRIOR

METHODS = ("uniform", "magnitude", "agreement")
ORDERS = tuple(permutations(range(4)))
SCALE = 8.


def signals(scores):
    """Compute all three weights for a newly arrived block, regardless of method."""
    delta = scores[:, :, 1]-scores[:, :, 0]
    a, b = delta[:, :2].mean(axis=1), delta[:, 2:].mean(axis=1)
    magnitude = np.abs((a+b)/2)
    agreement = np.sqrt(np.maximum(0., a*b))
    return np.stack([np.ones_like(a), 1+SCALE*magnitude, 1+SCALE*agreement],
                    axis=0).reshape(3, -1, 2).max(axis=2)


class Admission:
    """Maintain a weighted reservoir of whole maps via exponential race keys."""

    def __init__(self, method):
        self.index = METHODS.index(method)
        self.keys = np.empty(0)

    def update(self, memory, maps, uniforms, scores):
        if len(memory) != len(self.keys):
            raise ValueError("Memory and priorities out of sync")
        rates = signals(scores)[self.index]
        keys = np.r_[self.keys, -np.log1p(-uniforms)/rates]
        keep = np.argsort(keys, kind="stable")[:CAPACITY]
        self.keys = keys[keep]
        return np.r_[memory, maps][keep]


def fit(x, scores, ok, order, seed, method, steps=STEPS):
    priority = Admission(method)
    history = []

    def admit(memory, maps, uniforms):
        slots = (2*maps[:, None]+np.arange(2)).ravel()
        keep = priority.update(memory, maps, uniforms, scores[slots])
        history.append(keep.copy())  # Write-only log. Training uses only the current reservoir.
        return keep

    target = (scores[:, :, 1]-scores[:, :, 0]).mean(axis=1)
    states = list(stream(x, target, ok, order, "anchor", seed, steps, admission=admit))
    return states, history


def checkpoint(root, i):
    return root / f"order-{i:02d}.npz"


def fit_order(job):
    root, i, x, scores, ok, verify = job
    params, elapsed = {}, []
    for seed in SEEDS:
        first = None
        for method in METHODS:
            t = perf_counter()
            states, memory = fit(x, scores, ok, ORDERS[i], seed, method)
            elapsed.append(perf_counter()-t)
            if first is None:
                first = states[0]
            for name in first:
                np.testing.assert_array_equal(states[0][name], first[name])
            for j, state in enumerate(states):
                label = key("run", method, seed, j)
                params.update({label+"/"+k: v for k, v in state.items()})
                params[label+"/memory"] = memory[j]
    path = checkpoint(root, i)
    if verify:
        with np.load(path, allow_pickle=False) as ref:
            if set(ref.files) != set(params):
                raise ValueError("Checkpoint inventory changed")
            for k, v in params.items():
                np.testing.assert_allclose(ref[k], v, rtol=1e-5, atol=1e-6)
    else:
        np.savez_compressed(path, **params)
    return digest(path), elapsed


def data(previous):
    x, scores, ok, images = dataset(previous, "train")
    sha = training_hash(x, scores, ok)
    if sha != read(previous / "lock.json")["training"]:
        raise ValueError("Prior training sample changed")
    return x, scores, ok, images, sha


def train(root, previous, workers):
    root.mkdir(parents=True, exist_ok=True)
    x, scores, ok, _, sha = data(previous)
    lock = root / "lock.json"
    verify = lock.exists()
    times, hashes = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize) as pool:
        jobs = [(root, i, x, scores, ok, verify) for i in range(len(ORDERS))]
        for signature, elapsed in pool.map(fit_order, jobs):
            hashes.append(signature)
            times.extend(elapsed)
            print(len(hashes), "orders", flush=True)
    cfg = dict(training=sha, methods=list(METHODS), orders=[list(o) for o in ORDERS],
               seeds=list(SEEDS), capacity=CAPACITY, steps=STEPS, beta=BETA, rate=RATE,
               temp=TEMP, threshold=THRESHOLD, scale=SCALE, checkpoints=hashes)
    if verify:
        if cfg != read(lock):
            raise ValueError("Training lock changed")
    else:
        write(lock, cfg)
    print("Median seconds per four-campaign pass", np.median(times))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--previous", type=Path, default=PRIOR)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    start = perf_counter()
    train(args.root, args.previous, args.workers)
    print("Training wall seconds including checkpoints", perf_counter()-start)
