"""Learn a turn-three override from repeated terminal returns and a bounded memory."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.skills import digest
from research.midgame.features import load
from research.midgame.games import DRAWS, OUT, cases, file, initialize, validate
from research.selector.learn import ORDERS, SEEDS, context, visual

CAPACITY = 48
STEPS = 128
RATE = .003
TEMP = .1
BETA = .02
THRESHOLD = .025
METHODS = ("anchor", "replay", "sequential", "blind", "joint")


def dataset(root, split, panel=None):
    values, hashes = load(root, split, panel)
    n = len(values)
    scores = np.zeros((n, DRAWS[split], 2))
    legal = np.zeros(n, dtype=bool)
    public = []
    for i, t in enumerate(cases(split) if panel is None else panel):
        record = read(file(root, t))
        validate(t, record)
        for s, row in enumerate(record["rows"]):
            j = 2*i+s
            public.append(context(t["campaign"], s))
            if hashes[j] != row.get("image"):
                raise ValueError("Mismatched view")
            if "early" in row:
                scores[j] = row["early"]["score"]
            else:
                legal[j] = True
                scores[j] = [[r["score"] for r in pair] for pair in row["pairs"]]
    if np.any(values[~legal]):
        raise ValueError("Early terminal has features")
    x = np.column_stack([public, values]).astype(np.float32)
    x[legal, len(public[0]):] = visual(values[legal].astype(float))
    return x, scores, legal, hashes


def network(width, seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(width, 32), nn.Tanh(), nn.Linear(32, 1), nn.Flatten(0))


def divergence(pred, old):
    """KL(Bernoulli(old) || Bernoulli(pred)), using temperature-scaled logits."""
    p, q = old/TEMP, pred/TEMP
    return (F.softplus(q)-F.softplus(p) + p.sigmoid()*(p-q)).mean()


def retain(memory, maps, priorities):
    """Keep both seats of the maps with the lowest independent keys seen so far."""
    pool = np.concatenate([memory, maps])
    return pool[np.argsort(priorities[pool], kind="stable")[:CAPACITY]]


def seats(ids, legal):
    idx = (2*ids[:, None]+np.arange(2)).ravel()
    return idx[legal[idx]]


def stream(x, rewards, legal, order, method, seed, steps=STEPS, *, admission=None):
    if method not in METHODS or len(x) % (2*len(order)):
        raise ValueError("Invalid method or map grouping")
    if admission is not None and method != "anchor":
        raise ValueError("Custom memory requires anchored replay")
    width = 7 if method == "blind" else x.shape[1]
    features = torch.as_tensor(x[:, :width], dtype=torch.float32)
    targets = torch.as_tensor(rewards, dtype=torch.float32)
    model = network(width, seed)
    per = len(x)//(2*len(order))
    priorities = np.random.default_rng([seed, 17]).random(len(x)//2)
    memory, seen = np.empty(0, dtype=int), np.empty(0, dtype=int)
    teachers = {}
    for stage, campaign in enumerate(order):
        maps = campaign*per + np.arange(per)
        if method == "joint":
            seen = np.r_[seen, maps]
            model = network(width, seed)
        current = seats(seen if method == "joint" else maps, legal)
        if not len(current):
            raise ValueError("Campaign contains no decisions")
        old = seats(memory, legal)
        rng = np.random.default_rng([seed, stage])
        opt = torch.optim.Adam(model.parameters(), lr=RATE)
        for _ in range(steps*(stage+1 if method == "joint" else 1)):
            idx = rng.choice(current, 48)
            if len(old):
                replay = rng.choice(old, 16)
                idx[-16:] = replay
            pred = model(features[idx])
            loss = F.mse_loss(pred, targets[idx])
            if len(old) and method in ("anchor", "blind"):
                stored = torch.stack([teachers[i] for i in replay])
                loss = loss + BETA*divergence(pred[-16:], stored)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if method in ("anchor", "blind", "replay"):
            if admission is None:
                memory = retain(memory, maps, priorities)
            else:
                memory = admission(memory, maps, priorities[maps])
            if method != "replay":
                kept = seats(memory, legal)
                # Score the entire arriving block for matched admission comparisons.
                fresh = current.tolist() if admission is not None else [i for i in kept if i not in teachers]
                with torch.no_grad():
                    if fresh:
                        for i, value in zip(fresh, model(features[fresh]), strict=True):
                            teachers[i] = value.clone()
                teachers = {i: teachers[i] for i in kept}
        state = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
        if not all(np.isfinite(v).all() for v in state.values()):
            raise ValueError("Nonfinite policy")
        yield state


def key(way, method, seed, stage):
    return f"{way}_{method}_{seed}_{stage}"


def training_hash(x, scores, legal):
    h = hashlib.sha256()
    for a in (x, scores, legal):
        h.update(a.tobytes())
    return h.hexdigest()


def train(root):
    x, scores, legal, _ = dataset(root, "train")
    targets = (scores[:, :, 1]-scores[:, :, 0]).mean(axis=1)
    models = {}
    for way, order in ORDERS.items():
        for method in METHODS:
            for seed in SEEDS:
                for stage, weights in enumerate(stream(x, targets, legal, order, method, seed)):
                    name = key(way, method, seed, stage)
                    models.update({name+"/"+k: v for k, v in weights.items()})
            print(way, method, flush=True)
    cfg = dict(training=training_hash(x, scores, legal), maps=len(x)//2, eligible=int(legal.sum()),
               methods=list(METHODS), seeds=list(SEEDS), capacity=CAPACITY, steps=STEPS,
               rate=RATE, temp=TEMP, beta=BETA, threshold=THRESHOLD)
    dest = root / "policies.npz"
    path = root / "lock.json"
    if path.exists():
        if read(path) != dict(cfg, policies=digest(dest)):
            raise ValueError("Training lock changed")
        with np.load(dest, allow_pickle=False) as saved:
            if set(saved.files) != set(models):
                raise ValueError("Checkpoint inventory changed")
            for k, v in models.items():
                np.testing.assert_allclose(saved[k], v, atol=1e-6, rtol=1e-5)
    else:
        np.savez_compressed(dest, **models)
        write(path, dict(cfg, policies=digest(dest)))
    return cfg


def weights(root):
    path = root / "policies.npz"
    cfg = read(root / "lock.json")
    if digest(path) != cfg["policies"] or cfg["threshold"] != THRESHOLD:
        raise ValueError("Locked model or decision threshold changed")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def predict(models, name, x):
    w, b, v, a = (models[name+"/"+k] for k in ("0.weight", "0.bias", "2.weight", "2.bias"))
    hidden = np.tanh(x[..., :w.shape[1]] @ w.T + b)
    return (hidden @ v.T + a)[..., 0]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    args = cli.parse_args()
    initialize()
    print(train(args.root))
