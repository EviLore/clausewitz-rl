"""Continual reward learning on campaigns of full-feedback opening decisions."""

import argparse
from pathlib import Path

import numpy as np

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.learn import ENTROPY, gradient
from research.intervention.skills import digest
from research.selector.features import DIM, config
from research.selector.games import OPTIONS, OUT, SITES, SIZES, cases, file, observation, validate

RIDGE = 8.
CAPACITY = 24
SEEDS = tuple(range(41, 46))
ORDERS = {"forward": (0, 1, 2, 3), "reverse": (3, 2, 1, 0)}
KINDS = ("visual", "blind", "context", "exact", "image", "ring")
BATCHES = 128
RATE = 2.


def visual(vector):
    """Per-opening normalization. No fitting or centering across the stream."""
    regions = np.asarray(vector[..., :DIM], dtype=float).reshape(*vector.shape[:-1], 9, -1)
    centered = (regions-regions.mean(axis=-2, keepdims=True)).reshape(*vector.shape[:-1], DIM)
    norms = np.linalg.norm(centered, axis=-1, keepdims=True)
    if np.any(norms < 1e-10):
        raise ValueError("Empty visual features")
    return np.concatenate([centered/norms, .4*vector[..., DIM:]], axis=-1)


def context(campaign, seat):
    return np.r_[1., .4*np.eye(4)[THEATER_ORDER.index(campaign)], .25*np.eye(2)[seat]]


def inputs(root, split):
    folder = root / "features"
    source = folder / f"{split}.npy"
    meta = read(folder / f"{split}.json")
    cfg = config(split)
    if ({k: v for k, v in meta["config"].items() if k != "versions"} != cfg
            or meta["digest"] != digest(source)):
        raise ValueError("Unexpected feature configuration or content")
    features = np.load(source, allow_pickle=False).astype(float)
    contexts, maps, halves, returns, images = [], [], [], [], []
    for t in cases(split):
        data = read(file(root, t))
        validate(t, data)
        for s in data["seats"]:
            env = observation(t, s)
            contexts.append(context(t["campaign"], s["seat"]))
            maps.append(np.eye(len(SITES))[SITES.index(t["site"])])
            halves.append(np.eye(2)[int(env.active_unit().pos % 12 >= 6)])
            returns.append([r["score"] for r in s["runs"]])
            images.append(s["image"])
    if (images != meta["images"] or features.shape != (len(images), DIM+2)
            or not np.isfinite(features).all()):
        raise ValueError("Image alignment or feature error")
    v = visual(features)
    public = np.column_stack([contexts, maps])
    x = dict(visual=np.column_stack([contexts, v]), blind=np.array(contexts),
             context=public, exact=np.column_stack([public, .4*np.array(halves)]),
             image=np.column_stack([np.ones(len(v)), v]),
             ring=np.column_stack([contexts, v[:, -2:]]))
    return x, np.array(returns), images


def centered(q):
    return q-q.mean(axis=1, keepdims=True)


class ContinualRidge:
    """Accumulate the normal equations without retaining any individual example."""

    def __init__(self, width, actions, penalty=RIDGE):
        self.gram = np.eye(width)*penalty
        self.cross = np.zeros((width, actions))

    def update(self, x, q):
        self.gram += x.T @ x
        self.cross += x.T @ centered(q)
        return np.linalg.solve(self.gram, self.cross)


def sample_memory(per, campaign, seed):
    # Both seats of a map must enter or leave replay together.
    rng = np.random.default_rng([seed, campaign])
    ids = rng.choice(per//2, CAPACITY, replace=False)
    return (campaign*per+2*ids[:, None]+np.arange(2)).ravel()


def train_stream(x, q, order, method="online", seed=41):
    per = len(x)//len(order)
    online = ContinualRidge(x.shape[1], q.shape[1])
    policy = np.zeros_like(online.cross)
    rng = np.random.default_rng(seed)
    memory = np.empty(0, dtype=int)
    for campaign in order:
        current = campaign*per + np.arange(per)
        if method == "online":
            policy = online.update(x[current], q[current])
        elif method in ("latest", "replay"):
            idx = np.r_[current, memory] if method == "replay" else current
            policy = ContinualRidge(x.shape[1], q.shape[1]).update(x[idx], q[idx])
        elif method == "pg":
            for _ in range(BATCHES):
                idx = rng.choice(current, 32)
                if len(memory):
                    idx[-8:] = rng.choice(memory, 8)
                a = x[idx]
                policy += (RATE/len(idx)) * a.T @ gradient(a @ policy, q[idx])
        else:
            raise ValueError(method)
        if not np.isfinite(policy).all():
            raise ValueError("Nonfinite decision policy")
        yield policy.copy()
        if method in ("replay", "pg"):
            memory = np.r_[memory, sample_memory(per, campaign, seed)]


def train(root):
    x, q, images = inputs(root, "train")
    models = {}
    for way, order in ORDERS.items():
        for kind in KINDS:
            models[f"{way}_{kind}"] = np.stack(list(train_stream(x[kind], q, order)))
        models[f"{way}_latest"] = np.stack(list(train_stream(x["visual"], q, order, "latest")))
        for method in ("replay", "pg"):
            for seed in SEEDS:
                models[f"{way}_{method}_{seed}"] = np.stack(list(
                    train_stream(x["visual"], q, order, method, seed)))
    joint = ContinualRidge(x["visual"].shape[1], len(OPTIONS)).update(x["visual"], q)
    for way in ORDERS:
        np.testing.assert_allclose(models[f"{way}_visual"][-1], joint, rtol=1e-9, atol=1e-10)
    lock = dict(actions=list(OPTIONS), seeds=list(SEEDS), capacity=CAPACITY, penalty=RIDGE,
                fixed=int(q.mean(axis=0).argmax()), means=q.mean(axis=0).tolist(),
                campaigns=list(THEATER_ORDER), batches=BATCHES, rate=RATE, entropy=ENTROPY,
                maps_per_stratum=SIZES["train"], features=digest(root / "features/train.npy"),
                examples=len(images))
    return lock, models


def lock_training(root, verify=False):
    lock, models = train(root)
    dest = root / "policies.npz"
    key = root / "lock.json"
    if verify or key.exists():
        if read(key) != dict(lock, policies=digest(dest)):
            raise ValueError("Policy lock changed")
        with np.load(dest, allow_pickle=False) as data:
            if set(data.files) != set(models):
                raise ValueError("Policy inventory changed")
            for name, w in models.items():
                np.testing.assert_allclose(data[name], w, rtol=1e-9, atol=1e-10)
                models[name] = data[name]
    else:
        np.savez_compressed(dest, **models)
        write(key, dict(lock, policies=digest(dest)))
    return lock, models


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(lock_training(args.root, args.verify)[0])
