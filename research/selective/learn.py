"""Fit the identical pre-rehearsal checkpoints used by every memory rule."""

import argparse
import time
from pathlib import Path

import numpy as np

from clausewitz.llm.choice_probe import ChoiceModel
from clausewitz.llm.evaluation import runtime_versions
from clausewitz.llm.policy_gradient import snapshot
from clausewitz.llm.route_learning import attach, restore, save, update
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.skills import (
    PROJECTOR, VLM, WEIGHTS, attach_merger, digest, evaluate, inputs, signature,
)
from research.selective.panel import MODES, OUT, SEEDS, curriculum, dataset, identities

LR = 1e-5
BETA = .10
LORA_SEED = 42


def model(mode):
    import mlx.core as mx

    if digest(WEIGHTS) != PROJECTOR:
        raise ValueError("Wrong starting projector")
    policy = ChoiceModel(str(VLM))
    net = policy.model
    attach_merger(net)
    restore(net, mx.load(str(WEIGHTS)))
    if mode == "joint":
        attach(net, "language", LORA_SEED)
        net.vision_tower.merger.unfreeze()
    elif mode != "projector":
        raise ValueError(mode)
    initial = snapshot(net)
    mx.eval(initial)
    if (sum(k.startswith("vision_tower.merger.") for k in initial) != 6
            or any(not (k.startswith("vision_tower.merger.") or
                        (k.startswith("language_model.") and "lora_" in k)) for k in initial)
            or (len(initial) > 6) != (mode == "joint")):
        raise ValueError("Wrong trainable tensors")
    return policy, initial


def config(mode, keys, items):
    return dict(keys=keys, mode=mode, model=VLM.name, projector=PROJECTOR, lr=LR, beta=BETA,
                lora_seed=LORA_SEED, versions=runtime_versions(), hashes=identities(items))


def run(policy, base, path, plan, items, rows, parent, prefix=None):
    import mlx.core as mx
    import mlx.optimizers as optim

    path.mkdir(parents=True, exist_ok=True)
    dest = path / "weights.safetensors"
    meta = dict(parent=parent, plan=plan)
    if prefix is not None:
        meta["prefix"] = {"steps": prefix[0], "hash": prefix[2]}
    if (path / "done.json").exists():
        record = read(path / "done.json")
        if record["config"] != meta or digest(dest) != record["hash"]:
            raise ValueError("Mismatched resume")
        return
    restore(policy.model, base)
    optimizer = optim.Adam(learning_rate=LR)
    refs = {(r["seed"], r["member"]): r for r in rows}
    history = []
    start = time.monotonic()
    for key in plan:
        batch = []
        for m, item in enumerate(items[key]):
            ref = refs[key, m]
            if signature(item) != ref["inputs"]:
                raise ValueError("Reference mismatch")
            a, b = ref["margins"]
            batch.append((inputs(policy, item), (a-b)/2, np.eye(2)[m].tolist()))
        stats = update(policy, optimizer, batch, BETA)
        history.append(dict(key=key, **stats))
        if prefix is not None and len(history) == prefix[0]:
            current = snapshot(policy.model)
            if current.keys() != prefix[1].keys() or any(
                    not mx.array_equal(v, prefix[1][k]).item() for k, v in current.items()):
                raise ValueError("Rebuilt checkpoint differs before continuing Adam")
        write(path / "steps.json", history)
        print(path, len(history), key, round(stats["expected"], 4), flush=True)
    save(policy.model, dest)
    final = snapshot(policy.model)
    delta = {}
    for name in ("vision_tower", "language_model"):
        ds = [mx.sum((v.astype(mx.float32)-base[k].astype(mx.float32))**2)
              for k, v in final.items() if k.startswith(name)]
        if ds:
            delta[name] = float(mx.sqrt(sum(ds)).item())
    if any(not np.isfinite(x) or x <= 0 for x in delta.values()):
        raise ValueError("No parameter change")
    write(path / "done.json", dict(config=meta, hash=digest(dest), delta=delta,
                                  seconds=time.monotonic()-start, peak=mx.get_peak_memory()))


def load_base(path):
    import mlx.core as mx

    file = path / "weights.safetensors"
    sha = read(path / "done.json")["hash"]
    if digest(file) != sha:
        raise ValueError("Wrong checkpoint")
    return mx.load(str(file)), sha


def fit(root, mode):
    keys, items = dataset(root)
    folder = root / mode
    folder.mkdir(exist_ok=True)
    cfg = config(mode, keys, items)
    file = folder / "config.json"
    if file.exists() and read(file) != cfg:
        raise ValueError("Changed setup")
    write(file, cfg)
    policy, initial = model(mode)
    print(mode, "trainable tensors", len(initial), flush=True)
    ref = folder / "reference.json"
    if not ref.exists():
        rows = evaluate(policy, keys["memory"] + keys["new"], items)
        write(ref, rows)
    rows = read(ref)
    for seed in SEEDS:
        run(policy, initial, folder / str(seed) / "none", curriculum(keys["new"], seed),
            items, rows, PROJECTOR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--root", type=Path, default=OUT)
    args = parser.parse_args()
    fit(args.root, args.mode)
