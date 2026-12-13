"""Matched continual learning runs for the spatial Qwen policy."""

import argparse
import time
from pathlib import Path

import numpy as np

from clausewitz.llm.evaluation import runtime_versions
from clausewitz.llm.policy_gradient import snapshot
from clausewitz.llm.route_learning import restore, save
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.direct.games import OUT, SITES, THEATER_ORDER, path, position, rewards, validate
from research.direct.policy import Adam, BETA, LR, SEED, create, prepare, signature, update
from research.intervention.skills import PROJECTOR, VLM, digest

ARMS = ("replay", "sequential", "readout")
SIZE = 2 * len(SITES)


def available(root, stage):
    keys = []
    for k in range(SIZE * stage, SIZE * (stage + 1)):
        data = read(path(root, k))
        validate(data, k)
        if data["actions"] and np.ptp(rewards(data)) > 0:
            keys.append(k)
    if not keys:
        raise ValueError("No informative rewards")
    return keys


def plan(groups, arm):
    """Identical new boards. Extra slots revisit old or current positions."""
    if arm not in ARMS:
        raise ValueError(arm)
    rng = np.random.default_rng([SEED, len(groups)])
    fresh = groups[-1]
    n = (len(fresh) + 3) // 4
    old = [k for stage in groups[:-1] for k in stage]
    source = old if arm != "sequential" and old else fresh
    extra = rng.choice(source, n, replace=len(source) < n).tolist()
    # Keep all new examples in the same slots across comparisons.
    rng = np.random.default_rng([SEED, len(groups), 1])
    batch = fresh + extra
    if len(batch) % 2:
        batch.append(int(rng.choice(fresh)))
    rng.shuffle(batch)
    return [batch[i : i + 2] for i in range(0, len(batch), 2)]


def checkpoint(root, arm, stage):
    return root / arm / f"stage{stage + 1}.safetensors"


def settings(arm):
    return dict(model=VLM.name, projector=PROJECTOR, arm=arm, seed=SEED, beta=BETA, rates=LR)


def train(root, follow):
    import mlx.core as mx

    start = time.monotonic()
    policy, initial = create()
    net = policy.model
    batches = {}
    for arm in ARMS:
        folder = root / arm
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "lock.json").exists():
            raise FileExistsError(folder)
        restore(net, initial)
        opt = Adam(initial, arm == "readout")
        groups, steps, stages = [], [], []
        for st in range(len(THEATER_ORDER)):
            while follow and any(not path(root, k).exists() for k in range(SIZE * st, SIZE * (st + 1))):
                time.sleep(3)
            fresh = available(root, st)
            groups.append(fresh)
            for k in fresh:
                if k not in batches:
                    data = read(path(root, k))
                    env = position(data)
                    batches[k] = (prepare(policy, env), rewards(data).tolist(), signature(env))
            schedule = plan(groups, arm)
            for pair in schedule:
                stats = update(net, opt, [batches[k][:2] for k in pair])
                steps.append(dict(stage=st, pair=pair, inputs=[batches[k][2] for k in pair], **stats))
                write(folder / "steps.json", steps)
                print(
                    arm,
                    st + 1,
                    len(steps),
                    pair,
                    round(np.mean(stats["metrics"], axis=0)[2], 4),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
            dest = checkpoint(root, arm, st)
            save(net, dest)
            current = snapshot(net)
            changes = {
                g: int(
                    sum(
                        mx.sum(v != initial[k]) for k, v in current.items() if k.startswith(g + ".")
                    ).item()
                )
                for g in LR
            }
            if any(bool(changes[g]) != (g in opt.groups) for g in LR):
                raise ValueError(changes)
            stages.append(dict(fresh=fresh, changed=changes, hash=digest(dest)))
            write(folder / "progress.json", stages)
        write(
            folder / "lock.json",
            dict(
                settings=settings(arm),
                stages=stages,
                versions=runtime_versions(),
                steps=digest(folder / "steps.json"),
                peak=mx.get_peak_memory(),
            ),
        )
        del opt


def check(root, arm, weights=False):
    info = read(root / arm / "lock.json")
    file = root / arm / "steps.json"
    if info["settings"] != settings(arm) or digest(file) != info["steps"] or len(info["stages"]) != 4:
        raise ValueError("Training metadata changed")
    groups, expected, images = [], [], {}
    for st, rec in enumerate(info["stages"]):
        fresh = available(root, st)
        if rec["fresh"] != fresh or (weights and rec["hash"] != digest(checkpoint(root, arm, st))):
            raise ValueError("Training set or weights changed")
        for k in fresh:
            images[k] = signature(position(read(path(root, k))))
        groups.append(fresh)
        expected.extend((st, p) for p in plan(groups, arm))
    for row, (st, pair) in zip(read(file), expected, strict=True):
        if (
            row["stage"] != st
            or row["pair"] != pair
            or row["inputs"] != [images[k] for k in pair]
            or set(row["norms"]) != ({"move_head"} if arm == "readout" else set(LR))
        ):
            raise ValueError("Wrong training step")
        loss, value, kl = np.array(row["metrics"]).T
        np.testing.assert_allclose(loss, BETA * kl - value, atol=1e-6)
    return info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--follow", action="store_true")
    args = cli.parse_args()
    train(args.root, args.follow)
