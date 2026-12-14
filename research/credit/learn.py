"""Compare Champion and learner follow-ups with identical boards, candidates and updates."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np

from clausewitz.llm.policy_gradient import snapshot
from clausewitz.llm.route_learning import restore, save
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.credit.panel import ARMS, DEPTHS, OUT, SIZES, position, task
from research.credit.paths import endings, play, score
from research.direct.arena import file
from research.direct.games import initialize
from research.direct.learn import checkpoint
from research.direct.play import save_or_check
from research.direct.policy import Adam, update
from research.intervention.skills import digest
from research.value.policy import PARENT, inputs, model, query, softmax, validate
from research.value.sample import candidates

RATES = dict(vision_tower=4e-7, language_model=4e-7, move_head=5e-5)
ANCHOR, TEACHER = 0.30, 0.10
N = SIZES["train"] // len(DEPTHS)


def schedule(records, stage):
    fresh = sorted(k for k, r in records.items() if r and k // N == stage)
    old = sorted(k for k, r in records.items() if r and k // N < stage)
    if not fresh:
        raise ValueError("Wave has no decisions")
    rng = np.random.default_rng(2500 + stage)
    pool = old or fresh
    order = fresh + rng.choice(pool, 4, replace=len(pool) < 4).tolist()
    while len(order) < N + 4:
        order.append(int(rng.choice(fresh)))
    rng.shuffle(order)
    return [order[i : i + 2] for i in range(0, len(order), 2)]


def loss(logits, target):
    import mlx.core as mx
    import mlx.nn as nn

    ids, rewards, base, teacher = target
    q = mx.array(rewards, dtype=mx.float32)
    adv = mx.maximum(q - mx.mean(q), 0)
    w = adv / mx.maximum(mx.sum(adv), 1.0)
    actor = -mx.sum(w * nn.log_softmax(logits[mx.array(ids)]))
    logp = nn.log_softmax(logits)
    ref = mx.array(base)
    kl = mx.sum(ref * (mx.log(mx.maximum(ref, 1e-30)) - logp))
    imitation = -mx.sum(mx.array(teacher) * logp)
    return actor + ANCHOR * kl + TEACHER * imitation, (actor, kl)


def reference(root, k, policy=None):
    row, env = position(root, "train", k)
    dest = file(root, "reference", k)
    record = None
    if not env.done:
        base = query(policy, env) if policy else read(dest)["base"]
        validate(env, base)
        if any(v != 0.5 for v in base["values"]):
            raise ValueError("Non-neutral parent")
        ids = candidates(env, k, base, row["teacher"])[:4]
        record = dict(base=base, ids=ids)
    if not policy and not dest.exists():
        raise FileNotFoundError(dest)
    save_or_check(dest, record)
    return record


def follow(root, arm, k, move, policy=None, saved=None):
    _, env = position(root, "train", k)
    mode = "champion" if arm == ARMS[0] else "raw"
    return play(
        env, task("train", k), k % 2, policy, DEPTHS[k // N], forced=move, mode=mode, saved=saved
    )


def branch(root, arm, k, move, path=None, saved=None):
    state, record = follow(root, arm, k, move, saved=path)
    games = endings(state, task("train", k), k % 2, saved)
    return dict(path=record, games=games)


def collect(pool, root, arm, k, ref, policy):
    jobs = []
    if ref:
        for i in ref["ids"]:
            move = ref["base"]["actions"][i]
            path = None
            if arm == ARMS[1]:
                _, path = follow(root, arm, k, move, policy)
            jobs.append(pool.submit(branch, root, arm, k, move, path))
    return jobs


def target(root, k, branches):
    ref = read(file(root, "reference", k))
    row = read(file(root, "train", k))
    return (
        ref["ids"],
        [score(b["games"]) for b in branches],
        softmax(ref["base"]["logits"]).tolist(),
        row["teacher"],
    )


def train(root, arms, workers):
    import mlx.core as mx

    clock = monotonic()
    policy, initial = model()
    net = policy.model
    (root / "reference").mkdir(parents=True, exist_ok=True)
    refs = [reference(root, k, policy) for k in range(SIZES["train"])]
    with ProcessPoolExecutor(workers, initializer=initialize) as pool:
        for arm in arms:
            folder = root / arm
            if (folder / "lock.json").exists():
                raise FileExistsError(folder)
            (folder / "examples").mkdir(parents=True, exist_ok=True)
            restore(net, initial)
            opt = Adam(initial, False, rates=RATES)
            records, steps, stages = {}, [], []
            for st, depth in enumerate(DEPTHS):
                current = snapshot(net)
                pending = {}
                for k in range(N * st, N * (st + 1)):
                    pending[k] = collect(pool, root, arm, k, refs[k], policy)
                    print(arm, "depth", depth, "position", k, round(monotonic() - clock), flush=True)
                for k, futures in pending.items():
                    records[k] = [f.result() for f in futures]
                    save_or_check(file(folder, "examples", k), records[k])
                for pair in schedule(records, st):
                    batch = [
                        (inputs(policy, position(root, "train", k)[1]), target(root, k, records[k]))
                        for k in pair
                    ]
                    stats = update(net, opt, batch, loss_fn=loss)
                    steps.append(dict(stage=st, pair=pair, **stats))
                    write(folder / "steps.json", steps)
                    print(arm, depth, "update", len(steps), round(monotonic() - clock), flush=True)
                dest = checkpoint(root, arm, st)
                save(net, dest)
                updated = snapshot(net)
                changed = {
                    g: int(
                        sum(
                            mx.sum(v != current[key])
                            for key, v in updated.items()
                            if key.startswith(g + ".")
                        ).item()
                    )
                    for g in RATES
                }
                if (
                    not all(changed.values())
                    or not mx.array_equal(
                        updated["move_head.weight"][1], initial["move_head.weight"][1]
                    ).item()
                ):
                    raise ValueError("Frozen group or nonzero value row")
                stages.append(dict(depth=depth, hash=digest(dest), changed=changed))
            write(
                folder / "lock.json",
                dict(
                    parent=PARENT,
                    arm=arm,
                    rates=RATES,
                    anchor=ANCHOR,
                    teacher=TEACHER,
                    steps=digest(folder / "steps.json"),
                    stages=stages,
                ),
            )
            del opt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    initialize()
    train(args.root, args.arms, args.workers)
