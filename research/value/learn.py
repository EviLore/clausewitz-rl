"""Six stages of online data collection and matched continual updates."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

from clausewitz.llm.policy_gradient import snapshot
from clausewitz.llm.route_learning import restore, save
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.direct.arena import file
from research.direct.games import initialize
from research.direct.learn import checkpoint
from research.direct.policy import Adam, update
from research.intervention.skills import digest
from research.value.games import ARMS, OUT, STAGES, N, means
from research.value.policy import (
    BETA,
    PARENT,
    RATES,
    inputs,
    loss,
    model,
    query,
    softmax,
)
from research.value.sample import collect, label, position, schedule


def target(record, arm):
    data = record["label"]
    return (
        data["ids"],
        means(data["games"]).tolist(),
        data["teacher"],
        record["base"],
        BETA if arm in ("anchor", "combined") else 0.0,
    )


def train(root, arms, workers):
    import mlx.core as mx

    clock = monotonic()
    policy, initial = model()
    net = policy.model
    with ProcessPoolExecutor(workers, initializer=initialize) as pool:
        for arm in arms:
            folder = root / arm
            (folder / "examples").mkdir(parents=True, exist_ok=True)
            if (folder / "lock.json").exists():
                raise FileExistsError(folder)
            restore(net, initial)
            opt = Adam(initial, False)
            records = {}
            steps, stages = [], []
            for st in range(len(STAGES)):
                futures = {}
                for k in range(st * N, (st + 1) * N):
                    dest = file(folder, "examples", k)
                    rec = collect(policy, root, k)
                    records[k] = rec
                    if dest.exists():
                        cached = read(dest)
                        if any(rec[key] != cached[key] for key in rec):
                            raise ValueError("Different roll-in on resume")
                        futures[k] = pool.submit(label, (root, rec, cached["label"]))
                    else:
                        futures[k] = pool.submit(label, (root, rec, None))
                current = snapshot(net)
                restore(net, initial)
                for k, f in futures.items():
                    rec = records[k]
                    if rec["decision"] is not None:
                        env = position(root, k, rec["rows"])
                        logits = query(policy, env)["logits"] if st else rec["decision"]["logits"]
                        rec["base"] = softmax(logits).tolist()
                restore(net, current)
                print(arm, st, "sampling", round(monotonic() - clock), flush=True)
                for k, f in futures.items():
                    rec = records[k]
                    rec["label"] = f.result()
                    dest = file(folder, "examples", k)
                    if dest.exists() and read(dest) != rec:
                        raise ValueError("Stored examples changed")
                    write(dest, rec)
                for pair in schedule(records, st, arm):
                    batch = []
                    for k in pair:
                        rec = records[k]
                        env = position(root, k, rec["rows"])
                        batch.append((inputs(policy, env), target(rec, arm)))
                    stats = update(net, opt, batch, loss_fn=loss, all_outputs=True)
                    steps.append(dict(stage=st, pair=pair, **stats))
                    write(folder / "steps.json", steps)
                    print(arm, st, len(steps), round(monotonic() - clock), flush=True)
                dest = checkpoint(root, arm, st)
                save(net, dest)
                updated = snapshot(net)
                changed = {
                    g: int(
                        sum(
                            mx.sum(v != current[k]) for k, v in updated.items() if k.startswith(g + ".")
                        ).item()
                    )
                    for g in RATES
                }
                if (
                    not all(changed.values())
                    or mx.array_equal(
                        current["move_head.weight"][1], updated["move_head.weight"][1]
                    ).item()
                ):
                    raise ValueError("Frozen group or value row")
                stages.append(dict(hash=digest(dest), changed=changed))
                write(folder / "progress.json", stages)
            write(
                folder / "lock.json",
                dict(
                    parent=PARENT,
                    arm=arm,
                    rates=RATES,
                    steps=digest(folder / "steps.json"),
                    stages=stages,
                ),
            )
            del opt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--arms", nargs="+", choices=ARMS, default=["combined", "replay", "anchor", "sequential"]
    )
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--root", type=Path, default=OUT)
    args = cli.parse_args()
    initialize()
    train(args.root, args.arms, args.workers)
