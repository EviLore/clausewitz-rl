"""Compare expected reward and cross-entropy with matched memories and vanilla images."""

import argparse
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.llm.evaluation import runtime_versions
from clausewitz.llm.route_learning import objective, restore, save, update
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.alignment.probe import item
from research.alignment.worlds import natural
from research.intervention.retention import validate
from research.intervention.skills import PROJECTOR, VLM, digest, evaluate, inputs, signature
from research.relearn.games import OUT
from research.roadmap.panel import Rivers
from research.selective.learn import model
from research.selective.panel import POOL, route_items

BANK = Path("research/data/alignment.zip")
ARMS = ("ce", "reward")
STEPS = (5, 10, 20)
BETA = .02
LR = 1e-5


def routes(test):
    n = 8 if test else 2
    start = 510000 if test else 500000
    cases = {}
    for c, theater in enumerate(THEATER_ORDER):
        for j in range(n):
            k = c*n + j
            side, flank = divmod(k % 4, 2)
            ordinary = bool(j//4) if test else bool((c+j) % 2)
            t = Rivers(theater, side, "river", flank, start+k, ordinary)
            cases[t.seed] = route_items(t)
    return cases


def development():
    with tempfile.TemporaryDirectory() as work, zipfile.ZipFile(BANK) as bank:
        root = Path(work)
        panels = []
        for folder, first in (("", 220000), ("order/", 260000)):
            (root / "worlds.json").write_bytes(bank.read(f"alignment/{folder}worlds.json"))
            panels.append(natural(root, first))
    train, dev = {}, {}
    for c in range(4):
        for site in range(4):
            for j, target in enumerate((train, dev)):
                if j and site >= 2:
                    continue
                i = 4*(8*c+2*site+(c+site+j)%2)
                pair = panels[j][i+1:i+3]
                if [key[1] for key, _ in pair] != [6, 7]:
                    raise ValueError("Unexpected column order")
                target[pair[0][0][0]] = [item(im, "plain") for _, im in pair]
    new = list(train)
    plan = []
    for site in range(4):
        plan.extend(new[4*c+site] for c in range(4))
        memory = POOL[5*site]
        train[memory.seed] = route_items(memory)
        plan.append(memory.seed)
    dev.update(routes(False))
    return train, dev, plan


def details(train, dev, plan):
    return dict(model=VLM.name, projector=PROJECTOR, beta=BETA, lr=LR, plan=plan,
                steps=list(STEPS), ids=[signature(x) for data in (train, dev)
                                       for pair in data.values() for x in pair])


def right(rows):
    a, b = np.asarray([r["margins"] for r in rows], dtype=float).T
    return (b-a)/2


def threshold(scores):
    values = np.unique(scores)
    midpoints = (values[:-1]+values[1:])/2
    target = np.arange(len(scores)) % 2
    return float(min([0., *midpoints],
                     key=lambda x: (int(((scores > x) != target).sum()), abs(x), x)))


def summarize(rows):
    scores = right(rows)
    labels = np.arange(len(rows)) % 2
    missed = (scores > 0) != labels
    return dict(errors=int(missed.sum()), crossing=int(missed[16:].sum()),
                nll=float(np.logaddexp(0, (1-2*labels)*scores).mean()))


def lock(root, train, dev, plan):
    cfg = read(root / "config.json")
    if {k: v for k, v in cfg.items() if k != "versions"} != details(train, dev, plan):
        raise ValueError("Development data or model changed")
    refs = read(root / "reference.json")
    validate(refs, plan, train)
    cutoff = threshold(right([r for r in refs if r["seed"] >= 220000]))
    best = {}
    for arm in ARMS:
        options = []
        for step in STEPS:
            check = read(root / arm / f"{step}.json")
            validate(check["rows"], list(dev), dev)
            if [x["key"] for x in check["steps"]] != plan[:step]:
                raise ValueError("Training schedule changed")
            stats = summarize(check["rows"])
            options.append((stats["errors"], stats["crossing"], stats["nll"], step, check["hash"]))
        _, _, _, step, sha = min(options)
        best[arm] = dict(step=step, hash=sha)
    return dict(cutoff=cutoff, models=best)


def cross_entropy(margin, reference, rewards, beta):
    import mlx.core as mx

    _, (score, kl) = objective(margin, reference, rewards, beta)
    signed = margin * (rewards[0]-rewards[1])
    return mx.logaddexp(mx.zeros_like(signed), -signed) + beta*kl, (score, kl)


def learn(root):
    import mlx.optimizers as optim

    train, dev, plan = development()
    root.mkdir(exist_ok=True, parents=True)
    cfg = dict(**details(train, dev, plan), versions=runtime_versions())
    config = root / "config.json"
    if config.exists() and read(config) != cfg:
        raise ValueError("Different experiment in output folder")
    write(config, cfg)
    policy, initial = model("projector")
    ref = root / "reference.json"
    if not ref.exists():
        write(ref, evaluate(policy, plan, train))
    rows = read(ref)
    validate(rows, plan, train)
    refs = right(rows).reshape(-1, 2)
    for arm in ARMS:
        folder = root / arm
        folder.mkdir(exist_ok=True)
        if (folder / "20.json").exists():
            continue
        restore(policy.model, initial)
        optimizer = optim.Adam(learning_rate=LR)
        history = []
        for step, key in enumerate(plan, 1):
            batch = [(inputs(policy, x), -float(refs[step-1, m]), np.eye(2)[m].tolist())
                     for m, x in enumerate(train[key])]
            stats = update(policy, optimizer, batch, BETA,
                           loss_fn=cross_entropy if arm == "ce" else objective)
            history.append(dict(key=key, **stats))
            print(arm, step, key, round(stats["expected"], 3), flush=True)
            if step in STEPS:
                path = folder / f"{step}.safetensors"
                save(policy.model, path)
                rows = evaluate(policy, list(dev), dev)
                write(folder / f"{step}.json", dict(hash=digest(path), steps=history, rows=rows))
                print(arm, step, summarize(rows), flush=True)
    chosen = lock(root, train, dev, plan)
    print(chosen, flush=True)
    write(root / "lock.json", chosen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    learn(parser.parse_args().root)
