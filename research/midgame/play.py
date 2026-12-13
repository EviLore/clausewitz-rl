"""Play from turn one or verify live choices and trajectories against recorded forks."""

import argparse
from pathlib import Path

import numpy as np

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.llm.route_report import read
from research.intervention.vision import render
from research.midgame.games import (DRAWS, OPTIONS, OUT, SITES, SIZES, actors, branch, cases, champion,
                                     file, initialize, result, run, stream, world)
from research.midgame.learn import METHODS, THRESHOLD, dataset, key, predict, weights
from research.selector.features import encoder
from research.selector.learn import ORDERS, SEEDS, context, visual


def decide(models, name, features, campaign, side):
    x = np.r_[context(campaign, side), visual(features.astype(float))].astype(np.float32)
    return int(predict(models, name, x) > THRESHOLD)


def play(bundle, t, side, draws=1):
    process, models, name = bundle
    env = world(t)
    base = champion()
    prefix = run(env, side, actors(base, stream(t, side), "center"), prefix=True)
    if env.done:
        return prefix, None, [result(env, side)]
    choice = decide(models, name, process(render(env)), env.doctrine.key, side)
    runs = [branch(base, env, side, stream(t, side, j), OPTIONS[choice]) for j in range(draws)]
    return prefix, choice, runs


def verify(bundle, root, complete=False):
    _, models, name = bundle
    x, _, legal, _ = dataset(root, "test")
    chosen = predict(models, name, x) > THRESHOLD
    games, decisions, early = 0, 0, 0
    for i, t in enumerate(cases("test")):
        if not complete and i % SIZES["test"]:
            continue
        for s, row in enumerate(read(file(root, t))["rows"]):
            prefix, choice, runs = play(bundle, t, s, DRAWS["test"])
            j = 2*i+s
            expected = int(chosen[j]) if legal[j] else None
            outcomes = ([r[expected] for r in row["pairs"]] if legal[j] else [row["early"]])
            if prefix != row["prefix"] or choice != expected or runs != outcomes:
                raise ValueError(f"Live mismatch on {t['seed']}, seat {s}")
            games += len(runs)
            decisions += int(legal[j])
            early += int(not legal[j])
    print(games, "endings,", decisions, "decisions,", early, "early games matched")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--campaign", choices=THEATER_ORDER, default=THEATER_ORDER[0])
    cli.add_argument("--site", choices=SITES, default=SITES[0])
    cli.add_argument("--seed", type=int, default=90000000)
    cli.add_argument("--stage", type=int, choices=range(1, 5), default=4)
    cli.add_argument("--method", choices=METHODS, default="anchor")
    cli.add_argument("--order", choices=ORDERS, default="forward")
    cli.add_argument("--learner", type=int, choices=SEEDS, default=SEEDS[0])
    cli.add_argument("--verify", choices=("sample", "all"))
    args = cli.parse_args()
    initialize()
    bundle = encoder(), weights(args.root), key(args.order, args.method, args.learner, args.stage-1)
    if args.verify:
        verify(bundle, args.root, args.verify == "all")
    else:
        t = dict(campaign=args.campaign, site=args.site, seed=args.seed)
        for side in (0, 1):
            _, decision, games = play(bundle, t, side)
            print(side, "early" if decision is None else OPTIONS[decision], games[0]["score"])
