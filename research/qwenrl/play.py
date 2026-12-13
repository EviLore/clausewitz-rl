"""Play a new side-swapped pair or check direct, uncached inference against recorded games."""

import argparse
from pathlib import Path

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.llm.choice_probe import decision
from clausewitz.llm.route_report import read
from research.intervention.skills import inputs
from research.midgame.games import (DRAWS, OPTIONS, SITES, actors, branch, champion,
                                     file, initialize, result, run, stream, world)
from research.qwenrl.board import OUT, item, margins
from research.qwenrl.games import PER, panel
from research.qwenrl.learn import load_stage
from research.qwenrl.score import filename
from research.selective.learn import model


def play(policy, t, side, draws=1):
    env = world(t)
    base = champion()
    prefix = run(env, side, actors(base, stream(t, side), "center"), prefix=True)
    if env.done:
        return prefix, None, [result(env, side)]
    gap = margins(policy, inputs(policy, item(env)))
    choice = decision(gap)
    runs = [branch(base, env, side, stream(t, side, j), OPTIONS[choice]) for j in range(draws)]
    return prefix, dict(choice=choice, margins=gap), runs


def check_live(policy, root):
    eligible = endings = 0
    for i, t in enumerate(panel()):
        if i % PER:
            continue
        values = read(filename(root, 4, i//PER))["records"]
        pred = {r["index"]: r for r in values}
        for s, row in enumerate(read(file(root, t))["rows"]):
            prefix, pick, runs = play(policy, t, s, DRAWS["test"])
            if "early" in row:
                expected = None
                outcomes = [row["early"]]
            else:
                record = pred[2*i+s]
                expected = dict(choice=record["choice"], margins=record["margins"])
                outcomes = [pair[record["choice"]] for pair in row["pairs"]]
                eligible += 1
            if prefix != row["prefix"] or pick != expected or runs != outcomes:
                raise ValueError(f"Mismatch on map {t['seed']}, seat {s}")
            endings += len(runs)
    return dict(eligible=eligible, endings=endings)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--campaign", choices=THEATER_ORDER, default=THEATER_ORDER[0])
    cli.add_argument("--seed", type=int, default=120000000)
    cli.add_argument("--site", choices=SITES, default=SITES[0])
    cli.add_argument("--stage", type=int, choices=range(5), default=4)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    initialize()
    policy, _ = model("joint")
    if args.stage:
        load_stage(policy, args.root, args.stage)
    policy.model.eval()
    if args.verify:
        if args.stage != 4:
            cli.error("Only the final checkpoint has predictions on all eligible boards")
        print(check_live(policy, args.root))
    else:
        t = dict(campaign=args.campaign, seed=args.seed, site=args.site)
        for side in (0, 1):
            _, choice, runs = play(policy, t, side)
            print(side, "early" if choice is None else OPTIONS[choice["choice"]], runs[0]["score"])
