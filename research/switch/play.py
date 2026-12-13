"""Run a locked player on a fresh game or verify end-to-end uncached play."""

import argparse
from pathlib import Path

import numpy as np

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.llm.route_report import read
from research.intervention.skills import inputs
from research.midgame.games import (DRAWS, OPTIONS, SITES, actors, branch, champion, file,
                                    initialize, result, run, stream, world)
from research.qwenrl.board import item, margins
from research.selective.learn import model
from research.switch.games import OUT, PER, panel
from research.switch.score import PLAYERS, activate, cache, decide, logit


def play(policy, rule, task, side, draws=1):
    base = champion()
    env = world(task)
    prefix = run(env,side,actors(base,stream(task,side),"center"),prefix=True)
    if env.done:
        return prefix,None,None,[result(env,side)]
    scores = margins(policy,inputs(policy,item(env)))
    value = logit({"margins":scores})
    pick = int(decide(np.array([value]),rule)[0])
    games = [branch(base,env,side,stream(task,side,i),OPTIONS[pick]) for i in range(draws)]
    return prefix,scores,pick,games


def verify(root, policy, arm, rule):
    tasks = panel()
    n = switches = outcomes = 0
    for i,t in enumerate(tasks):
        if i%(PER*len(SITES)) >= 2:
            continue
        saved = read(cache(root,arm,i//PER))["rows"]
        for side,row in enumerate(read(file(root,t))["rows"]):
            prefix,scores,pick,games = play(policy,rule,t,side,DRAWS["test"])
            if "early" in row:
                expected = (row["prefix"], None, [row["early"]])
            else:
                rec = saved[str(i*2+side)]
                stored = int(decide(np.array([logit(rec)]),rule)[0])
                expected = (row["prefix"],rec["margins"],[p[stored] for p in row["pairs"]])
                n += 1
                switches += stored
            if (prefix,scores,games) != expected:
                raise ValueError(f"Live play mismatch on map {i} seat {side}")
            outcomes += len(games)
    return dict(player=arm,decisions=n,switches=switches,endings=outcomes)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=OUT)
    cli.add_argument("--player",choices=PLAYERS,default="advantage")
    cli.add_argument("--campaign",choices=THEATER_ORDER,default=THEATER_ORDER[0])
    cli.add_argument("--site",choices=SITES,default=SITES[0])
    cli.add_argument("--seed",type=int,default=150000000)
    cli.add_argument("--verify",action="store_true",help="Check all three locked players")
    args = cli.parse_args()
    initialize()
    rules = read(args.root/"rules.json")
    policy,initial = model("joint")
    for arm in PLAYERS if args.verify else (args.player,):
        activate(policy,initial,args.root,arm)
        rule = rules[arm]["selected"]
        if args.verify:
            print(verify(args.root,policy,arm,rule))
        else:
            task = dict(campaign=args.campaign,site=args.site,seed=args.seed)
            for side in (0,1):
                _,raw,choice,outcomes = play(policy,rule,task,side)
                print(dict(side=side,rule=rule["name"],margins=raw,
                           choice=OPTIONS[choice] if choice is not None else "early",
                           score=outcomes[0]["score"]))
