"""Exploratory follow-up of the full merger, separate from the locked challenger."""

import argparse
from pathlib import Path

import torch

from clausewitz.llm.choice_probe import ChoiceModel, decision
from clausewitz.llm.route_games import novel_trials
from clausewitz.llm.route_learning import restore
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from clausewitz.llm.routes import assess
from research.roadmap.learn import attach_merger
from research.roadmap.matches import (
    OUT, VLM, digest, factory, interval, key, natural, play, predict, scenarios,
)
from research.roadmap.panel import panel
from research.roadmap.variations import rule_probe

STYLES = ("marked", "plain", "gray")


def probe(root):
    import mlx.core as mx

    folder = root/"arms"/"merger"
    path = folder/"stage4.safetensors"
    policy = ChoiceModel(str(VLM))
    attach_merger(policy.model)
    restore(policy.model, mx.load(str(path)))
    policy.model.eval()
    if assess(policy,"dev",["marked"],panel()[:1]) != read(folder/"stage4.json")[:2]:
        raise ValueError("Fresh merger did not reproduce its final checkpoint")
    inputs = {}
    for t in scenarios():
        env = natural(t)
        inputs[key(t)] = {"trained_"+s:predict(policy,t,env,s) for s in STYLES}
    rules = rule_probe(policy, inputs)
    novel = assess(policy, "novel", ["marked"], novel_trials())
    return dict(checkpoint=digest(path), inputs=inputs, rules=rules, novel=novel)


def games(root, evidence, verify=False):
    folder = root/"transfer"
    path = folder/"games.json"
    source = read(root/"matches"/"incumbent.json")
    tint = read(root/"matches"/"color_incumbent.json")
    player = factory("fixed")
    rival = None
    saved = read(path) if path.exists() else {}
    for t in scenarios():
        k = key(t)
        sector = evidence["inputs"][k]["trained_marked"]["sector"]
        if verify:
            result = play(t, "incumbent", sector, "CENTER", player, player, saved[k]["orders"])
            if result != saved[k]:
                raise ValueError(f"Projector game diverged at {k}")
        elif k not in saved:
            same = [g for g in (*source[k].values(), tint[k]) if g["sector"]==sector]
            if same:
                saved[k] = same[0]
            else:
                print("New incumbent branch", k, sector, flush=True)
                if rival is None:
                    rival = factory("incumbent")
                saved[k] = play(t, "incumbent", sector, "CENTER", player, rival)
            write(path, saved)


def summarize(root, evidence):
    source = read(root/"matches"/"incumbent.json")
    inputs = read(root/"matches"/"openings.json")
    saved = read(root/"transfer"/"games.json")
    hits = dict.fromkeys(STYLES, 0)
    inverse = both = flipped = 0
    scores, delta = [], []
    for t in scenarios():
        k = key(t)
        expected = t.seed % 4 // 2
        row = evidence["inputs"][k]
        for s in STYLES:
            pred = row["trained_"+s]
            pick = decision(pred["margins"])
            if pred["sector"] != t.sectors[pick]:
                raise ValueError("Corrupt decision")
            if s != "plain" and pred["inputs"] != inputs[k]["trained_"+s]["inputs"]:
                raise ValueError("Different input from the primary comparison")
            hits[s] += int(pick==expected)
        orig = decision(row["trained_marked"]["margins"])
        inv = decision(evidence["rules"][k]["margins"])
        inverse += int(inv!=expected)
        both += int(orig==expected and inv!=expected)
        flipped += int(orig!=inv)
        g = saved[k]
        if (g["seed"], g["side"], g["sector"], g["opponent"]) != (t.seed, t.side, t.sectors[orig], "incumbent"):
            raise ValueError("Wrong comparison")
        scores.append(g["score"])
        delta.append(g["score"]-source[k]["marked"]["score"])
    widths = {"river":0, "cliff":0}
    labels = [(t.seed,i,t.family) for t in novel_trials() for i in (0,1)]
    for (seed,i,family), r in zip(labels,evidence["novel"],strict=True):
        if (r["seed"],r["member"],r["choice"]) != (seed,i,decision(r["margins"])):
            raise ValueError("Wrong transfer trial")
        widths[family] += int(i==r["choice"])
    return dict(hits=hits, inverted=inverse, both=both, flipped=flipped, widths=widths,
                score=interval(scores), wdl=[scores.count(x) for x in (1.,.5,0.)],
                versus_locked=interval(delta))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = args.root
    folder = root/"transfer"
    folder.mkdir(exist_ok=True)
    path = folder/"evidence.json"
    if not path.exists():
        if not (root/"arms/merger/done.json").exists():
            raise ValueError("Incomplete merger experiment")
        write(path, probe(root))
    evidence = read(path)
    if evidence["checkpoint"] != digest(root/"arms/merger/stage4.safetensors"):
        raise ValueError("Merger checkpoint changed")
    games(root, evidence)
    result = summarize(root, evidence)
    write(folder/"summary.json",result)
    print(result)


if __name__=="__main__":
    main()
