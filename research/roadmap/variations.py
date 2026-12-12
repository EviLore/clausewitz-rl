"""Role of rule text and visual style on the locked primary match positions."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import torch

from clausewitz.llm.choice_probe import ChoiceModel, decision
from clausewitz.llm.route_learning import attach, restore
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from clausewitz.llm.routes import route_image, route_prompt
from research.roadmap.matches import (
    OPPONENTS, OUT, VLM, WINNER, factory, interval, key, natural, play, scenarios,
)


def flipped(folder, inputs):
    import mlx.core as mx

    policy = ChoiceModel(str(VLM))
    attach(policy.model, "language", 42)
    restore(policy.model, mx.load(str(WINNER)))
    policy.model.eval()
    write(folder/"rule.json", rule_probe(policy, inputs))


def rule_probe(policy, inputs):
    result = {}
    for t in scenarios():
        margins = []
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"board.png"
            route_image(natural(t),t.side,"marked").save(path)
            for reverse in (False,True):
                original = route_prompt(t,reverse,"marked")
                prompt = original.replace("containing an open passage", "without an open passage")
                if prompt == original:
                    raise ValueError("Missing rule intervention")
                batch = policy.inputs(prompt,path)
                margins.append(float(policy.margin(policy.model,batch).item()))
        expected = t.seed % 4 // 2
        first = decision(inputs[key(t)]["trained_marked"]["margins"])
        second = decision(margins)
        result[key(t)] = dict(margins=margins, original=first, inverted=second,
                              correct=first==expected, reverse_correct=second!=expected)
    return result


def colors(folder, inputs, verify):
    player = factory("fixed")
    results = {}
    for name in OPPONENTS:
        games = read(folder/f"{name}.json")
        extra = {}
        rival = None
        path = folder/f"color_{name}.json"
        saved = read(path) if verify else None
        for t in scenarios():
            k = key(t)
            sector = inputs[k]["trained_tint"]["sector"]
            identical = [g for g in games[k].values() if g["sector"]==sector]
            if identical:
                extra[k] = identical[0]
            else:
                if rival is None:
                    rival = player if verify else factory(name)
                trace = saved[k]["orders"] if verify else None
                extra[k] = play(t,name,sector,inputs[k]["frozen_marked"]["sector"],player,rival,trace)
        if verify:
            if extra != saved:
                raise ValueError(f"Color replay failed for {name}")
        else:
            write(path,extra)
        results[name] = interval([extra[key(t)]["score"] for t in scenarios()])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT/"matches")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    inputs = read(args.folder/"openings.json")
    if not args.verify and not (args.folder/"rule.json").exists():
        flipped(args.folder,inputs)
    rules = read(args.folder/"rule.json")
    stats = dict(original=sum(x["correct"] for x in rules.values()),
                 inverted=sum(x["reverse_correct"] for x in rules.values()),
                 both=sum(x["correct"] and x["reverse_correct"] for x in rules.values()),
                 flipped=sum(x["original"]!=x["inverted"] for x in rules.values()),
                 color_scores=colors(args.folder,inputs,args.verify))
    if args.verify:
        if stats != read(args.folder/"variations.json"):
            raise ValueError("Variation summary mismatch")
    else:
        write(args.folder/"variations.json",stats)
    print(stats)


if __name__ == "__main__":
    main()
