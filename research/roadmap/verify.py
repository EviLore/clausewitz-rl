"""Recompute roadmap evidence on CPU. Optionally replay the full game logs."""

import argparse
from pathlib import Path

import numpy as np

from clausewitz.llm.choice_probe import decision
from clausewitz.llm.route_report import read
from research.roadmap.analysis import report
from research.roadmap.learn import ARMS, MEMORY, Reservoir, fingerprint, flip, plan
from research.roadmap.matches import (
    CHECKPOINT, OPPONENTS, OUT, digest, interval, key, metrics, run, scenarios,
)
from research.roadmap.panel import training
from research.roadmap.variations import colors
from research.roadmap.transfer import games as transfer_games, summarize as transfer_summary


def check(a, b, label):
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        for k in a:
            check(a[k], b[k], f"{label}/{k}")
    elif isinstance(a, list) and isinstance(b, list) and len(a)==len(b):
        for i,(x,y) in enumerate(zip(a,b)):
            check(x,y,f"{label}/{i}")
    elif isinstance(a,float) and isinstance(b,float) and np.isclose(a,b,atol=1e-9,rtol=0):
        return
    elif a!=b:
        raise ValueError(f"Mismatch in {label}")


def verify_memory(path):
    cfg = read(path/"config.json")
    memory = Reservoir(cfg["seed"]+200)
    schedule = plan(path.name,cfg["seed"])
    log = read(path/"history.json")
    for (stage,idx,earlier),r in zip(schedule,log,strict=True):
        if earlier is None:
            memory.add(stage,dict(seed=r["seed"]))
        else:
            scores = r["draw"]["candidates"]
            def priority(item):
                return scores[str(item["seed"])]
            item, options = memory.draw(earlier,priority if path.name=="priority" else None)
            check(options,scores,"candidate pool")
            check(item["seed"],r["draw"]["selected"],"replay draw")
    last = read(path/"memory4.json")
    pairs = training()
    for stage,items in memory.slots.items():
        check([x["seed"] for x in items],[x["seed"] for x in last[str(stage)]],"retained seeds")
        for item in last[str(stage)]:
            info = item["snapshot"]
            index = item["index"]
            check(fingerprint(pairs[index],flip(index)),info,"snapshot regeneration")
            if info["trial"]["seed"] != item["seed"] or not all(
                    x["legal"] and x["prompts"] and x["rng"] for x in info["observations"]):
                raise ValueError("Incomplete memory record")


def verify(root, replay=False):
    paths = root/"arms"
    data = report(root)
    if not set(ARMS[:-1]).issubset(data):
        raise ValueError("Missing an experiment")
    check(data,read(root/"panel_results.json"),"checkpoint results")
    for name in MEMORY:
        if name in data:
            verify_memory(paths/name)
    for name in ("fresh","anchor"):
        check(data[name]["training"]["repeats"],data["uniform"]["training"]["repeats"],"controlled draws")
    check(data["ordinary"]["training"]["tokens"],data["balanced"]["training"]["tokens"],"token budget")
    check(data["gray"]["training"]["updated"],0,"gray update")
    check(read(paths/"merger/reference.json"),read(paths/"merger43/reference.json"),"merger base margins")
    first, repeat = [[x["seed"] for x in read(paths/name/"history.json")]
                     for name in ("merger","merger43")]
    if first == repeat or sorted(first) != sorted(repeat):
        raise ValueError("Expected an independent ordering of the same training examples")
    rates = read(paths/"merger/rates.json")
    for name, seed in (("merger", 42), ("merger43", 43)):
        cfg = read(paths/name/"config.json")
        check(max(rates,key=lambda r:r["p"])["lr"],cfg["lr"],"merger rate")
        check(cfg["seed"],seed,"merger seed")
        # A trainable BF16 parameter can round back to its original value.
        changes = read(paths/name/"done.json")["delta"]
        layers = ("norm", "linear_fc1", "linear_fc2")
        expected = {f"vision_tower.merger.{layer}.{field}" for layer in layers
                    for field in ("weight","bias")}
        if set(changes) != expected or not all(np.isfinite(d) and d>=0 for d in changes.values()):
            raise ValueError("Wrong merger parameter set")
        for layer in layers[1:]:
            if changes[f"vision_tower.merger.{layer}.weight"] == 0:
                raise ValueError("Merger projection did not change")
    folder = root/"matches"
    config = read(folder/"config.json")
    if replay:
        check(digest(CHECKPOINT),config["sha256"],"executor checkpoint")
    initial = read(paths/"frozen/stage0.json")
    holdout = {k for r in initial if r["style"]=="marked" for k in r["inputs"]}
    for name in data:
        if name != "frozen" and holdout.intersection(read(paths/name/"reference.json")):
            raise ValueError("Evaluation example used for training")
    inputs = read(folder/"openings.json")
    rules = read(folder/"rule.json")
    totals = dict(original=0,inverted=0,both=0,flipped=0)
    for t in scenarios():
        k = key(t)
        row = rules[k]
        check(decision(inputs[k]["trained_marked"]["margins"]),row["original"],"original decision")
        check(decision(row["margins"]),row["inverted"],"inverted decision")
        expected = t.seed%4//2
        totals["original"] += row["original"]==expected
        totals["inverted"] += row["inverted"]!=expected
        totals["both"] += row["original"]==expected and row["inverted"]!=expected
        totals["flipped"] += row["original"]!=row["inverted"]
        for item in inputs[k].values():
            check(t.sectors[decision(item["margins"])],item["sector"],"sector")
    totals["color_scores"] = {}
    for name in OPPONENTS:
        games = read(folder/f"{name}.json")
        tint = read(folder/f"color_{name}.json")
        for t in scenarios():
            for style,game in {**games[key(t)],"tint":tint[key(t)]}.items():
                check([t.seed,t.side,t.theater,name],[game["seed"],game["side"],game["theater"],
                      game["opponent"]],"match pairing")
                check(game["sector"],inputs[key(t)]["trained_"+style]["sector"],"applied decision")
        totals["color_scores"][name] = interval([tint[key(t)]["score"] for t in scenarios()])
        if replay:
            run(folder,name,verify=True)
    if replay:
        colors(folder,inputs,verify=True)
    check(totals,read(folder/"variations.json"),"rule and color controls")
    check(metrics(folder),read(folder/"summary.json"),"head-to-head scores")
    evidence = read(root/"transfer/evidence.json")
    check(transfer_summary(root,evidence),read(root/"transfer/summary.json"),"projector transfer")
    if replay:
        transfer_games(root,evidence,verify=True)
    print("Verified",len(data),"configurations,",len(OPPONENTS),"opponents and projector transfer.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=OUT)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.replay:
        import torch
        torch.set_num_threads(1)
    verify(args.root,args.replay)
