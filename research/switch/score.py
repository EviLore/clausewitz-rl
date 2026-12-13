"""Freeze thresholds on calibration maps, then evaluate unchanged policies on new maps."""

import argparse
import time
from pathlib import Path

import numpy as np

from clausewitz.llm.route_learning import restore as restore_weights
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.skills import digest, signature
from research.midgame.games import cases, file, restore, validate
from research.qwenrl.board import item, opening, rewards
from research.qwenrl.score import infer
from research.selective.learn import model
from research.switch.games import OUT, PER, PREVIOUS, panel, records, split, subset
from research.switch.learn import ARMS, BETA, plan, settings, stage_path

PLAYERS = ("frozen", *ARMS)
SAMPLE = 4


def logit(record):
    a,b = record["margins"]
    if not np.isfinite([a,b]).all():
        raise ValueError("Nonfinite prediction")
    return (b-a)/2


def decide(z, rule):
    if rule["name"] in ("keep","switch"):
        return np.full_like(z,int(rule["name"]=="switch"),dtype=bool)
    return np.asarray(z) > rule["cut"]


def calibrate(z, q, early):
    """Quantile cuts are scalar thresholds, including separate explicit constant policies."""
    if len(z) != len(q) or not np.isfinite(z).all() or not len(z):
        raise ValueError("Missing calibration margins")
    options = [dict(name="zero",cut=0.),dict(name="keep")]
    for p in (.875,.75,.5,.25,0.):
        options.append(dict(name=f"q{p:g}",cut=float(np.quantile(z,p))))
    options.append(dict(name="switch"))
    for rule in options:
        choices = decide(z,rule).astype(int)
        rule.update(count=int(choices.sum()),score=float(
            (q[np.arange(len(q)),choices].sum()+sum(early))/(len(q)+len(early))))
    best = max(options,key=lambda r:(r["score"],-r["count"]))
    return dict(selected=best,options=options)


def verify_training(root, previous, weights=False):
    plans,targets = plan(root,previous)
    refs = read(root/"reference.json")
    keys = [k for s in plans for k in s["fresh"]]
    if len(set(keys)) != 52 or set(refs) != set(map(str,keys)):
        raise ValueError("Wrong reference set")
    tasks = cases("train")
    for k in keys:
        board,_ = opening(previous,tasks[k//2],k%2)
        r = refs[str(k)]
        if (r["inputs"] != signature(board) or r["target"] != targets[k]
                or not np.isfinite(logit(r))):
            raise ValueError("Training example changed")
    for arm in ARMS:
        folder = root/arm
        lock = read(folder/"lock.json")
        if (lock["settings"] != settings() or lock["plan"] != plans or lock["arm"] != arm
                or lock["steps"] != digest(folder/"steps.json") or len(lock["stages"]) != 4
                or lock["reference"] != digest(root/"reference.json")):
            raise ValueError("Inconsistent training record")
        steps = read(folder/"steps.json")
        if [(r["stage"],r["pair"]) for r in steps] != [
                (j,pair) for j,s in enumerate(plans,1) for pair in s["pairs"]]:
            raise ValueError("Mismatched schedule")
        for r in steps:
            np.testing.assert_allclose(BETA*r["kl"]-r["utility"],r["loss"],atol=1e-6)
            for group in ("vision_tower","language_model"):
                if not 0 < r[group] < np.inf:
                    raise ValueError("Invalid gradient")
        for j,stage in enumerate(lock["stages"],1):
            if weights and digest(stage_path(root,arm,j)) != stage["hash"]:
                raise ValueError("Checkpoint mismatch")
            for group in ("vision_tower","language_model"):
                if not stage["changed"][group] or not 0 < stage["delta"][group] < np.inf:
                    raise ValueError("Missing parameter change")


def identity(root, arm):
    return settings() if arm=="frozen" else read(root/arm/"lock.json")["stages"][-1]["hash"]


def activate(policy, initial, root, arm):
    import mlx.core as mx
    if arm == "frozen":
        weights = initial
    else:
        f = stage_path(root,arm,4)
        if digest(f) != identity(root,arm):
            raise ValueError("Unrecognized weights")
        weights = mx.load(str(f))
    restore_weights(policy.model,weights)
    policy.model.eval()


def calibration(root, previous):
    obs = [(k,t,r,q.mean(axis=0)) for k,t,r,q,_ in records(root,previous)
           if split(k//2)=="calibration"]
    early = [r["early"]["score"] for i,t in subset() if split(i)=="calibration"
             for r in read(file(previous,t))["rows"] if "early" in r]
    if len(obs)+len(early) != 160:
        raise ValueError("Incomplete calibration panel")
    return obs,early


def required(i,row):
    if "early" in row:
        return False
    a,b = rewards(row)
    return i%PER < SAMPLE or a != b


def test_positions(root, cell, tasks):
    for i in range(cell*PER,(cell+1)*PER):
        t = tasks[i]
        data = read(file(root,t))
        validate(t,data)
        for side,row in enumerate(data["rows"]):
            yield 2*i+side,t,row


def cache(root,arm,tag):
    return root/"answers"/f"{arm}-{tag}.json"


def predict(policy, root, arm, tag, positions):
    dest = cache(root,arm,tag)
    header = dict(arm=arm,tag=tag,model=identity(root,arm))
    if dest.exists():
        saved = read(dest)
        if saved["header"] != header:
            raise ValueError("Stale predictions")
        return saved["rows"]
    rows = {}
    for k,t,row in positions:
        env = restore(t,row)
        rows[str(k)] = infer(policy,env,check=(tag=="calibration" and not rows))
    write(dest,dict(header=header,rows=rows))
    return rows


def run(root,previous,follow):
    verify_training(root,previous,weights=True)
    (root/"answers").mkdir(exist_ok=True)
    policy,initial = model("joint")
    start = time.monotonic()
    dev,early = calibration(root,previous)
    q = np.stack([v for _,_,_,v in dev])
    rules = {}
    for arm in PLAYERS:
        activate(policy,initial,root,arm)
        rows = predict(policy,root,arm,"calibration",[(k,t,row) for k,t,row,_ in dev])
        z = np.array([logit(rows[str(k)]) for k,_,_,_ in dev])
        rules[arm] = calibrate(z,q,early)
        print(arm,rules[arm]["selected"],"elapsed",round(time.monotonic()-start,1))
    dest = root/"rules.json"
    if dest.exists() and read(dest) != rules:
        raise ValueError("Refusing to overwrite the calibration results")
    write(dest,rules)
    tasks = panel()
    for arm in reversed(PLAYERS):
        activate(policy,initial,root,arm)
        n = 0
        for cell in range(len(tasks)//PER):
            while follow and any(not file(root,t).exists() for t in tasks[cell*PER:(cell+1)*PER]):
                time.sleep(3)
            obs = [(k,t,r) for k,t,r in test_positions(root,cell,tasks) if required(k//2,r)]
            n += len(predict(policy,root,arm,cell,obs))
            print(arm,cell,n,round(time.monotonic()-start,1))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=OUT)
    cli.add_argument("--previous",type=Path,default=PREVIOUS)
    cli.add_argument("--follow",action="store_true")
    args = cli.parse_args()
    run(args.root,args.previous,args.follow)
