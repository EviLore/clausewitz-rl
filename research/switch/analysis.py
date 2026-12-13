"""Recompute calibration, matched-map uncertainty, and the independent allocation audit."""

import argparse
from pathlib import Path

import numpy as np

from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.analysis import check
from research.intervention.skills import signature
from research.midgame.games import restore
from research.qwenrl.board import item, rewards
from research.qwenrl.ranking import pairs, rank_scores
from research.selector.analysis import REPEATS, interval, resamples
from research.switch.games import OUT, PER, PREVIOUS, panel, records, split
from research.switch.score import (PLAYERS, SAMPLE, cache, calibrate, calibration, decide,
                                   identity, logit, required, test_positions, verify_training)

METHODS = ("four","eight","adaptive")


def compare_estimates(groups, count):
    """The audit trades noise for independence. Every allocation faces the same fresh draws."""
    idx, estimates, actual = [], [], []
    costs = np.zeros(3,dtype=int)
    for k,q,audit in groups:
        if len(audit) != 4 or len(q) not in (8,16,32):
            raise ValueError("Incorrect trial count")
        diff = q[:,1]-q[:,0]
        estimates.append([diff[:4].mean(),diff[:8].mean(),diff.mean()])
        costs += [4,8,len(q)]
        actual.append((audit[:,1]-audit[:,0]).mean())
        # Four training maps within each of the 40 campaign-site cells.
        idx.append(4*(k//20)+(k//2)%10)
    x,y = np.array(estimates),np.array(actual)[:,None]
    gain = (x>0)*y
    err = x-y
    values = dict(gain=gain, bias=err, mse=err**2, apparent=(x>0)*x)

    def sample(w):
        weights = w[:,idx]
        return np.concatenate([weights @ v/weights.sum(axis=1,keepdims=True)
                               for v in values.values()],axis=1)

    point = sample(np.ones((1,160)))[0]
    draws = np.concatenate([sample(w) for w in resamples(count,n=4)])
    methods = {}
    for j,name in enumerate(METHODS):
        metrics = {k:interval(point[3*i+j],draws[:,3*i+j]) for i,k in enumerate(values)}
        methods[name] = dict(pairs=int(costs[j]),switches=int((x[:,j]>0).sum()),metrics=metrics)
    paired = {}
    for offset,key in ((0,"gain"),(6,"mse")):
        for j in (0,1):
            a,b = offset+2,offset+j
            paired[key+"_vs_"+METHODS[j]] = interval(point[a]-point[b],draws[:,a]-draws[:,b])
    return dict(positions=len(groups),allocation={str(n):sum(len(q)==n for _,q,_ in groups)
                                                for n in (8,16,32)},
                methods=methods,paired=paired)


def audit_results(root, previous, count=REPEATS):
    groups = [(k,q,a) for k,_,_,q,a in records(root,previous) if split(k//2)=="fit"]
    return compare_estimates(groups,count)


def checked_rows(root,arm,tag,expected):
    payload = read(cache(root,arm,tag))
    if payload["header"] != dict(arm=arm,tag=tag,model=identity(root,arm)):
        raise ValueError("Prediction header changed")
    rows = payload["rows"]
    if set(rows) != set(map(str,expected)):
        raise ValueError("Missing or unexpected inference")
    for k,sig in expected.items():
        rec = rows[str(k)]
        if rec["inputs"] != sig or rec["choice"] != int(logit(rec)>0):
            raise ValueError("Mismatched inputs or score sign")
    return {int(k):logit(v) for k,v in rows.items()}


def verify_calibration(root,previous):
    obs,early = calibration(root,previous)
    sig = {k:signature(item(restore(t,row))) for k,t,row,_ in obs}
    q = np.stack([value for _,_,_,value in obs])
    rules = read(root/"rules.json")
    for arm in PLAYERS:
        saved = checked_rows(root,arm,"calibration",sig)
        z = np.array([saved[k] for k in sig])
        if rules[arm] != calibrate(z,q,early):
            raise ValueError("Threshold selection changed")
    return rules


def dataset(root,previous):
    tasks = panel()
    training = {row["image"] for _,_,row,_,_ in records(root,previous)}
    q = np.zeros((len(tasks)*2,2))
    legal = np.zeros(len(q),dtype=bool)
    logits = np.full((len(q),len(PLAYERS)),np.nan)
    for cell in range(len(tasks)//PER):
        expected = {}
        for k,t,row in test_positions(root,cell,tasks):
            if "early" in row:
                q[k] = row["early"]["score"]
                continue
            legal[k] = True
            if row["image"] in training:
                raise ValueError("Test image overlaps fit or calibration")
            q[k] = rewards(row)
            if required(k//2,row):
                expected[k] = signature(item(restore(t,row)))
        for j,arm in enumerate(PLAYERS):
            for k,v in checked_rows(root,arm,cell,expected).items():
                logits[k,j] = v
    return q,legal,logits


def summarize(q, legal, logits, rules, count):
    d = q[:,1]-q[:,0]
    observed = legal & (np.arange(len(q))//2%PER < SAMPLE)
    relevant = d != 0
    if not np.array_equal(np.isfinite(logits),np.broadcast_to(
            (observed|relevant)[:,None],logits.shape)):
        raise ValueError("Incomplete test coverage")
    values = {"keep":q[:,0],"switch":q[:,1]}
    actions = {}
    for j,arm in enumerate(PLAYERS):
        options = rules[arm]["options"]
        for suffix,rule in [("",rules[arm]["selected"]),("_zero",options[0]),
                            ("_median",next(r for r in options if r["name"]=="q0.5"))]:
            key = arm+suffix
            # Never impute actions on skipped boards. Only d != 0 contributes to score.
            choose = decide(logits[:,j],rule)
            values[key] = q[:,0].copy()
            values[key][relevant] += choose[relevant]*d[relevant]
            actions[key] = dict(sample=int(choose[observed].sum()),
                                relevant=int(choose[relevant].sum()),
                                better=int((choose & (d>0)).sum()),
                                worse=int((choose & (d<0)).sum()))
    campaigns = {k:v.reshape(4,-1).mean(axis=1).tolist() for k,v in values.items()}
    for arm in PLAYERS:
        for other in ("keep","switch","frozen",arm+"_zero"):
            if other != arm:
                values[arm+"_vs_"+other] = values[arm]-values[other]
    values["advantage_vs_preference"] = values["advantage"]-values["preference"]
    array = np.stack([v.reshape(-1,2).mean(axis=1) for v in values.values()],axis=1)
    a,b = pairs(d,PER)

    def sample(w):
        auc = rank_scores(w,a,b,logits)
        return np.column_stack([w @ array/len(array),auc,auc[:,1:]-auc[:,0:1]])

    point = sample(np.ones((1,len(array))))[0]
    draws = np.concatenate([sample(w) for w in resamples(count,n=PER)])
    names = [*values,*[k+"_auc" for k in PLAYERS],"preference_auc_change","advantage_auc_change"]
    stats = {k:interval(v,col) for k,v,col in zip(names,point,draws.T,strict=True)}
    return dict(stats=stats,campaigns=campaigns,actions=actions,eligible=int(legal.sum()),
                sample=int(observed.sum()),relevant=int(relevant.sum()),pairs=len(a),
                evaluated=int((observed|relevant).sum()),repeats=count)


def report(root,previous,count=REPEATS):
    verify_training(root,previous)
    rules = verify_calibration(root,previous)
    q,legal,logits = dataset(root,previous)
    return dict(audit=audit_results(root,previous,count),
                test=summarize(q,legal,logits,rules,count))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=OUT)
    cli.add_argument("--previous",type=Path,default=PREVIOUS)
    cli.add_argument("--verify",action="store_true")
    cli.add_argument("--audit-only",action="store_true")
    args = cli.parse_args()
    if args.audit_only:
        print(audit_results(args.root,args.previous))
    else:
        summary = report(args.root,args.previous)
        dest = args.root/"summary.json"
        if args.verify:
            check(summary,read(dest))
        else:
            write(dest,summary)
        print(summary)
