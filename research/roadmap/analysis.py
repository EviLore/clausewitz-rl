"""Recompute route scores from saved action preferences and terminal outcomes."""

from __future__ import annotations

import argparse
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.llm.choice_probe import decision
from clausewitz.llm.route_report import probability_correct, read
from clausewitz.llm.route_study import write
from research.roadmap.learn import ARMS, MEMORY, CAPACITY, plan
from research.roadmap.matches import OUT
from research.roadmap.panel import panel

NAMES = ("S","swapped","V","accuracy","probability","valid","neutral","fixed","oracle")


@lru_cache(maxsize=8)
def resampling_weights(g, n):
    indices = np.random.default_rng(2026).integers(n,size=(20000,g,n))
    return np.stack([(indices==i).sum(axis=2) for i in range(n)],axis=2)/(g*n)


def ci(x):
    """Resample pairs independently in each campaign, retaining both siblings."""
    x = np.asarray(x)
    samples = np.einsum("abc,bc->a", resampling_weights(*x.shape), x)
    return [float(x.mean()), *np.percentile(samples,[2.5,97.5]).tolist()]


def outcomes(root, executor):
    arrays = []
    executor_hash = None
    for t in panel():
        r = read(root/"panel"/executor/f"{t.seed}.json")
        if r["config"]["case"] != vars(t) or r["config"]["sectors"] != list(t.sectors):
            raise ValueError("Wrong simulator case")
        if r["seeds"] != [10000*t.seed+97*i for i in range(8)]:
            raise ValueError("Simulator seeds changed")
        if executor_hash is None:
            executor_hash = r["config"]["sha256"]
        if r["config"]["sha256"] != executor_hash or r["config"]["horizons"] != [1,3,0]:
            raise ValueError("Simulator configuration changed between cases")
        arr = np.array([[o[str(h)] + [o["neutral"]] for o in r["outcomes"]] for h in (1,3,0)])
        if arr.shape != (3,2,3,8) or not np.isin(arr,[0.,.5,1.]).all():
            raise ValueError("Unexpected simulator outcomes")
        arrays.append(arr.mean(axis=3))
    return np.array(arrays).transpose(1,0,2,3)


def values(rows, q, style="marked"):
    selected = [r for r in rows if r["style"] == style]
    if [(r["seed"],r["member"]) for r in selected] != [(t.seed,m) for t in panel() for m in (0,1)]:
        raise ValueError("Missing or disordered observations")
    for r in selected:
        if not np.isfinite(r["margins"]).all() or decision(r["margins"])!=r["choice"]:
            raise ValueError("Invalid calibrated choice")
    picks = np.array([x["choice"] for x in selected]).reshape(-1,2)
    p = np.array([probability_correct(r) for r in selected]).reshape(-1,2)
    if style == "gray" and not np.all(picks[:,0]==picks[:,1]):
        raise ValueError("Gray predictions depend on unobservable sibling identity")
    right = (picks == [0,1]).mean(axis=1)
    a = q[np.arange(len(q))[:,None],np.arange(2),picks].mean(axis=1)
    b = q[np.arange(len(q))[:,None],np.arange(2),picks[:,::-1]].mean(axis=1)
    return np.stack([a,b,a-b,right,p.mean(axis=1),np.ones(len(q)),
                     q[:,:,2].mean(axis=1),q[:,:,0].mean(axis=1),(q[:,0,0]+q[:,1,1])/2],axis=1).reshape(4,8,-1)


def statistics(v):
    return {k:ci(v[:,:,i]) for i,k in enumerate(NAMES)}


def changes(v):
    return {NAMES[i]:ci(v[:,:,i]) for i in range(5)}


def audit(folder):
    cfg = read(folder/"config.json")
    name = cfg["name"]
    history = read(folder/"history.json")
    reference = read(folder/"reference.json")
    schedules = list(plan(name,cfg["seed"]))
    seen = {}
    replayed = []
    for step, ((stage, idx, earlier), r) in enumerate(zip(schedules, history, strict=True)):
        if stage != r["stage"] or r["step"] != step or len(r["records"])!=2:
            raise ValueError("Wrong training budget")
        keys = [(x["key"],x["swapped"]) for x in r["records"]]
        if not all(k in reference for pair in keys for k in pair):
            raise ValueError("Missing frozen reference")
        if not np.isfinite([r[k] for k in ("loss","expected","norm","kl","penalty")]).all():
            raise ValueError("Nonfinite training statistic")
        if not np.isclose(r["penalty"], cfg["beta"]*r["kl"]*(1+r["previous_reference"])):
            raise ValueError("Wrong KL coefficient")
        if earlier is not None:
            draw = r["draw"]
            if draw["earlier"]!=earlier or draw["selected"] not in seen:
                raise ValueError("Replay source was not seen")
            if name == "fresh":
                if r["seed"] != draw["selected"]+1000 or keys==seen[draw["selected"]]:
                    raise ValueError("Fresh replay duplicated the source")
            elif r["seed"] != draw["selected"] or keys != seen[r["seed"]]:
                raise ValueError("Replay did not restore the original input")
            if name == "priority":
                scores = draw["candidates"]
                if scores[str(draw["selected"])] != max(scores.values()):
                    raise ValueError("Priority did not select the largest decline")
            replayed.append(draw["selected"])
        else:
            if r["seed"] != 93000+idx:
                raise ValueError("Incorrect current campaign")
            seen[r["seed"]] = keys
    memory = 0
    if name in MEMORY:
        mem = folder/"memory4.json"
        if len(set(replayed))!=6 or [len(v) for v in read(mem).values()] != [CAPACITY]*4:
            raise ValueError("Unbalanced reservoir or slot reuse")
        memory = mem.stat().st_size
    checks = read(folder/"done.json")
    if not checks["reload"]:
        raise ValueError("Missing reload check")
    grad = [r["norm"] for r in history]
    penalty = [r["penalty"] for r in history]
    return dict(steps=len(history), skipped=0, repeats=replayed, bytes=memory,
                tokens=sum(x["tokens"] for r in history for x in r["records"]),
                mean_kl=float(np.mean([r["kl"] for r in history])),
                mean_grad=float(np.mean(grad)), max_grad=max(grad),
                mean_penalty=float(np.mean(penalty)),
                penalty_to_reward=float(sum(penalty)/max(1e-10,sum(r["expected"] for r in history))),
                peak=checks["peak"], seconds=checks["seconds"],
                updated=sum(x>0 for x in checks["delta"].values()))


def endpoint(stages, name, q):
    series = np.array([values(rows,q[-1]) for rows in stages])
    info = dict(matrices={k:series[:,:,:,i].mean(axis=2).tolist() for i,k in enumerate(NAMES[:6])})
    info["strata"] = {k:statistics(series[-1,:,s,:])
                      for k,s in (("synthetic",slice(4)),("ordinary",slice(4,None)))}
    info["final"] = statistics(series[-1])
    info["both_correct"] = ci(series[-1,:,:,3] == 1)
    info["acquisition"] = changes(series[-1]-series[0])
    before, after = [np.array([r["choice"] for r in rows if r["style"]=="marked"])
                     for rows in (stages[0],stages[-1])]
    score = q[-1,:,:,:2].reshape(-1,2)
    change = score[np.arange(len(after)), after] - score[np.arange(len(before)), before]
    changed = before != after
    labels = np.arange(len(after)) % 2
    info["decision_changes"] = dict(corrected=int(sum(changed & (after==labels))),
                                    regressed=int(sum(changed & (after!=labels))),
                                    improved=int(sum(change>0)), harmed=int(sum(change<0)),
                                    unchanged_score=int(sum(changed & (change==0))))
    info["gray"] = statistics(values(stages[-1],q[-1],"gray"))
    info["tint"] = statistics(values(stages[-1],q[-1],"tint"))
    short,medium = [values(stages[-1], scores) for scores in q[:2]]
    info["duration"] = dict(one=changes(short), three=changes(medium),
                            full_minus_one=changes(series[-1]-short))
    if name not in ("mixed","frozen"):
        order = [3,2,1,0] if name=="reverse" else [0,1,2,3]
        diff = np.stack([series[-1,i]-series[j+1,i] for j,i in enumerate(order[:-1])])
        retention = changes(diff)
        info["retention"] = retention
        info["retention_strata"] = {k:changes(diff[:,s,:]) for k,s in
                                   (("synthetic",slice(4)),("ordinary",slice(4,None)))}
        s,v = retention["S"],retention["V"]
        info["hidden_forgetting"] = s[1]>=-.03 and s[2]<=.03 and v[0]<=-.05 and v[2]<0
        info["unstable"] = retention["probability"][0]<=-.05 or (v[0]<=-.05 and v[2]<0)
    return info


def report(root):
    paths = root/"arms"
    initial = read(paths/"frozen/stage0.json")
    sim = {k:outcomes(root,k) for k in ("champion","doctrine")}
    results = {}
    for name in ARMS:
        folder = paths/name
        if not (folder/"done.json").exists():
            continue
        stages = [initial]
        if name != "frozen":
            stages.extend(read(folder/f"stage{i}.json") for i in range(1,5))
        for rows in stages:
            signature = lambda row: [(r["inputs"],r["member"]) for r in row if r["style"]=="marked"]
            if signature(rows) != signature(initial):
                raise ValueError("Evaluation changed between stages")
        result = {k:endpoint(stages,name,q) for k,q in sim.items()}
        if name!="frozen":
            result["training"] = audit(folder)
        results[name] = result
    if "anchor" in results and results["uniform"]["training"]["repeats"] != results["anchor"]["training"]["repeats"]:
        raise ValueError("KL comparison changed replay slots")
    return results


def export_stages(result, path):
    """One row per policy, executor, training stage and evaluated campaign."""
    metrics = NAMES[:6]
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["arm","executor","stage","trained_on","evaluated_on",*metrics])
        for name, data in result.items():
            order = list(THEATER_ORDER)
            if name == "reverse":
                order.reverse()
            if name == "mixed":
                order = ["mixed"]*4
            for executor in ("champion","doctrine"):
                matrices = data[executor]["matrices"]
                for stage in range(len(matrices["S"])):
                    trained = order[stage-1] if stage else "initial"
                    for i, campaign in enumerate(THEATER_ORDER):
                        writer.writerow([name,executor,stage,trained,campaign,
                                         *(matrices[k][stage][i] for k in metrics)])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=OUT)
    parser.add_argument("--csv",type=Path,help="Export per-campaign checkpoint metrics")
    args = parser.parse_args()
    result = report(args.root)
    write(args.root/"panel_results.json",result)
    if args.csv:
        export_stages(result,args.csv)
    for name,r in result.items():
        d=r["champion"]
        print(name,*(round(d["final"][k][0],4) for k in NAMES[:5]),d.get("unstable"))
