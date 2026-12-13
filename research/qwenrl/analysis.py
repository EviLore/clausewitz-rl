"""CPU verification and paired map intervals for the end-to-end Qwen experiment."""

import argparse
from pathlib import Path

import numpy as np

from clausewitz.llm.choice_probe import decision
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.analysis import check
from research.intervention.skills import signature
from research.midgame.analysis import per_map, swap_gain
from research.midgame.games import SITES, file, restore, validate
from research.midgame.learn import THRESHOLD
from research.qwenrl.board import OUT, PREVIOUS, item, rewards
from research.qwenrl.games import PER, panel
from research.qwenrl.learn import verify
from research.qwenrl.score import expected, filename, required
from research.selector.analysis import REPEATS, interval, resamples
from research.selector.features import HEAD

CONTROL = "25620ba71fb3158f97fb4a8870213369baf62fbe9a2dd976a1cceaa628e2d80b"


def stages(idx):
    return (0, 4) if idx//len(SITES) == 3 else (0, idx//len(SITES)+1, 4)


def read_cells(root, lock):
    predictions = [dict() for _ in range(5)]
    for idx in range(4*len(SITES)):
        for stage in stages(idx):
            payload = read(filename(root, stage, idx))
            cfg = expected(lock, stage, idx)
            if stage == 0:
                cfg.update(head=CONTROL, detector=HEAD)
            if payload["config"] != cfg:
                raise ValueError("Checkpoint or comparator mismatch")
            for rec in payload["records"]:
                j = rec["index"]
                if j//(PER*2) != idx or j in predictions[stage]:
                    raise ValueError("Prediction out of place")
                if (len(rec["margins"]) != 2 or not np.isfinite(rec["margins"]).all()
                        or rec["choice"] != decision(rec["margins"])):
                    raise ValueError("Invalid Qwen decision")
                if not stage and (not np.isfinite(rec["head"])
                                  or rec["head_choice"] != int(rec["head"] > THRESHOLD)):
                    raise ValueError("Invalid frozen head decision")
                predictions[stage][j] = rec
    return predictions


def positions(root, previous, predictions):
    old = set(read(previous / "train.json")["images"])
    for i, t in enumerate(panel()):
        record = read(file(root, t))
        validate(t, record)
        for s, row in enumerate(record["rows"]):
            env = restore(t, row)
            j = i*2+s
            board = None if env.done else item(env)
            sig = None if env.done else signature(board)
            if not env.done and row["image"] in old:
                raise ValueError("Repeated training image")
            for stage, records in enumerate(predictions):
                if (j in records) != required(stage, i//(len(SITES)*PER), row):
                    raise ValueError("Missing or unexpected decision")
                if j in records and records[j]["inputs"] != sig:
                    raise ValueError("Mismatch between decision and game")
            yield j, t, row, board


def score_at(pair, record, key="choice"):
    if record is None:
        if pair[0] != pair[1]:
            raise ValueError("Missing a score-relevant choice")
        return pair[0]
    return pair[record[key]]


def estimates(values, q, eligible, selected, count):
    array = np.stack([per_map(v) for v in values.values()], axis=1)

    def sample(w):
        gain = swap_gain(w, eligible, selected, q[:, 1]-q[:, 0], PER)
        return np.column_stack([w @ array / len(array), gain])

    point = sample(np.ones((1, len(array))))[0]
    draws = np.concatenate([sample(w) for w in resamples(count, n=PER)])
    tables = dict(zip([*values, "gain_vs_swap"], draws.T, strict=True))
    means = dict(zip(tables, point, strict=True))
    means["swap"] = means["final"]-means["gain_vs_swap"]
    tables["swap"] = tables["final"]-tables["gain_vs_swap"]
    for k in ("center", "greedy", "initial", "head"):
        means["gain_vs_"+k] = means["final"]-means[k]
        tables["gain_vs_"+k] = tables["final"]-tables[k]
    return {k: interval(v, tables[k]) for k, v in means.items()}


def report(root, previous, count=REPEATS):
    lock = verify(root, previous, weights=False)
    predictions = read_cells(root, lock)
    rows = list(positions(root, previous, predictions))
    n = len(rows)
    q = np.empty((n, 2))
    legal = np.zeros(n, dtype=bool)
    actions = np.zeros(n, dtype=int)
    values = {k: np.empty(n) for k in ("final", "initial", "head", "acquisition")}
    endings = []
    for j, _, row, _ in rows:
        if "early" in row:
            q[j] = row["early"]["score"]
            endings.append(row["early"]["score"])
        else:
            legal[j] = True
            actions[j] = predictions[4][j]["choice"]
            q[j] = rewards(row)
            endings.extend(pair[actions[j]]["score"] for pair in row["pairs"])
        stage = j//(n//4)+1
        values["final"][j] = score_at(q[j], predictions[4].get(j))
        values["initial"][j] = score_at(q[j], predictions[0].get(j))
        values["head"][j] = score_at(q[j], predictions[0].get(j), "head_choice")
        values["acquisition"][j] = score_at(q[j], predictions[stage].get(j))
    values.update(center=q[:, 0], greedy=q[:, 1])
    campaign = {k: v.reshape(4, -1).mean(axis=1).tolist() for k,v in values.items()}
    old = np.arange(n) < 3*n//4
    difference = values["final"]-values.pop("acquisition")
    values["retention"] = difference*old*(4/3)
    for j in range(3):
        values[f"retention_{j+1}"] = difference*(np.arange(n)//(n//4) == j)*4
    stats = estimates(values, q, legal, actions, count)
    changed = values["final"]-values["initial"]
    final = predictions[4]
    relevant = list(predictions[0])
    details = dict(eligible=int(legal.sum()), early=int((~legal).sum()),
                   counts=[len(v) for v in predictions], switches=int(actions.sum()),
                   by_campaign=actions.reshape(4, -1).sum(axis=1).tolist(),
                   eligible_by_campaign=legal.reshape(4, -1).sum(axis=1).tolist(),
                   initial_switches=sum(predictions[0][j]["choice"] for j in relevant),
                   changed=sum(final[j]["choice"] != predictions[0][j]["choice"] for j in relevant),
                   better=int((changed > 0).sum()), worse=int((changed < 0).sum()),
                   by_seat=values["final"].reshape(-1, 2).mean(axis=0).tolist(),
                   raw_endings=[endings.count(v) for v in (1., .5, 0.)])
    return dict(summary=stats, campaigns=campaign, details=details, repeats=count)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--previous", type=Path, default=PREVIOUS)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    result = report(args.root, args.previous)
    dest = args.root / "summary.json"
    if args.verify:
        check(result, read(dest))
    else:
        write(dest, result)
    print(result)
