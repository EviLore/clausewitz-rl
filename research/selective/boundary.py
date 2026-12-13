"""Validate the discovered ring-position effect on fresh same-answer placements."""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import ImageDraw

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.llm.choice_probe import decision
from clausewitz.llm.commander import HierarchicalStaffAgent, RuleBasedStaffBackend
from clausewitz.llm.evaluation import checkpoint_info
from clausewitz.llm.grounding import CHECKPOINT
from clausewitz.llm.route_report import probability_correct, read
from clausewitz.llm.route_study import write
from research.decisions.games import CHAMPION
from research.intervention.games import SITES, Case, restore_world, start
from research.intervention.skills import PROJECTOR, evaluate, ring_prompt, signature
from research.intervention.vision import SIZE, render
from research.roadmap.analysis import ci
from research.selective.analysis import check
from research.selective.learn import model
from research.selective.panel import OUT

STYLES = ("plain", "vertical", "horizontal")
COLUMNS = (6, 7, 8)


def candidate(i, attempt):
    c, site = divmod(i, 4)
    return Case("test", THEATER_ORDER[c], SITES[site], (c+site)%2,
                190000 + 1000*i + attempt)


def markers(env):
    friends = env.alive_units(env.current_player)
    return [min((u.uid for u in friends if u.pos % 12 == col-1), default=None)
            for col in COLUMNS]


def collect():
    if checkpoint_info(CHECKPOINT)["sha256"] != CHAMPION:
        raise ValueError("Wrong Champion")
    torch.set_num_threads(1)
    agent = HierarchicalStaffAgent(RuleBasedStaffBackend(), CHECKPOINT)
    worlds = []
    for i in range(16):
        logs = []
        for j in range(1000):
            t = candidate(i, j)
            env, prefix = start(t, agent)
            logs.append(dict(case=asdict(t), history=prefix))
            if None not in markers(env):
                break
        else:
            raise ValueError("Missing eligible world")
        worlds.append(logs)
        print(i, len(logs), flush=True)
    return dict(executor=CHAMPION, worlds=worlds)


def guided(env, uid, style):
    board = render(env, uid)
    mid = SIZE // 2
    if style == "vertical":
        ImageDraw.Draw(board).rectangle((mid-1, 0, mid, SIZE-1), fill="white")
    elif style == "horizontal":
        ImageDraw.Draw(board).rectangle((0, mid-1, SIZE-1, mid), fill="white")
    elif style != "plain":
        raise ValueError(style)
    return board


def panel(folder):
    bank = read(folder / "worlds.json")
    if bank["executor"] != CHAMPION or len(bank["worlds"]) != 16:
        raise ValueError("Invalid follow-up")
    examples = {s: {} for s in STYLES}
    prompts = [ring_prompt(v) for v in (False, True)]
    for i, logs in enumerate(bank["worlds"]):
        if not 1 <= len(logs) <= 1000:
            raise ValueError("Invalid attempt count")
        for j, entry in enumerate(logs):
            t = candidate(i, j)
            if entry["case"] != asdict(t):
                raise ValueError("Changed campaign or seat")
            env = restore_world(t, entry["history"])
            ids = markers(env)
            if (None not in ids) != (j+1 == len(logs)):
                raise ValueError("World eligibility changed")
        for s in STYLES:
            examples[s][t.seed] = [(guided(env, uid, s), prompts) for uid in ids]
    return examples


def contrast(values):
    return ci(values.reshape(4, 4))


def summarize(correct, probability):
    result = {}
    for s in STYLES:
        result[s] = dict(accuracy=correct[s].mean(axis=0).tolist(),
                         probability=probability[s].mean(axis=0).tolist())
    x = correct["plain"]
    result["eight_minus_seven"] = contrast(x[:, 2] - x[:, 1])
    for s in ("plain", "horizontal"):
        d = correct["vertical"] - correct[s]
        result["vertical_vs_"+s] = [contrast(v) for v in d.T]
    return result


def report(folder, examples):
    correct, probability = {}, {}
    for s, cases in examples.items():
        record = read(folder / (s+".json"))
        rows = record["rows"]
        if record["checkpoint"] != PROJECTOR or len(rows) != 48:
            raise ValueError("Wrong evaluation")
        acc, prob = [], []
        for i, r in enumerate(rows):
            pos = i % 3
            label = int(pos > 0)
            key = list(cases)[i//3]
            if ((r["seed"], r["member"]) != (key, pos)
                    or r["inputs"] != signature(cases[key][pos])
                    or not np.isfinite(r["margins"]).all() or decision(r["margins"]) != r["choice"]):
                raise ValueError("Unmatched answer")
            acc.append(float(r["choice"] == label))
            prob.append(probability_correct(dict(r, member=label)))
        correct[s] = np.array(acc).reshape(16, 3)
        probability[s] = np.array(prob).reshape(16, 3)
    return summarize(correct, probability)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--action", choices=["collect", "replay", "infer", "verify"], required=True)
    args = parser.parse_args()
    folder = args.root / "boundary"
    folder.mkdir(exist_ok=True)
    file = folder / "worlds.json"
    if args.action in ("collect", "replay"):
        bank = collect()
        if file.exists() or args.action == "replay":
            if read(file) != bank:
                raise ValueError("Game prefix mismatch")
        else:
            write(file, bank)
    else:
        examples = panel(folder)
        if args.action == "infer":
            policy, _ = model("projector")
            for style, cases in examples.items():
                path = folder / (style+".json")
                if not path.exists():
                    rows = evaluate(policy, list(cases), cases)
                    write(path, dict(rows=rows, checkpoint=PROJECTOR))
                print(style, flush=True)
        result = report(folder, examples)
        if args.action == "verify":
            check(result, read(folder / "summary.json"))
        else:
            write(folder / "summary.json", result)
        print(result)
