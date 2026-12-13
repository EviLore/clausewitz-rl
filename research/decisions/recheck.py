"""Stress test the two replicated controlled contrasts with 64 further paired draws."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from clausewitz.llm.commander import HierarchicalStaffAgent, RuleBasedStaffBackend
from clausewitz.llm.evaluation import checkpoint_info
from clausewitz.llm.grounding import CHECKPOINT
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.decisions.analysis import MARGIN, reversals, rewards
from research.decisions.games import CHAMPION, OUT, cases, choices, play

SELECTED = {102001: [3, 1], 102010: [1, 0]}


def seeds_for(seed):
    return [2_000_000_000 + (seed - 102000) * 10000 + 97 * i for i in range(64)]


def simulate(case):
    torch.set_num_threads(1)
    agent = HierarchicalStaffAgent(RuleBasedStaffBackend(), CHECKPOINT)
    actions = choices(case)
    ids = SELECTED[case.seed]
    seeds = seeds_for(case.seed)
    data = [[[play(env, case.side, agent, actions[a], s) for s in seeds] for a in ids]
            for env in case.worlds()]
    return dict(seed=case.seed, actions=ids, draws=seeds, scores=data)


def summary(row):
    seed = row["seed"]
    values = np.array(row["scores"])
    if (row["draws"] != seeds_for(seed) or row["actions"] != SELECTED[seed]
            or values.shape != (2, 2, 64) or not np.isin(values, [0, .5, 1]).all()):
        raise ValueError("Unexpected independent check")
    diff = np.array([values[0, 0] - values[0, 1], values[1, 1] - values[1, 0]])
    indices = np.random.default_rng(2026).integers(64, size=(20000, 64))
    lo, hi = np.percentile(diff[:, indices].mean(axis=-1), [2.5, 97.5], axis=1)
    return dict(gaps=np.column_stack([diff.mean(axis=1), lo, hi]).tolist(),
                repeated=bool(diff.mean(axis=1).min() >= MARGIN))


def run(root, verify=False):
    pairs = cases("controlled")
    screen = rewards(root, "controlled", "screen")
    test = rewards(root, "controlled", "test")
    selected = {case.seed: row["actions"] for case, row in
                zip(pairs, reversals(screen, test, 4)["cases"], strict=True)
                if row and row["repeated"]}
    if selected != SELECTED:
        raise ValueError("Recheck must cover exactly the replicated controlled comparisons")
    path = root / "recheck.json"
    if verify:
        results = read(path)["results"]
    else:
        if checkpoint_info(CHECKPOINT)["sha256"] != CHAMPION:
            raise ValueError("Wrong executor")
        with ProcessPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(simulate, [t for t in pairs if t.seed in selected]))
    if [r["seed"] for r in results] != list(selected):
        raise ValueError("Wrong cases")
    record = dict(results=results, stats=[summary(row) for row in results])
    if verify or path.exists():
        if read(path) != record:
            raise ValueError("Independent confirmation differs")
    else:
        write(path, record)
    return record["stats"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(run(args.root, args.verify))
