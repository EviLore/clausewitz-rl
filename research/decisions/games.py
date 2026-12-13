"""Collect paired terminal rewards, separating training, screening and confirmation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.llm.commander import HierarchicalStaffAgent, RuleBasedStaffBackend
from clausewitz.llm.evaluation import checkpoint_info
from clausewitz.llm.grounding import CHECKPOINT, order
from clausewitz.llm.prompting import OperationalOrder, parse_operational_order
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from clausewitz.opponents import TacticalBot
from research.roadmap.panel import Rivers

OUT = Path("results/decisions")
ACTIONS = ("center", "flank", "unguided", "default")
SPLITS = ("train", "controlled", "ordinary")
CHAMPION = "ac3cff7214772529559f8379d6d7b733ae55f4fde47e70a6a8d863f222ca94bf"


def cases(split):
    base = 101000 + 1000 * SPLITS.index(split)
    count = 8 if split == "train" else 4
    return [Rivers(theater, (i // 2) % 2, "river", i % 2, base + j * count + i,
                   split == "ordinary")
            for j, theater in enumerate(THEATER_ORDER) for i in range(count)]


def streams(case, split):
    # Distinct streams even after applying the bot and executor offsets.
    base = 10000 * case.seed
    groups = {"train": 8} if split == "train" else {"screen": 8, "test": 16}
    return {key: [base + 4000 * j + 97 * i for i in range(n)]
            for j, (key, n) in enumerate(groups.items())}


def choices(case):
    return (*(parse_operational_order(order(s)) for s in case.sectors), None, OperationalOrder())


def play(env, side, agent, action, seed):
    sim = deepcopy(env)
    sim.rng = np.random.default_rng(seed)
    bot = TacticalBot(aggression=1., noise=.10, seed=seed+7)
    player = agent.for_episode(seed+11)
    if action is None:
        player.bias_strength = 0.
        action = OperationalOrder()
    while not sim.done:
        if sim.current_player == side:
            sim.step(player.act_with_order(sim, action))
        else:
            sim.step(bot.act(sim))
    return (1 + sim.outcome(side)) / 2


def config(case, split):
    return dict(case=asdict(case), split=split, seeds=streams(case, split),
                actions=list(ACTIONS), orders=[asdict(x) if x else None for x in choices(case)],
                executor=CHAMPION, noise=.10, bias=1.25)


def collect(job):
    case, split, root, replay = job
    torch.set_num_threads(1)
    path = root / split / f"{case.seed}.json"
    cfg = config(case, split)
    if path.exists() and not replay:
        if read(path)["config"] != cfg:
            raise ValueError(f"Configuration changed at {path}")
        return case.seed
    agent = HierarchicalStaffAgent(RuleBasedStaffBackend(), CHECKPOINT, bias_strength=cfg["bias"])
    worlds = case.worlds()
    if any(env.current_player != case.side for env in worlds):
        raise ValueError("Wrong opening seat")
    data = {"config": cfg}
    for key, seeds in cfg["seeds"].items():
        data[key] = [[[play(env, case.side, agent, a, s) for s in seeds]
                      for a in choices(case)] for env in worlds]
    if replay:
        if read(path) != data:
            raise ValueError(f"Replay failed at {path}")
    else:
        write(path, data)
    return case.seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if checkpoint_info(CHECKPOINT)["sha256"] != CHAMPION:
        raise ValueError("Expected the original Champion checkpoint")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split in SPLITS:
            if not args.replay:
                (args.root / split).mkdir(parents=True, exist_ok=True)
            jobs = [(case, split, args.root, args.replay) for case in cases(split)]
            for seed in pool.map(collect, jobs):
                print(split, seed, flush=True)


if __name__ == "__main__":
    main()
