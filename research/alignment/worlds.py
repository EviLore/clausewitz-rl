"""Confirmation positions drawn independently of the previous alignment diagnostics."""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.llm.commander import HierarchicalStaffAgent, RuleBasedStaffBackend
from clausewitz.llm.evaluation import checkpoint_info
from clausewitz.llm.grounding import CHECKPOINT
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.alignment.probe import OUT
from research.decisions.games import CHAMPION
from research.intervention.games import SITES, Case, restore_world, start
from research.intervention.vision import render

COLUMNS = (5, 6, 7, 8)


def candidate(slot, attempt, first=220000):
    c, i = divmod(slot, 8)
    return Case("test", THEATER_ORDER[c], SITES[i//2], i%2, first + 1000*slot + attempt)


def markers(env):
    units = env.alive_units(env.current_player)
    return [min((u.uid for u in units if 1 + u.pos % 12 == col), default=None)
            for col in COLUMNS]


def collect(first=220000):
    if checkpoint_info(CHECKPOINT)["sha256"] != CHAMPION:
        raise ValueError("Unexpected executor")
    agent = HierarchicalStaffAgent(RuleBasedStaffBackend(), CHECKPOINT)
    torch.set_num_threads(1)
    worlds = []
    for i in range(32):
        attempts = []
        for j in range(1000):
            t = candidate(i, j, first)
            env, history = start(t, agent)
            attempts.append(dict(case=asdict(t), history=history))
            if None not in markers(env):
                break
        else:
            raise ValueError("No eligible board")
        worlds.append(attempts)
        print("Slot", i, "attempts", len(attempts), flush=True)
    return dict(executor=CHAMPION, worlds=worlds)


def natural(root, first=220000):
    bank = read(root / "worlds.json")
    if bank["executor"] != CHAMPION or len(bank["worlds"]) != 32:
        raise ValueError("Wrong confirmation panel")
    items = []
    for i, attempts in enumerate(bank["worlds"]):
        if not 1 <= len(attempts) <= 1000:
            raise ValueError("Missing or overlapping attempts")
        for j, entry in enumerate(attempts):
            t = candidate(i, j, first)
            if entry["case"] != asdict(t):
                raise ValueError("Case mismatch")
            env = restore_world(t, entry["history"])
            ids = markers(env)
            if (None not in ids) != (j == len(attempts)-1):
                raise ValueError("Eligibility changed")
        items.extend(([t.seed, col], render(env, uid))
                     for col, uid in zip(COLUMNS, ids, strict=True))
    return items


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    args.root.mkdir(exist_ok=True, parents=True)
    file = args.root / "worlds.json"
    data = collect()
    if args.replay or file.exists():
        if read(file) != data:
            raise ValueError("Replay mismatch")
    else:
        write(file, data)
