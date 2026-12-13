"""Disjoint training streams, original rehearsal candidates and paired test prompts."""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.llm.commander import HierarchicalStaffAgent, RuleBasedStaffBackend
from clausewitz.llm.evaluation import checkpoint_info
from clausewitz.llm.grounding import CHECKPOINT
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from clausewitz.llm.routes import route_image, route_prompt
from research.decisions.games import CHAMPION
from research.intervention.games import SITES, Case, restore_world, start
from research.intervention.skills import ring_pair, ring_prompt, signature
from research.roadmap.panel import Rivers, training

OUT = Path("results/selective")
SEEDS = (71, 72, 73)
MODES = ("projector", "joint")
METHODS = ("none", "random", "uncertainty", "balanced", "interference")
POOL = [t for i, t in enumerate(training()) if i % 8 in (0, 1, 4, 5)]
MEMORY = [t.seed for t in POOL]


def case(c, j, attempt):
    """Use the same campaign/site/side slots when a marker cannot be placed."""
    return Case("train" if j < 6 else "test", THEATER_ORDER[c],
                SITES[(j//2 + c) % 4], j % 2, 140000 + 10000*c + 100*j + attempt)


def collect():
    if checkpoint_info(CHECKPOINT)["sha256"] != CHAMPION:
        raise ValueError("Wrong Champion")
    torch.set_num_threads(1)
    agent = HierarchicalStaffAgent(RuleBasedStaffBackend(), CHECKPOINT)
    slots = []
    for c in range(4):
        for j in range(10):
            attempts = []
            for k in range(100):
                t = case(c, j, k)
                env, history = start(t, agent)
                attempts.append(dict(case=asdict(t), history=history))
                if ring_pair(env):
                    break
            else:
                raise ValueError("Failed to find an eligible board")
            slots.append(attempts)
        print("Collected", len(slots), flush=True)
    return dict(executor=CHAMPION, slots=slots)


def route_items(t):
    return [(route_image(env, t.side, "marked"),
             [route_prompt(t, rev, "marked", m) for rev in (False, True)])
            for m, env in enumerate(t.worlds())]


def curriculum(train, seed):
    rng = np.random.default_rng(seed)
    stream = SEEDS.index(seed)
    blocks = [train[6*c+2*stream:6*c+2*stream+2] for c in range(4)]
    return [s for c in rng.permutation(4) for s in blocks[c]]


def dataset(root, held=False):
    bank = read(root / "worlds.json")
    if bank["executor"] != CHAMPION or len(bank["slots"]) != 40:
        raise ValueError("Wrong ring panel")
    items, rings = {}, []
    for i, attempts in enumerate(bank["slots"]):
        c, j = divmod(i, 10)
        if (j >= 6) != held:
            continue
        if not 1 <= len(attempts) <= 100:
            raise ValueError("Missing attempts")
        for k, record in enumerate(attempts):
            t = case(c, j, k)
            if record["case"] != asdict(t):
                raise ValueError("Unexpected world")
            pair = ring_pair(restore_world(t, record["history"]))
            if bool(pair) != (k == len(attempts)-1):
                raise ValueError("Eligibility changed")
        rings.append(t.seed)
        items[t.seed] = [(im, [ring_prompt(rev) for rev in (False, True)]) for im in pair]
    if not held:
        items.update({t.seed: route_items(t) for t in POOL})
        return dict(memory=MEMORY, new=rings), items
    routes = []
    for i in range(8):
        for side in (0, 1):
            for flank in (0, 1):
                t = Rivers(THEATER_ORDER[i//2], side, "river", flank, 181000+i, bool(i%2))
                key = 4*t.seed + side*2 + flank
                routes.append(key)
                items[key] = route_items(t)
                if flank:
                    for (a, p), (b, q) in zip(items[key-1], items[key], strict=True):
                        if a.tobytes() != b.tobytes() or p == q:
                            raise ValueError("Unmatched prompt test")
    return dict(route=routes, ring=rings), items


def identities(items):
    return [signature(sample) for pair in items.values() for sample in pair]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    args.root.mkdir(exist_ok=True, parents=True)
    path = args.root / "worlds.json"
    if args.replay or path.exists():
        if collect() != read(path):
            raise ValueError("Prefix replay failed")
    else:
        write(path, collect())
