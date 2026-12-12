"""Matched two-action trials. World construction and rollout scoring are CPU only."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from clausewitz.doctrine import THEATER_ORDER, Terrain
from clausewitz.hexgrid import COLS, ROWS
from clausewitz.llm.commander import HierarchicalStaffAgent, RuleBasedStaffBackend
from clausewitz.llm.evaluation import checkpoint_info
from clausewitz.llm.grpo_cl import score_group
from clausewitz.llm.visual_probe import make_pair

ROOT = Path("results/grounding")
CHECKPOINT = Path("results/checkpoints/champion_ppo_seed42.pt")
BANKS = {"dev": 81000, "train": 82000, "fresh": 83000, "test": 84000}
MARGIN = 0.125


@dataclass(frozen=True)
class Trial:
    theater: str
    side: int
    family: str
    variant: int
    seed: int

    @property
    def sectors(self):
        if self.family == "river":
            return "CENTER", ("WEST" if self.variant % 2 == 0 else "EAST")
        return "WEST", "EAST"

    def gaps(self, member):
        if self.family == "river":
            return (4, 5, 6, 7) if member == 0 else (2, 3, 8, 9)
        start = (self.variant % 2) if member == 0 else 8 + (self.variant % 2)
        return tuple(range(start, start + 3))

    def worlds(self):
        siblings = make_pair(self.theater, self.seed, self.side)
        worlds = [siblings["center"], siblings["split"]]
        if self.family == "river":
            return worlds
        for member, env in enumerate(worlds):
            terrain = env.terrain.reshape(ROWS, COLS)
            terrain[5:7, :] = Terrain.VOID
            terrain[5:7, self.gaps(member)] = Terrain.OPEN
            env.board_shape = "jena_auerstedt"  # Renderer chooses the cliff palette.
            env.layout = replace(env.layout, board_shape=env.board_shape,
                                 playable=env.terrain != Terrain.VOID, terrain=env.terrain.copy())
            env.setup_scenario([(u.owner, u.utype, u.pos) for u in env.units], current_player=self.side)
        return worlds


def trials(bank):
    return [Trial(theater, side, family, variant, BANKS[bank] + 8*i + 4*side + 2*f + variant)
            for i, theater in enumerate(THEATER_ORDER) for side in range(2)
            for f, family in enumerate(("river", "cliff")) for variant in range(2)]


def order(sector):
    fields = {"posture": "FLANK_ENVELOP", "sector": sector, "priority": "CAVALRY"}
    return f"<order>{json.dumps(fields)}</order>"


def score_matrix(outcomes):
    """World x choice, using terminal scores only."""
    return (np.mean(outcomes, axis=2) + 1) / 2


def reversal(matrix):
    diff = matrix[:, 0] - matrix[:, 1]
    return bool(diff.min() <= -MARGIN and diff.max() >= MARGIN)


def evaluate(trial, agent, repeats, offset):
    # Allocate disjoint ranges even after adding 97 per repetition.
    seed = 10000 * trial.seed + offset
    result = []
    for env in trial.worlds():
        samples, n = score_group(env, trial.side, [order(s) for s in trial.sectors],
                                 agent, seed, 0, repeats)
        if n != 2:
            raise ValueError("Expected two different valid choices")
        result.append([s["outcomes"] for s in samples])
    return result


def simulate(args):
    trial, bank, root, checkpoint, screen_n, eval_n = args
    torch.set_num_threads(1)
    meta = dict(trial=asdict(trial), bank=bank, **checkpoint_info(checkpoint),
                screen_n=screen_n, eval_n=eval_n, sectors=list(trial.sectors))
    path = root / bank / f"{trial.seed}.json"
    if path.exists():
        record = json.loads(path.read_text())
        if record["config"] != meta:
            raise ValueError(f"Use a new directory for a different experiment: {path}")
        return trial.seed, record["reversal"]
    agent = HierarchicalStaffAgent(RuleBasedStaffBackend(), checkpoint)
    screen = evaluate(trial, agent, screen_n, 0) if screen_n else None
    selected = reversal(score_matrix(screen)) if screen else None
    test = evaluate(trial, agent, eval_n, 5000)
    record = dict(config=meta, screen=screen, reversal=selected, outcomes=test)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(path)
    return trial.seed, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--banks", nargs="+", choices=BANKS, default=["dev"])
    parser.add_argument("--output", type=Path, default=ROOT / "scores")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for bank in args.banks:
            (args.output / bank).mkdir(exist_ok=True, parents=True)
            counts = (8, 16) if bank == "dev" else (0, 16)
            jobs = [(t, bank, args.output, args.checkpoint, *counts) for t in trials(bank)]
            for seed, selected in pool.map(simulate, jobs):
                print(bank, seed, "screen reversal", selected, flush=True)


if __name__ == "__main__":
    main()
