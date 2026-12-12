"""Hold out new crossing widths and play both seats on identical starting boards."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from clausewitz.doctrine import THEATER_ORDER, Terrain
from clausewitz.llm.commander import HierarchicalStaffAgent, RuleBasedStaffBackend
from clausewitz.llm.evaluation import checkpoint_info
from clausewitz.llm.grounding import ROOT, CHECKPOINT, Trial, order
from clausewitz.llm.prompting import parse_operational_order
from clausewitz.llm.visual_probe import make_pair
from clausewitz.opponents import TacticalBot


@dataclass(frozen=True)
class NovelTrial(Trial):
    """Same seed for the two seats. Unique prompt labels and per-game case IDs."""

    @property
    def world_seed(self):
        return self.seed - self.side

    def gaps(self, member):
        if self.family == "river":
            if self.variant == 0:
                return (5, 6) if member == 0 else (2, 9)
            return (4, 5, 6) if member == 0 else (1, 2, 10)
        cols = (1, 2) if self.variant == 0 else (0, 1, 2, 3)
        return cols if not member else tuple(11 - c for c in cols[::-1])

    def worlds(self):
        pair = make_pair(self.theater, self.world_seed, 0)
        worlds = [pair["center"], pair["split"]]
        for i, env in enumerate(worlds):
            terrain = env.terrain.reshape(12, 12)
            terrain[5:7] = Terrain.VOID
            terrain[5:7, self.gaps(i)] = Terrain.OPEN
            if self.family == "cliff":
                env.board_shape = "jena_auerstedt"
            env.layout = replace(env.layout, board_shape=env.board_shape,
                                 playable=env.terrain != Terrain.VOID, terrain=env.terrain.copy())
            env.setup_scenario([(u.owner, u.utype, u.pos) for u in env.units], current_player=0)
        return worlds


def novel_trials():
    return [NovelTrial(theater, side, family, variant, 85000+8*i+4*f+2*variant+side)
            for i, theater in enumerate(THEATER_ORDER)
            for f, family in enumerate(("river", "cliff"))
            for variant in range(2) for side in range(2)]


def play(world, side, agent, sector, seed, one_turn=False):
    """Pregame sector commitment for the full match or the first turn only."""
    from copy import deepcopy
    env = deepcopy(world)
    env.rng = np.random.default_rng(seed)
    bot = TacticalBot(aggression=1.0, noise=0.10, seed=seed+7)
    player = agent.for_episode(seed+11)
    if sector is None:
        player.bias_strength = 0.
    choice = parse_operational_order(order(sector or "CENTER"))
    while not env.done:
        if one_turn and env.turn > 1:
            player.bias_strength = 0.
        env.step(player.act_with_order(env, choice) if env.current_player == side else bot.act(env))
    return (env.outcome(side)+1)/2


def game_job(job):
    t, checkpoint, folder, repeats, one_turn = job
    torch.set_num_threads(1)
    meta = {**checkpoint_info(checkpoint), "trial": vars(t), "world_seed": t.world_seed,
            "sectors": list(t.sectors), "repeats": repeats}
    if one_turn:
        meta["one_turn"] = True
    path = folder/f"{t.seed}.json"
    if path.exists():
        if json.loads(path.read_text())["config"] != meta:
            raise ValueError("Existing game settings differ")
        return t.seed
    agent = HierarchicalStaffAgent(RuleBasedStaffBackend(), checkpoint)
    outcomes = []
    for world in t.worlds():
        outcomes.append([[play(world, t.side, agent, sector, t.world_seed*10000+97*r, one_turn)
                          for r in range(repeats)] for sector in (*t.sectors, None)])
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(dict(config=meta, scores=outcomes), indent=2)+"\n")
    tmp.replace(path)
    return t.seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--one-turn", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if args.output is None:
        args.output = ROOT / ("one_turn" if args.one_turn else "games")
    args.output.mkdir(exist_ok=True, parents=True)
    jobs = [(t,args.checkpoint,args.output,args.repeats,args.one_turn) for t in novel_trials()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for seed in pool.map(game_job, jobs):
            print("Completed game bank",seed,flush=True)


if __name__ == "__main__":
    main()
