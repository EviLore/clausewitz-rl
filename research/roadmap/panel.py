"""New development-independent structured and ordinary river observations."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.game import WargameEnv
from clausewitz.llm.commander import HierarchicalStaffAgent, RuleBasedStaffBackend
from clausewitz.llm.evaluation import checkpoint_info
from clausewitz.llm.grounding import CHECKPOINT, Trial, order
from clausewitz.llm.prompting import parse_operational_order
from clausewitz.llm.route_study import write
from clausewitz.opponents import TacticalBot
from research.roadmap.matches import OUT, RIVERS

OTHER = Path("results/checkpoints/doctrine_conditioned_ppo_seed42.pt")
HORIZONS = (1, 3, 0)


@dataclass(frozen=True)
class Rivers(Trial):
    ordinary: bool = False

    def worlds(self):
        if not self.ordinary:
            return super().worlds()
        worlds = []
        for i, site in enumerate(RIVERS):
            env = WargameEnv(self.theater, seed=10*self.seed+i, board_shape=site)
            env.setup_scenario([(u.owner,u.utype,u.pos) for u in env.units], current_player=self.side)
            worlds.append(env)
        return worlds


def panel():
    return [Rivers(c, i//2, "river", i%2, 92000 + 8*j + 4*o + i, bool(o))
            for j,c in enumerate(THEATER_ORDER) for o in range(2) for i in range(4)]


def training(ordinary=False, fresh=False):
    offset = 94000 if fresh else 93000
    return [Rivers(c, i//4, "river", i%2, offset + 8*j + i, ordinary)
            for j,c in enumerate(THEATER_ORDER) for i in range(8)]


def simulate(env, side, agent, sector, horizon, seed):
    sim = deepcopy(env)
    sim.rng = np.random.default_rng(seed)
    opp = TacticalBot(aggression=1., noise=.10, seed=seed+7)
    player = agent.for_episode(seed+11)
    action = parse_operational_order(order(sector or "CENTER"))
    if sector is None:
        player.bias_strength = 0.
    while not sim.done:
        if horizon and sim.turn > horizon:
            player.bias_strength = 0.
        if sim.current_player == side:
            sim.step(player.act_with_order(sim, action))
        else:
            sim.step(opp.act(sim))
    return (1+sim.outcome(side))/2


def job(args):
    trial, root, name, checkpoint, n = args
    torch.set_num_threads(1)
    meta = {**checkpoint_info(checkpoint), "case":asdict(trial), "n":n,
            "horizons":list(HORIZONS), "sectors":list(trial.sectors)}
    file = root/name/f"{trial.seed}.json"
    if file.exists():
        if json.loads(file.read_text())["config"] != meta:
            raise ValueError("Panel configuration changed")
        return trial.seed
    agent = HierarchicalStaffAgent(RuleBasedStaffBackend(), checkpoint)
    seeds = [10000*trial.seed+97*r for r in range(n)]
    results = []
    for env in trial.worlds():
        if env.current_player != trial.side:
            raise ValueError("Wrong starting side")
        scores = {str(h): [[simulate(env,trial.side,agent,s,h,seed) for seed in seeds]
                           for s in trial.sectors] for h in HORIZONS}
        scores["neutral"] = [simulate(env,trial.side,agent,None,0,seed) for seed in seeds]
        results.append(scores)
    write(file, dict(config=meta, seeds=seeds, outcomes=results))
    return trial.seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT/"panel")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for key, ckpt in (("champion",CHECKPOINT), ("doctrine",OTHER)):
            (args.output/key).mkdir(exist_ok=True, parents=True)
            jobs = [(trial,args.output,key,ckpt,args.repeats) for trial in panel()]
            for seed in pool.map(job,jobs):
                print(key,seed,flush=True)


if __name__ == "__main__":
    main()
