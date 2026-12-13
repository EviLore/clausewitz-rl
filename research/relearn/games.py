"""Use untouched turn-four activations. Fork orders before seeing any model decisions."""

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
from clausewitz.llm.prompting import parse_operational_order
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from clausewitz.opponents import TacticalBot
from research.decisions.games import CHAMPION
from research.intervention.games import SITES, TURN, Case, restore_world, start

OUT = Path("results/relearn")
DRAWS = 16
ORDERS = [parse_operational_order(order(s)) for s in ("WEST", "EAST", "CENTER")]


def case(index, attempt, replica=False):
    campaign, k = divmod(index, 32)
    return Case("test", THEATER_ORDER[campaign], SITES[k//8], (k//4) % 2,
                (620000 if replica else 320000) + 1000*index + attempt)


def column(env):
    return 1 + env.active_unit().pos % 12


def play(env, agent, option, seed):
    sim = deepcopy(env)
    side = sim.current_player
    sim.rng = np.random.default_rng(seed)
    bot = TacticalBot(aggression=1., noise=.10, seed=seed+7)
    player = agent.for_episode(seed+11)
    if option == 2:
        player.bias_strength = 0.
    moves = []
    while not sim.done:
        if sim.current_player == side:
            a = player.act_with_order(sim, ORDERS[option])
            if sim.turn == TURN:
                moves.append(int(a))
        else:
            a = bot.act(sim)
        sim.step(a)
    return dict(moves=moves, score=(1+sim.outcome(side))/2)


def config(i, replica=False):
    return dict(index=i, target=5+i%4, champion=CHAMPION, turn=TURN, bias=1.25,
                sectors=["WEST", "EAST", "unguided"], noise=.10,
                streams=[(8_000_000_000 if replica else 7_000_000_000) + 10000*i + 97*k for k in range(DRAWS)])


def simulate(task):
    i, root, verify, replica = task
    path = root / "games" / f"{i:03d}.json"
    if path.exists() and not verify:
        if read(path)["config"] != config(i, replica):
            raise ValueError("Different game protocol")
        return i
    torch.set_num_threads(1)
    agent = HierarchicalStaffAgent(RuleBasedStaffBackend(), CHECKPOINT, bias_strength=1.25)
    cfg = config(i, replica)
    attempts = []
    for j in range(1000):
        t = case(i, j, replica)
        env, history = start(t, agent)
        attempts.append(dict(case=asdict(t), history=history))
        if column(env) == cfg["target"]:
            break
    else:
        raise ValueError("No eligible game")
    runs = [[play(env, agent, option, seed) for option in range(3)] for seed in cfg["streams"]]
    data = dict(config=cfg, attempts=attempts, runs=runs)
    if verify:
        if read(path) != data:
            raise ValueError(f"Game {i} failed to replay")
    else:
        write(path, data)
    return i


def restore(root, i, replica=False):
    data = read(root / "games" / f"{i:03d}.json")
    attempts = data["attempts"]
    if data["config"] != config(i, replica) or not 1 <= len(attempts) <= 1000:
        raise ValueError("Wrong game configuration")
    for j, log in enumerate(attempts):
        t = case(i, j, replica)
        if asdict(t) != log["case"]:
            raise ValueError("Wrong game")
        env = restore_world(t, log["history"])
        if (column(env) == 5+i%4) != (j == len(attempts)-1):
            raise ValueError("Changed eligibility")
    if len(data["runs"]) != DRAWS or any(len(row) != 3 for row in data["runs"]):
        raise ValueError("Missing outcome")
    legal = env.action_mask()
    for row in data["runs"]:
        for result in row:
            if (result["score"] not in (0., .5, 1.) or not result["moves"]
                    or not 0 <= result["moves"][0] < len(legal) or not legal[result["moves"][0]]):
                raise ValueError("Invalid branch")
    return env, data["runs"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--replica", action="store_true")
    args = parser.parse_args()
    if args.replica:
        args.root = args.root / "replica"
    if checkpoint_info(CHECKPOINT)["sha256"] != CHAMPION:
        raise ValueError("Wrong executor")
    (args.root / "games").mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for i in workers.map(simulate, [(i, args.root, args.replay, args.replica) for i in range(128)]):
            if i % 8 == 7:
                print(i+1, flush=True)
