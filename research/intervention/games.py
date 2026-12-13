"""Fork a real game at the first friendly decision of turn four."""

import argparse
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
from clausewitz.llm.grounding import CHECKPOINT, order
from clausewitz.llm.prompting import OperationalOrder, parse_operational_order
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from clausewitz.opponents import TacticalBot
from research.decisions.games import CHAMPION

OUT = Path("results/intervention")
SITES = ("austerlitz", "waterloo", "berezina", "aspern_essling")
OPTIONS = ("defer", "keep", "change")
ORDERS = (None, parse_operational_order(order("CENTER")), OperationalOrder())
DRAW_COUNT = {"train": 8, "test": 16}
TURN = 4


@dataclass(frozen=True)
class Case:
    split: str
    campaign: str
    site: str
    side: int
    seed: int

    def streams(self):
        return [self.seed * 10000 + 97 * j for j in range(DRAW_COUNT[self.split])]


def cases(split):
    n = {"train": 4, "test": 2}[split]
    start = {"train": 110000, "test": 120000}[split]
    return [Case(split, campaign, site, side, start + 1000*c + 100*i + 10*side + j)
            for c, campaign in enumerate(THEATER_ORDER)
            for i, site in enumerate(SITES) for side in (0, 1) for j in range(n)]


def start(case, agent):
    """Keep a prefix from the first eligible seed, including skipped game identifiers."""
    skipped = []
    for offset in range(100):
        seed = case.seed + offset * 1_000_000
        world = WargameEnv(case.campaign, seed=seed, board_shape=case.site)
        player = agent.for_episode(seed + 100_000_000)
        bot = TacticalBot(aggression=1., noise=.10, seed=seed + 200_000_000)
        prefix = []
        while not world.done and (world.turn, world.current_player) != (TURN, case.side):
            a = player.act_with_order(world, ORDERS[1]) if world.current_player == case.side else bot.act(world)
            prefix.append(int(a))
            world.step(a)
        if not world.done:
            return world, dict(seed=seed, skipped=skipped, prefix=prefix)
        skipped.append(seed)
    raise ValueError("No eligible world")


def restore_world(case, record):
    seed = record["seed"]
    if (record["skipped"] != [case.seed + i * 1_000_000 for i in range(len(record["skipped"]))]
            or seed != case.seed + len(record["skipped"]) * 1_000_000):
        raise ValueError("Prefix seed changed")
    env = WargameEnv(case.campaign, seed=seed, board_shape=case.site)
    for a in record["prefix"]:
        if env.done or (env.turn, env.current_player) == (TURN, case.side) or not env.action_mask()[a]:
            raise ValueError("Unexpected prefix action")
        env.step(a)
    if env.done or (env.turn, env.current_player) != (TURN, case.side):
        raise ValueError("Wrong intervention point")
    return env


def branch(world, agent, option, seed):
    """Return first action, first friendly turn, terminal score and remaining decisions."""
    env = deepcopy(world)
    side = env.current_player
    env.rng = np.random.default_rng(seed)
    bot = TacticalBot(aggression=1., noise=.10, seed=seed + 7)
    player = agent.for_episode(seed + 11)
    action = ORDERS[option]
    if action is None:
        player.bias_strength = 0.
        action = ORDERS[1]
    turn = []
    while not env.done:
        if env.current_player == side:
            a = player.act_with_order(env, action)
            if env.turn == TURN:
                turn.append(int(a))
        else:
            a = bot.act(env)
        env.step(a)
    return dict(turn=turn, score=(1 + env.outcome(side)) / 2,
                length=env.n_decisions - world.n_decisions)


def metadata(case):
    return dict(case=asdict(case), turn=TURN, draws=case.streams(), executor=CHAMPION,
                options=list(OPTIONS), orders=[asdict(x) if x else None for x in ORDERS],
                bias=1.25, bot_noise=.10)


def collect(job):
    case, root, verify = job
    torch.set_num_threads(1)
    path = root / case.split / f"{case.seed}.json"
    cfg = metadata(case)
    if path.exists() and not verify:
        if read(path)["config"] != cfg:
            raise ValueError("Changed configuration")
        return case.seed
    agent = HierarchicalStaffAgent(RuleBasedStaffBackend(), CHECKPOINT, bias_strength=cfg["bias"])
    env, history = start(case, agent)
    scores = [[branch(env, agent, i, seed) for i in range(len(OPTIONS))] for seed in case.streams()]
    record = dict(config=cfg, history=history, results=scores)
    if verify:
        if record != read(path):
            raise ValueError(f"Failed to replay {case.seed}")
    else:
        write(path, record)
    return case.seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if checkpoint_info(CHECKPOINT)["sha256"] != CHAMPION:
        raise ValueError("Expected original Champion weights")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split in ("train", "test"):
            if not args.replay:
                (args.root / split).mkdir(parents=True, exist_ok=True)
            jobs = [(case, args.root, args.replay) for case in cases(split)]
            for i, seed in enumerate(pool.map(collect, jobs), 1):
                if i % 8 == 0:
                    print(split, i, seed, flush=True)


if __name__ == "__main__":
    main()
