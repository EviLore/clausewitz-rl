"""Side-swapped full games against tournament Champion with all options evaluated."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path

import numpy as np
import torch

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.game import WargameEnv
from clausewitz.llm.commander import compute_order_action_bias
from clausewitz.llm.evaluation import checkpoint_info
from clausewitz.llm.grounding import CHECKPOINT
from clausewitz.llm.prompting import OperationalOrder
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from clausewitz.maps import BOARD_SHAPE_ORDER
from clausewitz.obs import encode_observation, from_canonical_action, to_canonical_action
from clausewitz.opponents import TacticalBot
from clausewitz.replay import PolicyAgent
from research.decisions.games import CHAMPION
from research.intervention.vision import render

OUT = Path("results/selector")
OPTIONS = ("defer", "greedy", "center", "advice", "tactical")
SIZES = {"train": 12, "test": 16, "replica": 24}
SITES = BOARD_SHAPE_ORDER


def cases(split):
    first = {"train": 30000000, "test": 40000000, "replica": 60000000}[split]
    return [dict(split=split, campaign=c, site=site, index=i,
                 seed=first + 100000*a + 1000*b + i)
            for a, c in enumerate(THEATER_ORDER)
            for b, site in enumerate(SITES) for i in range(SIZES[split])]


def world(t):
    return WargameEnv(t["campaign"], seed=t["seed"], board_shape=t["site"])


def fingerprint(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def player(base, seed):
    agent = copy(base)
    agent.generator = torch.Generator().manual_seed(seed)
    return agent


class Executor:
    """Commit to a delegation mode for one game, with all networks frozen."""

    def __init__(self, agent, option, seed):
        if option not in OPTIONS:
            raise ValueError("Unknown delegation")
        self.option = option
        self.agent = agent
        self.agent.deterministic = option == "greedy"
        self.advisor = TacticalBot(aggression=1., noise=.10, seed=seed)

    @torch.no_grad()
    def act(self, env):
        if self.option in ("defer", "greedy"):
            return self.agent.act(env)
        if self.option == "tactical":
            return self.advisor.act(env)
        side = env.current_player
        obs = encode_observation(env, player=side)
        logits, _, _ = self.agent.model(*(
            torch.from_numpy(arr).unsqueeze(0) for arr in
            (obs.grid, obs.globals, obs.action_mask, obs.doctrine)))
        if self.option == "center":
            bias = compute_order_action_bias(env, OperationalOrder())
            for h in np.flatnonzero(bias):
                logits[0, to_canonical_action(int(h), side)] += 1.25*float(bias[h])
        else:
            idx = to_canonical_action(self.advisor.act(env), side)
            logits[0, idx] += 3.
        probs = torch.distributions.Categorical(logits=logits).probs
        pick = torch.multinomial(probs, 1, generator=self.agent.generator)
        return from_canonical_action(int(pick.item()), side)


def scenario(t, side):
    # Fixed per-seat streams make the two deferral branches the same game.
    seed = 10*t["seed"]
    return dict(seat=side, learner=seed+side, opponent=seed+1-side, advisor=seed+2+side)


def game(base, t, side, option):
    seeds = scenario(t, side)
    env = world(t)
    ours = Executor(player(base, seeds["learner"]), option, seeds["advisor"])
    rival = player(base, seeds["opponent"])
    moves, prefix, image = [], None, None
    while not env.done:
        if env.current_player == side:
            if prefix is None:
                prefix = moves.copy()
                image = fingerprint(render(env))
            move = ours.act(env)
        else:
            move = rival.act(env)
        moves.append(int(move))
        env.step(move)
    if prefix is None:
        raise ValueError("Game ended before a friendly decision")
    return dict(prefix=prefix, image=image, moves=moves,
                score=(1 + env.outcome(side))/2, reason=env.end_reason)


def observation(t, seat):
    env = world(t)
    for move in seat["prefix"]:
        if env.done or env.current_player == seat["seat"]:
            raise ValueError("Noncausal observation")
        env.step(move)
    if env.done or env.current_player != seat["seat"] or fingerprint(render(env)) != seat["image"]:
        raise ValueError("Invalid opening")
    return env


def file(root, t):
    return root / t["split"] / f"{t['seed']}.json"


def validate(t, data, replay=False):
    if (data["case"] != t or data["champion"] != CHAMPION or data["options"] != list(OPTIONS)
            or len(data["seats"]) != 2):
        raise ValueError("Unexpected match")
    for side, seat in enumerate(data["seats"]):
        if any(seat[k] != v for k, v in scenario(t, side).items()) or len(seat["runs"]) != len(OPTIONS):
            raise ValueError("Invalid random streams or missing branch")
        if replay:
            observation(t, seat)
        for r in seat["runs"]:
            if r["moves"][:len(seat["prefix"])] != seat["prefix"] or r["score"] not in (0., .5, 1.):
                raise ValueError("Mismatched prefix or return")
            if replay:
                env = world(t)
                for a in r["moves"]:
                    env.step(a)
                if (not env.done or r["score"] != (1+env.outcome(side))/2 or
                        r["reason"] != env.end_reason):
                    raise ValueError("Outcome replay failed")
    a, b = [s["runs"][0] for s in data["seats"]]
    if a["moves"] != b["moves"] or a["score"] + b["score"] != 1:
        raise ValueError("Deferral differs from Champion self-play")


def collect(job):
    t, root, mode = job
    path = file(root, t)
    if mode == "verify" or (mode == "run" and path.exists()):
        validate(t, read(path), replay=mode == "verify")
        return
    base = PolicyAgent(CHECKPOINT, deterministic=False)
    seats = []
    for side in (0, 1):
        results = [game(base, t, side, name) for name in OPTIONS]
        prefix = results[0]["prefix"]
        image = results[0]["image"]
        for r in results:
            if r.pop("prefix") != prefix or r.pop("image") != image:
                raise ValueError("Mode leaked into first observation")
        seats.append(dict(**scenario(t, side), prefix=prefix, image=image, runs=results))
    data = dict(case=t, champion=CHAMPION, options=list(OPTIONS), seats=seats)
    validate(t, data)
    if mode == "resimulate":
        if data != read(path):
            raise ValueError("Policy replay failed")
    else:
        write(path, data)


def initialize():
    torch.set_num_threads(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SIZES)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--mode", choices=("run", "verify", "resimulate"), default="run")
    args = parser.parse_args()
    if args.mode != "verify" and checkpoint_info(CHECKPOINT)["sha256"] != CHAMPION:
        raise ValueError("Unexpected Champion")
    (args.root / args.split).mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize) as workers:
        tasks = [(t, args.root, args.mode) for t in cases(args.split)]
        for i, _ in enumerate(workers.map(collect, tasks), 1):
            if i % 40 == 0 or i == len(tasks):
                print(i, args.split, flush=True)
