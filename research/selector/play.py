"""Play a live side-swapped pair using the learned Qwen selector against Champion."""

import argparse
from pathlib import Path

import numpy as np
import torch

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.llm.evaluation import checkpoint_info
from clausewitz.llm.grounding import CHECKPOINT
from clausewitz.llm.route_report import read
from clausewitz.replay import PolicyAgent
from research.intervention.skills import digest
from research.intervention.vision import render
from research.selector.features import encoder
from research.selector.games import CHAMPION, OPTIONS, OUT, SITES, Executor, player, scenario, world
from research.selector.learn import context, visual


class VisualPlayer:
    """A new instance per game. The learned decision sees no branch values or seed."""

    def __init__(self, extract, weights, base, seeds, image_only=False):
        self.extract = extract
        self.weights = weights
        self.image_only = image_only
        self.agent = player(base, seeds["learner"])
        self.advisor_seed = seeds["advisor"]
        self.executor = None

    def act(self, env):
        if self.executor is None:
            features = self.extract(render(env))
            public = [1.] if self.image_only else context(env.doctrine.key, env.current_player)
            vector = np.r_[public, visual(features)]
            option = OPTIONS[int((vector @ self.weights).argmax())]
            self.executor = Executor(self.agent, option, self.advisor_seed)
        return self.executor.act(env)


def load(root, stage=4, image_only=False):
    path = root / "policies.npz"
    locked = read(root / "lock.json")
    if (locked["actions"] != list(OPTIONS) or locked["policies"] != digest(path)
            or checkpoint_info(CHECKPOINT)["sha256"] != CHAMPION):
        raise ValueError("Wrong policy or Champion")
    with np.load(path, allow_pickle=False) as models:
        weights = models["forward_image" if image_only else "forward_visual"][stage-1]
    return encoder(), weights, PolicyAgent(CHECKPOINT, deterministic=False), image_only


def match(bundle, t, side):
    extract, weights, base, image_only = bundle
    seeds = scenario(t, side)
    ours = VisualPlayer(extract, weights, base, seeds, image_only)
    rival = player(base, seeds["opponent"])
    env = world(t)
    moves = []
    while not env.done:
        move = (ours if env.current_player == side else rival).act(env)
        moves.append(int(move))
        env.step(move)
    return ours.executor.option, dict(moves=moves, score=(1+env.outcome(side))/2,
                                      reason=env.end_reason)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--campaign", choices=THEATER_ORDER, default=THEATER_ORDER[0])
    parser.add_argument("--site", choices=SITES, default=SITES[0])
    parser.add_argument("--seed", type=int, default=50000000)
    parser.add_argument("--stage", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--image-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    bundle = load(args.root, args.stage, args.image_only)
    t = dict(campaign=args.campaign, site=args.site, seed=args.seed)
    for side in (0, 1):
        choice, result = match(bundle, t, side)
        print(side, choice, result["score"], result["reason"], len(result["moves"]))
