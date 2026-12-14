"""Shared controlled paths. Count friendly decisions rather than game turns."""

from copy import deepcopy

import numpy as np

from research.credit.panel import DRAWS, adjust
from research.direct.games import actors, champion, result, rollout, seed
from research.value.policy import VALUE_SCALE, query, validate


def action(row, mode, fit):
    if mode == "raw":
        return row["pick"]
    v = np.array(row["values"])
    h = np.array(row["logits"]) - VALUE_SCALE * (v - 0.5)
    if mode == "calibrated":
        h += VALUE_SCALE * (adjust(v, fit) - 0.5)
    elif mode != "disabled":
        raise ValueError(mode)
    return row["actions"][int(np.argmax(h))]


def play(start, t, side, policy, n, forced=None, mode="raw", fit=None, saved=None, predict=query):
    """Identical initial environment and rival RNG for every treatment on this start."""
    env = deepcopy(start)
    if forced is not None:
        env.step(forced)
    control = mode == "champion"
    if saved is None:
        agents = actors(champion(), seed(t, side, 3), "defer")
    count = 0
    moves, choices = [], []
    while count < n and not env.done:
        if env.current_player == side and not control:
            row = predict(policy, env) if saved is None else saved["choices"][count]
            validate(env, row)
            choices.append(row)
            pick = action(row, mode, fit)
        elif saved is not None:
            pick = saved["moves"][len(moves)]
        else:
            pick = int(agents[int(env.current_player != side)].act(env))
        count += int(env.current_player == side)
        moves.append(pick)
        env.step(pick)
    record = dict(forced=forced, mode=mode, n=n, count=count, moves=moves, choices=choices)
    if saved is not None and record != saved:
        raise ValueError("Changed path")
    return env, record


def endings(env, t, side, saved=None):
    if env.done:
        return [dict(moves=[], **result(env, side))]
    return [
        rollout(env, t, side, 10 + j, stored=None if saved is None else saved[j]) for j in range(DRAWS)
    ]


def score(games):
    return float(np.mean([g["score"] for g in games]))
