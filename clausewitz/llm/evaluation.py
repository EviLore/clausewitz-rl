"""Fixed, paired evaluation for staff models. No MLX dependency at import time."""

from __future__ import annotations

import hashlib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from clausewitz.game import WargameEnv
from clausewitz.llm.commander import HierarchicalStaffAgent
from clausewitz.maps import DEFAULT_BOARD_SHAPE
from clausewitz.opponents import TacticalBot


def checkpoint_info(path: Path | None) -> dict:
    if path is None:
        return {"executor": "TacticalBot"}
    return {"executor": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def runtime_versions() -> dict:
    versions = {}
    for key in ("numpy", "torch", "matplotlib", "mlx", "mlx-lm", "mlx-vlm", "transformers"):
        try:
            versions[key] = version(key)
        except PackageNotFoundError:
            pass
    return versions


def evaluate_staff_on_theater(
    agent: HierarchicalStaffAgent,
    theater: str,
    n_games: int = 4,
    seed: int = 0,
    board_shape: str = DEFAULT_BOARD_SHAPE,
) -> dict:
    """Greedy staff over a seeded stochastic executor, both seats per world."""
    if n_games < 2 or n_games % 2:
        raise ValueError("Use a positive even game count for paired evaluation")
    rng = np.random.default_rng(seed)
    games = []
    for _ in range(n_games // 2):
        world, opponent, executor = map(int, rng.integers(1 << 30, size=3))
        for side in (0, 1):
            env = WargameEnv(doctrine=theater, seed=world, board_shape=board_shape, record_history=True)
            opp = TacticalBot(aggression=1.0, noise=0.10, seed=opponent)
            player = agent.for_episode(executor)
            player.temperature = 0.0
            while not env.done:
                env.step(player.act(env) if env.current_player == side else opp.act(env))
            orders = [
                {k: event[k] for k in ("turn", "posture", "sector", "priority", "valid")}
                for event in env.history if event.get("type") == "staff_order"
            ]
            games.append({
                "theater": theater, "site": env.layout.board_shape, "side": side,
                "world_seed": world, "opponent_seed": opponent, "executor_seed": executor,
                "score": (env.outcome(side) + 1) / 2, "orders": orders,
            })
    scores = [g["score"] for g in games]
    valid = [o["valid"] for g in games for o in g["orders"]]
    return {
        "games": games, "win_rate": round(sum(scores) / n_games, 4),
        "wins": scores.count(1), "draws": scores.count(0.5), "losses": scores.count(0),
        "valid_order_rate": round(sum(valid) / max(1, len(valid)), 4),
    }
