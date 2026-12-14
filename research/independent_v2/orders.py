"""Clean factorized order grammar with per-factor log-prob tracking for PPO v2."""
from __future__ import annotations

import numpy as np

from research.independent.orders import (
    CELLS,
    HORIZON,
    MAX_CORPS,
    MAX_UNITS,
    UNTARGETED,
    Pick,
    components,
    roster,
)


def decode_v2(
    obs: dict,
    routes: tuple[dict, np.ndarray],
    limit: int,
    sample,
    *,
    allow_schedule: bool = False,
    max_orders: int | None = None,
):
    """Sample legal orders without replacement, optionally disabling random future scheduling."""
    if obs["done"] or obs["width"] * obs["height"] > CELLS or limit > HORIZON:
        raise ValueError("Expected a live campaign within the action space")
    cells, region = routes
    actors = roster(obs)
    trace: list[Pick] = []
    orders: list[dict] = []
    cap = min(int(obs["capacity"]), int(max_orders)) if max_orders is not None else int(obs["capacity"])

    def draw(head: str, valid, actor: int = 0) -> int:
        valid_arr = np.asarray(valid, dtype=np.int32)
        k = int(sample(head, actor, valid_arr))
        if not 0 <= k < len(valid_arr):
            raise ValueError("Invalid categorical index")
        trace.append(Pick(head, actor, valid_arr, k))
        return int(valid_arr[k])

    for _ in range(cap):
        groups = [s for s in actors if s < MAX_CORPS]
        units = [s for s in actors if s >= MAX_CORPS]
        kind = draw("kind", [0] + ([1] if groups else []) + ([2] if units else []))
        if kind == 0:
            break
        actor = draw("actor", groups if kind == 1 else units)
        c, unit, pos = actors.pop(actor)
        mode = obs["modes"][draw("mode", range(len(obs["modes"])), actor)]
        order: dict = dict(c=c, mode=mode)
        if unit is not None:
            order["unit"] = unit
        if mode not in UNTARGETED:
            order["target"] = draw("target", cells[int(region[pos])], actor)
        if allow_schedule and obs["turn"] < limit and draw("later", [0, 1], actor):
            order["at"] = 1 + draw("date", range(obs["turn"], limit), actor)
        orders.append(order)
        if unit is not None:
            actors = {s: v for s, v in actors.items() if s >= MAX_CORPS or v[0] != c}
    return orders, trace


def categorical_v2(logits: dict[str, np.ndarray], rng: np.random.Generator, factor_logps: list[float]):
    def sample(head: str, actor: int, valid: np.ndarray) -> int:
        v = logits[head][actor, valid].astype(np.float64)
        v = v - v.max()
        p = np.exp(v)
        p /= p.sum()
        k = int(rng.choice(len(p), p=p))
        factor_logps.append(float(np.log(max(p[k], 1e-30))))
        return k
    return sample


__all__ = [
    "CELLS",
    "HORIZON",
    "MAX_CORPS",
    "MAX_UNITS",
    "UNTARGETED",
    "Pick",
    "categorical_v2",
    "components",
    "decode_v2",
    "roster",
]
