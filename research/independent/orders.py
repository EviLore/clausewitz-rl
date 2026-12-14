"""An order grammar for GrandEnv. Only public geometry and the acting seat are needed."""
from collections import deque
from dataclasses import dataclass

import numpy as np

# Stable slots in the acting seat's roster, never global IDs from the other seat.
MAX_CORPS, MAX_UNITS, CELLS, HORIZON = 16, 80, 4096, 144
UNTARGETED = {"hold", "rally", "reserve"}


def components(tiles, width):
    """Connected passable components, using Atlas odd-row offset coordinates."""
    group = np.full(len(tiles), -1, dtype=int)
    height = len(tiles) // width
    for start, tile in enumerate(tiles):
        if not tile["cost"] or group[start] >= 0:
            continue
        group[start] = start
        queue = deque([start])
        while queue:
            y, x = divmod(queue.popleft(), width)
            a = x + (y & 1)
            for xx, yy in ((x-1, y), (x+1, y), (a-1, y-1), (a, y-1), (a-1, y+1), (a, y+1)):
                i = yy * width + xx
                if 0 <= xx < width and 0 <= yy < height and group[i] < 0 and tiles[i]["cost"]:
                    group[i] = start
                    queue.append(i)
    return {int(k): np.flatnonzero(group == k) for k in set(group) if k >= 0}, group


@dataclass(frozen=True)
class Pick:
    head: str
    actor: int
    valid: np.ndarray
    choice: int  # Index inside the masked vector.


def roster(obs):
    units = {u["id"]: u for u in obs["units"]}
    broken = {a["name"] for a in obs["strategy"]["armies"] if a["brokenAt"] is not None}
    result = {}
    slot = MAX_CORPS
    for i, c in enumerate(obs["corps"]):
        for uid in c["ids"]:
            if uid in units and c["army"] not in broken:
                pos = units[uid]["i"]
                result.setdefault(i, (c["id"], None, pos))
                result[slot] = (c["id"], uid, pos)
            slot += 1
    if slot > MAX_CORPS + MAX_UNITS or len(obs["corps"]) > MAX_CORPS:
        raise ValueError("Unsupported roster")
    return result


def decode(obs, routes, limit, sample):
    """Sample without replacement. The trace defines the exact conditional likelihood."""
    if obs["done"] or obs["width"] * obs["height"] > CELLS or limit > HORIZON:
        raise ValueError("Expected a live campaign within the action space")
    cells, region = routes
    actors = roster(obs)
    trace, orders = [], []

    def draw(head, valid, actor=0):
        valid = np.asarray(valid, dtype=np.int32)
        k = int(sample(head, actor, valid))
        if not 0 <= k < len(valid):
            raise ValueError("Invalid categorical index")
        trace.append(Pick(head, actor, valid, k))
        return int(valid[k])

    for _ in range(obs["capacity"]):
        groups = [s for s in actors if s < MAX_CORPS]
        units = [s for s in actors if s >= MAX_CORPS]
        kind = draw("kind", [0] + ([1] if groups else []) + ([2] if units else []))
        if kind == 0:
            break
        actor = draw("actor", groups if kind == 1 else units)
        c, unit, pos = actors.pop(actor)
        mode = obs["modes"][draw("mode", range(len(obs["modes"])), actor)]
        order = dict(c=c, mode=mode)
        if unit is not None:
            order["unit"] = unit
        if mode not in UNTARGETED:
            order["target"] = draw("target", cells[int(region[pos])], actor)
        if obs["turn"] < limit and draw("later", [0, 1], actor):
            order["at"] = 1 + draw("date", range(obs["turn"], limit), actor)
        orders.append(order)
        # Prevent a subsequent group order from erasing an earlier detachment.
        # A group order can still be followed by distinct unit orders.
        if unit is not None:
            actors = {s: v for s, v in actors.items() if s >= MAX_CORPS or v[0] != c}
    return orders, trace


def categorical(logits, rng, trace):
    def sample(head, actor, valid):
        v = logits[head][actor, valid].astype(np.float64)
        p = np.exp(v - v.max())
        p /= p.sum()
        k = rng.choice(len(p), p=p)
        trace.append(float(np.log(p[k])))
        return k
    return sample
