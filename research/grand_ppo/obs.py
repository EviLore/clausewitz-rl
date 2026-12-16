"""Pure public spatial + global tensor encoding for 64x64 Clausewitz II.

Uses only public fog-of-war observations and public terrain. Deliberately
ignores private simulator state, staff goal hints, historical corps names,
and RNG seeds.
"""
from __future__ import annotations

import numpy as np

from research.independent.orders import MAX_CORPS, UNTARGETED

UNIT_TYPES = ("line", "light", "horse", "guard", "staff")
UNIT_TYPE_INDEX = {name: i for i, name in enumerate(UNIT_TYPES)}
# Matches docs/grand/engine.js weather vocabulary exactly: Damp, Fair, Cloud, Mist, Rain
WEATHERS = ("damp", "fair", "cloud", "mist", "rain")
LEGACY_WEATHERS = ("clear", "rain", "mud", "fog", "dusk")
SITES = ("waterloo", "austerlitz", "leipzig")

# Spatial channels:
#   0..7:   terrain (passable, z, road, village, trees, marsh, crest, water)
#   8..12:  fog & goals (visible, goal_value, goal_ours, goal_theirs, goal_neutral)
#   13..23: friendly units (present, supplied, connected, hp, morale, fresh, 5 unit types)
#   24..27: enemy contacts (fresh, stale, hp, recency)
#   28..29: active corps lead-unit marker, active corps current target marker
N_SPATIAL_CHANNELS = 30
# Global vector:
#   turn_frac, side, own_cohesion, own_ready_frac, own_score_norm,
#   weather one-hot (5), site one-hot (3), active_corps_frac, own_broken
N_GLOBAL_FEATURES = 15
N_MODES = 7
GRID_SIZE = 64
N_CELLS = GRID_SIZE * GRID_SIZE


def encode_terrain(tiles: list[dict], width: int = GRID_SIZE) -> np.ndarray:
    """Precompute static [8, H, W] float32 terrain channels."""
    height = len(tiles) // width
    arr = np.zeros((8, height * width), dtype=np.float32)
    for i, t in enumerate(tiles):
        arr[0, i] = 1.0 if t.get("cost", 0) else 0.0
        arr[1, i] = float(t.get("z", 0.0))
        arr[2, i] = 1.0 if t.get("road") else 0.0
        arr[3, i] = 1.0 if t.get("village") else 0.0
        arr[4, i] = 1.0 if t.get("trees") else 0.0
        arr[5, i] = 1.0 if t.get("marsh") else 0.0
        arr[6, i] = 1.0 if t.get("crest") else 0.0
        arr[7, i] = 1.0 if t.get("water") else 0.0
    return arr.reshape(8, height, width)


def active_corps_info(obs: dict, routes: tuple[dict, np.ndarray]):
    """Return active non-broken corps slots (0..MAX_CORPS-1) with their lead hex and reachable region."""
    cells, region = routes
    units = {u["id"]: u for u in obs["units"]}
    broken = {
        a["name"]
        for a in obs["strategy"]["armies"]
        if int(a.get("side", obs["side"])) == int(obs["side"]) and a.get("brokenAt") is not None
    }
    info = {}
    for slot, c in enumerate(obs["corps"]):
        if slot >= MAX_CORPS or c.get("army") in broken:
            continue
        active_u = [units[uid] for uid in c["ids"] if uid in units]
        if not active_u:
            continue
        lead_pos = int(active_u[0]["i"])
        reg = int(region[lead_pos])
        info[slot] = dict(
            corps_id=int(c["id"]),
            pos=lead_pos,
            region=reg,
            valid_cells=cells[reg] if reg >= 0 else np.array([], dtype=np.int32),
            n_units=len(active_u),
        )
    return info


def encode_observation(
    obs: dict,
    terrain_ch: np.ndarray,
    limit: int,
    site: str,
    routes: tuple[dict, np.ndarray],
    *,
    legacy_weather: bool = False,
) -> dict[str, np.ndarray]:
    """Encode a public GrandEnv observation into spatial, global, corps-pos, and legal masks."""
    h, w = int(obs["height"]), int(obs["width"])
    spatial = np.zeros((N_SPATIAL_CHANNELS, h, w), dtype=np.float32)
    spatial[:8] = terrain_ch

    vis = np.asarray(obs["visible"], dtype=np.float32).reshape(h, w)
    spatial[8] = vis

    own_goal_val = 0.0
    opp_goal_val = 0.0
    total_goal_val = 0.0
    for g in obs["goals"]:
        idx = int(g["i"])
        y, x = divmod(idx, w)
        val = float(g.get("value", 1))
        total_goal_val += val
        spatial[9, y, x] = min(val / 4.0, 1.0)
        owner = int(g.get("owner", -1))
        if owner == obs["side"]:
            spatial[10, y, x] = 1.0
            own_goal_val += val
        elif owner >= 0:
            spatial[11, y, x] = 1.0
            opp_goal_val += val
        else:
            spatial[12, y, x] = 1.0

    for u in obs["units"]:
        y, x = divmod(int(u["i"]), w)
        spatial[13, y, x] = min(spatial[13, y, x] + 0.5, 1.0)
        if u.get("supplied"):
            spatial[14, y, x] = 1.0
        if u.get("connected"):
            spatial[15, y, x] = 1.0
        spatial[16, y, x] = max(spatial[16, y, x], float(u.get("hp", 0)) / 100.0)
        spatial[17, y, x] = max(spatial[17, y, x], float(u.get("morale", 0)) / 100.0)
        spatial[18, y, x] = max(spatial[18, y, x], 1.0 - float(u.get("fatigue", 0)) / 100.0)
        ti = UNIT_TYPE_INDEX.get(u.get("type", "line"), 0)
        spatial[19 + ti, y, x] = 1.0

    turn = int(obs["turn"])
    for ct in obs["contacts"]:
        y, x = divmod(int(ct["i"]), w)
        age = max(0, turn - int(ct.get("turn", turn)))
        if age == 0:
            spatial[24, y, x] = 1.0
        else:
            spatial[25, y, x] = 1.0
        spatial[26, y, x] = max(spatial[26, y, x], float(ct.get("hp", 50)) / 100.0)
        spatial[27, y, x] = max(spatial[27, y, x], max(0.0, 1.0 - age / 4.0))

    corps = active_corps_info(obs, routes)
    corps_mask = np.zeros(MAX_CORPS + 1, dtype=np.bool_)
    corps_mask[0] = True  # Slot 0 = STOP / keep standing orders
    corps_pos = np.zeros(MAX_CORPS, dtype=np.int64)
    corps_regions = np.full(MAX_CORPS, -1, dtype=np.int64)

    for slot, info in corps.items():
        corps_mask[slot + 1] = True
        pos = info["pos"]
        corps_pos[slot] = pos
        corps_regions[slot] = info["region"]
        y, x = divmod(pos, w)
        spatial[28, y, x] = 1.0
        cur = obs["corps"][slot].get("order") or {}
        tgt = int(cur.get("target", -1))
        if 0 <= tgt < h * w:
            ty, tx = divmod(tgt, w)
            spatial[29, ty, tx] = 1.0

    # Global vector
    glob = np.zeros(N_GLOBAL_FEATURES, dtype=np.float32)
    glob[0] = turn / max(float(limit), 1.0)
    glob[1] = float(obs["side"])
    armies = [
        a for a in obs["strategy"]["armies"]
        if int(a.get("side", obs["side"])) == int(obs["side"])
    ]
    if armies:
        glob[2] = float(np.mean([a.get("cohesion", 0) for a in armies])) / 100.0
        committed = sum(float(a.get("committed", 0)) for a in armies)
        ready = sum(float(a.get("ready", 0)) for a in armies)
        glob[3] = ready / max(committed, 1.0)
        glob[14] = 1.0 if any(a.get("brokenAt") is not None for a in armies) else 0.0
    glob[4] = own_goal_val / max(total_goal_val, 1.0)
    w_name = str(obs.get("weather", "fair")).lower()
    vocab = LEGACY_WEATHERS if legacy_weather else WEATHERS
    if w_name in vocab:
        glob[5 + vocab.index(w_name)] = 1.0
    elif not legacy_weather:
        raise ValueError(f"Unknown engine weather state {w_name!r}; expected one of {WEATHERS}")
    if site in SITES:
        glob[10 + SITES.index(site)] = 1.0
    glob[13] = len(corps) / float(MAX_CORPS)

    # Public-only potential Phi(s) in [-1, 1] for policy-invariant PBRS (Ng et al. 1999)
    public_potential = float((own_goal_val - opp_goal_val) / max(total_goal_val, 1.0))

    # Legal target mask per active corps (computed lazily via region lookup at action time;
    # here we provide the [H*W] passable mask and region map index).
    return dict(
        spatial=spatial,
        glob=glob,
        corps_mask=corps_mask,
        corps_pos=corps_pos,
        corps_regions=corps_regions,
        corps=corps,
        public_potential=public_potential,
    )


def build_order(obs: dict, corps: dict, actor_choice: int, mode_idx: int, target_cell: int) -> list[dict]:
    """Decode (actor_choice, mode_idx, target_cell) into a legal GrandEnv order list."""
    if actor_choice == 0:
        return []
    slot = actor_choice - 1
    if slot not in corps:
        return []
    mode = obs["modes"][mode_idx]
    order = dict(c=corps[slot]["corps_id"], mode=mode)
    if mode not in UNTARGETED:
        order["target"] = int(target_cell)
    return [order]


def build_orders_multi(
    obs: dict,
    corps: dict,
    actors: list[int],
    modes: list[int],
    targets: list[int],
) -> list[dict]:
    """Decode up to K sequential corps picks into a deduplicated legal order list."""
    orders: list[dict] = []
    seen_corps: set[int] = set()
    for a, m, t in zip(actors, modes, targets):
        if a <= 0:
            break
        slot = int(a) - 1
        if slot not in corps:
            continue
        cid = int(corps[slot]["corps_id"])
        if cid in seen_corps:
            continue
        seen_corps.add(cid)
        mode = obs["modes"][int(m)]
        order = dict(c=cid, mode=mode)
        if mode not in UNTARGETED:
            order["target"] = int(t)
        orders.append(order)
    return orders
