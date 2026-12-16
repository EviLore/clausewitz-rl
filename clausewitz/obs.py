"""Canonical egocentric observation encoding for the 12x12 Clausewitzian hex wargame.

Player 1's view is rotated 180 degrees (`h -> 143 - h`) so every policy always sees its
own Command HQ at the bottom and the opponent's HQ at the top.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from clausewitz.doctrine import DOCTRINE_DIM, N_TERRAIN, N_UNIT_TYPES
from clausewitz.game import HOLD, N_ACTIONS, WargameEnv
from clausewitz.hexgrid import COLS, N_HEX, ROWS, rotate_180

# Grid channels (31 total):
#   0..3   : terrain one-hot (OPEN, COVER, RIDGE, DEPOT)
#   4..5   : magazine/depot owner (friendly, enemy)
#   6..7   : Command HQ markers (friendly HQ, enemy HQ)
#   8      : sensor visibility mask (Fog of War)
#   9      : friendly magazine supply network
#  10      : active unit location (one-hot)
#  11..15  : friendly unit arm one-hot (INF, CAV, ART, HUS, TIR)
#  16      : friendly unit HP fraction
#  17      : friendly unit Morale [0, 1]
#  18      : friendly unit entrenched / Infantry Square flag
#  19      : friendly unit ready-to-act flag
#  20      : friendly unit in-supply flag
#  21..25  : visible enemy unit arm one-hot
#  26      : visible enemy unit HP fraction
#  27      : visible enemy unit Morale [0, 1]
#  28      : visible enemy entrenched / Square flag
#  29..30  : legal move mask, legal attack mask
OBS_CHANNELS = 31
GLOBAL_DIM = 11 + N_UNIT_TYPES

_PERM_P0 = np.arange(N_HEX, dtype=np.int64)
_PERM_P1 = np.arange(N_HEX - 1, -1, -1, dtype=np.int64)


@dataclass(frozen=True)
class CanonicalObs:
    grid: np.ndarray        # float32[OBS_CHANNELS, 12, 12]
    globals: np.ndarray     # float32[GLOBAL_DIM]
    doctrine: np.ndarray    # float32[DOCTRINE_DIM]
    action_mask: np.ndarray # bool[N_ACTIONS]


def to_canonical_hex(hex_index: int, player: int) -> int:
    return rotate_180(hex_index) if player == 1 else int(hex_index)


def to_canonical_action(action: int, player: int) -> int:
    if action == HOLD or player == 0:
        return int(action)
    return rotate_180(action)


def from_canonical_action(action: int, player: int) -> int:
    return to_canonical_action(action, player)


OBS_VERSION = "v2_strict_fog"
LEGACY_OBS_VERSION = "v1_public_totals"


def encode_observation(
    env: WargameEnv,
    player: int | None = None,
    *,
    strict_fog: bool = True,
) -> CanonicalObs:
    """Encode the battlefield from ``player``'s Fog-of-War canonical perspective.

    When ``strict_fog=True`` (default, ``v2_strict_fog``), opponent HP and morale
    globals are computed strictly from spotted enemy units so concealed enemy
    state never leaks into global features. Pass ``strict_fog=False`` only when
    evaluating legacy ``v1_public_totals`` checkpoints.
    """
    p = env.current_player if player is None else int(player)
    other = 1 - p
    flat = np.zeros((OBS_CHANNELS, N_HEX), dtype=np.float32)

    perm = _PERM_P0 if p == 0 else _PERM_P1

    terrain_c = env.terrain[perm]
    for t in range(N_TERRAIN):
        flat[t] = (terrain_c == t).astype(np.float32)

    depot_c = env.depot_owner[perm]
    flat[4] = (depot_c == p).astype(np.float32)
    flat[5] = (depot_c == other).astype(np.float32)
    flat[6, to_canonical_hex(env.layout.hq[p], p)] = 1.0
    flat[7, to_canonical_hex(env.layout.hq[other], p)] = 1.0

    vis_map = env.visibility_map(p)
    flat[8] = vis_map[perm].astype(np.float32)
    flat[9] = (env.supply_dist[p][perm] >= 0).astype(np.float32)

    active = env.active_unit() if p == env.current_player else None
    if active is not None:
        flat[10, to_canonical_hex(active.pos, p)] = 1.0

    vis_units = env.visible_units(p)
    for u in env.units:
        if not u.alive:
            continue
        ch = to_canonical_hex(u.pos, p)
        if u.owner == p:
            flat[11 + int(u.utype), ch] = 1.0
            flat[16, ch] = u.hp_frac
            flat[17, ch] = u.morale
            flat[18, ch] = 1.0 if u.entrenched else 0.0
            flat[19, ch] = 1.0 if u.ready else 0.0
            flat[20, ch] = 1.0 if u.in_supply else 0.0
        elif vis_units[u.uid]:
            flat[21 + int(u.utype), ch] = 1.0
            flat[26, ch] = u.hp_frac
            flat[27, ch] = u.morale
            flat[28, ch] = 1.0 if u.entrenched else 0.0

    move_abs, atk_abs = env.legal_masks() if p == env.current_player else (
        np.zeros(N_HEX, dtype=bool),
        np.zeros(N_HEX, dtype=bool),
    )
    move_c = move_abs[perm]
    atk_c = atk_abs[perm]
    flat[29] = move_c.astype(np.float32)
    flat[30] = atk_c.astype(np.float32)

    mask = np.zeros(N_ACTIONS, dtype=bool)
    mask[:N_HEX] = move_c | atk_c
    mask[HOLD] = True

    active_onehot = np.zeros(N_UNIT_TYPES, dtype=np.float32)
    active_hp = 0.0
    active_morale = 0.0
    active_sup = 0.0
    active_friction = 0.0
    if active is not None:
        active_onehot[int(active.utype)] = 1.0
        active_hp = active.hp_frac
        active_morale = active.morale
        active_sup = 1.0 if active.in_supply else 0.0
        active_friction = env.command_friction_prob(active)

    if strict_fog:
        spotted_enemies = [u for u in env.alive_units(other) if vis_units[u.uid]]
        enemy_max_hp = sum(u.max_hp for u in env.units if u.owner == other) or 1.0
        enemy_hp_frac = float(sum(u.hp for u in spotted_enemies) / enemy_max_hp)
        enemy_morale = (
            float(sum(u.morale for u in spotted_enemies) / len(spotted_enemies))
            if spotted_enemies
            else 0.0
        )
    else:
        enemy_hp_frac = env.hp_fraction(other)
        enemy_morale = env.mean_morale(other)

    g_scalars = np.array(
        [
            env.turn / max(env.doctrine.max_turns, 1),
            env.hp_fraction(p),
            enemy_hp_frac,
            env.mean_morale(p),
            enemy_morale,
            env.node_share(p),
            env.node_share(other),
            float(vis_map.mean()),
            active_hp,
            active_morale,
            active_sup - active_friction,
        ],
        dtype=np.float32,
    )
    return CanonicalObs(
        grid=flat.reshape(OBS_CHANNELS, ROWS, COLS),
        globals=np.concatenate([g_scalars, active_onehot]),
        doctrine=env.doctrine.vector(),
        action_mask=mask,
    )
