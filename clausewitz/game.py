"""Core 12x12 fog-of-war combined-arms hex wargame engine.

Turn structure: on a side's turn, every friendly unit activates once in doctrine order
(recon -> fires -> air defense -> maneuver). Each activation is one decision: move to a
reachable hex, attack a visible enemy in range, or hold. The action space is therefore a
fixed pointer over the board: ``action in [0, 143]`` targets a hex (move or attack,
which are disjoint) and ``action == HOLD (144)`` holds position.

Win conditions: capture the enemy HQ with a ground unit, eliminate all enemy non-drone
units, or lead on material + supply-node control at the turn limit.
"""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from clausewitz.doctrine import (
    ACTION_PRIORITY,
    EFFECTIVENESS,
    GROUND_COMBAT,
    UNIT_CODES,
    DoctrineConfig,
    Terrain,
    UnitType,
    get_doctrine,
)
from clausewitz.hexgrid import COLS, DISTANCE, N_HEX, NEIGHBORS, ROWS, rotate_180, to_index
from clausewitz.maps import MapLayout, generate_map

HOLD = N_HEX
N_ACTIONS = N_HEX + 1
_INF = 1 << 30


@dataclass
class Unit:
    uid: int
    owner: int
    utype: UnitType
    hp: float
    max_hp: float
    pos: int
    alive: bool = True
    ready: bool = False
    in_supply: bool = True

    @property
    def hp_frac(self) -> float:
        return max(self.hp, 0.0) / self.max_hp


class WargameEnv:
    """A single two-player game. Player 0 deploys at the bottom, player 1 at the top."""

    def __init__(
        self,
        doctrine: str | DoctrineConfig = "open_maneuver",
        seed: int | None = None,
        record_history: bool = False,
    ) -> None:
        self.doctrine = get_doctrine(doctrine)
        self.rng = np.random.default_rng(seed)
        self.record_history = record_history
        self.reset()

    # ------------------------------------------------------------------ setup
    def reset(self, seed: int | None = None, doctrine: str | DoctrineConfig | None = None) -> "WargameEnv":
        if doctrine is not None:
            self.doctrine = get_doctrine(doctrine)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        cfg = self.doctrine
        self.layout: MapLayout = generate_map(cfg, self.rng)
        self.terrain = self.layout.terrain.copy()

        types = [UnitType(t) for t in UnitType for _ in range(cfg.roster[t])]
        positions = self.rng.choice(self.layout.deploy[1], size=len(types), replace=False)
        placements = [(0, t, rotate_180(int(p))) for t, p in zip(types, positions)]
        placements += [(1, t, int(p)) for t, p in zip(types, positions)]
        self._init_state(placements)
        return self

    def setup_scenario(
        self,
        placements: Iterable[tuple[int, UnitType, int]],
        terrain_overrides: dict[int, Terrain] | None = None,
        current_player: int = 0,
    ) -> "WargameEnv":
        """Replace units (and optionally terrain) with a hand-built scenario (tests / analysis)."""
        if terrain_overrides:
            for h, t in terrain_overrides.items():
                self.terrain[h] = int(t)
        self._init_state(list(placements), current_player=current_player)
        return self

    def _init_state(self, placements: list[tuple[int, UnitType, int]], current_player: int = 0) -> None:
        self._stats = [self.doctrine.unit_stats(t) for t in UnitType]
        self.depot_owner = np.full(N_HEX, -1, dtype=np.int8)
        self.depot_owner[self.layout.hq[0]] = 0
        self.depot_owner[self.layout.hq[1]] = 1
        self.occ = np.full(N_HEX, -1, dtype=np.int64)
        self.units: list[Unit] = []
        for owner, utype, pos in placements:
            hp = self._stats[utype].hp
            unit = Unit(uid=len(self.units), owner=owner, utype=UnitType(utype), hp=hp, max_hp=hp, pos=int(pos))
            if self.occ[unit.pos] >= 0:
                raise ValueError(f"Hex {unit.pos} is already occupied")
            self.occ[unit.pos] = unit.uid
            self.units.append(unit)
        self._initial_hp = [
            sum(u.max_hp for u in self.units if u.owner == p) or 1.0 for p in (0, 1)
        ]
        self.supply_dist = [np.full(N_HEX, -1, dtype=np.int16), np.full(N_HEX, -1, dtype=np.int16)]
        self.turn = 1
        self.current_player = current_player
        self.done = False
        self.winner: int | None = None
        self.end_reason: str | None = None
        self.n_decisions = 0
        self.history: list[dict] = []
        self._queue: deque[int] = deque()
        self._version = 0
        self._cache: dict = {}
        self._cache_version = -1
        self._update_supply(1 - current_player)
        self._begin_turn(current_player, apply_attrition=False)

    # ------------------------------------------------------------------ caching
    def _cached(self, key, fn):
        if self._cache_version != self._version:
            self._cache.clear()
            self._cache_version = self._version
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    # ------------------------------------------------------------------ queries
    def stats(self, utype: UnitType):
        return self._stats[utype]

    def active_unit(self) -> Unit | None:
        while self._queue:
            u = self.units[self._queue[0]]
            if u.alive and u.ready and u.owner == self.current_player:
                return u
            self._queue.popleft()
        return None

    def alive_units(self, owner: int | None = None) -> list[Unit]:
        return [u for u in self.units if u.alive and (owner is None or u.owner == owner)]

    def unit_at(self, hex_index: int) -> Unit | None:
        uid = int(self.occ[hex_index])
        return self.units[uid] if uid >= 0 else None

    def vision_range(self, u: Unit) -> int:
        v = self._stats[u.utype].vision
        if u.utype == UnitType.DRONE:
            if self._ada_within(u.pos, 1 - u.owner, self.doctrine.ew_radius):
                v -= self.doctrine.ew_vision_penalty
            return max(v, 1)
        if self.terrain[u.pos] == Terrain.RIDGE:
            v += 1
        return v

    def _visibility(self, player: int) -> tuple[np.ndarray, np.ndarray]:
        def compute():
            vis_units = np.zeros(len(self.units), dtype=bool)
            vis_map = np.zeros(N_HEX, dtype=bool)
            observers = self.alive_units(player)
            ranges = []
            for o in observers:
                vis_units[o.uid] = True
                v = self.vision_range(o)
                ranges.append(v)
                vis_map |= DISTANCE[o.pos] <= v
            for e in self.alive_units(1 - player):
                for o, v in zip(observers, ranges):
                    d = DISTANCE[o.pos, e.pos]
                    if d > v:
                        continue
                    concealed = self.terrain[e.pos] == Terrain.COVER and e.utype != UnitType.DRONE
                    if not concealed or d <= 1 or o.utype == UnitType.DRONE:
                        vis_units[e.uid] = True
                        break
            return vis_units, vis_map

        return self._cached(("vis", player), compute)

    def visible_units(self, player: int) -> np.ndarray:
        """Bool per unit: own units and enemy units currently spotted by ``player``."""
        return self._visibility(player)[0]

    def visibility_map(self, player: int) -> np.ndarray:
        """Bool per hex inside ``player``'s sensor coverage."""
        return self._visibility(player)[1]

    def enemy_zoc(self, player: int) -> np.ndarray:
        """Hexes adjacent to an enemy ground combat unit (zone of control)."""

        def compute():
            zoc = np.zeros(N_HEX, dtype=bool)
            for e in self.alive_units(1 - player):
                if e.utype in GROUND_COMBAT:
                    zoc[list(NEIGHBORS[e.pos])] = True
            return zoc

        return self._cached(("zoc", player), compute)

    def move_cost(self, utype: UnitType, hex_index: int) -> int:
        if utype == UnitType.DRONE:
            return 1
        t = self.terrain[hex_index]
        if t == Terrain.RIDGE:
            return 2
        if t == Terrain.COVER:
            if utype == UnitType.INFANTRY:
                return 1
            if utype == UnitType.ARMOR:
                return self.doctrine.armor_cover_move_cost
            return 2
        return 1

    def legal_masks(self) -> tuple[np.ndarray, np.ndarray]:
        """``(move_mask, attack_mask)`` over hexes for the active unit (absolute coordinates)."""

        def compute():
            move = np.zeros(N_HEX, dtype=bool)
            attack = np.zeros(N_HEX, dtype=bool)
            u = self.active_unit()
            if u is None or self.done:
                return move, attack
            self._fill_moves(u, move)
            self._fill_attacks(u, attack)
            return move, attack

        return self._cached("legal", compute)

    def action_mask(self) -> np.ndarray:
        move, attack = self.legal_masks()
        mask = np.zeros(N_ACTIONS, dtype=bool)
        mask[:N_HEX] = move | attack
        mask[HOLD] = True
        return mask

    def _fill_moves(self, u: Unit, out: np.ndarray) -> None:
        budget = self._stats[u.utype].move
        is_drone = u.utype == UnitType.DRONE
        zoc = self.enemy_zoc(u.owner)
        best = {u.pos: 0}
        heap = [(0, u.pos)]
        while heap:
            cost, h = heapq.heappop(heap)
            if cost > best[h]:
                continue
            if h != u.pos and not is_drone and zoc[h]:
                continue  # entering an enemy zone of control ends ground movement
            for n in NEIGHBORS[h]:
                oid = self.occ[n]
                if oid >= 0 and not is_drone and self.units[oid].owner != u.owner:
                    continue
                c = cost + self.move_cost(u.utype, n)
                if c > budget and cost > 0:
                    continue  # a unit may always move at least one hex
                if c < best.get(n, _INF):
                    best[n] = c
                    heapq.heappush(heap, (c, n))
        for h in best:
            if h != u.pos and self.occ[h] < 0:
                out[h] = True

    def _fill_attacks(self, u: Unit, out: np.ndarray) -> None:
        st = self._stats[u.utype]
        vis = self.visible_units(u.owner)
        bonus = 1 if u.utype in (UnitType.ARTILLERY, UnitType.AIR_DEFENSE) and self.terrain[u.pos] == Terrain.RIDGE else 0
        max_range = st.attack_range + bonus
        for e in self.units:
            if not e.alive or e.owner == u.owner or not vis[e.uid]:
                continue
            d = DISTANCE[u.pos, e.pos]
            if u.utype == UnitType.ARTILLERY:
                if e.utype == UnitType.DRONE or d < st.min_range or d > max_range:
                    continue
            elif u.utype == UnitType.AIR_DEFENSE:
                if (e.utype == UnitType.DRONE and d > max_range) or (e.utype != UnitType.DRONE and d > 1):
                    continue
            elif d > 1:
                continue
            out[e.pos] = True

    def _ada_within(self, hex_index: int, owner: int, radius: int) -> bool:
        return any(
            u.alive and u.owner == owner and u.utype == UnitType.AIR_DEFENSE and DISTANCE[u.pos, hex_index] <= radius
            for u in self.units
        )

    def terrain_defense(self, hex_index: int) -> float:
        t = self.terrain[hex_index]
        if t == Terrain.COVER:
            return self.doctrine.cover_defense
        if t == Terrain.RIDGE:
            return self.doctrine.ridge_defense
        if t == Terrain.DEPOT:
            return 0.5 * (1.0 + self.doctrine.cover_defense)
        return 1.0

    def _has_forward_observer(self, target_pos: int, owner: int) -> bool:
        """True if an ISR drone (within EW-adjusted vision) or nearby ground unit spots target_pos."""
        for u in self.units:
            if not u.alive or u.owner != owner:
                continue
            d = DISTANCE[u.pos, target_pos]
            if u.utype == UnitType.DRONE and d <= self.vision_range(u):
                return True
            if u.utype != UnitType.ARTILLERY and d <= 2:
                return True
        return False

    def expected_damage(self, att: Unit, dfn: Unit) -> float:
        cfg = self.doctrine
        if att.utype == UnitType.AIR_DEFENSE and dfn.utype == UnitType.DRONE:
            base, mult = cfg.ada_vs_drone_attack, 1.0
        else:
            base, mult = self._stats[att.utype].attack, float(EFFECTIVENESS[att.utype, dfn.utype])
        mult *= 0.5 + 0.5 * att.hp_frac
        if not att.in_supply:
            mult *= cfg.out_of_supply_attack_mult
        if dfn.utype != UnitType.DRONE:
            mult *= self.terrain_defense(dfn.pos)
        t_att, t_def = self.terrain[att.pos], self.terrain[dfn.pos]
        if att.utype == UnitType.ARMOR and (t_att == Terrain.COVER or t_def == Terrain.COVER):
            mult *= cfg.armor_cover_attack_mult
        if att.utype == UnitType.INFANTRY and t_att == Terrain.COVER and dfn.utype == UnitType.ARMOR:
            mult *= cfg.infantry_ambush_mult
        if att.utype == UnitType.ARTILLERY:
            if DISTANCE[att.pos, dfn.pos] >= 3 and not self._has_forward_observer(dfn.pos, att.owner):
                mult *= 0.55  # unspotted long-range indirect fire penalty
            if self._ada_within(dfn.pos, dfn.owner, cfg.ew_radius):
                mult *= cfg.ew_artillery_mult
        return base * mult

    def hp_fraction(self, player: int) -> float:
        return sum(u.hp for u in self.units if u.alive and u.owner == player) / self._initial_hp[player]

    def node_share(self, player: int) -> float:
        nodes = self.layout.supply_nodes
        if not nodes:
            return 0.0
        return float(np.mean([self.depot_owner[h] == player for h in nodes]))

    def score(self, player: int) -> float:
        if self.layout.supply_nodes:
            return 0.6 * self.hp_fraction(player) + 0.4 * self.node_share(player)
        return self.hp_fraction(player)

    def potential(self, player: int) -> float:
        """Shaping potential: material and supply-node advantage from ``player``'s view."""
        other = 1 - player
        return 0.5 * (self.hp_fraction(player) - self.hp_fraction(other)) + 0.25 * (
            self.node_share(player) - self.node_share(other)
        )

    # ------------------------------------------------------------------ dynamics
    def step(self, action: int) -> None:
        if self.done:
            raise RuntimeError("Game is over")
        u = self.active_unit()
        if u is None:
            raise RuntimeError("No active unit")
        action = int(action)
        move, attack = self.legal_masks()
        if action == HOLD:
            healed = self._resupply_hold(u)
            event = {"type": "hold", "healed": round(healed, 2)}
        elif 0 <= action < N_HEX and move[action]:
            event = {"type": "move", "from": u.pos, "to": action}
            self._move(u, action)
        elif 0 <= action < N_HEX and attack[action]:
            target = self.units[int(self.occ[action])]
            event = {"type": "attack", "from": u.pos, "to": action, "target": target.uid}
            event.update(self._attack(u, target))
        else:
            raise ValueError(f"Illegal action {action} for unit {u.uid} ({UNIT_CODES[u.utype]}) at hex {u.pos}")
        if self.record_history:
            event.update({"turn": self.turn, "player": self.current_player, "unit": u.uid})
            self.history.append(event)
        u.ready = False
        self.n_decisions += 1
        if not self.done:
            self._check_elimination()
        if not self.done:
            self._advance()
        self._version += 1

    def _resupply_hold(self, u: Unit) -> float:
        """In-supply ground units that hold position receive modest field repair from held nodes."""
        if u.utype == UnitType.DRONE or not u.in_supply or u.hp >= u.max_hp:
            return 0.0
        owned_nodes = sum(1 for h in self.layout.supply_nodes if self.depot_owner[h] == u.owner)
        on_depot = self.terrain[u.pos] == Terrain.DEPOT and self.depot_owner[u.pos] == u.owner
        if owned_nodes == 0 and not on_depot:
            return 0.0
        heal = min(u.max_hp - u.hp, 0.6 + 0.35 * owned_nodes + (0.6 if on_depot else 0.0))
        u.hp += heal
        return float(heal)

    def _move(self, u: Unit, dest: int) -> None:
        self.occ[u.pos] = -1
        u.pos = dest
        self.occ[dest] = u.uid
        if u.utype != UnitType.DRONE and self.terrain[dest] == Terrain.DEPOT:
            enemy = 1 - u.owner
            # Non-HQ supply nodes flip immediately; enemy HQ must be held through the enemy's turn
            if dest != self.layout.hq[enemy] and dest != self.layout.hq[u.owner]:
                self.depot_owner[dest] = u.owner

    def _attack(self, att: Unit, dfn: Unit) -> dict:
        dmg = self.expected_damage(att, dfn) * float(self.rng.uniform(0.85, 1.15))
        dfn.hp -= dmg
        result = {"damage": round(dmg, 3), "killed": False, "counter": 0.0}
        if dfn.hp <= 1e-6:
            self._kill(dfn)
            result["killed"] = True
        elif DISTANCE[att.pos, dfn.pos] == 1 and dfn.utype in GROUND_COMBAT:
            counter = 0.5 * self.expected_damage(dfn, att) * float(self.rng.uniform(0.85, 1.15))
            att.hp -= counter
            result["counter"] = round(counter, 3)
            if att.hp <= 1e-6:
                self._kill(att)
        return result

    def _kill(self, u: Unit) -> None:
        u.alive = False
        u.ready = False
        u.hp = 0.0
        if self.occ[u.pos] == u.uid:
            self.occ[u.pos] = -1

    def _advance(self) -> None:
        if self.active_unit() is not None:
            return
        nxt = 1 - self.current_player
        if nxt == 0:
            self.turn += 1
            if self.turn > self.doctrine.max_turns:
                self._resolve_time_limit()
                return
        self.current_player = nxt
        self._begin_turn(nxt, apply_attrition=True)
        if not self.done:
            self._check_elimination()

    def _begin_turn(self, player: int, apply_attrition: bool) -> None:
        self._version += 1
        self._update_supply(player)
        if apply_attrition:
            for u in self.alive_units(player):
                if not u.in_supply:
                    u.hp -= self.doctrine.out_of_supply_attrition
                    if u.hp <= 1e-6:
                        self._kill(u)
        # Holding the enemy HQ through a full enemy turn completes capture
        enemy_hq = self.layout.hq[1 - player]
        occupant = self.unit_at(enemy_hq)
        if occupant is not None and occupant.owner == player and occupant.utype != UnitType.DRONE:
            self._finish(player, "hq_captured")
            return
        order = sorted(self.alive_units(player), key=lambda u: (ACTION_PRIORITY[u.utype], u.uid))
        for u in order:
            u.ready = True
        self._queue = deque(u.uid for u in order)

    def _update_supply(self, player: int) -> None:
        """BFS supply trace from friendly depots; enemy units block, enemy ZOC interdicts."""
        enemy_occ = np.zeros(N_HEX, dtype=bool)
        zoc = np.zeros(N_HEX, dtype=bool)
        for e in self.alive_units(1 - player):
            enemy_occ[e.pos] = True
            if e.utype in GROUND_COMBAT:
                zoc[list(NEIGHBORS[e.pos])] = True
        dist = np.full(N_HEX, -1, dtype=np.int16)
        queue: deque[int] = deque()
        for h in self.layout.depots:
            if self.depot_owner[h] == player and not enemy_occ[h]:
                dist[h] = 0
                queue.append(h)
        limit = self.doctrine.supply_range
        while queue:
            h = queue.popleft()
            if dist[h] >= limit or (dist[h] > 0 and zoc[h]):
                continue
            for n in NEIGHBORS[h]:
                if dist[n] < 0 and not enemy_occ[n]:
                    dist[n] = dist[h] + 1
                    queue.append(n)
        self.supply_dist[player] = dist
        for u in self.alive_units(player):
            u.in_supply = u.utype == UnitType.DRONE or dist[u.pos] >= 0

    def _check_elimination(self) -> None:
        has_combat = [
            any(u.alive and u.owner == p and u.utype != UnitType.DRONE for u in self.units) for p in (0, 1)
        ]
        if not has_combat[0] and not has_combat[1]:
            self._finish(None, "mutual_destruction")
        elif not has_combat[0]:
            self._finish(1, "elimination")
        elif not has_combat[1]:
            self._finish(0, "elimination")

    def _resolve_time_limit(self) -> None:
        s0, s1 = self.score(0), self.score(1)
        if abs(s0 - s1) <= 0.05:
            self._finish(None, "time_limit_draw")
        else:
            self._finish(0 if s0 > s1 else 1, "time_limit")

    def _finish(self, winner: int | None, reason: str) -> None:
        self.done = True
        self.winner = winner
        self.end_reason = reason
        self._queue.clear()

    # ------------------------------------------------------------------ export
    def outcome(self, player: int) -> float:
        """+1 win, -1 loss, 0 draw/ongoing from ``player``'s perspective."""
        if not self.done or self.winner is None:
            return 0.0
        return 1.0 if self.winner == player else -1.0

    def to_dict(self) -> dict:
        return {
            "theater": self.doctrine.key,
            "turn": self.turn,
            "current_player": self.current_player,
            "terrain": self.terrain.tolist(),
            "hq": list(self.layout.hq),
            "depot_owner": self.depot_owner.tolist(),
            "units": [
                {"uid": u.uid, "owner": u.owner, "type": UNIT_CODES[u.utype], "hp": round(u.hp, 2),
                 "max_hp": u.max_hp, "pos": u.pos, "alive": u.alive, "in_supply": u.in_supply}
                for u in self.units
            ],
            "done": self.done,
            "winner": self.winner,
            "end_reason": self.end_reason,
        }

    def render_ascii(self) -> str:
        terrain_chars = {Terrain.OPEN: ".", Terrain.COVER: "#", Terrain.RIDGE: "^", Terrain.DEPOT: "D"}
        unit_chars = "IARDE"
        lines = []
        for r in range(ROWS):
            cells = []
            for c in range(COLS):
                h = to_index(r, c)
                u = self.unit_at(h)
                if u is not None:
                    ch = unit_chars[u.utype]
                    cells.append(ch if u.owner == 0 else ch.lower())
                elif h in self.layout.hq:
                    cells.append("H")
                else:
                    cells.append(terrain_chars[Terrain(self.terrain[h])])
            lines.append((" " if r & 1 else "") + " ".join(cells))
        header = f"{self.doctrine.name} | turn {self.turn}/{self.doctrine.max_turns} | to move: P{self.current_player}"
        return header + "\n" + "\n".join(lines)
