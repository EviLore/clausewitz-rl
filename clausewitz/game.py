"""Core 12x12 Clausewitzian Kriegsspiel hex wargame engine.

Implements Clausewitz's *On War* operational mechanics cleanly on a 12x12 hex grid:
  - Fog of War (*Nebel des Krieges*) with cover concealment and Hussar vedette spotting
  - Distance-scaled Command Friction (*Reibung* / 1824 Kriegsspiel courier strain)
  - Moral Forces (*Moralische Größen*): dual HP + Morale, Shaken disorder, and Cavalry Pursuit
  - Defense as the Stronger Form: HOLD entrenches (Infantry forms Square vs Cavalry)
  - Culminating Point (*Kulminationspunkt*): offensive power decays past magazine reach
  - Center of Gravity (*Schwerpunkt*): capturing enemy magazines shocks morale; holding
    the enemy Command HQ for 1 full turn wins the campaign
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
from clausewitz.maps import DEFAULT_BOARD_SHAPE, MapLayout, generate_map

HOLD = N_HEX
N_ACTIONS = N_HEX + 1
SHAKEN_THRESHOLD = 0.30
_INF = 1 << 30


@dataclass
class Unit:
    uid: int
    owner: int
    utype: UnitType
    hp: float
    max_hp: float
    pos: int
    morale: float = 1.0
    entrenched: bool = False  # For Line Infantry, entrenched == Infantry Square (Le Carré)
    alive: bool = True
    ready: bool = False
    in_supply: bool = True

    @property
    def hp_frac(self) -> float:
        return max(self.hp, 0.0) / self.max_hp

    @property
    def is_shaken(self) -> bool:
        return self.morale < SHAKEN_THRESHOLD

    @property
    def in_square(self) -> bool:
        return self.utype == UnitType.INFANTRY and self.entrenched


class WargameEnv:
    """Two-player Clausewitzian hex wargame. Player 0 deploys south, Player 1 north."""

    def __init__(
        self,
        doctrine: str | DoctrineConfig = "schwerpunkt",
        seed: int | None = None,
        record_history: bool = False,
        board_shape: str = DEFAULT_BOARD_SHAPE,
    ) -> None:
        self.doctrine = get_doctrine(doctrine)
        self.board_shape = board_shape
        self.rng = np.random.default_rng(seed)
        self.record_history = record_history
        self.reset()

    # ------------------------------------------------------------------ setup
    def reset(
        self,
        seed: int | None = None,
        doctrine: str | DoctrineConfig | None = None,
        board_shape: str | None = None,
    ) -> "WargameEnv":
        if doctrine is not None:
            self.doctrine = get_doctrine(doctrine)
        if board_shape is not None:
            self.board_shape = board_shape
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        cfg = self.doctrine
        self.layout: MapLayout = generate_map(cfg, self.rng, board_shape=self.board_shape)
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
        """Replace units and optional terrain with a hand-built scenario (tests / analysis)."""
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
        if self.terrain[u.pos] == Terrain.RIDGE:
            v += 1
        return max(v, 1)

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
            vis_map &= self.terrain != Terrain.VOID
            for e in self.alive_units(1 - player):
                for o, v in zip(observers, ranges):
                    d = DISTANCE[o.pos, e.pos]
                    if d > v:
                        continue
                    concealed = self.terrain[e.pos] == Terrain.COVER
                    # Cover conceals formations beyond adjacent hex unless scouted by Hussar vedettes
                    if not concealed or d <= 1 or (o.utype == UnitType.HUSSAR and d <= 2):
                        vis_units[e.uid] = True
                        break
            return vis_units, vis_map

        return self._cached(("vis", player), compute)

    def visible_units(self, player: int) -> np.ndarray:
        return self._visibility(player)[0]

    def visibility_map(self, player: int) -> np.ndarray:
        return self._visibility(player)[1]

    def enemy_zoc(self, player: int) -> np.ndarray:
        def compute():
            zoc = np.zeros(N_HEX, dtype=bool)
            for e in self.alive_units(1 - player):
                if e.utype in GROUND_COMBAT:
                    zoc[list(NEIGHBORS[e.pos])] = True
            return zoc

        return self._cached(("zoc", player), compute)

    def move_cost(self, utype: UnitType, hex_index: int) -> int:
        t = self.terrain[hex_index]
        if utype == UnitType.TIRAILLEUR:
            return 1 if t != Terrain.RIDGE else 2
        if t == Terrain.RIDGE:
            return 2
        if t == Terrain.COVER:
            if utype == UnitType.INFANTRY:
                return 1
            if utype == UnitType.CAVALRY:
                return self.doctrine.cavalry_cover_move_cost
            return 2
        return 1

    def legal_masks(self) -> tuple[np.ndarray, np.ndarray]:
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
        is_vedette = u.utype == UnitType.HUSSAR
        zoc = self.enemy_zoc(u.owner)
        best = {u.pos: 0}
        heap = [(0, u.pos)]
        while heap:
            cost, h = heapq.heappop(heap)
            if cost > best[h]:
                continue
            if h != u.pos and not is_vedette and zoc[h]:
                continue  # enemy zone of control pins heavy formations
            for n in NEIGHBORS[h]:
                if self.terrain[n] == Terrain.VOID:
                    continue
                oid = self.occ[n]
                if oid >= 0 and self.units[oid].owner != u.owner:
                    continue
                c = cost + self.move_cost(u.utype, n)
                if c > budget and cost > 0:
                    continue
                if c < best.get(n, _INF):
                    best[n] = c
                    heapq.heappush(heap, (c, n))
        for h in best:
            if h != u.pos and self.occ[h] < 0:
                out[h] = True

    def _fill_attacks(self, u: Unit, out: np.ndarray) -> None:
        st = self._stats[u.utype]
        vis = self.visible_units(u.owner)
        bonus = 1 if u.utype == UnitType.ARTILLERY and self.terrain[u.pos] == Terrain.RIDGE else 0
        max_range = st.attack_range + bonus
        for e in self.units:
            if not e.alive or e.owner == u.owner or not vis[e.uid]:
                continue
            d = DISTANCE[u.pos, e.pos]
            if d < st.min_range or d > max_range:
                continue
            out[e.pos] = True

    def _has_forward_observer(self, target_pos: int, owner: int) -> bool:
        """True if a Hussar vedette (in vision) or nearby friendly formation spots target_pos."""
        for u in self.units:
            if not u.alive or u.owner != owner:
                continue
            d = DISTANCE[u.pos, target_pos]
            if u.utype == UnitType.HUSSAR and d <= self.vision_range(u):
                return True
            if u.utype != UnitType.ARTILLERY and d <= 2:
                return True
        return False

    def is_flanked(self, dfn: Unit) -> bool:
        """True if ``dfn`` is engaged by 2 or more adjacent enemy units."""
        adj_enemies = sum(
            1 for n in NEIGHBORS[dfn.pos]
            if self.occ[n] >= 0 and self.units[int(self.occ[n])].owner != dfn.owner
        )
        return adj_enemies >= 2

    def culmination_factor(self, u: Unit) -> float:
        """Clausewitz's Culminating Point: offensive effectiveness decays past magazine reach."""
        cfg = self.doctrine
        sd = int(self.supply_dist[u.owner][u.pos])
        if sd < 0:
            return cfg.out_of_supply_attack_mult
        if sd <= cfg.culmination_dist:
            return 1.0
        excess = sd - cfg.culmination_dist
        return max(cfg.out_of_supply_attack_mult, 1.0 - 0.08 * excess)

    def command_friction_prob(self, u: Unit) -> float:
        """1824 Kriegsspiel / On War Friction: rises with courier distance from HQ & isolation."""
        cfg = self.doctrine
        hq_dist = int(DISTANCE[u.pos, self.layout.hq[u.owner]])
        p = cfg.friction_prob * (0.4 + 0.6 * min(hq_dist, 12) / 10.0)
        if not u.in_supply:
            p += 0.10
        if u.is_shaken:
            p += 0.08
        return float(min(p, 0.45))

    def terrain_defense(self, hex_index: int) -> float:
        t = self.terrain[hex_index]
        if t == Terrain.COVER:
            return self.doctrine.cover_defense
        if t == Terrain.RIDGE:
            return self.doctrine.ridge_defense
        if t == Terrain.DEPOT:
            return 0.5 * (1.0 + self.doctrine.cover_defense)
        return 1.0

    def expected_damage(self, att: Unit, dfn: Unit) -> float:
        cfg = self.doctrine
        base = self._stats[att.utype].attack
        mult = float(EFFECTIVENESS[att.utype, dfn.utype])

        # Strength, Moral Forces, & Culminating Point
        mult *= 0.50 + 0.50 * att.hp_frac
        mult *= 0.65 if att.is_shaken else (0.85 + 0.15 * att.morale)
        mult *= self.culmination_factor(att)

        # Defender terrain & Defense-as-Stronger-Form (Infantry Square / Entrenchment)
        mult *= self.terrain_defense(dfn.pos)
        if dfn.in_square:
            if att.utype in (UnitType.CAVALRY, UnitType.HUSSAR):
                mult *= cfg.square_vs_cavalry_def
            elif att.utype == UnitType.ARTILLERY:
                mult *= cfg.square_vs_artillery_vuln
            elif att.utype == UnitType.TIRAILLEUR:
                mult *= cfg.square_vs_tirailleur_vuln
            else:
                mult *= 0.85
        elif dfn.entrenched:
            mult *= 0.88

        # Napoleonic terrain & combined-arms interactions
        t_att, t_def = self.terrain[att.pos], self.terrain[dfn.pos]
        if att.utype == UnitType.CAVALRY and (t_att == Terrain.COVER or t_def == Terrain.COVER):
            mult *= cfg.cavalry_cover_attack_mult
        if att.utype == UnitType.TIRAILLEUR and t_att == Terrain.COVER:
            mult *= cfg.tirailleur_cover_bonus
        if att.utype == UnitType.ARTILLERY and DISTANCE[att.pos, dfn.pos] >= 3:
            if not self._has_forward_observer(dfn.pos, att.owner):
                mult *= 0.55

        # Flanking & Cavalry Pursuit against Shaken units
        if self.is_flanked(dfn):
            mult *= cfg.flank_attack_mult
        if dfn.is_shaken and att.utype in (UnitType.CAVALRY, UnitType.HUSSAR):
            mult *= cfg.pursuit_shaken_mult

        return base * mult

    def hp_fraction(self, player: int) -> float:
        return sum(u.hp for u in self.units if u.alive and u.owner == player) / self._initial_hp[player]

    def mean_morale(self, player: int) -> float:
        alive = self.alive_units(player)
        if not alive:
            return 0.0
        return float(np.mean([u.morale for u in alive]))

    def node_share(self, player: int) -> float:
        nodes = self.layout.supply_nodes
        if not nodes:
            return 0.0
        return float(np.mean([self.depot_owner[h] == player for h in nodes]))

    def score(self, player: int) -> float:
        if self.layout.supply_nodes:
            return 0.50 * self.hp_fraction(player) + 0.30 * self.node_share(player) + 0.20 * self.mean_morale(player)
        return 0.70 * self.hp_fraction(player) + 0.30 * self.mean_morale(player)

    def potential(self, player: int) -> float:
        other = 1 - player
        return (
            0.45 * (self.hp_fraction(player) - self.hp_fraction(other))
            + 0.25 * (self.node_share(player) - self.node_share(other))
            + 0.15 * (self.mean_morale(player) - self.mean_morale(other))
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
            healed, rallied = self._hold_and_rally(u)
            event = {"type": "hold", "healed": round(healed, 2), "rallied": round(rallied, 2), "square": u.in_square}
        elif 0 <= action < N_HEX and move[action]:
            actual_dest, friction_hit = self._resolve_move_with_friction(u, action, move)
            event = {"type": "move", "from": u.pos, "to": actual_dest, "friction": friction_hit}
            if actual_dest != u.pos:
                self._move(u, actual_dest)
        elif 0 <= action < N_HEX and attack[action]:
            u.entrenched = False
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

    def _resolve_move_with_friction(self, u: Unit, dest: int, legal_move: np.ndarray) -> tuple[int, bool]:
        """Apply Clausewitzian command friction on multi-hex marches."""
        d_req = int(DISTANCE[u.pos, dest])
        if d_req <= 1 or self.doctrine.friction_prob <= 0.0:
            return dest, False
        if float(self.rng.random()) >= self.command_friction_prob(u):
            return dest, False
        # Friction stalls the march 1 hex short at the closest legal intermediate hex
        candidates = [
            int(h) for h in np.flatnonzero(legal_move)
            if DISTANCE[u.pos, h] < d_req and DISTANCE[h, dest] < d_req
        ]
        if candidates:
            short_hex = min(candidates, key=lambda h: (int(DISTANCE[h, dest]), -int(DISTANCE[u.pos, h])))
            return short_hex, True
        return u.pos, True

    def _hold_and_rally(self, u: Unit) -> tuple[float, float]:
        """Defense as stronger form: entrench / form Square, rally morale, & field repair if supplied."""
        u.entrenched = u.utype in (UnitType.INFANTRY, UnitType.TIRAILLEUR, UnitType.ARTILLERY)
        old_morale = u.morale
        rally_amt = 0.24 if u.in_supply else 0.08
        u.morale = min(1.0, u.morale + rally_amt)
        rallied = u.morale - old_morale

        healed = 0.0
        if u.in_supply and u.hp < u.max_hp:
            owned_nodes = sum(1 for h in self.layout.supply_nodes if self.depot_owner[h] == u.owner)
            on_depot = self.terrain[u.pos] == Terrain.DEPOT and self.depot_owner[u.pos] == u.owner
            if owned_nodes > 0 or on_depot:
                healed = min(u.max_hp - u.hp, 0.55 + 0.35 * owned_nodes + (0.6 if on_depot else 0.0))
                u.hp += healed
        return float(healed), float(rallied)

    def _move(self, u: Unit, dest: int) -> None:
        u.entrenched = False
        self.occ[u.pos] = -1
        u.pos = dest
        self.occ[dest] = u.uid
        if self.terrain[dest] == Terrain.DEPOT:
            enemy = 1 - u.owner
            # Capturing an enemy Magazine deals a Center-of-Gravity morale shock
            if dest != self.layout.hq[enemy] and dest != self.layout.hq[u.owner]:
                if self.depot_owner[dest] == enemy:
                    for eu in self.alive_units(enemy):
                        eu.morale = max(0.0, eu.morale - 0.12 * self.doctrine.morale_shock_mult)
                self.depot_owner[dest] = u.owner

    def _attack(self, att: Unit, dfn: Unit) -> dict:
        dmg = self.expected_damage(att, dfn) * float(self.rng.uniform(0.85, 1.15))
        dfn.hp -= dmg

        # Moral Forces: fire, artillery bombardment, & flanking erode morale
        morale_hit = (dmg / dfn.max_hp) * 0.65 * self.doctrine.morale_shock_mult
        if att.utype == UnitType.ARTILLERY:
            morale_hit *= 1.45
        if self.is_flanked(dfn):
            morale_hit *= 1.35
        if not dfn.in_supply:
            morale_hit *= 1.25
        dfn.morale = max(0.0, dfn.morale - morale_hit)

        result = {"damage": round(dmg, 2), "morale_hit": round(morale_hit, 2), "killed": False, "counter": 0.0}
        if dfn.hp <= 1e-6:
            self._kill(dfn)
            result["killed"] = True
            # Nearby friendly witnesses suffer morale shock when a neighboring unit shatters
            for n in NEIGHBORS[dfn.pos]:
                nid = int(self.occ[n])
                if nid >= 0 and self.units[nid].owner == dfn.owner:
                    self.units[nid].morale = max(0.0, self.units[nid].morale - 0.10 * self.doctrine.morale_shock_mult)
        elif DISTANCE[att.pos, dfn.pos] == 1 and dfn.utype in GROUND_COMBAT:
            counter = 0.50 * self.expected_damage(dfn, att) * float(self.rng.uniform(0.85, 1.15))
            att.hp -= counter
            att.morale = max(0.0, att.morale - (counter / att.max_hp) * 0.40 * self.doctrine.morale_shock_mult)
            result["counter"] = round(counter, 2)
            if att.hp <= 1e-6:
                self._kill(att)
        return result

    def _kill(self, u: Unit) -> None:
        u.alive = False
        u.ready = False
        u.hp = 0.0
        u.morale = 0.0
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
                    u.morale = max(0.0, u.morale - 0.12 * self.doctrine.morale_shock_mult)
                    if u.hp <= 1e-6:
                        self._kill(u)
        # Holding enemy Command HQ through a full counter-turn captures the Center of Gravity
        enemy_hq = self.layout.hq[1 - player]
        occupant = self.unit_at(enemy_hq)
        if occupant is not None and occupant.owner == player:
            self._finish(player, "hq_captured")
            return
        order = sorted(self.alive_units(player), key=lambda u: (ACTION_PRIORITY[u.utype], u.uid))
        for u in order:
            u.ready = True
        self._queue = deque(u.uid for u in order)

    def _update_supply(self, player: int) -> None:
        """BFS lines of communication from friendly Magazines; enemy ZOC interdicts supply."""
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
                if self.terrain[n] == Terrain.VOID:
                    continue
                if dist[n] < 0 and not enemy_occ[n]:
                    dist[n] = dist[h] + 1
                    queue.append(n)
        self.supply_dist[player] = dist
        for u in self.alive_units(player):
            u.in_supply = u.utype == UnitType.HUSSAR or dist[u.pos] >= 0

    def _check_elimination(self) -> None:
        has_force = [any(u.alive and u.owner == p for u in self.units) for p in (0, 1)]
        if not has_force[0] and not has_force[1]:
            self._finish(None, "mutual_destruction")
        elif not has_force[0]:
            self._finish(1, "elimination")
        elif not has_force[1]:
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
                {
                    "uid": u.uid, "owner": u.owner, "type": UNIT_CODES[u.utype],
                    "hp": round(u.hp, 2), "max_hp": u.max_hp, "morale": round(u.morale, 2),
                    "entrenched": bool(u.entrenched), "pos": int(u.pos),
                    "alive": bool(u.alive), "in_supply": bool(u.in_supply),
                }
                for u in self.units
            ],
            "done": self.done,
            "winner": self.winner,
            "end_reason": self.end_reason,
        }

    def render_ascii(self) -> str:
        terrain_chars = {Terrain.OPEN: ".", Terrain.COVER: "#", Terrain.RIDGE: "^", Terrain.DEPOT: "M"}
        unit_chars = "ICAHT"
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
