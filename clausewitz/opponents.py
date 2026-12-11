"""Clausewitzian heuristic opponents for benchmarking RL & Continual Learning policies."""

from __future__ import annotations

import numpy as np

from clausewitz.doctrine import Terrain, UnitType
from clausewitz.game import HOLD, WargameEnv
from clausewitz.hexgrid import DISTANCE


class RandomBot:
    """Uniform random over all legal actions."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, env: WargameEnv) -> int:
        legal = np.flatnonzero(env.action_mask())
        return int(self.rng.choice(legal))


class TacticalBot:
    """Clausewitzian combined-arms heuristic commander.

    Understands Napoleonic & *On War* operational fundamentals:
    - Line Infantry forms Square (`HOLD`) when Heavy Cavalry threatens nearby or when Shaken.
    - Heavy Cavalry pursues Shaken units, flanks artillery, and avoids Squares/dense woods.
    - Gribeauval Artillery targets entrenched Squares and enemy clusters from ridges/standoff.
    - Hussar Vedettes scout Fog of War, spot for Artillery, and raid enemy Magazines.
    - Tirailleurs exploit woods/villages for range-2 harassment without melee exposure.
    """

    def __init__(self, aggression: float = 1.0, noise: float = 0.15, seed: int | None = None) -> None:
        self.aggression = aggression
        self.noise = noise
        self.rng = np.random.default_rng(seed)

    def act(self, env: WargameEnv) -> int:
        u = env.active_unit()
        if u is None:
            return HOLD

        move_mask, atk_mask = env.legal_masks()
        player = u.owner
        enemy = 1 - player
        own_hq = env.layout.hq[player]
        enemy_hq = env.layout.hq[enemy]
        vis_map = env.visibility_map(player)
        vis_units = env.visible_units(player)
        visible_enemies = [e for e in env.units if e.alive and e.owner == enemy and vis_units[e.uid]]

        # Baseline value of HOLD (Form Square / Rally morale / Field repair)
        best_action = HOLD
        best_score = -0.10
        if u.is_shaken and u.in_supply:
            best_score += 2.4  # rally disordered troops before re-engaging
        if u.utype == UnitType.INFANTRY:
            cav_threat = any(
                e.utype == UnitType.CAVALRY and DISTANCE[u.pos, e.pos] <= 3 for e in visible_enemies
            )
            art_threat = any(
                e.utype == UnitType.ARTILLERY and DISTANCE[u.pos, e.pos] <= 3 for e in visible_enemies
            )
            if cav_threat and not art_threat:
                best_score += 2.2  # form Infantry Square against approaching Cuirassiers

        # 1. Evaluate legal attacks
        for h in np.flatnonzero(atk_mask):
            target = env.unit_at(int(h))
            if target is None:
                continue
            dmg = env.expected_damage(u, target)
            kill_bonus = 5.5 if dmg >= target.hp * 0.92 else 0.0
            hq_def = 12.0 if target.pos == own_hq else (3.5 if DISTANCE[target.pos, own_hq] <= 2 else 0.0)
            pursuit_bonus = 2.0 if (target.is_shaken and u.utype in (UnitType.CAVALRY, UnitType.HUSSAR)) else 0.0
            square_bonus = 2.0 if (target.in_square and u.utype in (UnitType.ARTILLERY, UnitType.TIRAILLEUR)) else 0.0

            counter_pen = 0.0
            if DISTANCE[u.pos, target.pos] == 1 and target.utype in (UnitType.INFANTRY, UnitType.CAVALRY, UnitType.TIRAILLEUR):
                if dmg < target.hp:
                    counter_pen = 0.45 * env.expected_damage(target, u)

            priority = 1.35 if target.utype == UnitType.ARTILLERY else 1.0
            score = self.aggression * (dmg * priority + kill_bonus + hq_def + pursuit_bonus + square_bonus - counter_pen)
            score += float(self.rng.normal(0.0, self.noise))
            if score > best_score:
                best_score = score
                best_action = int(h)

        # 2. Evaluate legal moves
        unowned_nodes = [h for h in env.layout.supply_nodes if env.depot_owner[h] != player]
        cfg = env.doctrine
        cur_hq_dist = int(DISTANCE[u.pos, enemy_hq])
        hq_threat = env.unit_at(own_hq)
        hq_contested = hq_threat is not None and hq_threat.owner == enemy

        for h in np.flatnonzero(move_mask):
            h = int(h)
            score = 0.0

            if h == enemy_hq:
                score += 6.5

            if hq_contested:
                score += 3.5 * (int(DISTANCE[u.pos, own_hq]) - int(DISTANCE[h, own_hq]))

            if h in unowned_nodes:
                score += 4.8 if cfg.out_of_supply_attrition >= 1.2 else 3.0

            target_hex = enemy_hq
            if unowned_nodes:
                nearest_node = min(unowned_nodes, key=lambda n: DISTANCE[u.pos, n])
                if DISTANCE[u.pos, nearest_node] <= cur_hq_dist:
                    target_hex = nearest_node
            score += 0.52 * (int(DISTANCE[u.pos, target_hex]) - int(DISTANCE[h, target_hex]))

            terr = Terrain(env.terrain[h])
            if u.utype == UnitType.INFANTRY:
                if terr == Terrain.COVER:
                    score += 1.1 / max(cfg.cover_defense, 0.3)
            elif u.utype == UnitType.CAVALRY:
                if terr == Terrain.COVER and cfg.cavalry_cover_attack_mult < 0.65:
                    score -= 1.8
                elif terr == Terrain.OPEN:
                    score += 0.35
                shaken_enemies = [e for e in visible_enemies if e.is_shaken]
                if shaken_enemies:
                    ns = min(shaken_enemies, key=lambda e: DISTANCE[h, e.pos])
                    score += 0.8 * (int(DISTANCE[u.pos, ns.pos]) - int(DISTANCE[h, ns.pos]))
            elif u.utype == UnitType.ARTILLERY:
                if terr == Terrain.RIDGE:
                    score += 1.6
                if visible_enemies:
                    min_e = min(int(DISTANCE[h, e.pos]) for e in visible_enemies)
                    if min_e <= 1:
                        score -= 2.8
                    elif 2 <= min_e <= env.stats(u.utype).attack_range:
                        score += 1.3
            elif u.utype == UnitType.HUSSAR:
                unseen = np.logical_and(DISTANCE[h] <= env.vision_range(u), ~vis_map)
                score += 0.14 * float(unseen.sum())
            elif u.utype == UnitType.TIRAILLEUR:
                if terr == Terrain.COVER:
                    score += 1.4
                if visible_enemies:
                    min_e = min(int(DISTANCE[h, e.pos]) for e in visible_enemies)
                    if min_e == 2:
                        score += 1.1  # ideal skirmish standoff range
                    elif min_e == 1 and terr != Terrain.COVER:
                        score -= 1.2

            # Respect Culminating Point & Supply Reach
            sd = int(env.supply_dist[player][h])
            if u.utype != UnitType.HUSSAR:
                if sd < 0:
                    score -= 1.0 * (1.0 + cfg.out_of_supply_attrition)
                elif sd > cfg.culmination_dist:
                    score -= 0.25 * (sd - cfg.culmination_dist)

            score += float(self.rng.normal(0.0, self.noise))
            if score > best_score:
                best_score = score
                best_action = h

        return best_action
