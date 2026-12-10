"""Rule-based tactical opponents for benchmarking RL & Continual Learning policies."""

from __future__ import annotations

import numpy as np

from clausewitz.doctrine import Terrain, UnitType
from clausewitz.game import HOLD, WargameEnv
from clausewitz.hexgrid import DISTANCE, N_HEX


class RandomBot:
    """Uniform random over all legal actions."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, env: WargameEnv) -> int:
        legal = np.flatnonzero(env.action_mask())
        return int(self.rng.choice(legal))


class TacticalBot:
    """Doctrine-aware combined-arms heuristic commander.

    Provides a meaningful, non-trivial benchmark across all four theaters:
    - Evaluates expected damage, kill bonuses, and counter-attack risk when attacking.
    - Uses drones to expand fog-of-war coverage and spot enemy forces.
    - Positions artillery on ridges / standoff range and air defense against drones.
    - Captures unowned supply nodes and advances on the enemy HQ while respecting supply.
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
        enemy_hq = env.layout.hq[enemy]
        vis_map = env.visibility_map(player)
        vis_units = env.visible_units(player)
        visible_enemies = [e for e in env.units if e.alive and e.owner == enemy and vis_units[e.uid]]

        best_action = HOLD
        best_score = -0.15  # mild preference for taking purposeful action over idling

        # 1. Evaluate legal attacks
        own_hq = env.layout.hq[player]
        for h in np.flatnonzero(atk_mask):
            target = env.unit_at(int(h))
            if target is None:
                continue
            dmg = env.expected_damage(u, target)
            kill_bonus = 5.5 if dmg >= target.hp * 0.92 else 0.0
            hq_defense_bonus = 12.0 if target.pos == own_hq else (3.5 if DISTANCE[target.pos, own_hq] <= 2 else 0.0)
            counter_pen = 0.0
            if DISTANCE[u.pos, target.pos] == 1 and target.utype in (UnitType.INFANTRY, UnitType.ARMOR):
                if dmg < target.hp:
                    counter_pen = 0.45 * env.expected_damage(target, u)
            priority = 1.35 if target.utype in (UnitType.ARTILLERY, UnitType.DRONE) else 1.0
            score = self.aggression * (dmg * priority + kill_bonus + hq_defense_bonus - counter_pen)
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

            # Moving onto enemy HQ contests it (wins if held for 1 turn)
            if u.utype != UnitType.DRONE and h == enemy_hq:
                score += 6.5

            # Urgently pull back if our own HQ is contested!
            if hq_contested and u.utype != UnitType.DRONE:
                d_before = int(DISTANCE[u.pos, own_hq])
                d_after = int(DISTANCE[h, own_hq])
                score += 3.5 * (d_before - d_after)

            # Capture unowned supply nodes (weighted heavily in contested logistics)
            if u.utype != UnitType.DRONE and h in unowned_nodes:
                score += 4.5 if cfg.out_of_supply_attrition >= 1.5 else 2.8

            # Progress toward enemy HQ or nearest unowned node
            target_hex = enemy_hq
            if u.utype != UnitType.DRONE and unowned_nodes:
                nearest_node = min(unowned_nodes, key=lambda n: DISTANCE[u.pos, n])
                if DISTANCE[u.pos, nearest_node] <= cur_hq_dist:
                    target_hex = nearest_node
            delta_d = int(DISTANCE[u.pos, target_hex]) - int(DISTANCE[h, target_hex])
            score += 0.55 * delta_d

            # Unit-specific doctrine positioning
            terr = Terrain(env.terrain[h])
            if u.utype == UnitType.INFANTRY:
                if terr == Terrain.COVER:
                    score += 1.2 * (1.0 / max(cfg.cover_defense, 0.25))
            elif u.utype == UnitType.ARMOR:
                if terr == Terrain.COVER and cfg.armor_cover_attack_mult < 0.65:
                    score -= 1.6  # avoid urban ambush traps
                elif terr == Terrain.OPEN:
                    score += 0.35
            elif u.utype == UnitType.ARTILLERY:
                if terr == Terrain.RIDGE:
                    score += 1.4
                if visible_enemies:
                    min_e = min(int(DISTANCE[h, e.pos]) for e in visible_enemies)
                    if min_e <= 1:
                        score -= 2.5  # stay out of melee
                    elif 2 <= min_e <= env.stats(u.utype).attack_range:
                        score += 1.3
            elif u.utype == UnitType.DRONE:
                # Maximize newly revealed fog-of-war hexes
                unseen = np.logical_and(DISTANCE[h] <= env.vision_range(u), ~vis_map)
                score += 0.14 * float(unseen.sum())
            elif u.utype == UnitType.AIR_DEFENSE:
                enemy_drones = [e for e in visible_enemies if e.utype == UnitType.DRONE]
                if enemy_drones:
                    nd = min(int(DISTANCE[h, e.pos]) for e in enemy_drones)
                    if nd <= env.stats(u.utype).attack_range:
                        score += 1.6

            # Supply awareness
            if u.utype != UnitType.DRONE and env.supply_dist[player][h] < 0:
                score -= 0.9 * (1.0 + cfg.out_of_supply_attrition)

            score += float(self.rng.normal(0.0, self.noise))
            if score > best_score:
                best_score = score
                best_action = h

        return best_action
