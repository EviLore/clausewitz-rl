"""Unit types, terrain, combat effectiveness, and the four operational doctrine theaters.

Each theater is a single :class:`DoctrineConfig`. Sequential theaters shift terrain
regimes, force composition, sensor/EW lethality, and logistics constraints so that the
dominant operational doctrine genuinely changes between tasks — the source of
non-stationarity for the continual reinforcement learning experiments.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import IntEnum

import numpy as np


class UnitType(IntEnum):
    INFANTRY = 0
    ARMOR = 1
    ARTILLERY = 2
    DRONE = 3
    AIR_DEFENSE = 4


class Terrain(IntEnum):
    OPEN = 0
    COVER = 1  # urban blocks / forest: defensive bonus, concealment, slows armor
    RIDGE = 2  # high ground: +vision, +indirect-fire range, defensive bonus
    DEPOT = 3  # HQ or capturable supply node


N_UNIT_TYPES = len(UnitType)
N_TERRAIN = len(Terrain)
UNIT_CODES = ("INF", "ARM", "ART", "ISR", "ADA")

# Units that exert a zone of control (stop enemy ground movement, interdict supply lines).
GROUND_COMBAT = frozenset({UnitType.INFANTRY, UnitType.ARMOR})

# Activation order within a turn: recon -> fires -> air defense -> maneuver.
ACTION_PRIORITY = {
    UnitType.DRONE: 0,
    UnitType.ARTILLERY: 1,
    UnitType.AIR_DEFENSE: 2,
    UnitType.ARMOR: 3,
    UnitType.INFANTRY: 4,
}


@dataclass(frozen=True)
class UnitStats:
    hp: float
    move: int
    attack: float
    attack_range: int
    min_range: int
    vision: int


BASE_STATS: dict[UnitType, UnitStats] = {
    UnitType.INFANTRY: UnitStats(hp=10.0, move=2, attack=4.0, attack_range=1, min_range=1, vision=2),
    UnitType.ARMOR: UnitStats(hp=14.0, move=3, attack=7.0, attack_range=1, min_range=1, vision=2),
    UnitType.ARTILLERY: UnitStats(hp=7.0, move=2, attack=6.0, attack_range=3, min_range=2, vision=1),
    UnitType.DRONE: UnitStats(hp=4.0, move=4, attack=2.0, attack_range=1, min_range=1, vision=4),
    UnitType.AIR_DEFENSE: UnitStats(hp=8.0, move=2, attack=5.0, attack_range=3, min_range=1, vision=2),
}

# EFFECTIVENESS[attacker, defender] damage multiplier.
#                         INF   ARM   ART   ISR   ADA   (defender)
EFFECTIVENESS = np.array(
    [
        [1.00, 0.70, 1.20, 0.40, 1.10],  # INF
        [1.10, 1.00, 1.40, 0.30, 1.30],  # ARM
        [1.00, 0.90, 1.00, 0.00, 1.10],  # ART (cannot engage drones)
        [0.60, 0.70, 1.20, 0.50, 1.00],  # ISR drone strike
        [0.40, 0.30, 0.60, 1.00, 0.50],  # ADA (vs drones uses doctrine.ada_vs_drone_attack)
    ],
    dtype=np.float32,
)


@dataclass(frozen=True)
class DoctrineConfig:
    key: str
    name: str
    description: str
    # Map generation
    cover_frac: float
    ridge_frac: float
    n_supply_nodes: int
    # Force composition per side: (INF, ARM, ART, ISR, ADA)
    roster: tuple[int, int, int, int, int]
    # Terrain & combat modifiers
    cover_defense: float = 0.65
    ridge_defense: float = 0.80
    armor_cover_attack_mult: float = 0.80
    armor_cover_move_cost: int = 2
    infantry_ambush_mult: float = 1.20
    # Sensors, drones & electronic warfare
    drone_vision: int = 4
    drone_attack: float = 2.0
    drone_move: int = 4
    ew_radius: int = 2
    ew_vision_penalty: int = 2
    ew_artillery_mult: float = 0.70
    ada_vs_drone_attack: float = 5.0
    # Fires
    artillery_range: int = 3
    artillery_attack: float = 6.0
    # Logistics
    supply_range: int = 10
    out_of_supply_attrition: float = 0.5
    out_of_supply_attack_mult: float = 0.80
    # Episode length
    max_turns: int = 30

    def unit_stats(self, utype: UnitType) -> UnitStats:
        base = BASE_STATS[UnitType(utype)]
        if utype == UnitType.DRONE:
            return replace(base, move=self.drone_move, attack=self.drone_attack, vision=self.drone_vision)
        if utype == UnitType.ARTILLERY:
            return replace(base, attack=self.artillery_attack, attack_range=self.artillery_range)
        return base

    def vector(self) -> np.ndarray:
        """Normalized doctrine descriptor (the 'doctrine briefing' given to conditioned policies)."""
        scalars = np.array(
            [
                self.cover_frac,
                self.ridge_frac,
                self.n_supply_nodes / 4.0,
                self.cover_defense,
                self.ridge_defense,
                self.armor_cover_attack_mult,
                self.armor_cover_move_cost / 3.0,
                self.infantry_ambush_mult / 2.0,
                self.drone_vision / 6.0,
                self.drone_attack / 6.0,
                self.drone_move / 6.0,
                self.ew_radius / 3.0,
                self.ew_vision_penalty / 3.0,
                self.ew_artillery_mult,
                self.ada_vs_drone_attack / 8.0,
                self.artillery_range / 5.0,
                self.artillery_attack / 8.0,
                self.supply_range / 12.0,
                self.out_of_supply_attrition / 3.0,
                self.out_of_supply_attack_mult,
                self.max_turns / 40.0,
            ],
            dtype=np.float32,
        )
        roster = np.asarray(self.roster, dtype=np.float32) / 4.0
        return np.concatenate([scalars, roster])


THEATERS: dict[str, DoctrineConfig] = {
    "open_maneuver": DoctrineConfig(
        key="open_maneuver",
        name="Open Maneuver",
        description="Clear sightlines and open ground: armored breakthroughs supported by spotted artillery.",
        cover_frac=0.08,
        ridge_frac=0.10,
        n_supply_nodes=2,
        roster=(2, 3, 2, 1, 1),
        cover_defense=0.65,
        armor_cover_attack_mult=0.85,
        armor_cover_move_cost=2,
        infantry_ambush_mult=1.10,
        out_of_supply_attack_mult=0.85,
        max_turns=30,
    ),
    "urban_asymmetric": DoctrineConfig(
        key="urban_asymmetric",
        name="Urban / Asymmetric",
        description="Dense cover and chokepoints: frontal armor pushes are ambushed; infantry holds the city.",
        cover_frac=0.45,
        ridge_frac=0.04,
        n_supply_nodes=2,
        roster=(4, 2, 1, 1, 1),
        cover_defense=0.45,
        armor_cover_attack_mult=0.45,
        armor_cover_move_cost=3,
        infantry_ambush_mult=1.90,
        artillery_attack=5.0,
        max_turns=32,
    ),
    "drone_ew": DoctrineConfig(
        key="drone_ew",
        name="Drone & EW Saturation",
        description="Cheap long-range ISR/strike drones dominate unless contested by air defense and jamming.",
        cover_frac=0.15,
        ridge_frac=0.12,
        n_supply_nodes=2,
        roster=(2, 2, 2, 3, 2),
        drone_vision=5,
        drone_attack=5.0,
        drone_move=5,
        ew_radius=3,
        ew_vision_penalty=3,
        ew_artillery_mult=0.50,
        ada_vs_drone_attack=7.0,
        artillery_range=4,
        max_turns=30,
    ),
    "contested_logistics": DoctrineConfig(
        key="contested_logistics",
        name="Contested Logistics",
        description="Short supply lines and severe attrition: seizing nodes and cutting enemy supply beats brute force.",
        cover_frac=0.18,
        ridge_frac=0.10,
        n_supply_nodes=4,
        roster=(3, 2, 2, 1, 1),
        supply_range=5,
        out_of_supply_attrition=2.0,
        out_of_supply_attack_mult=0.40,
        max_turns=34,
    ),
}

THEATER_ORDER: tuple[str, ...] = tuple(THEATERS)
DOCTRINE_DIM = int(next(iter(THEATERS.values())).vector().shape[0])


def get_doctrine(doctrine: str | DoctrineConfig) -> DoctrineConfig:
    if isinstance(doctrine, DoctrineConfig):
        return doctrine
    try:
        return THEATERS[doctrine]
    except KeyError as exc:
        raise KeyError(f"Unknown theater {doctrine!r}; choose from {list(THEATERS)}") from exc
