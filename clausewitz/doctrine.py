"""Clausewitzian unit arms, terrain, and the four sequential operational campaigns.

Grounded in Carl von Clausewitz's *On War* (*Vom Kriege*, 1832), early-19th-century
Napoleonic combined arms (Book V, Ch. 4: "Relation of the Three Arms"), and
Reisswitz's 1824 Prussian *Kriegsspiel*:
  - 5 Napoleonic Corps Arms:
      * Line Infantry (`INF`) — backbone; forms Infantry Square (*Le Carré*) on HOLD
      * Heavy Cavalry (`CAV`) — Cuirassiers; open-ground shock & pursuit of Shaken troops
      * Gribeauval Artillery (`ART`) — mobile 4/8/12-lb guns; shatters Squares & morale
      * Hussar Vedettes (`HUS`) — fast light cavalry piercing the Fog of War & raiding depots
      * Tirailleurs / Jäger (`TIR`) — loose-order skirmishers excelling in woods & villages
  - Core *On War* Principles parameterized in :class:`DoctrineConfig`:
      * Fog of War (*Nebel des Krieges*, Bk I Ch. 6)
      * Distance-scaled Command Friction (*Reibung*, Bk I Ch. 7 & 1824 Kriegsspiel couriers)
      * Moral Forces & Pursuit (*Moralische Größen*, Bk III Ch. 3-5, Bk IV Ch. 12)
      * Defense as the Stronger Form (Bk VI Ch. 1 — Square/entrenchment & cover)
      * Culminating Point of Victory (*Kulminationspunkt*, Bk VII Ch. 5 & 22)
      * Center of Gravity (*Schwerpunkt*, Bk VI Ch. 27 & Bk VIII Ch. 4)
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import IntEnum

import numpy as np


class UnitType(IntEnum):
    INFANTRY = 0    # Line Infantry: holds ground & forms Square on HOLD
    CAVALRY = 1     # Heavy Cavalry (Cuirassiers): shock breakthrough & pursuit
    ARTILLERY = 2   # Gribeauval Field Artillery: long-range fire, morale shock, breaks Squares
    HUSSAR = 3      # Hussar Vedettes: wide Fog-of-War recon, spots for artillery, raids magazines
    TIRAILLEUR = 4  # Tirailleurs / Jäger: loose-order skirmishers in woods/villages (range 2)


class Terrain(IntEnum):
    OPEN = 0
    COVER = 1  # villages, woods, & orchards: concealment + defense, impedes cavalry
    RIDGE = 2  # commanding heights: +vision, +artillery range, defensive advantage
    DEPOT = 3  # army HQ / fixed supply magazine
    VOID = 4   # impassable off-board margin or deep river obstacle (shapes & chokes)


N_UNIT_TYPES = len(UnitType)
N_TERRAIN = 4  # playable terrain types (OPEN..DEPOT); VOID is encoded as all-zero terrain channels
UNIT_CODES = ("INF", "CAV", "ART", "HUS", "TIR")

# Units that exert a zone of control (pin enemy movement & interdict lines of communication).
GROUND_COMBAT = frozenset({UnitType.INFANTRY, UnitType.CAVALRY, UnitType.TIRAILLEUR})

# Activation order: vedette scouting -> artillery prep -> skirmishers -> shock cavalry -> line.
ACTION_PRIORITY = {
    UnitType.HUSSAR: 0,
    UnitType.ARTILLERY: 1,
    UnitType.TIRAILLEUR: 2,
    UnitType.CAVALRY: 3,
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
    UnitType.INFANTRY: UnitStats(hp=12.0, move=2, attack=4.4, attack_range=1, min_range=1, vision=2),
    UnitType.CAVALRY: UnitStats(hp=13.0, move=3, attack=6.8, attack_range=1, min_range=1, vision=2),
    UnitType.ARTILLERY: UnitStats(hp=7.0, move=2, attack=6.0, attack_range=3, min_range=2, vision=1),
    UnitType.HUSSAR: UnitStats(hp=6.5, move=4, attack=3.2, attack_range=1, min_range=1, vision=4),
    UnitType.TIRAILLEUR: UnitStats(hp=8.5, move=3, attack=3.6, attack_range=2, min_range=1, vision=3),
}

# EFFECTIVENESS[attacker, defender] combat multiplier.
#                         INF   CAV   ART   HUS   TIR   (defender)
EFFECTIVENESS = np.array(
    [
        [1.00, 0.90, 1.25, 0.95, 1.00],  # INF (musket volley & bayonet)
        [1.15, 1.00, 1.60, 1.15, 1.35],  # CAV (shock charge; lethal vs exposed ART & open TIR)
        [1.15, 0.95, 1.00, 0.65, 0.85],  # ART (roundshot & canister; shatters dense formations)
        [0.65, 0.70, 1.30, 1.00, 0.95],  # HUS (vedette skirmish & artillery raid)
        [1.05, 0.70, 1.20, 0.90, 1.00],  # TIR (skirmisher harassment; snipes gunners & squares)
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
    # Corps composition per side: (INF, CAV, ART, HUS, TIR)
    roster: tuple[int, int, int, int, int]
    # Terrain & Napoleonic combined-arms modifiers
    cover_defense: float = 0.65
    ridge_defense: float = 0.78
    cavalry_cover_attack_mult: float = 0.70
    cavalry_cover_move_cost: int = 2
    square_vs_cavalry_def: float = 0.45       # Infantry Square halves cavalry shock
    square_vs_artillery_vuln: float = 1.45    # Dense Square takes devastating artillery fire
    square_vs_tirailleur_vuln: float = 1.25   # Skirmishers harass immobile Squares
    tirailleur_cover_bonus: float = 1.25      # Skirmishers firing from woods/villages
    # Fog of War & Vedette Reconnaissance
    base_vision_penalty: int = 0
    hussar_vision: int = 4
    hussar_move: int = 4
    artillery_range: int = 3
    artillery_attack: float = 6.0
    # Clausewitzian Principles: Friction, Moral Forces, & Culminating Point
    friction_prob: float = 0.05               # base order friction (scales with distance from HQ)
    morale_shock_mult: float = 1.0            # scales morale damage from fire, flanks & isolation
    flank_attack_mult: float = 1.25           # bonus attacking an enemy engaged from 2+ hexes
    pursuit_shaken_mult: float = 1.45         # Cavalry/Hussar shock bonus vs Shaken (<0.30 morale)
    culmination_dist: int = 8                 # supply distance beyond which attack power decays
    supply_range: int = 10
    out_of_supply_attrition: float = 0.5
    out_of_supply_attack_mult: float = 0.75
    max_turns: int = 30

    def unit_stats(self, utype: UnitType) -> UnitStats:
        base = BASE_STATS[UnitType(utype)]
        vis = max(1, base.vision - self.base_vision_penalty)
        if utype == UnitType.HUSSAR:
            return replace(base, move=self.hussar_move, vision=max(2, self.hussar_vision - self.base_vision_penalty))
        if utype == UnitType.ARTILLERY:
            return replace(base, attack=self.artillery_attack, attack_range=self.artillery_range, vision=vis)
        return replace(base, vision=vis)

    def vector(self) -> np.ndarray:
        """Normalized operational briefing vector for doctrine-conditioned Continual RL."""
        scalars = np.array(
            [
                self.cover_frac,
                self.ridge_frac,
                self.n_supply_nodes / 4.0,
                self.cover_defense,
                self.ridge_defense,
                self.cavalry_cover_attack_mult,
                self.cavalry_cover_move_cost / 3.0,
                self.square_vs_cavalry_def,
                self.square_vs_artillery_vuln / 2.0,
                self.square_vs_tirailleur_vuln / 2.0,
                self.tirailleur_cover_bonus / 2.0,
                self.base_vision_penalty / 2.0,
                self.hussar_vision / 6.0,
                self.hussar_move / 6.0,
                self.artillery_range / 5.0,
                self.artillery_attack / 8.0,
                self.friction_prob / 0.25,
                self.morale_shock_mult / 2.0,
                self.flank_attack_mult / 2.0,
                self.pursuit_shaken_mult / 2.0,
                self.culmination_dist / 12.0,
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
    "schwerpunkt": DoctrineConfig(
        key="schwerpunkt",
        name="Schwerpunkt (1805 Open Maneuver)",
        description="Rolling plains and commanding heights: mass Heavy Cavalry and Gribeauval Artillery at the decisive point.",
        cover_frac=0.08,
        ridge_frac=0.12,
        n_supply_nodes=2,
        roster=(2, 3, 2, 1, 1),
        cover_defense=0.65,
        cavalry_cover_attack_mult=0.75,
        friction_prob=0.04,
        morale_shock_mult=1.0,
        culmination_dist=9,
        supply_range=11,
        max_turns=30,
    ),
    "kleinkrieg": DoctrineConfig(
        key="kleinkrieg",
        name="Kleinkrieg (Villages & Squares)",
        description="Dense woods and villages where defense is the stronger form: Cavalry stalls against Squares; Line & Tirailleurs dominate.",
        cover_frac=0.44,
        ridge_frac=0.05,
        n_supply_nodes=2,
        roster=(3, 1, 1, 1, 3),
        cover_defense=0.45,
        cavalry_cover_attack_mult=0.40,
        cavalry_cover_move_cost=3,
        square_vs_cavalry_def=0.35,
        tirailleur_cover_bonus=1.45,
        friction_prob=0.08,
        morale_shock_mult=1.15,
        max_turns=32,
    ),
    "nebel_vedettes": DoctrineConfig(
        key="nebel_vedettes",
        name="Nebel & Vedettes (1806 Deep Fog)",
        description="Heavy Fog of War blinds main corps: Hussar vedette screens, spotted Artillery, and flank morale shock decide the battle.",
        cover_frac=0.18,
        ridge_frac=0.14,
        n_supply_nodes=2,
        roster=(2, 2, 2, 3, 1),
        base_vision_penalty=1,
        hussar_vision=5,
        hussar_move=5,
        artillery_range=4,
        artillery_attack=6.5,
        friction_prob=0.08,
        morale_shock_mult=1.40,
        flank_attack_mult=1.40,
        pursuit_shaken_mult=1.60,
        max_turns=30,
    ),
    "kulminationspunkt": DoctrineConfig(
        key="kulminationspunkt",
        name="Kulminationspunkt (1812 Winter)",
        description="Severe courier Friction and short Magazine reach: overextended offensives collapse past the culminating point.",
        cover_frac=0.18,
        ridge_frac=0.10,
        n_supply_nodes=4,
        roster=(3, 2, 1, 2, 1),
        friction_prob=0.18,
        morale_shock_mult=1.50,
        culmination_dist=4,
        supply_range=6,
        out_of_supply_attrition=1.6,
        out_of_supply_attack_mult=0.45,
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
        raise KeyError(f"Unknown campaign {doctrine!r}; choose from {list(THEATERS)}") from exc
