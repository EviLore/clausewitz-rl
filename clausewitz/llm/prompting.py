"""Clausewitzian General Staff operational briefing serialization and order parsing.

Designed for open-weight reasoning models (Qwen3-1.7B / Qwen3-4B / Qwen3.5-4B) acting as
a once-per-turn General Staff (*Auftragstaktik*) issuing high-level operational directives
to a fast Corps executor (`HexPolicyNet` or combined-arms heuristic).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import numpy as np

from clausewitz.doctrine import UNIT_CODES, UnitType
from clausewitz.game import WargameEnv
from clausewitz.hexgrid import COLS, DISTANCE, to_rowcol
from clausewitz.maps import BOARD_SHAPES, DEFAULT_BOARD_SHAPE

OPERATIONAL_POSTURES: tuple[str, ...] = (
    "ASSAULT_HQ",       # Concentrate maximum combat power toward enemy Command HQ
    "FLANK_ENVELOP",    # Sweep cavalry & mobile corps around the chosen flank sector
    "DEFEND_SQUARE",    # Hold ground, form Infantry Squares, rally shaken corps
    "MAGAZINE_RAID",    # Prioritize capturing enemy supply magazines & severing lines
    "ARTILLERY_PREP",   # Screen with Hussars/Infantry while bombarding from ridges
    "CONSOLIDATE",      # Regroup within Magazine reach to respect the Culminating Point
)

OPERATIONAL_SECTORS: tuple[str, ...] = ("WEST", "CENTER", "EAST")

OPERATIONAL_PRIORITIES: tuple[str, ...] = (
    "INFANTRY",
    "CAVALRY",
    "ARTILLERY",
    "HUSSAR",
    "TIRAILLEUR",
    "BALANCED",
)

SYSTEM_PROMPT = """You are a Napoleonic Chief of Staff grounded in Carl von Clausewitz's *On War* (1832).
At the start of each turn, analyze the Fog-of-War operational briefing (doctrine, terrain, board shape, supply reach, moral forces, and spotted enemy corps) and issue ONE mission-type operational order (*Auftragstaktik*) for your corps commanders.

Think briefly inside <think>...</think> (2-4 concise sentences), then output a single JSON object inside <order>...</order> with exact keys:
- "posture": one of ["ASSAULT_HQ", "FLANK_ENVELOP", "DEFEND_SQUARE", "MAGAZINE_RAID", "ARTILLERY_PREP", "CONSOLIDATE"]
- "sector": one of ["WEST", "CENTER", "EAST"] (main effort / Schwerpunkt flank)
- "priority": one of ["INFANTRY", "CAVALRY", "ARTILLERY", "HUSSAR", "TIRAILLEUR", "BALANCED"]

Example:
<think>Enemy Cuirassiers threaten our eastern flank while their magazine is lightly guarded. Hold our center line in Square and sweep Hussars east to raid their supply line.</think>
<order>{"posture": "MAGAZINE_RAID", "sector": "EAST", "priority": "HUSSAR"}</order>"""


@dataclass(frozen=True)
class OperationalOrder:
    posture: str = "ASSAULT_HQ"
    sector: str = "CENTER"
    priority: str = "BALANCED"
    thinking: str = ""
    valid_format: bool = True
    raw_text: str = ""


def _sector_name(col: int) -> str:
    if col <= 3:
        return "WEST"
    if col >= 8:
        return "EAST"
    return "CENTER"


def serialize_staff_briefing(
    env: WargameEnv,
    player: int | None = None,
    *,
    strict_fog: bool = True,
) -> str:
    """Serialize the Fog-of-War battlefield into a concise Clausewitzian Staff Briefing."""
    p = env.current_player if player is None else int(player)
    other = 1 - p
    cfg = env.doctrine
    shape_spec = BOARD_SHAPES.get(env.layout.board_shape, BOARD_SHAPES[DEFAULT_BOARD_SHAPE])

    vis_units = env.visible_units(p)
    vis_map = env.visibility_map(p)
    playable_count = max(int((env.terrain != 4).sum()), 1)
    vis_pct = int(round(100.0 * float(vis_map.sum()) / playable_count))

    own_hq = env.layout.hq[p]
    enemy_hq = env.layout.hq[other]
    ohq_r, ohq_c = to_rowcol(own_hq)
    ehq_r, ehq_c = to_rowcol(enemy_hq)

    friendly = [u for u in env.units if u.alive and u.owner == p]
    spotted = [u for u in env.units if u.alive and u.owner == other and vis_units[u.uid]]

    def _fmt_unit(u) -> str:
        r, c = to_rowcol(u.pos)
        flags = []
        if u.is_shaken:
            flags.append("SHAKEN")
        if u.in_square:
            flags.append("SQUARE")
        if not u.in_supply:
            flags.append("NO_SUP")
        flag_str = f" [{' '.join(flags)}]" if flags else ""
        return f"{UNIT_CODES[u.utype]}@({r},{c},{_sector_name(c)}) hp={u.hp:.1f}/{u.max_hp:.0f} mor={int(u.morale*100)}%{flag_str}"

    mag_lines = []
    for h in env.layout.supply_nodes:
        r, c = to_rowcol(h)
        own = env.depot_owner[h]
        owner_lbl = "OURS" if own == p else ("ENEMY" if own == other else "NEUTRAL")
        mag_lines.append(f"({r},{c},{_sector_name(c)}:{owner_lbl})")

    # Check if enemy threatens our HQ
    hq_alert = ""
    hq_occ = env.unit_at(own_hq)
    if hq_occ is not None and hq_occ.owner == other:
        hq_alert = "CRITICAL: ENEMY OCCUPIES OUR HQ — RECAPTURE IMMEDIATELY!"
    elif any(DISTANCE[e.pos, own_hq] <= 2 for e in spotted):
        hq_alert = "WARNING: Enemy forces within 2 hexes of our Command HQ."

    if strict_fog:
        enemy_max_hp = sum(u.max_hp for u in env.units if u.owner == other) or 1.0
        enemy_hp_pct = int((sum(u.hp for u in spotted) / enemy_max_hp) * 100)
        enemy_mor_pct = int((sum(u.morale for u in spotted) / len(spotted)) * 100) if spotted else 0
        enemy_bal = f"Spotted Enemy HP={enemy_hp_pct}% Morale={enemy_mor_pct}% Mags={int(env.node_share(other)*100)}%"
    else:
        enemy_bal = (
            f"Enemy HP={int(env.hp_fraction(other)*100)}% Morale={int(env.mean_morale(other)*100)}% "
            f"Mags={int(env.node_share(other)*100)}%"
        )

    lines = [
        f"CAMPAIGN: {cfg.name}",
        f"BATTLE SITE: {shape_spec.name} — {shape_spec.description}",
        f"DOCTRINE: friction={int(cfg.friction_prob*100)}% culmination_dist={cfg.culmination_dist} "
        f"supply_range={cfg.supply_range} cover_def={cfg.cover_defense:.2f} "
        f"cav_cover_mult={cfg.cavalry_cover_attack_mult:.2f} attrition={cfg.out_of_supply_attrition:.1f}",
        f"TURN: {env.turn}/{cfg.max_turns} | SIDE: {'BLUE(South->North)' if p == 0 else 'RED(North->South)'} | VISIBILITY: {vis_pct}%",
        f"BALANCE: Our HP={int(env.hp_fraction(p)*100)}% Morale={int(env.mean_morale(p)*100)}% Mags={int(env.node_share(p)*100)}% | "
        f"{enemy_bal}",
        f"HQs: Own=({ohq_r},{ohq_c},{_sector_name(ohq_c)}) Enemy=({ehq_r},{ehq_c},{_sector_name(ehq_c)}) | MAGAZINES: {', '.join(mag_lines) or 'none'}",
    ]
    if hq_alert:
        lines.append(hq_alert)
    lines.append("FRIENDLY CORPS: " + ("; ".join(_fmt_unit(u) for u in friendly) or "none"))
    lines.append("SPOTTED ENEMIES: " + ("; ".join(_fmt_unit(u) for u in spotted) or "none visible in Fog of War"))
    lines.append("Issue your <think> analysis and <order> JSON directive for this turn.")
    return "\n".join(lines)


_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_ORDER_RE = re.compile(r"<order>(.*?)</order>", re.DOTALL | re.IGNORECASE)
_JSON_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def parse_operational_order(text: str) -> OperationalOrder:
    """Parse ``<think>...</think><order>{...}</order>`` into a validated ``OperationalOrder``."""
    think_m = _THINK_RE.search(text)
    thinking = think_m.group(1).strip() if think_m else ""

    order_m = _ORDER_RE.search(text)
    json_blob = order_m.group(1).strip() if order_m else ""
    if not json_blob:
        jm = _JSON_RE.search(text)
        json_blob = jm.group(0) if jm else ""

    if not json_blob:
        return OperationalOrder(thinking=thinking, valid_format=False, raw_text=text)

    try:
        obj = json.loads(json_blob)
    except json.JSONDecodeError:
        return OperationalOrder(thinking=thinking, valid_format=False, raw_text=text)

    if not isinstance(obj, dict):
        return OperationalOrder(thinking=thinking, valid_format=False, raw_text=text)

    raw_posture = str(obj.get("posture", "")).upper().strip()
    raw_sector = str(obj.get("sector", "")).upper().strip()
    raw_priority = str(obj.get("priority", "BALANCED")).upper().strip()

    valid = (
        order_m is not None
        and raw_posture in OPERATIONAL_POSTURES
        and raw_sector in OPERATIONAL_SECTORS
        and raw_priority in OPERATIONAL_PRIORITIES
    )
    posture = raw_posture if raw_posture in OPERATIONAL_POSTURES else "ASSAULT_HQ"
    sector = raw_sector if raw_sector in OPERATIONAL_SECTORS else "CENTER"
    priority = raw_priority if raw_priority in OPERATIONAL_PRIORITIES else "BALANCED"

    return OperationalOrder(
        posture=posture,
        sector=sector,
        priority=priority,
        thinking=thinking,
        valid_format=valid,
        raw_text=text,
    )
