"""Disjoint 64x64 scenario pools, provenance digests, and seat-specific terminal outcome helpers.

Enforces strict separation between training seeds, development/validation seeds,
and never-consulted final test seeds across both `research/independent_v2` and
`research/grand_ppo`.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

ENGINE_PATH = Path(__file__).resolve().parents[2] / "docs" / "grand" / "engine.js"

# Strictly disjoint seed pools (zero overlap by construction & asserted in CI):
GRAND_PPO_TRAIN_START = 100001
GRAND_PPO_TRAIN_END = 199999

V2_JOINT_TRAIN_START = 200001
V2_JOINT_TRAIN_END = 249999

V2_CL_TRAIN_START = 250001
V2_CL_TRAIN_END = 299999

# Development / validation panel (used for model selection, ablations, checkpoint re-eval)
DEV_EVAL_SEEDS: tuple[int, ...] = tuple(range(82001, 82017))

# Locked final test panel — NEVER consult during hyperparameter tuning or checkpoint selection!
LOCKED_TEST_SEEDS: tuple[int, ...] = tuple(range(92001, 92017))


def engine_sha256() -> str:
    return hashlib.sha256(ENGINE_PATH.read_bytes()).hexdigest()


def assert_disjoint_panels(**named_seed_sets: Iterable[int]) -> None:
    """Raise ValueError if any two named seed panels share any seed."""
    materialized = {name: set(int(s) for s in seeds) for name, seeds in named_seed_sets.items()}
    names = list(materialized.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = sorted(materialized[names[i]] & materialized[names[j]])
            if overlap:
                raise ValueError(
                    f"Seed panel overlap between {names[i]!r} and {names[j]!r}: "
                    f"{overlap[:10]} (total={len(overlap)})"
                )


def seat_collapse_flags(terminal_obs: dict, side: int) -> tuple[bool, bool]:
    """Return `(lost_organization, own_army_broken)` strictly for `side`.

    On terminal turns `engine.js` returns BOTH sides in `strategy.armies`, so
    checking `any(a.brokenAt)` without filtering `a.side == side` falsely marks
    both seats collapsed whenever either side breaks.
    """
    side = int(side)
    res_sides = terminal_obs["strategy"]["result"]["sides"]
    lost_org = not bool(res_sides[side]["standing"])
    armies = terminal_obs["strategy"]["armies"]
    own_broken = any(
        int(ar.get("side", -1)) == side and ar.get("brokenAt") is not None
        for ar in armies
    )
    return lost_org, own_broken
