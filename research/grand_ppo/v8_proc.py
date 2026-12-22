"""Procedural 64x64 theater environment wrapper for Grand ExIt v8 (Stage D).

Uses additive `v8_proc_worker.cjs` + `v8_proc_maps.cjs` so ZERO files under `docs/grand/`
or `clausewitz/grand.py` are modified (keeping downstream vendor/SHA256SUMS byte-for-byte intact).

Strictly disjoint procedural theater seed allocation:
  - Training theaters (16, 4/archetype):  5101..5104, 5201..5204, 5301..5304, 5401..5404
  - Validation theaters (4, 1/archetype): 6101, 6201, 6301, 6401
  - Clausewitz benchmark dev/holdout panels (NEVER used in training/val): 7100..7499
"""

from __future__ import annotations

import copy
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from clausewitz.grand import GrandEnv

from .vec_env import EnvSlot, VecGrandEnv

_PROC_WORKER = Path(__file__).resolve().parent / "v8_proc_worker.cjs"

PROC_ARCHETYPES = ("river_line", "twin_ridges", "crossroads_fort", "valley_corridor")

PROC_TRAIN_SITES: tuple[str, ...] = (
    "proc_river_line_5101",
    "proc_river_line_5102",
    "proc_river_line_5103",
    "proc_river_line_5104",
    "proc_twin_ridges_5201",
    "proc_twin_ridges_5202",
    "proc_twin_ridges_5203",
    "proc_twin_ridges_5204",
    "proc_crossroads_fort_5301",
    "proc_crossroads_fort_5302",
    "proc_crossroads_fort_5303",
    "proc_crossroads_fort_5304",
    "proc_valley_corridor_5401",
    "proc_valley_corridor_5402",
    "proc_valley_corridor_5403",
    "proc_valley_corridor_5404",
)

PROC_VAL_SITES: tuple[str, ...] = (
    "proc_river_line_6101",
    "proc_twin_ridges_6201",
    "proc_crossroads_fort_6301",
    "proc_valley_corridor_6401",
)

# Disjoint Clausewitz benchmark dev theaters (read-only zero-shot evaluation only; NEVER trained on!)
PROC_BENCH_DEV_SITES: tuple[str, ...] = (
    "proc_river_line_7104",
    "proc_river_line_7101",
    "proc_twin_ridges_7201",
    "proc_twin_ridges_7202",
    "proc_crossroads_fort_7306",
    "proc_crossroads_fort_7301",
    "proc_valley_corridor_7405",
    "proc_valley_corridor_7408",
)


def assert_disjoint_proc_theaters() -> None:
    s_tr = set(PROC_TRAIN_SITES)
    s_va = set(PROC_VAL_SITES)
    s_bn = set(PROC_BENCH_DEV_SITES)
    if (s_tr & s_va) or (s_tr & s_bn) or (s_va & s_bn):
        raise AssertionError("Procedural theater splits overlap")
    for site in s_tr | s_va:
        num = int(site.rsplit("_", 1)[-1])
        if 7000 <= num < 8000:
            raise AssertionError(f"Reserved benchmark theater seed leaked into train/val: {site}")


class ProcGrandEnv(GrandEnv):
    """Persistent Node worker supporting both historical and `proc_*` 64x64 theaters."""

    def __init__(self) -> None:
        if not _PROC_WORKER.is_file():
            raise FileNotFoundError(f"Missing procedural worker: {_PROC_WORKER}")
        self._proc = subprocess.Popen(
            ["node", str(_PROC_WORKER)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        self.terrain: dict[str, Any] = {}
        self.last_issued: list[list[dict[str, Any]]] = [[], []]


class ProcVecGrandEnv(VecGrandEnv):
    """Vectorized persistent pool backed by ProcGrandEnv (historical + procedural 64x64)."""

    def __init__(self, n_envs: int, max_workers: int | None = None, *, legacy_weather: bool = False) -> None:
        self.n_envs = int(n_envs)
        self.legacy_weather = bool(legacy_weather)
        self._pool = ThreadPoolExecutor(max_workers=max_workers or min(n_envs, 16))
        self.slots = [EnvSlot(env=ProcGrandEnv()) for _ in range(self.n_envs)]


def evaluate_vs_staff_sites(
    model,
    arm: str,
    sites: tuple[str, ...] | list[str],
    seeds: list[int],
    *,
    deterministic: bool = False,
    policy_seed: int = 101,
    belief_mode: str = "intact",
    vec: ProcVecGrandEnv | None = None,
) -> dict[str, Any]:
    """Evaluate a model vs native `staff` across an arbitrary list of historical/procedural sites."""
    from .v3_train import play_episodes

    jobs = [(site, side) for site in sites for side in (0, 1)]
    own_vec = vec is None or vec.n_envs < len(jobs)
    pool = ProcVecGrandEnv(len(jobs)) if own_vec else vec
    per_game: list[dict[str, Any]] = []
    orig_dev = next(model.parameters()).device
    was_train = model.training
    try:
        cpu_m = copy.deepcopy(model).to("cpu").eval() if orig_dev.type != "cpu" else model.eval()
        for sd in seeds:
            _, recs = play_episodes(
                pool,
                cpu_m,
                arm,
                [sd],
                training=False,
                policy_seed=policy_seed,
                deterministic=deterministic,
                belief_mode=belief_mode,
                jobs_override=jobs,
            )
            per_game.extend(recs)
    finally:
        if orig_dev.type == "cpu":
            model.train(was_train)
        if own_vec:
            pool.close()

    by_site: dict[str, dict[str, Any]] = {}
    for site in sites:
        rows = [r for r in per_game if r["site"] == site]
        by_site[site] = {
            "games": len(rows),
            "score": round(float(np.mean([(r["reward"] + 1.0) / 2.0 for r in rows])), 4),
            "mean_margin": round(float(np.mean([r["margin"] for r in rows])), 2),
            "lost_org_rate": round(float(np.mean([1.0 if r["collapsed"] else 0.0 for r in rows])), 4),
        }

    by_arch: dict[str, float] = {}
    for arch in PROC_ARCHETYPES:
        arows = [r for r in per_game if r["site"].startswith(f"proc_{arch}_")]
        if arows:
            by_arch[arch] = round(float(np.mean([(r["reward"] + 1.0) / 2.0 for r in arows])), 4)

    return {
        "games": len(per_game),
        "sites": list(sites),
        "seeds": list(seeds),
        "deterministic": deterministic,
        "score": round(float(np.mean([(r["reward"] + 1.0) / 2.0 for r in per_game])), 4),
        "mean_margin": round(float(np.mean([r["margin"] for r in per_game])), 2),
        "lost_org_rate": round(float(np.mean([1.0 if r["collapsed"] else 0.0 for r in per_game])), 4),
        "by_site": by_site,
        "by_archetype": by_arch,
        "per_game": per_game,
    }
