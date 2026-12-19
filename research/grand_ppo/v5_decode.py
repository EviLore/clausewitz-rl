"""Matched zero-search factor interventions on the two frozen v5 policies."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from research.independent_v2.scenarios import engine_sha256

from .v3 import JOBS
from .v3_eval import HOLDOUT_SEEDS, VAL_SEEDS, _load_v3_model
from .v3_train import play_episodes, summarize_records
from .vec_env import VecGrandEnv

FACTORS = ("corps", "mode", "waypoint")
FITS = (42, 137)
ALL = 7
PANELS = {"screen": (HOLDOUT_SEEDS, 101), "repeat": (VAL_SEEDS, 202)}
BASE = Path(__file__).with_name("results_v5.json")
ROOT = Path("results/grand_ppo_v5")


class Decoder(torch.nn.Module):
    """Bit i keeps sampling decision i. Inactive orders still use the policy's masks."""

    def __init__(self, policy, mask):
        super().__init__()
        if type(mask) is not int or mask not in range(8):
            raise ValueError("Unknown sampling mask")
        self.policy = policy
        self.mask = mask

    def forward(self, state, persistent, *, sample):
        if persistent:
            raise ValueError("Only single-turn v5 policies are eligible")

        def select(logits, order, factor):
            if not 0 <= factor < len(FACTORS):
                raise ValueError("Unexpected order factor")
            if self.mask & (1 << factor):
                return sample(logits, order, factor)
            return logits.argmax(dim=-1)

        return self.policy(state, False, sample=select)


def cell(vec, model, panel, mask):
    seeds, draw = PANELS[panel]
    decoder = Decoder(model, mask).eval()
    records = []
    for start in range(0, len(seeds), 2):
        _, rows = play_episodes(
            vec,
            decoder,
            "waypoint-turn",
            seeds[start : start + 2],
            training=False,
            policy_seed=draw,
            deterministic=False,
        )
        records.extend(rows)
    return records


def endpoint(rows, entry, mask):
    reference = entry["holdout_stoch" if mask else "holdout_det"]
    metrics = summarize_records(rows, include_per_game=False)
    return [k for k, v in metrics.items() if v != reference[k]]


def check_cell(cell: dict, panel: str, sd: int, mask: int, base: dict) -> list[dict]:
    seeds, draw = PANELS[panel]
    entry = base["models_holdout"][f"v5_s{sd}_ppo_best"]
    expected = {
        "panel": panel,
        "fit": sd,
        "mask": mask,
        "seeds": seeds,
        "policy_seed": draw,
        "engine_sha256": base["engine_sha256"],
        "weights_sha256": entry["weights_sha256"],
    }
    if {k: v for k, v in cell.items() if k != "games"} != expected:
        raise ValueError(f"Wrong panel, checkpoint or stream for {panel}/{sd}/{mask}")
    rows = cell["games"]
    keys = [(seed, site, side) for seed in seeds for site, side in JOBS]
    if [(g["seed"], g["site"], g["side"]) for g in rows] != keys:
        raise ValueError("Missing, reordered or duplicated campaign")
    for row in rows:
        turns = row["turns"]
        if not (
            turns > 0
            and turns == row["decisions"]
            and row["review_intervals"] == [turns, 0, 0, 0]
            and row["vs_staff"] is True
            and row["opponent_id"] is None
            and row["reward"] in (-1, 0, 1)
            and row["margin"] == row["own_score"] - row["opp_score"]
            and isinstance(row["collapsed"], bool)
            and row["standing"] is (not row["collapsed"])
            and 0 <= row["empty_turns"] <= turns
            and 0 <= row["objectives"] <= row["targeted"] <= row["orders"]
            and turns - row["empty_turns"] <= row["orders"] <= 4 * (turns - row["empty_turns"])
        ):
            raise ValueError("Inconsistent game outcome or budget")
    if panel == "screen" and mask in (0, ALL):
        mismatches = endpoint(rows, entry, mask)
        if mismatches:
            raise ValueError(f"Does not reproduce v5 endpoint {sd}/{mask}: {mismatches}")
    return rows


def select_factor(screen):
    def reduction(index):
        return sum(
            sum(r["collapsed"] for r in screen[sd][ALL])
            - sum(r["collapsed"] for r in screen[sd][ALL ^ (1 << index)])
            for sd in FITS
        )

    return max(range(len(FACTORS)), key=reduction)


def run(out, root=ROOT, screen_masks=None):
    torch.set_num_threads(1)
    base = json.loads(BASE.read_text())
    if base["engine_sha256"] != engine_sha256():
        raise ValueError("Engine differs from the v5 baseline")
    entries = {sd: base["models_holdout"][f"v5_s{sd}_ppo_best"] for sd in FITS}
    models = {}
    for sd, entry in entries.items():
        policy, cfg, sha = _load_v3_model(root / entry["checkpoint"])
        if (
            sha != entry["weights_sha256"]
            or cfg["arm"] != "waypoint-turn"
            or entry["is_imitation_control"]
        ):
            raise ValueError("Unexpected v5 checkpoint")
        models[sd] = policy

    out.mkdir(parents=True, exist_ok=True)
    screen = {sd: {} for sd in FITS}
    with VecGrandEnv(2 * len(JOBS)) as vec:
        for panel, (seeds, draw) in PANELS.items():
            if panel == "screen":
                masks = screen_masks or [ALL, 0, 6, 5, 3, 1, 2, 4]
            elif screen_masks:
                return
            else:
                masks = [ALL, ALL ^ (1 << select_factor(screen)), 0]
            for mask in masks:
                for sd, model in models.items():
                    path = out / f"{panel}-{sd}-{mask}.json"
                    header = {
                        "panel": panel,
                        "fit": sd,
                        "mask": mask,
                        "seeds": seeds,
                        "policy_seed": draw,
                        "weights_sha256": entries[sd]["weights_sha256"],
                        "engine_sha256": engine_sha256(),
                    }
                    if path.exists():
                        saved = json.loads(path.read_text())
                        rows = check_cell(saved, panel, sd, mask, base)
                    else:
                        rows = cell(vec, model, panel, mask)
                        for row in rows:
                            row.pop("order_counts")
                        tmp = path.with_suffix(f".{os.getpid()}.tmp")
                        result = {**header, "games": rows}
                        check_cell(result, panel, sd, mask, base)
                        tmp.write_text(json.dumps(result, allow_nan=False))
                        try:
                            os.link(tmp, path)
                        except FileExistsError:
                            if json.loads(path.read_text()) != result:
                                raise ValueError(f"Inconsistent concurrent results for {path}")
                        finally:
                            tmp.unlink()
                    if panel == "screen":
                        screen[sd][mask] = rows
                    print(
                        panel,
                        sd,
                        mask,
                        sum(r["collapsed"] for r in rows),
                        sum((r["reward"] + 1) / 2 for r in rows),
                        flush=True,
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--screen-masks",
        type=int,
        choices=range(8),
        nargs="+",
        help="Run just these exploratory cells, then stop before selection",
    )
    args = parser.parse_args()
    run(args.out, screen_masks=args.screen_masks)
