"""Paired river-layout diagnostic with independent perception and decision queries."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from clausewitz.doctrine import THEATER_ORDER, Terrain
from clausewitz.game import WargameEnv
from clausewitz.hexgrid import COLS, ROWS
from clausewitz.llm.commander import HierarchicalStaffAgent, RuleBasedStaffBackend
from clausewitz.llm.evaluation import checkpoint_info, runtime_versions
from clausewitz.llm.grpo_cl import score_group
from clausewitz.llm.prompting import parse_operational_order
from clausewitz.llm.vision import (
    VISION_SYSTEM_PROMPT, MLXVLMStaffBackend, VisionStaffAgent, render_tactical_map,
)
from clausewitz.maps import board_shape_mask

LAYOUTS = {"split": "aspern_essling", "center": "berezina"}
QUESTION = (
    "Look at the horizontal band of blue river hexagons across the middle two rows. "
    "Where are the non-blue gaps in that band? Reply with exactly CENTER for a single "
    "central opening or SPLIT for two separated openings on the left and right."
)
REVERSED_QUESTION = (
    "Look at the horizontal band of blue river hexagons across the middle two rows. "
    "Where are the non-blue gaps in that band? Reply with exactly SPLIT for two separated "
    "openings on the left and right or CENTER for a single central opening."
)


def perception_controls(backend, directory, seed):
    """Cross river brightness with answer order on the same sixteen images."""
    results = []
    questions = {"center_first": QUESTION, "split_first": REVERSED_QUESTION}
    with tempfile.TemporaryDirectory() as tmp:
        for i, theater in enumerate(THEATER_ORDER):
            for side in (0, 1):
                pair_seed = seed + 2 * i + side
                for label, env in make_pair(theater, pair_seed, side).items():
                    for bright in (False, True):
                        image = render_tactical_map(env, side, Path(tmp) / "board.png",
                                                    bright_river=bright)
                        answers = {
                            name: backend.generate_with_image(
                                "Read the hex grid.", question, image, max_tokens=8, temperature=0
                            ).strip().lower()
                            for name, question in questions.items()
                        }
                        results.append({
                            "seed": pair_seed, "label": label, "bright": bright,
                            "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
                            **answers,
                        })
    (directory / "controls.json").write_text(json.dumps(
        {"questions": questions, "results": results}, indent=2
    ))
    for bright in (False, True):
        for name in questions:
            rows = [r for r in results if r["bright"] == bright]
            print("bright", bright, name, sum(r["label"] == r[name] for r in rows), "/", len(rows))


def make_pair(theater: str, seed: int, side: int) -> dict[str, WargameEnv]:
    """Change only the crossing mask. Never move depots, units or other terrain."""
    band = slice((ROWS // 2 - 1) * COLS, (ROWS // 2 + 1) * COLS)
    rng = np.random.default_rng(seed)
    for _ in range(100):
        base = WargameEnv(theater, seed=int(rng.integers(1 << 30)), board_shape="austerlitz")
        if not np.any(base.terrain[band] == Terrain.DEPOT) and np.all(base.occ[band] < 0):
            break
    else:
        raise RuntimeError("Could not find a vacant center band")

    placements = [(u.owner, u.utype, u.pos) for u in base.units]
    worlds = {}
    for label, shape in LAYOUTS.items():
        env = deepcopy(base)
        playable = board_shape_mask(shape)
        env.terrain[band] = np.where(playable[band], Terrain.OPEN, Terrain.VOID)
        env.board_shape = shape
        env.layout = replace(env.layout, board_shape=shape, playable=playable, terrain=env.terrain.copy())
        env.setup_scenario(placements, current_player=side)
        worlds[label] = env
    return worlds


def paired_benefit(scores: dict[str, dict[str, float]]) -> float:
    """Rows are actual worlds, columns are the images that elicited each choice."""
    return 0.5 * (
        (scores["center"]["center"] - scores["center"]["split"])
        + (scores["split"]["split"] - scores["split"]["center"])
    )


def probe_pair(agent, theater, seed, side, rollouts):
    worlds = make_pair(theater, seed, side)
    player = "BLUE (South)" if side == 0 else "RED (North)"
    brief = f"Campaign: {worlds['center'].doctrine.name}. Turn 1. Side: {player}. Issue one order."
    perception, choices, hashes = {}, {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for label, env in worlds.items():
            image = render_tactical_map(env, side, Path(tmp) / "board.png")
            hashes[label] = hashlib.sha256(image.read_bytes()).hexdigest()
            perception[label] = agent.backend.generate_with_image(
                "Read the hex grid.", QUESTION, image, max_tokens=8, temperature=0
            ).strip().lower()
            choices[label] = agent.backend.generate_with_image(
                VISION_SYSTEM_PROMPT, brief, image, max_tokens=agent.max_tokens, temperature=0
            )
    if len(set(hashes.values())) != 2:
        raise ValueError("The intervention did not change the image")
    # With greedy decoding, the same brief without a map produces one choice for both states.
    choices["blind"] = agent.backend.generate(
        VISION_SYSTEM_PROMPT, brief, max_tokens=agent.max_tokens, temperature=0
    )
    orders = {label: parse_operational_order(raw) for label, raw in choices.items()}
    record = {
        "theater": theater, "seed": seed, "side": side, "brief": brief, "image_sha256": hashes,
        "perception": perception,
        "orders": {k: [o.posture, o.sector, o.priority] if o.valid_format else None
                   for k, o in orders.items()},
    }
    if not all(o.valid_format for o in orders.values()):
        return {**record, "excluded": "invalid_order"}
    return {**record, **score_pair(worlds, side, choices, agent, seed, rollouts)}


def score_pair(worlds, side, choices, agent, seed, rollouts):
    scores, outcomes = {}, {}
    for label, env in worlds.items():
        samples, _ = score_group(env, side, choices.values(), agent, seed + 10000, 0, rollouts)
        scores[label] = {k: (sample["reward"] + 1) / 2 for k, sample in zip(choices, samples)}
        outcomes[label] = {k: sample["outcomes"] for k, sample in zip(choices, samples)}
    return {"scores": scores, "outcomes": outcomes, "benefit": paired_benefit(scores)}


def verify_probe(directory: Path, checkpoint: Path) -> dict:
    """Replay all valid decisions on both layouts, checking individual simulator outcomes."""
    config = json.loads((directory / "config.json").read_text())
    if config["sha256"] != checkpoint_info(checkpoint)["sha256"]:
        raise ValueError("Wrong executor checkpoint")
    agent = HierarchicalStaffAgent(RuleBasedStaffBackend(), checkpoint)
    correct = both = changed = excluded = 0
    matched, swapped, blind = [], [], []
    for i, theater in enumerate(THEATER_ORDER):
        for side in (0, 1):
            seed = config["seed"] + 2 * i + side
            record = json.loads((directory / f"{theater}_{side}.json").read_text())
            if (record["theater"], record["side"], record["seed"]) != (theater, side, seed):
                raise ValueError("Unexpected probe schedule")
            hits = sum(record["perception"][label] == label for label in LAYOUTS)
            correct += hits
            both += hits == 2
            orders = record["orders"]
            if set(orders) != {*LAYOUTS, "blind"}:
                raise ValueError("Missing probe condition")
            if None in orders.values():
                if record.get("excluded") != "invalid_order" or "scores" in record:
                    raise ValueError("Incorrect exclusion")
                excluded += 1
                continue
            changed += orders["center"] != orders["split"]
            choices = {}
            for key, fields in orders.items():
                obj = dict(zip(("posture", "sector", "priority"), fields, strict=True))
                choices[key] = f"<order>{json.dumps(obj)}</order>"
            result = score_pair(make_pair(theater, seed, side), side, choices, agent,
                                seed, config["rollouts"])
            if "excluded" in record or any(record[k] != v for k, v in result.items()):
                raise ValueError(f"Probe replay diverged for {theater} side {side}")
            for actual, other in (("split", "center"), ("center", "split")):
                row = result["scores"][actual]
                matched.append(row[actual])
                swapped.append(row[other])
                blind.append(row["blind"])
    summary = {"pairs": 2 * len(THEATER_ORDER), "correct_images": correct,
               "both_correct": both, "excluded": excluded, "changed_orders": changed}
    if matched:
        summary.update(matched=float(np.mean(matched)), swapped=float(np.mean(swapped)),
                       blind=float(np.mean(blind)), benefit=float(np.mean(matched) - np.mean(swapped)))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mlx-community/Qwen3.5-4B-MLX-4bit")
    parser.add_argument("--checkpoint", type=Path, default=Path("results/checkpoints/champion_ppo_seed42.pt"))
    parser.add_argument("--seed", type=int, default=77120)
    parser.add_argument("--rollouts", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=Path("results/phase1/river"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify", action="store_true", help="Replay recorded choices on CPU")
    modes.add_argument("--controls", action="store_true", help="Probe answer order and river brightness only")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.verify:
        print(json.dumps(verify_probe(args.output_dir, args.checkpoint), indent=2))
        return
    if args.rollouts < 1:
        parser.error("--rollouts must be positive")
    meta = {
        **checkpoint_info(args.checkpoint), "model": args.model, "versions": runtime_versions(),
        "seed": args.seed, "rollouts": args.rollouts, "question": QUESTION,
        "temperature": 0, "max_tokens": 160, "order_prompt": VISION_SYSTEM_PROMPT,
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "config.json").write_text(json.dumps(meta, indent=2))
    backend = MLXVLMStaffBackend(model_id=args.model)
    if args.controls:
        perception_controls(backend, args.output_dir, args.seed)
        return
    agent = VisionStaffAgent(backend, corps_checkpoint=args.checkpoint, max_tokens=meta["max_tokens"])
    for i, theater in enumerate(THEATER_ORDER):
        for side in (0, 1):
            record = probe_pair(agent, theater, args.seed + 2 * i + side, side, args.rollouts)
            path = args.output_dir / f"{theater}_{side}.json"
            path.write_text(json.dumps(record, indent=2))
            print(theater, side, record["perception"], record.get("benefit", "excluded"), flush=True)


if __name__ == "__main__":
    main()
