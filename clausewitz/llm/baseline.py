"""Run a frozen, paired Qwen3.5 baseline. Saves each completed campaign independently."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.game import WargameEnv
from clausewitz.llm.commander import HierarchicalStaffAgent, RuleBasedStaffBackend
from clausewitz.llm.evaluation import checkpoint_info, evaluate_staff_on_theater, runtime_versions
from clausewitz.llm.prompting import OperationalOrder
from clausewitz.llm.vision import MLXVLMStaffBackend, VISION_SYSTEM_PROMPT, VisionStaffAgent
from clausewitz.opponents import TacticalBot


def replay_game(agent, game):
    """Reproduce a recorded outcome on CPU from orders, without loading the VLM."""
    world = WargameEnv(game["theater"], seed=game["world_seed"], board_shape="random")
    if world.layout.board_shape != game["site"]:
        raise ValueError("Recorded board does not match the world seed")
    agent = agent.for_episode(game["executor_seed"])
    opponent = TacticalBot(aggression=1.0, noise=0.10, seed=game["opponent_seed"])
    orders = iter(game["orders"])
    turn = None
    while not world.done:
        if world.current_player == game["side"]:
            if world.turn != turn:
                record = next(orders, None)
                if record is None or record["turn"] != world.turn:
                    raise ValueError(f"Missing decision for turn {world.turn}")
                turn = world.turn
                order = OperationalOrder(record["posture"], record["sector"], record["priority"])
            world.step(agent.act_with_order(world, order))
        else:
            world.step(opponent.act(world))
    if next(orders, None) is not None or (world.outcome(game["side"]) + 1) / 2 != game["score"]:
        raise ValueError("Replay diverged from recorded game")


def verify_baseline(directory: Path, checkpoint: Path) -> dict:
    """Check both seats, both modalities and the full seed schedule before summarizing."""
    config = json.loads((directory / "config.json").read_text())
    if config["sha256"] != checkpoint_info(checkpoint)["sha256"]:
        raise ValueError("Wrong executor checkpoint")
    agent = HierarchicalStaffAgent(RuleBasedStaffBackend(), checkpoint)
    summary = {}
    for i, theater in enumerate(THEATER_ORDER):
        rng = np.random.default_rng(config["seed"] + 900 + i)
        schedule = []
        for _ in range(config["games_per_theater"] // 2):
            seeds = tuple(rng.integers(1 << 30, size=3))
            schedule.extend([(theater, *seeds, side) for side in (0, 1)])
        fields = ("theater", "world_seed", "opponent_seed", "executor_seed", "side")
        summary[theater] = {}
        for mode in ("text", "vision"):
            log = json.loads((directory / f"{theater}_{mode}.json").read_text())
            games = log["games"]
            if [tuple(g[k] for k in fields) for g in games] != schedule:
                raise ValueError(f"Broken pairing in {theater} / {mode}")
            for game in games:
                replay_game(agent, game)
            scores = [g["score"] for g in games]
            score = sum(scores)
            valid = [order["valid"] for g in games for order in g["orders"]]
            expected = {
                "win_rate": round(score / len(games), 4),
                "wins": scores.count(1), "draws": scores.count(0.5), "losses": scores.count(0),
                "valid_order_rate": round(sum(valid) / max(1, len(valid)), 4),
            }
            if any(log[k] != v for k, v in expected.items()):
                raise ValueError("Incorrect game or order aggregates")
            summary[theater][mode] = score
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mlx-community/Qwen3.5-4B-MLX-4bit")
    parser.add_argument("--checkpoint", type=Path, default=Path("results/checkpoints/champion_ppo_seed42.pt"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--games-per-theater", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("results/phase0/frozen"))
    parser.add_argument("--verify", action="store_true", help="Replay an existing run from --output-dir on CPU")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.verify:
        print(json.dumps(verify_baseline(args.output_dir, args.checkpoint), indent=2))
        return
    if args.games_per_theater < 2 or args.games_per_theater % 2:
        parser.error("--games-per-theater must be positive and even")
    meta = {
        **checkpoint_info(args.checkpoint), "model": args.model, "versions": runtime_versions(),
        "seed": args.seed, "games_per_theater": args.games_per_theater,
        "temperature": 0.0, "max_tokens": 160, "dpi": 100, "opponent": "TacticalBot",
        "prompt_sha256": hashlib.sha256(VISION_SYSTEM_PROMPT.encode()).hexdigest(),
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "config.json").write_text(json.dumps(meta, indent=2))
    backend = MLXVLMStaffBackend(model_id=args.model)
    for i, theater in enumerate(THEATER_ORDER):
        for mode in ("text", "vision"):
            backend.use_vision = mode == "vision"
            agent = VisionStaffAgent(backend, corps_checkpoint=args.checkpoint,
                                     use_vision=backend.use_vision, max_tokens=meta["max_tokens"])
            result = evaluate_staff_on_theater(
                agent, theater, n_games=args.games_per_theater, seed=args.seed + 900 + i, board_shape="random"
            )
            out = args.output_dir / f"{theater}_{mode}.json"
            out.write_text(json.dumps(result, indent=2))
            print(theater, mode, result["win_rate"], "valid", result["valid_order_rate"], flush=True)


if __name__ == "__main__":
    main()
