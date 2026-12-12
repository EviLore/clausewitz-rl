"""Measure whether the format example controls the generated sector on pilot images."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import torch

from clausewitz.llm.choice_probe import MODEL
from clausewitz.llm.evaluation import checkpoint_info
from clausewitz.llm.grounding import CHECKPOINT, ROOT
from clausewitz.llm.prompting import SYSTEM_PROMPT, parse_operational_order
from clausewitz.llm.vision import (
    MLXVLMStaffBackend, VISION_SYSTEM_PROMPT, VisionStaffAgent, render_tactical_map,
)
from clausewitz.llm.visual_probe import make_pair, score_pair


def prompts():
    before, example = SYSTEM_PROMPT.split("\n\nExample:\n")
    west = example.replace("eastern", "western").replace("east to", "west to").replace("EAST", "WEST")
    return {
        "original": VISION_SYSTEM_PROMPT,
        "mirrored": VISION_SYSTEM_PROMPT.replace(example, west),
        "removed": VISION_SYSTEM_PROMPT.replace(SYSTEM_PROMPT, before),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--output", type=Path, default=ROOT/"examples")
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = Path("research/data/river")
    config = json.loads((data/"config.json").read_text())
    if checkpoint_info(CHECKPOINT)["sha256"] != config["sha256"] or config["order_prompt"] != VISION_SYSTEM_PROMPT:
        raise ValueError("Different executor or initial prompt")
    variants = prompts()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"config.json").write_text(json.dumps(dict(
        prompts=variants, snapshot=Path(args.model).name, **checkpoint_info(CHECKPOINT)), indent=2))
    agent = VisionStaffAgent(MLXVLMStaffBackend(args.model), corps_checkpoint=CHECKPOINT)
    for path in sorted(data.glob("*_?.json")):
        row = json.loads(path.read_text())
        side, seed = row["side"], row["seed"]
        worlds = make_pair(row["theater"], seed, side)
        results = {}
        with tempfile.TemporaryDirectory() as temp:
            images = {label: render_tactical_map(env, side, Path(temp)/f"{label}.png")
                      for label, env in worlds.items()}
            if any(hashlib.sha256(p.read_bytes()).hexdigest() != row["image_sha256"][k]
                   for k, p in images.items()):
                raise ValueError("Pilot image mismatch")
            for name, prompt in variants.items():
                draws = {k: agent.backend.generate_with_image(
                    prompt, row["brief"], image, max_tokens=config["max_tokens"], temperature=0
                ) for k, image in images.items()}
                orders = {}
                for k, raw in draws.items():
                    o = parse_operational_order(raw)
                    orders[k] = [o.posture, o.sector, o.priority] if o.valid_format else None
                result = {"orders": orders}
                if all(orders.values()):
                    result.update(score_pair(worlds, side, draws, agent, seed, config["rollouts"]))
                results[name] = result
        (args.output/path.name).write_text(json.dumps(results,indent=2)+"\n")
        print(seed,[r.get("benefit","invalid") for r in results.values()], flush=True)


if __name__ == "__main__":
    main()
