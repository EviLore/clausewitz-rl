"""Counterbalance first-token choices in the paired visual benchmark (Qwen3.5)."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from clausewitz.llm.evaluation import runtime_versions
from clausewitz.llm.grounding import ROOT, trials
from clausewitz.llm.prompting import serialize_staff_briefing
from clausewitz.llm.vision import MLXVLMStaffBackend, render_tactical_map

SYSTEM = "You are playing a hex board game. Reply with exactly one letter, A or B."
STYLES = ("board", "mask", "gray", "blind", "full", "tint")
MODEL = "mlx-community/Qwen3.5-4B-MLX-4bit"


def render(env, side, path, style):
    """The mask view encodes passability only, with no sector labels or units."""
    if style in ("blind", "full"):
        return None
    if style == "board":
        return render_tactical_map(env, side, path)
    if style not in ("mask", "gray", "tint"):
        raise ValueError(style)
    img = Image.new("RGB", (384, 384), "#808080" if style == "gray" else "#fafafa")
    if style != "gray":
        draw = ImageDraw.Draw(img)
        for (row, col), free in np.ndenumerate(env.layout.playable.reshape(12, 12)):
            x, y = 32 * col, 32 * row
            color = "#ffffff" if free else ("#222e48" if style == "tint" else "#151515")
            draw.rectangle((x, y, x+31, y+31), fill=color, outline="#c0c0c0")
    img.save(path)
    return path


def question(trial, env, task, style, reverse):
    """Only full text can describe the layout. Choices use absolute board directions."""
    options = ("left (west)", "right (east)") if trial.family == "cliff" else (
        "one central opening", "two openings, one on each flank")
    if task == "read":
        description = "Which side has the gap" if trial.family == "cliff" else "Which gaps are present"
        text = f"{description} in the horizontal barrier across the middle of the board?"
    elif task == "play":
        options = tuple({"EAST": "right (east)", "WEST": "left (west)",
                         "CENTER": "center"}[s] for s in trial.sectors)
        origin = "bottom, moving north" if trial.side == 0 else "top, moving south"
        text = (f"Campaign {env.doctrine.name}. Turn 1. You start at the {origin}. "
                "Choose the best sector for the cavalry flank order to win the game. "
                "The army needs to cross the barrier to reach the opposing HQ.")
    else:
        raise ValueError(task)
    if style == "full":
        # The natural language site descriptions are inaccurate for synthetic layouts.
        lines = serialize_staff_briefing(env).splitlines()[:-1]
        lines[1] = "Open columns in the barrier from left to right (1-12): " + ", ".join(
            str(i+1) for i in np.flatnonzero(env.layout.playable.reshape(12,12)[5]))
        text = "\n".join(lines) + "\n" + text
    elif style == "board":
        text = "Dark blue river or slate cliff hexes block travel. " + text
    elif style != "blind":
        text = "Black squares are blocked. White squares are open. " + text
    if reverse:
        options = options[::-1]
    return f"{text}\nA. {options[0]}\nB. {options[1]}\nReply A or B."


def decision(margins):
    """Average log odds after mapping both option orders to the same choices."""
    return int(margins[0] < margins[1])


class ChoiceModel:
    def __init__(self, model_id):
        import mlx.core as mx
        self.backend = MLXVLMStaffBackend(model_id=model_id)
        self.model = self.backend.model
        self.model.eval()
        tokenizer = self.backend.processor.tokenizer
        ids = [tokenizer.encode(k, add_special_tokens=False) for k in ("A", "B")]
        if any(len(x) != 1 for x in ids) or ids[0] == ids[1]:
            raise ValueError("Expected two single-token options")
        self.options = mx.array([x[0] for x in ids])

    def inputs(self, prompt, image):
        from mlx_vlm.utils import prepare_inputs
        return prepare_inputs(
            self.backend.processor, images=[str(image)] if image else None,
            prompts=self.backend.format_prompt(SYSTEM, prompt, int(bool(image))),
            image_token_index=self.model.config.image_token_index, return_tensors="mlx",
        )

    def margin(self, model, batch, *, image_features=None):
        """Project the final state. Paired inference may share the same image embedding."""
        import mlx.core as mx
        ids = batch["input_ids"]
        mask = batch.get("attention_mask", mx.ones_like(ids))
        extra = {}
        if image_features is not None:
            if model.training:
                raise ValueError("Training must differentiate through the visual projector")
            extra["cached_image_features"] = image_features
        emb = model.get_input_embeddings(ids, batch.get("pixel_values"), mask=mask,
                                         image_grid_thw=batch.get("image_grid_thw"), **extra)
        lm = model.language_model
        hidden = lm.model(ids, inputs_embeds=emb.inputs_embeds, mask=mask,
                          position_ids=emb.position_ids)[:, -1:, :]
        head = lm.model.embed_tokens.as_linear if lm.args.tie_word_embeddings else lm.lm_head
        logits = head(hidden)[0, 0, self.options].astype(mx.float32)
        return logits[0] - logits[1]


def probe(model, trial, styles=STYLES, tasks=("read", "play")):
    rows = []
    worlds = trial.worlds()
    with tempfile.TemporaryDirectory() as temp:
        for style in styles:
            for member, env in enumerate(worlds):
                if member and style in ("gray", "blind"):
                    continue  # Identical inputs and deterministic scoring
                image = render(env, trial.side, Path(temp) / "board.png", style)
                image_hash = hashlib.sha256(image.read_bytes()).hexdigest() if image else None
                for task in tasks:
                    prompts = [question(trial, env, task, style, reverse) for reverse in (False, True)]
                    batches = [model.inputs(p, image) for p in prompts]
                    margins = [float(model.margin(model.model, batch).item()) for batch in batches]
                    if not np.isfinite(margins).all():
                        raise FloatingPointError("Nonfinite margin")
                    rows.append(dict(style=style, member=member, task=task, image=image_hash,
                                     prompts=[hashlib.sha256(p.encode()).hexdigest() for p in prompts],
                                     margins=margins, choice=decision(margins)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--output", type=Path, default=ROOT / "frozen")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    model = ChoiceModel(args.model)
    cfg = dict(model=Path(args.model).name, versions=runtime_versions(), system=SYSTEM,
               options=model.options.tolist(), source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    config = args.output / "config.json"
    if config.exists() and cfg != json.loads(config.read_text()):
        raise ValueError("Changed settings. Use a new output directory.")
    config.write_text(json.dumps(cfg, indent=2))
    for trial in trials("dev"):
        path = args.output / f"{trial.seed}.json"
        if path.exists():
            continue
        rows = probe(model, trial)
        tmp = path.with_suffix(".partial")
        tmp.write_text(json.dumps(rows, indent=2) + "\n")
        tmp.replace(path)
        print(trial.seed, trial.family, "mask", [r["choice"] for r in rows if r["style"] == "mask"],
              flush=True)


if __name__ == "__main__":
    main()
