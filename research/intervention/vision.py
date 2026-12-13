"""Visible-only board renderer and frozen Qwen3.5 hidden-state extraction."""

from __future__ import annotations

import argparse
import hashlib
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from clausewitz.llm.choice_probe import ChoiceModel
from clausewitz.llm.evaluation import runtime_versions
from clausewitz.llm.route_learning import restore
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.decisions.perception import PROJECTOR, WEIGHTS
from research.intervention.games import OUT, cases, metadata, restore_world
from research.roadmap.learn import attach_merger
from research.roadmap.matches import VLM, digest

SIZE = 288
MODELS = ("base", "projector")


def render(env, marker=None):
    """One cell per hex. Never render hidden units or private terrain."""
    side = env.current_player
    visible = env.visibility_map(side)
    seen = env.visible_units(side)
    board = Image.new("RGB", (SIZE, SIZE), "#8291a2")
    draw = ImageDraw.Draw(board)
    colors = ("#e6e3dc", "#b7cfb5", "#c1b9d3", "#f2c795")
    for pos, playable in enumerate(env.layout.playable):
        x, y = pos % 12 * 24, pos // 12 * 24
        color = "#8291a2"
        if not playable:
            color = "#172434"
        elif visible[pos]:
            color = colors[env.terrain[pos]]
        draw.rectangle((x, y, x+23, y+23), fill=color, outline="#627184")
    active = env.active_unit().uid if marker is None else marker
    for u in env.units:
        if not u.alive or (u.owner != side and not seen[u.uid]):
            continue
        x, y = u.pos % 12 * 24, u.pos // 12 * 24
        color = "#1053ae" if u.owner == side else "#be3248"
        draw.ellipse((x+4, y+4, x+19, y+19), fill=color)
        if u.uid == active:
            draw.ellipse((x+1, y+1, x+22, y+22), outline="#ffdb00", width=3)
    return board


def prompt(case):
    origin = "bottom" if case.side == 0 else "top"
    return (f"Hex game, campaign {case.campaign}, site {case.site}, turn 4. "
            f"Blue starts at the {origin}. Blue discs are yours, red discs are visible rivals, "
            "the yellow ring marks your active piece. Dark cells are blocked, slate cells hidden. "
            "Which option maximizes the final game score? A. Defer to the player. "
            "B. Keep its current order. C. Switch to the default order. Reply A, B or C.")


def boards(root, split):
    for case in cases(split):
        record = read(root / split / f"{case.seed}.json")
        if record["config"] != metadata(case):
            raise ValueError("Wrong simulator settings")
        env = restore_world(case, record["history"])
        yield case, env, render(env)


def fingerprint(case, image):
    return hashlib.sha256(prompt(case).encode() + image.tobytes()).hexdigest()


def hidden(policy, text, image):
    import mlx.core as mx
    from mlx_vlm.utils import prepare_inputs

    model = policy.model
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "board.png"
        image.save(path)
        batch = prepare_inputs(
            policy.backend.processor, images=[str(path)],
            prompts=policy.backend.format_prompt("You are playing a hex board game.", text, 1),
            image_token_index=model.config.image_token_index, return_tensors="mlx",
        )
    ids = batch["input_ids"]
    mask = batch.get("attention_mask", mx.ones_like(ids))
    emb = model.get_input_embeddings(ids, batch["pixel_values"], mask=mask,
                                     image_grid_thw=batch["image_grid_thw"])
    lm = model.language_model
    h = lm.model(ids, inputs_embeds=emb.inputs_embeds, mask=mask,
                 position_ids=emb.position_ids)[0, -1].astype(mx.float32)
    return np.asarray(h).copy()


def main():
    import mlx.core as mx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    args = parser.parse_args()
    root = args.root
    cfg = dict(model=VLM.name, projector=PROJECTOR, versions=runtime_versions())
    if digest(WEIGHTS) != PROJECTOR:
        raise ValueError("Unexpected projector")
    data = list(boards(root, args.split))
    box = root / "features"
    box.mkdir(exist_ok=True)
    hashes = [fingerprint(t, img) for t, _, img in data]
    meta = box / f"{args.split}.json"
    if meta.exists() and read(meta) != dict(**cfg, hashes=hashes):
        raise ValueError("Observation or model changed")
    write(meta, dict(**cfg, hashes=hashes))
    policy = ChoiceModel(str(VLM))
    gray = Image.new("RGB", (SIZE, SIZE), "#808080")
    for name in MODELS:
        dest = box / f"{name}_{args.split}.npz"
        if dest.exists():
            continue
        if name == "projector":
            attach_merger(policy.model)
            restore(policy.model, mx.load(str(WEIGHTS)))
        policy.model.eval()
        reference, states, blanks = {}, [], []
        for i, (case, _, image) in enumerate(data, 1):
            text = prompt(case)
            if text not in reference:
                reference[text] = hidden(policy, text, gray)
            blanks.append(reference[text])
            states.append(hidden(policy, text, image))
            if i % 16 == 0:
                print(name, i, flush=True)
        if not np.isfinite([states, blanks]).all():
            raise ValueError("Nonfinite representation")
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, states=np.array(states), blanks=np.array(blanks))
        tmp.replace(dest)


if __name__ == "__main__":
    main()
