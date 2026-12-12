"""A verifiable route-choice bandit, scored separately from game outcomes."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

from clausewitz.llm.choice_probe import decision
from clausewitz.llm.grounding import trials

SECTORS = {"WEST": "left third", "CENTER": "middle third", "EAST": "right third"}


def route_image(env, side, style):
    """Draw a small schematic from the public obstacle mask and visible pieces."""
    if style not in ("marked", "plain", "gray", "tint"):
        raise ValueError(style)
    size = 24
    image = Image.new("RGB", (size * 12, size * 12), "#808080")
    if style == "gray":
        return image
    draw = ImageDraw.Draw(image)
    visible = env.visibility_map(side)
    for pos, free in enumerate(env.layout.playable):
        row, col = divmod(pos, 12)
        x, y = col * size, row * size
        if row in (5, 6):
            opening = "#fff" if style == "plain" else "#ffdc00"
            color = opening if free else "#181818"
        elif visible[pos]:
            color = ("#ddd", "#bfd9be", "#d1c5de", "#b9becb")[env.terrain[pos]]
        else:
            color = "#aaa"
        draw.rectangle((x, y, x+size-1, y+size-1), fill=color, outline="#888")
    seen = env.visible_units(side)
    for unit in env.units:
        if not unit.alive or (unit.owner != side and not seen[unit.uid]):
            continue
        row, col = divmod(unit.pos, 12)
        x, y = col * size, row * size
        palette = ("#1857ac", "#bc2929") if style != "tint" else ("#16476e", "#ae5778")
        draw.ellipse((x+4, y+4, x+19, y+19), fill=palette[unit.owner])
    return image


def route_prompt(trial, reverse, style, member=None):
    options = [SECTORS[s] for s in trial.sectors]
    if reverse:
        options.reverse()
    if style == "positive":
        if member not in (0, 1):
            raise ValueError("Positive text control needs a known member")
        fact = f"The open passage is in the {SECTORS[trial.sectors[member]]}."
    else:
        marker = "white" if style == "plain" else "yellow"
        fact = f"The {marker} squares in the horizontal black barrier are open passages."
    origin = "bottom" if trial.side == 0 else "top"
    return (f"Campaign {trial.theater}. You start at the {origin}. {fact} "
            f"Choose the sector containing an open passage.\nA. {options[0]}\nB. {options[1]}\nReply A or B.")


def example(policy, trial, env, member, style, reverse):
    text = route_prompt(trial, reverse, style, member)
    image = None if style == "positive" else route_image(env, trial.side, style)
    key = hashlib.sha256(text.encode())
    if image is not None:
        key.update(image.tobytes())
    with tempfile.TemporaryDirectory() as tmp:
        path = None
        if image is not None:
            path = Path(tmp) / "board.png"
            image.save(path)
        inputs = policy.inputs(text, path)
    return inputs, key.hexdigest()


def assess(policy, bank, styles, subset=None):
    """Use both label assignments. Gray input is identical across the two siblings."""
    rows = []
    cache = {}
    for t in trials(bank) if subset is None else subset:
        worlds = t.worlds()
        for style in styles:
            for member, env in enumerate(worlds):
                margins, hashes = [], []
                for reverse in (False, True):
                    inputs, key = example(policy, t, env, member, style, reverse)
                    if key not in cache:
                        cache[key] = float(policy.margin(policy.model, inputs).item())
                    margins.append(cache[key])
                    hashes.append(key)
                rows.append(dict(seed=t.seed, style=style, member=member, inputs=hashes,
                                 margins=margins, choice=decision(margins)))
    return rows
