"""Compare rendered input geometry with fixed prompts, positions and Qwen weights."""

import argparse
import zipfile
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from clausewitz.llm.spatial import separate_halves
from clausewitz.llm.choice_probe import ChoiceModel, decision
from clausewitz.llm.evaluation import runtime_versions
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.skills import PROJECTOR, VLM, inputs, ring_prompt, signature
from research.selective.boundary import panel
from research.selective.learn import model

OUT = Path("results/alignment")
DEV = Path("research/data/selective.zip")
SCREEN = ("plain", "pad_x", "pad_y", "gap", "wide", "scale384", "scale352",
          "mirror", "explicit", "base")
BACKGROUND = (130, 145, 162)


def transform(board, variant):
    if board.size != (288, 288) or board.mode != "RGB":
        raise ValueError("Expected a 12 by 12 schematic with 24-pixel tiles")
    if variant in ("plain", "base", "explicit"):
        return board
    if variant == "mirror":
        return board.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if variant in ("scale384", "scale352"):
        size = int(variant[5:])
        return board.resize((size, size), Image.Resampling.NEAREST)
    if variant in ("pad_x", "pad_y", "wide"):
        x, y = {"pad_x": (16, 0), "pad_y": (0, 16), "wide": (32, 0)}[variant]
        result = Image.new("RGB", (288+2*x, 288+2*y), BACKGROUND)
        result.paste(board, (x, y))
        return result
    if variant in ("gap", "gap64", "gap96"):
        return separate_halves(board, {"gap": 32, "gap64": 64, "gap96": 96}[variant])
    if variant in ("west", "east", "border96"):
        width, offset = {"west": (320, 4), "east": (320, 28), "border96": (384, 48)}[variant]
        result = Image.new("RGB", (width, 288), BACKGROUND)
        result.paste(board, (offset, 0))
        return result
    raise ValueError(variant)


def item(board, variant):
    prefix = ("The board has 12 columns. Columns 1 through 6 are on the left. "
              "Columns 7 through 12 are on the right.\n") if variant == "explicit" else ""
    return transform(board, variant), [prefix+ring_prompt(r) for r in (False, True)]


def run_case(policy, sample):
    batches = inputs(policy, sample)
    grid = np.asarray(batches[0]["image_grid_thw"]).reshape(-1).tolist()
    n = int((batches[0]["input_ids"] == policy.model.config.image_token_index).sum().item())
    w, h = sample[0].size
    if grid != [1, h//16, w//16] or n != (w//32)*(h//32):
        raise ValueError(f"Unexpected Qwen geometry: {w}x{h} {grid} {n}")
    raw = [float(policy.margin(policy.model, b).item()) for b in batches]
    if not np.isfinite(raw).all():
        raise ValueError("Invalid choice logits")
    return dict(inputs=signature(sample), grid=grid, tokens=n, margins=raw,
                choice=decision(raw), size=[w, h])


def predict(policy, cases, folder, variant, *, original=False):
    policy.model.eval()
    path = folder / f"{variant}.json"
    meta = dict(model=VLM.name, projector=None if original or variant == "base" else PROJECTOR,
                variant=variant, versions=runtime_versions())
    records = []
    if path.exists():
        saved = read(path)
        if saved["config"] != meta:
            raise ValueError("Changed configuration")
        records = saved["rows"]
    for j, (key, board) in enumerate(cases):
        sample = item(board, variant)
        if j < len(records):
            if records[j]["key"] != key or records[j]["inputs"] != signature(sample):
                raise ValueError("Changed observations")
            continue
        records.append(dict(key=key, **run_case(policy, sample)))
        if len(records) % 12 == 0 or len(records) == len(cases):
            write(path, dict(config=meta, rows=records))
            print(variant, len(records), records[-1]["grid"], records[-1]["tokens"], flush=True)
    if len(records) != len(cases):
        raise ValueError("Panel size changed")


def development_bank():
    with zipfile.ZipFile(DEV) as src, tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "worlds.json"
        path.write_bytes(src.read("selective/boundary/worlds.json"))
        return read(path), panel(path.parent)["plain"]


def develop():
    return [([seed, col], im) for seed, group in development_bank()[1].items()
            for col, (im, _) in enumerate(group, 6)]


def screen(root):
    folder = root / "dev"
    folder.mkdir(parents=True, exist_ok=True)
    cases = develop()
    policy, initial = model("projector")
    for variant in SCREEN[:-1]:
        predict(policy, cases, folder, variant)
    del policy, initial
    import gc
    gc.collect()
    predict(ChoiceModel(str(VLM)), cases, folder, "base")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    screen(parser.parse_args().root)
