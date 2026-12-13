"""Additional size-matched controls and a fixed-row horizontal sweep."""

import argparse
from pathlib import Path

from PIL import ImageDraw

from research.alignment.probe import OUT, develop, development_bank, predict
from research.alignment.worlds import COLUMNS
from research.intervention.games import Case, restore_world
from research.intervention.vision import render
from research.selective.learn import model

EXTRA = ("gap64", "gap96", "border96")
ROW_TEST = ("plain", "west", "pad_x", "east", "gap64", "gap96")


def strip_cases():
    # An artificial four-disc row removes variation in y. It is never used for play.
    bank, _ = development_bank()
    out = []
    for i, logs in enumerate(bank["worlds"][::2]):
        record = logs[-1]
        t = Case(**record["case"])
        env = restore_world(t, record["history"])
        board = render(env, -1)
        y = 24*(2 + i)
        for col in COLUMNS:
            image = board.copy()
            draw = ImageDraw.Draw(image)
            for c in COLUMNS:
                x = 24*(c-1)
                draw.rectangle((x,y,x+23,y+23), fill="#e6e3dc", outline="#627184")
                draw.ellipse((x+4,y+4,x+19,y+19), fill="#1053ae")
                if c == col:
                    draw.ellipse((x+1,y+1,x+22,y+22), outline="#ffdb00", width=3)
            out.append(([t.seed, col], image))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    root = parser.parse_args().root
    policy, _ = model("projector")
    for name, cases, variants in (("dev", develop(), EXTRA), ("row", strip_cases(), ROW_TEST)):
        folder = root / name
        folder.mkdir(exist_ok=True, parents=True)
        for variant in variants:
            predict(policy, cases, folder, variant)
