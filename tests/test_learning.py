"""Guard the interactive course against drift from the published run."""

import base64
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def test_course_matches_qwen_game_and_training_log():
    page = (DOCS / "learn.html").read_text()
    raw = re.search(r'src="data:image/png;base64,([^"]+)"', page).group(1)
    image = Image.open(io.BytesIO(base64.b64decode(raw)))
    with zipfile.ZipFile(ROOT / "research/data/qwenrl.zip") as source:
        steps = json.loads(source.read("qwenrl/steps.json"))
        refs = json.loads(source.read("qwenrl/reference.json"))
        report = json.loads(source.read("qwenrl/summary.json"))
    with zipfile.ZipFile(ROOT / "research/data/midgame.zip") as source:
        game = json.loads(source.read("midgame/train/70009001.json"))
    row = game["rows"][1]
    assert hashlib.sha256(image.tobytes()).hexdigest() == row["image"]
    assert [[r["score"] for r in pair] for pair in row["pairs"]] == [[1,1],[0,0],[0,0],[0,1]]
    assert steps[0]["pair"][0] == 183
    assert refs["183"]["margins"] == [6.125, -.5]
    assert refs["183"]["returns"] == [.25, .5]
    assert report["details"]["switches"] == 0
    assert f'{report["summary"]["final"][0]:.2%}' in page
    trace = json.loads(re.search(r"const steps=(.*?);", page).group(1))
    assert trace == [[any(i//200 < r["stage"]-1 for i in r["pair"]),
                      round(r["vision_tower"], 5), round(r["language_model"], 5)] for r in steps]


def test_course_has_navigation_checks_and_offline_copy():
    page = (DOCS / "learn.html").read_text()
    lessons = re.findall(r'<section id="([^"]+)" data-name=', page)
    assert len(set(lessons)) == len(lessons) == 10
    bank = page.split("const questions=[")[1].split("];")[0]
    assert len(re.findall(r"^\['", bank, re.M)) == 2*len(lessons)
    for name in ("arena", "index", "benchmarks", "qwenrl"):
        assert 'learn.html"' in (DOCS / f"{name}.html").read_text()
    assert (DOCS / "qwen-learning.pdf").read_bytes().startswith(b"%PDF")
