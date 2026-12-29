"""Build a self-contained private CPU script for the independent timing panel.

This module prepares files only. The worker receives the campaign sources,
clock orders and requested schedules. No selectors or training games are sent.
"""

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

from . import v5_switch_stress as stress
from . import v5_switch_worker as worker


def payload():
    spec = stress.design()
    root = stress.HERE.parents[1]
    files = {}
    for name, expected in spec["source"].items():
        if name.endswith(".js"):
            path = root / "docs" / "grand" / name
        elif name == stress.grid.GAME.name:
            path = stress.grid.GAME
        elif name.endswith("-game.cjs") or name in (
            "continuations.cjs",
            "adaptive.cjs",
        ):
            path = root / "research" / "grand" / name
        else:
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Simulation source changed")
        files[path.relative_to(root).as_posix()] = path.read_text()
    return {
        "files": files,
        "design_sha256": stress.digest(spec),
        "clock": stress.grid.clock(),
        "jobs": [
            [j["seed"], j["futureSeed"], plan]
            for j, plan in zip(spec["jobs"], spec["plans"]["stress"], strict=True)
        ],
    }


def prepare(folder, owner, run):
    data = base64.b64encode(
        gzip.compress(json.dumps(payload()).encode(), mtime=0)
    ).decode()
    title = f"Clausewitz RL Switch CPU {run}"
    metadata = {
        "id": f"{owner}/" + title.lower().replace(" ", "-"),
        "title": title,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    folder.mkdir(parents=True, exist_ok=False)
    source = Path(worker.__file__).read_text()
    (folder / "run.py").write_text(source + f'\nworker("{data}")\n')
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("owner")
    parser.add_argument("run", help="Use a fresh lowercase alphanumeric suffix")
    args = parser.parse_args()
    prepare(args.folder, args.owner, args.run)
