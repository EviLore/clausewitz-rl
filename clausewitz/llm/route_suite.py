"""Run route training arms serially, each in a fresh MLX process."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from clausewitz.llm.choice_probe import MODEL
from clausewitz.llm.grounding import ROOT
from clausewitz.llm.route_study import ARMS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--output", type=Path, default=ROOT / "study")
    parser.add_argument("--arms", nargs="+", choices=ARMS,
                        default=[k for k in ARMS if k != "frozen"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.000004)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    failed = []
    for name in args.arms:
        folder = args.output / name
        if (folder/"done.json").exists():
            cfg = json.loads((folder/"config.json").read_text())
            if (cfg["model"], cfg["arm"], cfg["seed"], cfg["lr"]) != (
                    Path(args.model).name, name, args.seed, args.lr):
                raise ValueError(f"Existing experiment has different settings in {folder}")
            print("Already finished", name, flush=True)
            continue
        if folder.exists():
            print("Preserving incomplete run", name, flush=True)
            failed.append(name)
            continue
        cmd = [sys.executable, "-u", "-m", "clausewitz.llm.route_study", "--arm", name,
               "--output", str(args.output), "--model", args.model, "--seed", str(args.seed),
               "--lr", str(args.lr)]
        print("Starting", name, flush=True)
        with (args.output / f"{name}.log").open("a") as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        if proc.returncode or not (folder/"done.json").is_file():
            failed.append(name)
            print("Failed", name, "see local log", flush=True)
            break
        else:
            print("Completed", name, flush=True)
    if failed:
        raise RuntimeError(f"Inspect logs for {failed}")


if __name__ == "__main__":
    main()
