"""Run each roadmap arm in its own MLX process. Never clobber interrupted runs."""

import argparse
import subprocess
import sys
from pathlib import Path

from research.roadmap.learn import ARMS
from research.roadmap.matches import OUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS[:-1]))
    parser.add_argument("--output",type=Path,default=OUT/"arms")
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for arm in args.arms:
        folder = args.output/arm
        if (folder/"done.json").exists():
            print("Already complete", arm, flush=True)
            continue
        if folder.exists():
            raise FileExistsError(f"Preserved incomplete run {folder}. Use another --output.")
        print("Starting", arm, flush=True)
        with (args.output/f"{arm}.log").open("a") as log:
            subprocess.run([sys.executable,"-u","-m","research.roadmap.learn",arm,
                            "--output",str(args.output)],stdout=log,stderr=subprocess.STDOUT,check=True)
        if not (folder/"done.json").is_file():
            raise RuntimeError(f"Missing completion checks for {arm}")
        print("Completed",arm,flush=True)


if __name__=="__main__":
    main()
