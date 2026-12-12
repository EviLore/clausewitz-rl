"""Complete interrupted evaluation after the last optimizer step. Never resume mid-training."""

import argparse

from clausewitz.llm.choice_probe import ChoiceModel
from clausewitz.llm.route_learning import attach, restore
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from clausewitz.llm.routes import assess
from research.roadmap.learn import MERGERS, attach_merger
from research.roadmap.matches import OUT, VLM
from research.roadmap.panel import panel


def main():
    import time
    import mlx.core as mx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    args = parser.parse_args()
    folder = OUT/"arms"/args.name
    cfg = read(folder/"config.json")
    if (folder/"done.json").exists() or len(read(folder/"history.json")) != 32:
        raise ValueError("Requires a finished training history and incomplete evaluation")
    if cfg["model"] != VLM.name or cfg["name"] != folder.name:
        raise ValueError("Wrong configuration")
    t0 = time.monotonic()
    policy = ChoiceModel(str(VLM))
    model = policy.model
    params = attach_merger(model) if args.name in MERGERS else attach(model,"language",cfg["seed"])
    model.eval()
    holdout = panel()
    restore(model,mx.load(str(folder/"stage3.safetensors")))
    if assess(policy,"dev",["marked"],holdout) != read(folder/"stage3.json"):
        raise ValueError("Prior-stage reproduction failed")
    path = folder/"stage4.safetensors"
    last = mx.load(str(path))
    restore(model,last)
    styles = ["marked","gray","tint"]
    rows = assess(policy,"dev",styles,holdout)
    delta = {k:float(mx.linalg.norm(v.astype(mx.float32)-params[k].astype(mx.float32)).item())
             for k,v in last.items()}
    if bool(any(delta.values())) != (args.name!="gray"):
        raise ValueError("Unexpected parameter delta")
    restore(model,params)
    restore(model,mx.load(str(path)))
    check = assess(policy,"dev",styles,holdout[:1])
    if check != rows[:len(check)]:
        raise ValueError("Last stage reload failed")
    if (folder/"stage4.json").exists() and read(folder/"stage4.json") != rows:
        raise ValueError("Existing scores differ")
    write(folder/"stage4.json",rows)
    training_seconds = path.stat().st_mtime - (folder/"config.json").stat().st_mtime
    write(folder/"done.json",dict(seconds=training_seconds+time.monotonic()-t0,
        peak=mx.get_peak_memory(), delta=delta, frozen=None, reload=True,
        recovered=True, timing="approximate, peak for evaluation only"))
    print("Restored final evaluation",folder)


if __name__=="__main__":
    main()
