"""Use a selected Qwen checkpoint for the turn-four decision in an actual game."""

import argparse
from pathlib import Path

import numpy as np

from clausewitz.llm.route_report import read
from research.alignment.probe import item, run_case
from research.intervention.skills import digest
from research.intervention.vision import render
from research.relearn.games import ORDERS, OUT, TURN, restore
from research.relearn.readout import encode, predict
from research.relearn.score import FITTED, METHODS, reload_model
from research.selective.learn import model


def controller(root, name):
    """Return a callable taking only a 288×288 rendered RGB board."""
    policy, _ = model("projector")
    chosen = read(root / "lock.json")
    if name == "blend":
        chosen["models"]["blend"] = read(root / "blend/lock.json")
    if name in FITTED:
        reload_model(policy, root, name, chosen)
    elif name == "readout":
        file = root / "readout.npz"
        if digest(file) != read(root / "readout-lock.json")["hash"]:
            raise ValueError("Wrong readout")
        with np.load(file) as params:
            coef, intercept = params["coef"], params["intercept"]
    elif name not in ("start", "cutoff", "gap"):
        raise ValueError("Unknown model")
    policy.model.eval()

    def choose(board):
        if board.mode != "RGB" or board.size != (288, 288):
            raise ValueError("Expected the original schematic")
        if name == "readout":
            return int(predict(encode(policy, board), coef, intercept).argmax())
        sample = item(board, "gap64" if name == "gap" else "plain")
        a, b = run_case(policy, sample)["margins"]
        cutoff = chosen["cutoff"] if name == "cutoff" else 0.
        return int((b-a)/2 > cutoff)

    return choose


def turn_order(env, choose):
    """Call once at the start of friendly turn four and keep this order to the end."""
    if env.done or env.turn != TURN:
        raise ValueError("Expected a live turn-four position")
    return ORDERS[choose(render(env))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--model", choices=(*METHODS, "cutoff", "readout"), default="ce")
    parser.add_argument("indices", type=int, nargs="+")
    args = parser.parse_args()
    choose = controller(args.root, args.model)
    for index in args.indices:
        if not 0 <= index < 128:
            raise ValueError("Expected a position index from 0 through 127")
        env, _ = restore(args.root, index)
        print(index, turn_order(env, choose).sector)
