"""After testing, measure which fitting advantages survive independent draws."""

import argparse
from pathlib import Path

import numpy as np
from collections import Counter
from clausewitz.game import HOLD

from clausewitz.llm.route_report import read
from research.direct.arena import advance, case, check_choice, file, query, start
from research.direct.games import OUT, initialize, path, position, rewards
from research.direct.learn import ARMS, settings
from research.direct.play import activate, save_or_check
from research.direct.policy import cells, create, image, GREEN, PALE

MODELS = ("initial", *ARMS)


def diagnostic(root):
    policy, _ = create()
    (root / "diagnostic").mkdir(exist_ok=True)
    for model in MODELS:
        identity = settings("initial") if model == "initial" else activate(policy, root, model, 3)
        dest = root / "diagnostic" / f"{model}.json"
        if dest.exists():
            continue
        rows = {}
        for k in range(80):
            data = read(path(root, k))
            if data["actions"]:
                rows[str(k)] = query(policy, position(data))
        save_or_check(dest, dict(weights=identity, rows=rows))
        print(model, len(rows), flush=True)

    sha = activate(policy, root, "replay", 3)
    swapped = {}
    for k in range(80):
        env = start(root, k)
        if not env.done:
            swapped[str(k)] = query(policy, env, "swap")
    save_or_check(root / "diagnostic" / "swap.json", dict(weights=sha, rows=swapped))


def swatches(env):
    im = image(env)
    return {
        action: (
            {PALE: "pale", GREEN: "green"}.get(im.getpixel((h % 12 * 32 + 4, h // 12 * 32 + 4)), "other")
            if action != HOLD
            else "hold"
        )
        for action, h in zip(np.flatnonzero(env.action_mask()).tolist(), cells(env), strict=True)
    }


def visual(root):
    info = read(root / "diagnostic" / "swap.json")
    if info["weights"] != read(root / "replay" / "lock.json")["stages"][-1]["hash"]:
        raise ValueError("Wrong palette control")
    players = ("champion", "replay", "sequential", "readout", "mask")
    first = {name: Counter() for name in players}
    swap, window = Counter(), Counter()
    for k in range(80):
        task, side = case(k)
        env = start(root, k)
        if env.done:
            continue
        tiles = swatches(env)
        trial = info["rows"][str(k)]
        check_choice(env, trial, "swap")
        original = read(file(root, "replay", k))["moves"]
        alternate = trial["pick"]
        swap["changed"] += int(alternate != original[0])
        if "pale" in tiles.values() and "green" in tiles.values():
            swap["both"] += 1
            swap["before_pale"] += int(tiles[original[0]] == "pale")
            swap["after_pale"] += int(tiles[alternate] == "green")
            swap["followed_pale"] += int(tiles[original[0]] == "pale" and tiles[alternate] == "green")
        attacks = env.legal_masks()[1]
        for name in players:
            pick = read(file(root, name, k))["moves"][0]
            first[name]["available"] += int(attacks.any())
            first[name]["occupied"] += int(pick != HOLD and attacks[pick])
            first[name]["pale"] += int(tiles[pick] == "pale")
        for i, a in enumerate(original):
            colors = swatches(env)
            window["legal"] += len(colors)
            window["pale_options"] += list(colors.values()).count("pale")
            window["selected"] += int(colors[a] == "pale")
            advance(env, task, side, i)
            env.step(a)
    if len(info["rows"]) != sum(bool(read(file(root, "replay", k))["moves"]) for k in range(80)):
        raise ValueError("Wrong palette coverage")
    return dict(first={name: dict(c) for name, c in first.items()}, swap=dict(swap), window=dict(window))


def summarize_fit(root):
    eligible = {str(k): read(path(root, k)) for k in range(80)}
    eligible = {k: r for k, r in eligible.items() if r["actions"]}
    boards = {k: position(r) for k, r in eligible.items()}
    trained = {str(k) for stage in read(root / "replay" / "lock.json")["stages"] for k in stage["fresh"]}
    output = {}
    for model in MODELS:
        info = read(root / "diagnostic" / f"{model}.json")
        expected = (
            settings("initial")
            if model == "initial"
            else read(root / model / "lock.json")["stages"][-1]["hash"]
        )
        if info["weights"] != expected or set(info["rows"]) != set(eligible):
            raise ValueError("Wrong diagnostic")
        gains = []
        for k, data in eligible.items():
            row = info["rows"][k]
            check_choice(boards[k], row)
            if k in trained:
                chosen = data["actions"].index(row["pick"])
                scores = [rewards(data, audit) for audit in (False, True)]
                gains.append([q[chosen] - q.mean() for q in scores])
        output[model] = np.mean(gains, axis=0).tolist()
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    args = cli.parse_args()
    initialize()
    diagnostic(args.root)
    print(summarize_fit(args.root))
