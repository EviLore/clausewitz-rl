"""Check a smaller learned displacement after the first CE checkpoint overshot."""

import argparse
from pathlib import Path

from clausewitz.llm.route_learning import restore, save
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.retention import validate
from research.intervention.skills import PROJECTOR, digest, evaluate
from research.relearn.games import OUT
from research.relearn.learn import development, summarize
from research.selective.learn import model

MIXES = (25, 50, 75)


def select(root, dev):
    parent = read(root / "ce/5.json")["hash"]
    candidates = []
    for pct in MIXES:
        record = read(root / "blend" / f"{pct}.json")
        if record["parents"] != [PROJECTOR, parent] or record["pct"] != pct:
            raise ValueError("Changed mixture")
        validate(record["rows"], list(dev), dev)
        stats = summarize(record["rows"])
        candidates.append((stats["errors"], stats["crossing"], stats["nll"], pct, record["hash"]))
    _, _, _, pct, sha = min(candidates)
    return dict(step=pct, hash=sha)


def train(root):
    import mlx.core as mx

    _, dev, _ = development()
    policy, initial = model("projector")
    path = root / "ce/5.safetensors"
    sha = digest(path)
    if sha != read(root / "ce/5.json")["hash"]:
        raise ValueError("Changed CE weights")
    updated = mx.load(str(path))
    folder = root / "blend"
    folder.mkdir(exist_ok=True)
    for pct in MIXES:
        a = pct/100
        weights = {key: ((1-a)*v.astype(mx.float32)+a*updated[key].astype(mx.float32)).astype(v.dtype)
                   for key, v in initial.items()}
        restore(policy.model, weights)
        out = folder / f"{pct}.safetensors"
        save(policy.model, out)
        rows = evaluate(policy, list(dev), dev)
        write(folder / f"{pct}.json", dict(parents=[PROJECTOR, sha], hash=digest(out),
                                           pct=pct, rows=rows))
        print(pct, summarize(rows), flush=True)
    write(folder / "lock.json", select(root, dev))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    train(parser.parse_args().root)
