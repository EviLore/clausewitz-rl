"""Generate an offline report with every turn-three image and matched game result."""

import argparse
import json
import zipfile
from pathlib import Path

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.llm.route_report import read
from research.intervention.publish import picture
from research.midgame.games import SITES, cases, file
from research.qwenrl.analysis import positions, read_cells, stages
from research.qwenrl.board import OUT, PREVIOUS, opening
from research.qwenrl.diagnose import AUDIT_ROOT, MODES, audit, check_changes
from research.qwenrl.games import PER, panel
from research.qwenrl.score import filename


def payload(root, previous, prior):
    lock = read(root / "lock.json")
    predictions = read_cells(root, lock)
    games = []
    for j, t, row, board in positions(root, previous, predictions):
        record = dict(seed=t["seed"])
        if board is None:
            record["early"] = row["early"]
        else:
            scores = [[r["score"] for r in pair] for pair in row["pairs"]]
            record.update(image=picture(board[0]), scores=scores,
                          final=predictions[4][j]["margins"])
            if j in predictions[0]:
                start = predictions[0][j]
                record.update(initial=start["margins"], head=start["head_choice"],
                              acquired=predictions[j//(2*PER*len(SITES))+1][j]["margins"])
        games.append(record)
    refs = read(root / "reference.json")
    final = read(root / "reset-joint.json")
    examples = {}
    for key, ref in refs.items():
        index = int(key)
        task = cases("train")[index//2]
        board, returns = opening(previous, task, index%2)
        examples[key] = dict(image=picture(board[0]), seed=task["seed"], seat=index%2,
                             campaign=task["campaign"], returns=returns,
                             initial=ref["margins"], final=final[key]["margins"])
    return dict(examples=examples, campaigns=THEATER_ORDER, sites=SITES, per=PER, games=games,
                report=read(root / "summary.json"), ranking=read(root / "ranking.json"),
                resets=audit(root, prior),
                steps=read(root / "steps.json"), changes=check_changes(root))


def sources(root):
    for name in ("summary", "ranking", "changes", "config", "lock", "steps", "reference"):
        yield root / f"{name}.json"
    for mode in MODES:
        yield root / f"reset-{mode}.json"
    for i in range(len(panel())//PER):
        for stage in stages(i):
            yield filename(root, stage, i)
    for t in panel():
        yield file(root, t)


def publish(root, previous, prior, dest, archive):
    template = Path(__file__).with_name("template.html").read_text()
    contents = json.dumps(payload(root, previous, prior), separators=(",", ":"), allow_nan=False)
    dest.write_text(template.replace("__DATA__", contents))
    if archive:
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
            for path in sources(root):
                z.write(path, Path("qwenrl") / path.relative_to(root))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--previous", type=Path, default=PREVIOUS)
    cli.add_argument("--audit", type=Path, default=AUDIT_ROOT)
    cli.add_argument("--output", type=Path, default=Path("docs/qwenrl.html"))
    cli.add_argument("--archive", type=Path)
    args = cli.parse_args()
    publish(args.root, args.previous, args.audit, args.output, args.archive)
