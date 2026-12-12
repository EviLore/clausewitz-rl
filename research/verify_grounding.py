"""Verify the recorded trials and recompute metrics without running Qwen or training."""

import argparse
from pathlib import Path

from clausewitz.llm.grounding import ROOT, trials
from clausewitz.llm.grounding_metrics import report, load_values, score_matrix, reversal
from clausewitz.llm.route_confirm import game_controls
from clausewitz.llm.route_games import novel_trials
from clausewitz.llm.route_report import read, route_summary, development, select
from research.order_duration import duration


def check(actual, expected, what):
    if actual != expected:
        raise ValueError(f"Failed verification of {what}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    root = parser.parse_args().root
    check(report(root), read(root/"summary.json"), "frozen benchmark")
    for directory in (root, root/"second"):
        selected = replicated = 0
        for trial in trials("dev"):
            q, log = load_values(trial, "dev", directory)
            if log["reversal"]:
                screen = score_matrix(log["screen"])
                selected += 1
                replicated += int(reversal(q) and (screen.argmax(1) == q.argmax(1)).all())
        print(log["config"]["executor"], "selected", selected, "replicated", replicated)
    result = development(root/"study", root)
    check(result, read(root/"development.json"), "development summary")
    winner = select(result)
    lock = read(root/"confirmation/selection.json")
    check((winner, result), (lock["selected"], lock["dev"]), "selection")
    for record in read(root/"study/terminal/history.json"):
        for item in record["records"]:
            trial = trials("train")[item["seed"]-82000]
            values = list(load_values(trial, "train", root)[0][item["member"]])
            check(values[::-1] if item["reverse"] else values, item["rewards"], "terminal reward")
    for key, expected in read(root/"swaps/summary.json").items():
        rows = read(root/"swaps"/f"{key}.json")
        check(route_summary(rows, trials("dev"), "marked", "dev", root), expected, key)
    summary = read(root/"confirmation/summary.json")
    check(game_controls(root), summary["controls"], "full game controls")
    check(duration(root), read(root/"duration.json"), "order duration")
    flips = failures = 0
    for path in Path("research/data/river").glob("*_?.json"):
        pilot = read(path)
        variants = read(root/"examples"/path.name)
        for label in ("center", "split"):
            original = variants["original"]["orders"][label]
            check(original, pilot["orders"][label], "original order")
            flips += original[1] == "EAST" and variants["mirrored"]["orders"][label][1] == "WEST"
            failures += variants["removed"]["orders"][label] is None
    check((flips, failures), (14,16), "example intervention")
    for name in ("frozen", winner):
        for bank, cases in (("test", trials("test")), ("novel", novel_trials())):
            rows = read(root/"confirmation"/f"{name}_{bank}.json")
            for style in ("marked", "gray", "tint"):
                d = route_summary(rows, cases, style, bank, root)
                check(d, summary[name][bank][style], f"{name}/{bank}/{style}")
            print(name, bank, summary[name][bank]["marked"])
    print("All recomputed metrics matched.")


if __name__ == "__main__":
    main()
