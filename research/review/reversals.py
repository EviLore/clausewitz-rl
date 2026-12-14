"""Compare the original crossover with three follow-up draws on the same starts.

Run 'python -m research.review.reversals' from the repository root.
This is a descriptive reanalysis. It does not compare successive learner checkpoints.
"""

import json
from collections import Counter
from statistics import mean
from zipfile import ZipFile

CONDITIONS = ("guided_then_champion", "combined_then_champion", "guided_then_combined", "stage6")


def gaps(cells):
    """Combined pick minus Guided pick under Champion and Combined continuations."""
    a, b, c, d = cells
    return b - a, d - c


def reversal(pair):
    champ, learner = pair
    if champ > 0 > learner:
        return "predicted"
    if champ < 0 < learner:
        return "opposite"
    return "none"


def compare(archive):
    def read(key):
        return json.loads(archive.read(f"credit/{key}.json"))

    def score(games):
        return mean(game["score"] for game in games)

    counts = Counter()
    distinct = 0
    examples = []
    effects = []
    for k in range(32):
        original = [score(read(f"endings/{name}/{k:03}")) for name in CONDITIONS]
        draws = [
            [score(b["games"]) for b in read(f"repeat/{j}/{k:03}")["branches"]]
            for j in range(3)
        ]
        picks = [read(f"paths/{name}/{k:03}")["path"]["moves"][0] for name in ("guided", "stage6")]
        if picks[0] == picks[1]:
            assert all(gaps(cells) == (0, 0) for cells in [original, *draws])
        else:
            distinct += 1
        # Average streams first. Four endings after a handoff share the preceding game.
        pairs = [gaps(original), gaps(list(map(mean, zip(*draws, strict=True))))]
        effects.append([y - x for x, y in pairs])
        key = tuple(map(reversal, pairs))
        counts[key] += 1
        if key != ("none", "none"):
            examples.append((k + 1, key, pairs))
    means = list(map(mean, zip(*effects, strict=True)))
    return distinct, counts, examples, means


if __name__ == "__main__":
    with ZipFile("research/data/credit.zip") as z:
        distinct, counts, examples, means = compare(z)
    print("Distinct first moves", distinct)
    print("Reversals (original, fresh average)", dict(counts))
    print("Mean interaction in points", [round(100 * v, 4) for v in means])
    for position, outcome, pairs in examples:
        print(position, outcome, [[round(100 * v, 2) for v in pair] for pair in pairs])
