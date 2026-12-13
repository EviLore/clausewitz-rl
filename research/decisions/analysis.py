"""Fit the two-state decision table on training games and score it on untouched draws."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.llm.choice_probe import decision
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from clausewitz.llm.routes import route_image, route_prompt
from research.decisions.games import ACTIONS, OUT, SPLITS, cases, config
from research.decisions.perception import PROJECTOR
from research.roadmap.analysis import ci, resampling_weights
from research.roadmap.matches import VLM

MODELS = ("projector", "base")
MARGIN = .125


def input_hashes(split):
    """Rebuild observation identities on CPU from the public game state."""
    for case in cases(split):
        for member, world in enumerate(case.worlds()):
            pixels = route_image(world, case.side, "marked").tobytes()
            yield tuple(hashlib.sha256(
                route_prompt(case, reverse, "marked", member).encode() + pixels
            ).hexdigest() for reverse in (False, True))


def observations(root, split):
    folder = root / "perception"
    meta = read(folder / "config.json")
    if meta["model"] != VLM.name or meta["projector"] != PROJECTOR:
        raise ValueError("Changed visual encoder")
    predictions = {}
    inputs = list(input_hashes(split))
    expected = [(t.seed, m) for t in cases(split) for m in (0, 1)]
    for model in MODELS:
        rows = read(folder / f"{model}_{split}.json")
        if [(r["seed"], r["member"]) for r in rows] != expected:
            raise ValueError("Missing or reordered predictions")
        for row in rows:
            if (row["style"] != "marked" or len(row["margins"]) != 2
                    or not np.isfinite(row["margins"]).all()
                    or decision(row["margins"]) != row["choice"]):
                raise ValueError("Inconsistent visual decision")
        keys = [tuple(r["inputs"]) for r in rows]
        if keys != inputs:
            raise ValueError("Model inputs differ from regenerated boards and prompts")
        predictions[model] = np.array([r["choice"] for r in rows]).reshape(-1, 2)
    return predictions, set(inputs)


def rewards(root, split, group):
    result = []
    for case in cases(split):
        data = read(root / split / f"{case.seed}.json")
        meta = config(case, split)
        if data["config"] != meta:
            raise ValueError("Unexpected game configuration")
        outcomes = np.asarray(data[group])
        if (outcomes.shape != (2, len(ACTIONS), len(meta["seeds"][group]))
                or not np.isin(outcomes, [0., .5, 1.]).all()):
            raise ValueError("Invalid terminal scores")
        result.append(outcomes.mean(axis=-1))
    return np.array(result)


def fit(q, labels):
    """Maximize training reward within each observed label. Back off if a state is absent."""
    overall = q.mean(axis=(0, 1))
    fixed = int(overall.argmax())
    table = []
    for i in (0, 1):
        sample = q[labels == i]
        means = sample.mean(axis=0) if len(sample) else overall
        table.append(dict(n=len(sample), means=means.tolist(), action=int(means.argmax())))
    return dict(fixed=fixed, means=overall.tolist(), table=table)


def train(root):
    labels, _ = observations(root, "train")
    q = rewards(root, "train", "train")
    models = {name: fit(q, pred) for name, pred in labels.items()}
    models["stages"] = campaign_rules(q, labels["projector"])
    return models


def action_table(fitted):
    return [row["action"] for row in fitted["table"]]


def stability(q, labels, model):
    """Resample whole training pairs within campaign and refit without touching test scores."""
    weights = resampling_weights(len(THEATER_ORDER), len(q) // len(THEATER_ORDER))
    weights = weights.reshape(len(weights), len(q))
    fixed = (weights @ q.mean(axis=1)).argmax(axis=1)
    selected = []
    for state in (0, 1):
        mask = labels == state
        totals = weights @ (q * mask[..., None]).sum(axis=1)
        selected.append(np.where(weights @ mask.sum(axis=1) > 0, totals.argmax(axis=1), fixed))

    def frequencies(x):
        return (np.bincount(x, minlength=len(ACTIONS)) / len(x)).tolist()

    exact = (np.stack(selected, axis=1) == action_table(model)).all(axis=1)
    return dict(fixed=frequencies(fixed), table=[frequencies(x) for x in selected],
                fixed_match=float(np.mean(fixed == model["fixed"])),
                table_match=float(exact.mean()))


def campaign_rules(q, labels):
    """Training pairs are in campaign order. Test labels and scores are unavailable here."""
    n = len(THEATER_ORDER)
    per = len(q) // n
    if not per or len(q) != per * n:
        raise ValueError("Expected balanced campaign blocks")
    stages, stored = [], []
    for i in range(n):
        start, end = i * per, (i + 1) * per
        current = action_table(fit(q[start:end], labels[start:end]))
        pooled = action_table(fit(q[:end], labels[:end]))
        stored.append(current)
        stages.append(dict(current=[current] * n, pooled=[pooled] * n,
                           separate=stored + [pooled] * (n - len(stored))))
    return stages


def policies(models, labels):
    pred = labels["projector"]
    fixed = models["projector"]["fixed"]
    result = {name: np.full_like(pred, i) for i, name in enumerate(ACTIONS)}
    result.update(fixed=np.full_like(pred, fixed), follow=pred,
                  true_open=np.broadcast_to([0, 1], pred.shape))
    for name in MODELS:
        rule = np.array(action_table(models[name]))
        result[name] = rule[labels[name]]
    result["swapped"] = result["projector"][:, ::-1]
    return result


def score(q, picks):
    """Keep each pair together, preserving the pairing across alternative policies."""
    return np.take_along_axis(q, picks[..., None], axis=2).mean(axis=(1, 2))


def campaign_report(stages, panels):
    """Axes are stage, campaign, board source and paired world."""
    n = len(THEATER_ORDER)
    scores, report = {}, {}
    for name in ("current", "pooled", "separate"):
        series = []
        for stage in stages:
            by_source = []
            for q, labels in panels:
                campaign = np.repeat(np.arange(n), len(q) // n)
                choices = np.asarray(stage[name])[campaign[:, None], labels]
                by_source.append(score(q, choices).reshape(n, -1))
            series.append(np.stack(by_source, axis=1))
        scores[name] = np.array(series)
        last = scores[name][-1]
        change = np.stack([last[i] - scores[name][i, i] for i in range(n - 1)])
        report[name] = dict(matrix=scores[name].mean(axis=(2, 3)).tolist(),
                            final=ci(last.reshape(-1, last.shape[-1])),
                            retention=ci(change.reshape(-1, change.shape[-1])))
    for name in ("current", "separate"):
        difference = scores[name][-1] - scores["pooled"][-1]
        report[name]["vs_pooled"] = ci(difference.reshape(-1, difference.shape[-1]))
    return report


def select_reversal(q, k):
    """Select only from screening draws. Resolve ties in lexicographic action order."""
    contrasts = [(a, b) for a in range(k) for b in range(k) if a != b]

    def strength(pair):
        a, b = pair
        return min(q[0, a] - q[0, b], q[1, b] - q[1, a])

    best = max(contrasts, key=strength)
    return best if strength(best) >= MARGIN else None


def reversals(screen, test, k):
    details = []
    for pilot, confirm in zip(screen, test, strict=True):
        pair = select_reversal(pilot, k)
        if pair is None:
            details.append(None)
            continue
        a, b = pair

        def gaps(q):
            return [float(q[0, a] - q[0, b]), float(q[1, b] - q[1, a])]

        details.append(dict(actions=[a, b], screen=gaps(pilot), test=gaps(confirm),
                            repeated=min(gaps(confirm)) >= MARGIN))
    return dict(total=len(details), selected=sum(r is not None for r in details),
                repeated=sum(r["repeated"] for r in details if r), cases=details)


def summarize(root, models):
    training_labels, used = observations(root, "train")
    report = {"stability": stability(rewards(root, "train", "train"),
                                     training_labels["projector"], models["projector"])}
    scores, panels = [], []
    for split in SPLITS[1:]:
        labels, keys = observations(root, split)
        if keys & used:
            raise ValueError("Repeated observation across train and test splits")
        used.update(keys)
        q = rewards(root, split, "test")
        panels.append((q, labels["projector"]))
        screen = rewards(root, split, "screen")
        picks = policies(models, labels)
        by_pair = {name: score(q, choices) for name, choices in picks.items()}
        for other in ("fixed", "follow", "swapped", "base", "unguided"):
            by_pair[f"vs_{other}"] = by_pair["projector"] - by_pair[other]
        for name, preds in labels.items():
            by_pair[f"{name}_accuracy"] = (preds == [0, 1]).mean(axis=1)
        scores.append(by_pair)
        report[split] = dict(metrics={k: ci(x.reshape(4, 4)) for k, x in by_pair.items()},
                             original=reversals(screen, q, 2), expanded=reversals(screen, q, 4))
    report["all"] = {key: ci(np.stack([s[key] for s in scores]).reshape(8, 4))
                     for key in scores[0]}
    report["campaigns"] = campaign_report(models["stages"], panels)
    if report["campaigns"]["pooled"]["final"][0] != report["all"]["projector"][0]:
        raise ValueError("Final pooled policy differs from primary fit")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--fit-only", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    root = args.root
    path = root / "policy.json"
    models = train(root)
    if args.verify or path.exists():
        if read(path) != models:
            raise ValueError("Training policy lock changed")
    else:
        write(path, models)
    for name in MODELS:
        model = models[name]
        print(name, "fixed", ACTIONS[model["fixed"]], "conditional",
              [ACTIONS[r["action"]] for r in model["table"]])
    if args.fit_only:
        return
    report = summarize(root, models)
    path = root / "summary.json"
    if args.verify:
        if read(path) != report:
            raise ValueError("Recomputed summary differs")
    else:
        write(path, report)
    print("Score difference and 95% interval vs fixed", report["all"]["vs_fixed"])


if __name__ == "__main__":
    main()
