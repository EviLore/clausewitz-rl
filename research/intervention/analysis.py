"""Evaluate the locked readouts and measure how reliably the simulator ranks actions."""

import argparse
from pathlib import Path

import numpy as np

from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.games import OPTIONS, OUT, SITES
from research.intervention.learn import METHODS, ORDERS, SEEDS, features, outcomes, train
from research.roadmap.analysis import ci


def interval(x):
    # The two images paired for the swap stay in the same bootstrap group.
    return ci(np.asarray(x).reshape(4, 8, 2).mean(axis=-1))


def returns(q, picks):
    return q[np.arange(len(q)), picks]


def diagnostic(scores, records, fixed):
    """How much does retrospectively selecting the winning action overstate its value?"""
    a, b = np.split(scores, 2, axis=1)
    a, b = a.mean(axis=1), b.mean(axis=1)
    left, right = a.argmax(axis=1), b.argmax(axis=1)
    prior = .5 * (a[:, fixed] + b[:, fixed])
    apparent = .5 * (returns(a, left) + returns(b, right))
    honest = .5 * (returns(b, left) + returns(a, right))
    traces = [row for r in records for row in r["results"]]
    first = [len({arm["turn"][0] for arm in row}) > 1 for row in traces]
    turn = [len({tuple(arm["turn"]) for arm in row}) > 1 for row in traces]
    terminal = np.ptp(scores, axis=-1) > 0
    skips = {site: sum(len(r["history"]["skipped"]) for r in records
                       if r["config"]["case"]["site"] == site) for site in SITES}
    return dict(first=float(np.mean(first)), turn=float(np.mean(turn)), terminal=float(terminal.mean()),
                skipped=skips, in_sample=interval(apparent), held_out=interval(honest),
                in_sample_gain=interval(apparent-prior), held_out_gain=interval(honest-prior),
                optimism=interval(apparent-honest), agreement=interval(left == right),
                best_same_draw=interval(scores.mean(axis=1).max(axis=1)))


def evaluate(q, x, weights, order, method):
    kind = method if method in ("base", "context") else "projector"
    obs = x[kind]
    # Training seed x stage x board. Each pair has exactly the same public context.
    picks = (obs @ weights).argmax(axis=-1)
    end = picks[:, -1]
    matched = returns(q, picks)
    avg = matched.mean(axis=0)
    final = avg[-1]
    swapped = returns(q, end[:, np.arange(len(q)) ^ 1]).mean(axis=0)
    blind = (x["context"] @ weights[:, -1, :x["context"].shape[1]]).argmax(axis=-1)
    rows = dict(score=interval(final), seed_scores=matched[:, -1].mean(axis=1).tolist(),
                swap=interval(swapped), vs_swap=interval(final-swapped),
                gray=interval(returns(q, blind).mean(axis=0)),
                changed=float(np.mean(end != end[:, np.arange(len(q)) ^ 1])),
                fractions=[float(np.mean(end == i)) for i in range(len(OPTIONS))],
                matrix=avg.reshape(4, 4, 16).mean(axis=2).tolist(),
                final_choices=end.tolist())
    if method != "joint":
        deltas = [(avg[-1] - avg[j]).reshape(4, 8, 2)[c].mean(axis=-1)
                  for j, c in enumerate(order[:-1])]
        rows["retention"] = ci(np.stack(deltas))
    return rows, final


def report(root):
    cfg, policies = train(root)
    if cfg != read(root / "lock.json"):
        raise ValueError("Changed training lock")
    if (root / "policies.npz").exists():
        with np.load(root / "policies.npz", allow_pickle=False) as saved:
            for k, w in policies.items():
                np.testing.assert_allclose(w, saved[k], atol=1e-10, rtol=1e-9)
    train_ids, test_ids = [set(read(root / "features" / f"{s}.json")["hashes"])
                           for s in ("train", "test")]
    if train_ids & test_ids:
        raise ValueError("Training board observed in test")
    x = features(root, "test")
    raw, records = outcomes(root, "test")
    q = raw.mean(axis=1)
    fixed = cfg["fixed"]
    result = dict(actions={name: interval(q[:, i]) for i, name in enumerate(OPTIONS)},
                  diagnostics=diagnostic(raw, records, fixed),
                  train_skipped=sum(len(r["history"]["skipped"]) for r in outcomes(root, "train")[1]))
    for way, order in ORDERS.items():
        result[way] = {}
        scores = {}
        for method in METHODS:
            w = np.stack([policies[f"{way}_{method}_{s}"] for s in SEEDS])
            stats, final = evaluate(q, x, w, order, method)
            result[way][method] = stats
            scores[method] = final
        chosen = scores["replay"]
        controls = dict(**scores, fixed=q[:, fixed], defer=q[:, 0])
        result[way]["contrasts"] = {k: interval(chosen - v) for k, v in controls.items()
                                    if k != "replay"}
    return result


def check(data, saved):
    if isinstance(data, dict):
        if data.keys() != saved.keys():
            raise ValueError("Summary keys changed")
        for key, value in data.items():
            check(value, saved[key])
    elif isinstance(data, list) and any(isinstance(x, dict) for x in data):
        for value, expected in zip(data, saved, strict=True):
            check(value, expected)
    else:
        np.testing.assert_allclose(data, saved, rtol=0, atol=1e-10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = report(args.root)
    output = args.root / "summary.json"
    if args.verify:
        check(result, read(output))
    else:
        write(output, result)
    print("Replay vs fixed", result["forward"]["contrasts"]["fixed"])
    print("Replay vs swapped", result["forward"]["replay"]["vs_swap"])
