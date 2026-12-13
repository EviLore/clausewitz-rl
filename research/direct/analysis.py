"""Compare matched games, retention and the independent check of chosen actions."""

import argparse
from pathlib import Path

import numpy as np

from clausewitz.game import HOLD
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.direct.arena import PLAYERS, file, keys, play
from research.direct.diagnose import summarize_fit, visual
from research.direct.games import AUDIT, FIT, OUT, path, rewards, validate
from research.direct.learn import ARMS, SIZE, check
from research.direct.play import exhibition, match
from research.intervention.analysis import check as compare

REPEATS = 20000


def interval(values):
    """Sample whole maps in each campaign. Entries are in adjacent seat pairs."""
    array = np.array(values, dtype=float).reshape(-1, SIZE // 2, 2).mean(axis=2)
    rng = np.random.default_rng(2026)
    draws = rng.integers(0, SIZE // 2, size=(REPEATS, *array.shape))
    sims = array[np.arange(len(array))[None, :, None], draws].mean(axis=(1, 2))
    return [float(array.mean()), *np.quantile(sims, [0.025, 0.975]).tolist()]


def audit(root):
    choices, fit, fresh = [], [], []
    for k in range(4 * SIZE):
        record = read(path(root, k))
        validate(record, k)
        if not record["actions"]:
            continue
        q = rewards(record)
        a = rewards(record, audit=True)
        best = q == q.max()
        choices.append(len(q))
        fit.append(q[best].mean() - q.mean())
        fresh.append(a[best].mean() - a.mean())
    return dict(
        eligible=len(choices),
        actions=sum(choices),
        median=float(np.median(choices)),
        fit_games=sum(choices) * FIT,
        audit_games=sum(choices) * AUDIT,
        apparent=float(np.mean(fit)),
        fresh=float(np.mean(fresh)),
    )


def summarize(outcomes):
    scores = {
        name: np.array([np.mean([g["score"] for g in rec["games"]]) for rec in games])
        for name, games in outcomes.items()
    }
    final = [n for n in PLAYERS if not n.endswith("_early")]
    stats = {n: interval(scores[n]) for n in final}
    gains = {n: interval(scores["replay"] - scores[n]) for n in final if n != "replay"}
    retention = {}
    changes = {}
    for arm in ("replay", "sequential"):
        early = scores[arm + "_early"]
        late = scores[arm][: len(early)]
        changes[arm] = late - early
        retention[arm] = dict(
            early=float(early.mean()),
            late=float(late.mean()),
            change=interval(changes[arm]),
            campaigns=np.stack([early, late], axis=1).reshape(3, SIZE, 2).mean(axis=1).tolist(),
        )
    retention["difference"] = interval(changes["replay"] - changes["sequential"])
    behavior = {}
    for name in final:
        pairs = [
            (r["moves"][0], b["moves"][0])
            for r, b in zip(outcomes[name], outcomes["champion"], strict=True)
            if b["moves"]
        ]
        behavior[name] = dict(
            positions=len(pairs),
            different=sum(a != b for a, b in pairs),
            hold=sum(a == HOLD for a, b in pairs),
        )
    behavior["mask"]["vs_replay"] = sum(
        r["moves"][0] != b["moves"][0]
        for r, b in zip(outcomes["mask"], outcomes["replay"], strict=True)
        if b["moves"]
    )
    return dict(stats=stats, gains=gains, retention=retention, behavior=behavior)


def report(root):
    info = {arm: check(root, arm) for arm in ARMS}
    training = {}
    for arm, lock in info.items():
        steps = read(root / arm / "steps.json")
        training[arm] = dict(
            steps=len(steps),
            fresh=[len(s["fresh"]) for s in lock["stages"]],
            replayed=sum(k // SIZE < r["stage"] for r in steps for k in r["pair"]),
            changed=lock["stages"][-1]["changed"],
        )
    outcomes, counts, peaks = {}, {}, {}
    for name in PLAYERS:
        outcomes[name] = []
        if name in ARMS:
            counts[name] = []
            peaks[name] = []
        for k in keys(name):
            arm = "replay" if name == "mask" else name.removesuffix("_early")
            if arm in ARMS:
                st = k // SIZE if name.endswith("_early") else 3
                ans = read(file(root / "answers", name, k))
                if ans["weights"] != info[arm]["stages"][st]["hash"]:
                    raise ValueError("Wrong model on test board")
                if name in ARMS:
                    counts[name].extend(len(r["actions"]) for r in ans["rows"])
                    for row in ans["rows"]:
                        z = np.array(row["logits"])
                        peaks[name].append(float(1 / np.exp(z - z.max()).sum()))
            rec = read(file(root, name, k))
            if rec != play(root, name, k, rec):
                raise ValueError("Recorded game does not replay")
            outcomes[name].append(rec)
    full = []
    sha = info["replay"]["stages"][-1]["hash"]
    for k in range(8):
        data = read(file(root, "exhibition", k))
        if match(None, sha, exhibition(k // 2), k % 2, data) != data:
            raise ValueError("Mismatch in a full game")
        full.append(
            dict(
                side=k % 2,
                score=data["score"],
                decisions=len(data["choices"]),
                actions=sum(len(r["actions"]) for r in data["choices"]),
            )
        )
    counts = {
        n: dict(
            decisions=len(v),
            actions=sum(v),
            median=float(np.median(v)),
            median_peak=float(np.median(peaks[n])),
            above_99=sum(p > 0.99 for p in peaks[n]),
        )
        for n, v in counts.items()
    }
    return dict(
        training=training,
        audit=audit(root),
        fitted=summarize_fit(root),
        visual=visual(root),
        test=summarize(outcomes),
        counts=counts,
        exhibition=full,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    summary = report(args.root)
    dest = args.root / "summary.json"
    if args.verify:
        compare(summary, read(dest))
    else:
        write(dest, summary)
    print(summary)
