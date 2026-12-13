"""Allocate matched continuations and select high-confidence mistakes for rehearsal."""

import numpy as np

from clausewitz.game import HOLD
from clausewitz.llm.route_report import read
from research.direct.arena import file
from research.direct.games import active, legal
from research.transfer.learn import teacher
from research.value.games import EXTEND, SCREEN, N, means, start, task, trial
from research.value.policy import query, softmax, validate


def position(root, k, rows):
    t = task("train", k)
    _, env = start(t, k % 2, read(file(root, "train", k))["start"])
    for row in rows:
        if not active(env, k % 2):
            raise ValueError("Roll-in exceeded window")
        validate(env, row)
        env.step(row["pick"])
    return env


def collect(policy, root, k):
    env = position(root, k, [])
    rows = []
    for _ in range(1 + k % 3):
        if not active(env, k % 2):
            break
        rows.append(query(policy, env))
        env.step(rows[-1]["pick"])
    return dict(k=k, rows=rows, decision=query(policy, env) if active(env, k % 2) else None)


def candidates(env, k, row, teacher_probs):
    legal_set = legal(env)
    occupied = env.legal_masks()[1]
    order = np.argsort(-np.array(row["logits"]), kind="stable").tolist()
    ids = [order[0], int(np.argmax(teacher_probs))]
    for kind in (True, False):
        ids.extend(
            [i for i in order if legal_set[i] != HOLD and bool(occupied[legal_set[i]]) == kind][:1]
        )
    ids.extend(np.random.default_rng(300 + k).permutation(len(order)).tolist())
    return list(dict.fromkeys(ids))[:6]


def finalists(games):
    # Keep a leader. Favor noisy alternatives whose gap could plausibly close.
    q = means(games)
    leader = int(q.argmax())
    uncertainty = np.std([[g["score"] for g in r] for r in games], axis=1)
    priority = (0.15 + uncertainty) / (0.25 + q[leader] - q)
    priority[leader] = np.inf
    return np.argsort(-priority, kind="stable")[:3].tolist()


def label(job):
    root, record, saved = job
    k = record["k"]
    t = task("train", k)
    env = position(root, k, record["rows"])
    if len(record["rows"]) != 1 + k % 3 and active(env, k % 2):
        raise ValueError("Wrong roll-in length")
    if not active(env, k % 2):
        if record["decision"] is not None:
            raise ValueError("Extra decision")
        return None
    row = record["decision"]
    validate(env, row)
    p = teacher(env) if saved is None else saved["teacher"]
    if len(p) != len(legal(env)) or min(p) < 0 or not np.isclose(sum(p), 1):
        raise ValueError("Bad teacher")
    ids = candidates(env, k, row, p)

    def draw(i, j):
        return trial(
            env, t, k % 2, j, row["actions"][ids[i]], None if saved is None else saved["games"][i][j]
        )

    games = [[draw(i, j) for j in range(SCREEN)] for i in range(len(ids))]
    extra = finalists(games)
    for i in extra:
        games[i].extend(draw(i, j) for j in range(SCREEN, SCREEN + EXTEND))
    return dict(teacher=p, ids=ids, games=games, extra=extra)


def priority(rec):
    q = means(rec["label"]["games"])
    return float(softmax(rec["decision"]["logits"]).max() * (q.max() - q[0]))


def schedule(records, stage, arm):
    fresh = [k for k in records if k // N == stage and records[k]["label"]]
    if not fresh:
        raise ValueError("No new examples")
    old = [k for k in records if k // N < stage and records[k]["label"]]
    rng = np.random.default_rng(942 + stage)
    if arm in ("replay", "combined") and old:
        extra = sorted(old, key=lambda k: (-priority(records[k]), k))[:4]
    else:
        extra = rng.choice(fresh, 4, replace=len(fresh) < 4).tolist()
    if len(extra) < 4:
        extra = (extra * 4)[:4]
    batch = fresh + extra
    while len(batch) < N + 4:
        batch.append(int(rng.choice(fresh)))
    rng.shuffle(batch)
    return [batch[i : i + 2] for i in range(0, len(batch), 2)]
