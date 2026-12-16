"""Frozen two-policy seat-swapped evaluator for independent Qwen self-play."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from clausewitz.grand import GrandEnv
from .observation import draw, terrain_image
from .orders import categorical, components, decode
from .rollout import INIT, REVISION, choose, save_json


def _transform_image(image, mode, seed, turn, side):
    if mode == "intact":
        return image
    from PIL import Image

    arr = np.asarray(image)
    if mode == "blank":
        return Image.fromarray(np.full_like(arr, 96))
    if mode == "shuffled":
        # Shuffle 16x16 patches deterministically to destroy spatial layout while keeping color histogram.
        h, w, c = arr.shape
        patch = 16
        blocks = arr.reshape(h // patch, patch, w // patch, patch, c).transpose(0, 2, 1, 3, 4)
        flat = blocks.reshape(-1, patch, patch, c)
        rng = np.random.default_rng([seed, turn, side, 7919])
        perm = rng.permutation(len(flat))
        out = flat[perm].reshape(h // patch, w // patch, patch, patch, c).transpose(0, 2, 1, 3, 4).reshape(h, w, c)
        return Image.fromarray(out)
    raise ValueError(f"Unsupported board mode: {mode}")


def choose_with_board(backend, model, obs, board, limit, routes, seed, board_mode="intact"):
    if board_mode == "intact":
        return choose(backend, model, obs, board, limit, routes, seed)
    import mlx.core as mx
    from mlx_vlm.utils import prepare_inputs
    from .observation import RULES, prompt

    img = _transform_image(draw(obs, board), board_mode, seed, obs["turn"], obs["side"])
    batch = prepare_inputs(
        backend.processor,
        images=[img],
        prompts=backend.format_prompt(RULES, prompt(obs, limit), 1),
        image_token_index=backend.model.config.image_token_index,
        return_tensors="mlx",
    )
    outputs = model(batch)
    mx.eval(outputs)
    logits = {k: np.asarray(v) for k, v in outputs.items()}
    rng = np.random.default_rng([seed, obs["turn"], obs["side"]])
    logp = []
    orders, trace = decode(obs, routes, limit, categorical(logits, rng, logp))
    return dict(orders=orders, logp=sum(logp), factors=len(trace))


def _summarize_seat_turns(turns, seat):
    stops = 0
    total_orders = 0
    scheduled = 0
    for pair in turns:
        orders = pair[seat]["orders"]
        if not orders:
            stops += 1
        total_orders += len(orders)
        scheduled += sum(1 for o in orders if "at" in o)
    n = max(len(turns), 1)
    return dict(
        turns=len(turns),
        stops=stops,
        stop_rate=stops / n,
        orders=total_orders,
        orders_per_turn=total_orders / n,
        scheduled=scheduled,
        scheduled_rate=scheduled / max(total_orders, 1),
    )


def play_match(site, seed, seat0_fn, seat1_fn, meta):
    """Play one frozen two-policy game with simultaneous fog-of-war views."""
    with GrandEnv() as env:
        a = env.reset(site=site, seed=seed)
        limit = env.terrain["limit"]
        board = terrain_image(env.terrain["tiles"], a["width"])
        routes = components(env.terrain["tiles"], a["width"])
        turns = []
        start = time.monotonic()
        while not a["done"]:
            obs0, obs1 = a, env.view(1)
            p0 = seat0_fn(obs0, board, limit, routes, seed)
            p1 = seat1_fn(obs1, board, limit, routes, seed)
            a, reward, done = env.step(p0["orders"], opponent=p1["orders"])
            turns.append([p0, p1])
            if done or len(turns) % 25 == 1:
                print(
                    f"[eval {site} seed={seed} leg={meta.get('leg')}] turn {len(turns)}/{limit} "
                    f"elapsed={time.monotonic()-start:.1f}s",
                    flush=True,
                )
        result = a["strategy"]["result"]
        armies = a["strategy"]["armies"]
        # On terminal turns `strategy.armies` contains BOTH sides — filter strictly by seat!
        own_broken = [
            any(int(ar.get("side", -1)) == seat and ar.get("brokenAt") is not None for ar in armies)
            for seat in (0, 1)
        ]
        lost_org = [not bool(result["sides"][seat]["standing"]) for seat in (0, 1)]
        return dict(
            config=dict(site=site, game_seed=seed, **meta),
            turns=turns,
            returns=[reward, -reward],
            score=[s["score"] for s in result["sides"]],
            collapsed=lost_org,
            own_army_broken=own_broken,
            seat_stats=[_summarize_seat_turns(turns, 0), _summarize_seat_turns(turns, 1)],
            elapsed_seconds=round(time.monotonic() - start, 2),
        )


def _outcome_score(ret):
    return 1.0 if ret > 0 else 0.5 if ret == 0 else 0.0


def bootstrap_ci(values, n_boot=10000, seed=12345):
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [float(lo), float(hi)]


def summarize_pairs(records):
    """Aggregate paired seat-swapped results with whole-seed-pair bootstrap CI."""
    pair_scores = []
    pair_margins = []
    by_seat = {0: [], 1: []}
    challenger_stats = {0: [], 1: []}
    baseline_stats = {0: [], 1: []}
    for rec in records:
        leg_f = rec["challenger_as_0"]
        leg_c = rec["challenger_as_1"]
        s0 = _outcome_score(leg_f["returns"][0])
        s1 = _outcome_score(leg_c["returns"][1])
        pair_scores.append(0.5 * (s0 + s1))
        m0 = leg_f["score"][0] - leg_f["score"][1]
        m1 = leg_c["score"][1] - leg_c["score"][0]
        pair_margins.append(0.5 * (m0 + m1))
        by_seat[0].append(dict(score=s0, ret=leg_f["returns"][0], margin=m0,
                               challenger_collapsed=leg_f["collapsed"][0],
                               baseline_collapsed=leg_f["collapsed"][1]))
        by_seat[1].append(dict(score=s1, ret=leg_c["returns"][1], margin=m1,
                               challenger_collapsed=leg_c["collapsed"][1],
                               baseline_collapsed=leg_c["collapsed"][0]))
        challenger_stats[0].append(leg_f["seat_stats"][0])
        baseline_stats[1].append(leg_f["seat_stats"][1])
        challenger_stats[1].append(leg_c["seat_stats"][1])
        baseline_stats[0].append(leg_c["seat_stats"][0])

    def seat_summary(rows, c_stats, b_stats):
        wins = sum(1 for r in rows if r["ret"] > 0)
        draws = sum(1 for r in rows if r["ret"] == 0)
        losses = sum(1 for r in rows if r["ret"] < 0)
        return dict(
            games=len(rows),
            wins=wins,
            draws=draws,
            losses=losses,
            mean_score=float(np.mean([r["score"] for r in rows])),
            mean_margin=float(np.mean([r["margin"] for r in rows])),
            challenger_collapse_rate=float(np.mean([r["challenger_collapsed"] for r in rows])),
            baseline_collapse_rate=float(np.mean([r["baseline_collapsed"] for r in rows])),
            challenger_stop_rate=float(np.mean([s["stop_rate"] for s in c_stats])),
            baseline_stop_rate=float(np.mean([s["stop_rate"] for s in b_stats])),
            challenger_orders_per_turn=float(np.mean([s["orders_per_turn"] for s in c_stats])),
            baseline_orders_per_turn=float(np.mean([s["orders_per_turn"] for s in b_stats])),
            challenger_scheduled_rate=float(np.mean([s["scheduled_rate"] for s in c_stats])),
            baseline_scheduled_rate=float(np.mean([s["scheduled_rate"] for s in b_stats])),
        )

    return dict(
        pairs=len(records),
        games=2 * len(records),
        paired_mean_score=float(np.mean(pair_scores)),
        paired_score_ci95=bootstrap_ci(pair_scores),
        paired_mean_margin=float(np.mean(pair_margins)),
        paired_margin_ci95=bootstrap_ci(pair_margins),
        per_seed_scores=pair_scores,
        challenger_as_side0=seat_summary(by_seat[0], challenger_stats[0], baseline_stats[1]),
        challenger_as_side1=seat_summary(by_seat[1], challenger_stats[1], baseline_stats[0]),
    )


def _weights_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path else None


def evaluate(
    root,
    site,
    seeds,
    challenger_weights,
    baseline_weights=None,
    init=INIT,
    board_mode="intact",
):
    import mlx.core as mx
    from clausewitz.llm.policy_gradient import snapshot
    from clausewitz.llm.route_learning import restore
    from .qwen import load

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    ch_digest = _weights_digest(challenger_weights)
    ba_digest = _weights_digest(baseline_weights)
    spec = dict(
        site=site,
        seeds=list(seeds),
        init=init,
        base=REVISION,
        challenger=ch_digest,
        baseline=ba_digest,
        board_mode=board_mode,
    )
    save_json(root / "protocol.json", spec)

    backend_b, model_b, _ = load(init)
    if baseline_weights:
        restore(model_b, mx.load(str(baseline_weights)))
    backend_c, model_c, _ = load(init)
    if challenger_weights:
        restore(model_c, mx.load(str(challenger_weights)))

    snap_b0 = {k: np.asarray(v.astype(mx.float32)).copy() for k, v in snapshot(model_b).items()}
    snap_c0 = {k: np.asarray(v.astype(mx.float32)).copy() for k, v in snapshot(model_c).items()}

    def make_fn(backend, model):
        return lambda obs, board, limit, routes, seed: choose_with_board(
            backend, model, obs, board, limit, routes, seed, board_mode=board_mode
        )

    fn_b = make_fn(backend_b, model_b)
    fn_c = make_fn(backend_c, model_c)

    records = []
    for seed in seeds:
        rec = dict(seed=seed)
        for leg, s0, s1 in (
            ("challenger_as_0", fn_c, fn_b),
            ("challenger_as_1", fn_b, fn_c),
        ):
            path = root / f"{seed}_{leg}.json"
            if path.exists():
                doc = json.loads(path.read_text())
            else:
                meta = dict(
                    leg=leg,
                    init=init,
                    base=REVISION,
                    challenger=ch_digest,
                    baseline=ba_digest,
                    board_mode=board_mode,
                )
                doc = play_match(site, seed, s0, s1, meta)
                save_json(path, doc)
            rec[leg] = doc
        records.append(rec)

    # Assert strict immutability of both policies across the entire evaluation.
    for k, arr0 in snap_b0.items():
        assert np.array_equal(arr0, np.asarray(snapshot(model_b)[k].astype(mx.float32))), f"Baseline mutated: {k}"
    for k, arr0 in snap_c0.items():
        assert np.array_equal(arr0, np.asarray(snapshot(model_c)[k].astype(mx.float32))), f"Challenger mutated: {k}"

    summary = dict(protocol=spec, **summarize_pairs(records))
    save_json(root / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--site", default="waterloo")
    p.add_argument("--start", type=int, default=52001)
    p.add_argument("--pairs", type=int, default=8)
    p.add_argument("--challenger", type=Path, required=True)
    p.add_argument("--baseline", type=Path, default=None)
    p.add_argument("--board-mode", choices=("intact", "blank", "shuffled"), default="intact")
    args = p.parse_args()
    evaluate(
        args.root,
        args.site,
        list(range(args.start, args.start + args.pairs)),
        args.challenger,
        args.baseline,
        board_mode=args.board_mode,
    )
