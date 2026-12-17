"""Replay the dev order counts of a Grand PPO v3 player with random legal orders."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from research.independent.orders import UNTARGETED
from research.independent_v2.scenarios import engine_sha256

from . import v3
from .plans import MAX_ORDERS, GrandPlanPolicy, destination_mask
from .vec_env import VecGrandEnv


def random_orders(obs, enc, count, waypoints, rng):
    """Match the requested count whenever enough distinct corps are available."""
    n = min(count, len(enc["corps"]))
    if not n:
        return []
    legal = destination_mask(obs, enc, waypoints)
    orders = []
    for i in rng.choice(list(enc["corps"]), size=n, replace=False):
        mode = obs["modes"][rng.integers(len(obs["modes"]))]
        order = {"c": enc["corps"][i]["corps_id"], "mode": mode}
        if mode not in UNTARGETED:
            order["target"] = int(rng.choice(np.flatnonzero(legal[i])))
        orders.append(order)
    return orders


def verify_trace(record):
    counts = record["order_counts"]
    if (
        len(counts) != record["turns"]
        or sum(counts) != record["orders"]
        or counts.count(0) != record["empty_turns"]
        or any(type(n) is not int or not 0 <= n <= MAX_ORDERS for n in counts)
    ):
        raise ValueError("Invalid order count trace")


def control_batch(vec, arm, records, control_seed):
    seed = records[0]["seed"]
    v3.validate_seed(seed, training=False)
    if [(r["site"], r["side"], r["seed"]) for r in records] != [
        (site, side, seed) for site, side in v3.JOBS
    ]:
        raise ValueError("Incomplete or misaligned development block")
    for record in records:
        verify_trace(record)
    encs, _ = vec.reset_all(
        [s for s, _ in v3.JOBS], [seed] * len(records), [p for _, p in v3.JOBS]
    )
    actual = [[] for _ in records]
    live = list(range(len(records)))
    results = [None] * len(records)
    while live:
        futures = {}
        for i in live:
            obs = vec.slots[i].obs
            seq = records[i]["order_counts"]
            t = obs["turn"] - 1
            # The neural game may have ended first. Issue no further orders.
            requested = seq[t] if t < len(seq) else 0
            rng = np.random.default_rng([control_seed, seed, i, t])
            orders = random_orders(
                obs, encs[i], requested, arm.startswith("waypoint-"), rng
            )
            actual[i].append(len(orders))
            futures[i] = vec._pool.submit(vec._step_one, i, orders, "staff")
        live = []
        for i, fut in futures.items():
            step = fut.result()
            if not step["done"]:
                live.append(i)
                encs[i] = step["enc"]
                continue
            counts = actual[i]
            reference = records[i]
            result = step["info"]
            result.update(
                order_counts=counts, orders=sum(counts), empty_turns=counts.count(0)
            )
            verify_trace(result)
            results[i] = {
                "policy": reference,
                "random": result,
                "same_trace": reference["order_counts"] == counts,
                "order_shortfall": reference["orders"] - result["orders"],
                "score_difference": (reference["reward"] - result["reward"]) / 2,
            }
    return results


def evaluate(folder, arm, control_seed=29):
    summary = json.loads((folder / "summary.json").read_text())
    config = summary["config"]
    if (
        config["arm"] != arm
        or arm not in v3.ARMS
        or summary["engine_sha256"] != engine_sha256()
    ):
        raise ValueError("Mismatched arm or engine")
    seeds = config["dev_seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct development seeds")
    for seed in seeds:
        v3.validate_seed(seed, training=False)
    records = summary["evaluation"]["per_game"]
    if len(records) != len(v3.JOBS) * len(seeds):
        raise ValueError("Incorrect development panel size")
    replay = any("order_counts" not in r for r in records)
    if replay:
        # Early v3 summaries did not include counts. Never silently substitute a different run.
        path = folder / "final.pt"
        if hashlib.sha256(path.read_bytes()).hexdigest() != summary["weights_sha256"]:
            raise ValueError("Checkpoint digest mismatch")
        model = GrandPlanPolicy(config["width"]).to(config["device"])
        model.load_state_dict(
            torch.load(path, map_location=config["device"], weights_only=True)["model"]
        )
    pairs = []
    with VecGrandEnv(len(v3.JOBS)) as vec:
        for seed in seeds:
            block = [r for r in records if r["seed"] == seed]
            if replay:
                _, regenerated = v3.play_batch(
                    vec,
                    model,
                    arm,
                    seed,
                    training=False,
                    policy_seed=config["eval_policy_seed"],
                )
                if len(block) != len(regenerated) or any(
                    any(b[k] != v for k, v in a.items())
                    for a, b in zip(block, regenerated, strict=True)
                ):
                    raise ValueError("Could not reproduce original evaluation")
                block = regenerated
            if len(block) != len(v3.JOBS):
                raise ValueError("Missing game in development block")
            pairs.extend(control_batch(vec, arm, block, control_seed))
    return {
        "arm": arm,
        "control_seed": control_seed,
        "replayed_policy": replay,
        "weights_sha256": summary["weights_sha256"],
        "engine_sha256": summary["engine_sha256"],
        "games": len(pairs),
        "identical_traces": sum(p["same_trace"] for p in pairs),
        "order_shortfall": sum(p["order_shortfall"] for p in pairs),
        "policy_score": float(
            np.mean([(p["policy"]["reward"] + 1) / 2 for p in pairs])
        ),
        "random_score": float(
            np.mean([(p["random"]["reward"] + 1) / 2 for p in pairs])
        ),
        "pairs": pairs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--arm", choices=(*v3.ARMS, "all"), default="all")
    parser.add_argument("--control-seed", type=int, default=29)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    for arm in v3.ARMS if args.arm == "all" else [args.arm]:
        folder = args.root / arm
        result = evaluate(folder, arm, args.control_seed)
        out = folder / f"control_{args.control_seed}.json"
        out.write_text(json.dumps(result, indent=2) + "\n")
        print(
            f"{arm} policy {result['policy_score']:.4f}, random {result['random_score']:.4f}, identical traces {result['identical_traces']}/{result['games']}",
            flush=True,
        )
