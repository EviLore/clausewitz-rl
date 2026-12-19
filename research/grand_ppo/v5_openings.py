"""Matched opening and continuation interventions for the v5 French seat."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from research.independent_v2.scenarios import (
    DEV_EVAL_SEEDS,
    LOCKED_TEST_SEEDS,
    assert_disjoint_panels,
    engine_sha256,
)

from .obs import build_orders_multi
from .plans import MAX_ORDERS, PlanMemory, batch_states, decision_state
from .v3 import validate_seed
from .v3_eval import _load_v3_model
from .v5_decode import BASE, ROOT
from .vec_env import VecGrandEnv

SEEDS = tuple(range(114801, 114817))
FOLLOWUP_SEEDS = tuple(range(114821, 114837))
OPENINGS = ("stop", "farm", "defense", "both")
CONTINUATIONS = ("v5_42", "v5_137", "persist", "cycle")
FARM = (0, 5)
DEFENSE = (1, 2, 3, 4, 6, 7)
HYBRIDS = ("v5_42", "v5_137", "cycle", "v5_42_farm", "v5_42_defense", "v5_137_farm", "v5_137_defense")
ARCHIVE = Path(__file__).with_name("results_v5_openings.json.gz")


def fingerprint(obs):
    return hashlib.sha256(json.dumps(obs, sort_keys=True, allow_nan=False).encode()).hexdigest()


def scripted_orders(obs, enc, opening, continuation, group=None):
    t = obs["turn"]
    orders = []
    for slot in enc["corps"]:
        c = obs["corps"][slot]
        n = c["number"]
        farm = n in FARM
        if group is not None and n not in group:
            continue
        if t <= 3:
            enabled = opening == "both" or opening == ("farm" if farm else "defense")
            if not enabled or t != (2 if farm or n in DEFENSE[:2] else 3):
                continue
            mode = "press" if farm else "march"
        else:
            if continuation != "cycle" or t < (10 if farm else 12):
                continue
            mode = "press" if farm and t >= 29 and (t - 29) % 9 < 5 else "hold"
            if c["pending"] or c["order"]["mode"] == mode:
                continue
        order = {"c": c["id"], "mode": mode}
        if mode != "hold":
            goal = obs["goals"][1 if farm else 4]
            if goal["name"] != ("La Haye Sainte" if farm else "Plancenoit"):
                raise ValueError("Unexpected objective layout")
            order["target"] = goal["i"]
        orders.append(order)
        if len(orders) == MAX_ORDERS:
            break
    return orders


def allocate(obs, enc, proposed, group):
    """Give the specified corps to the schedule, with no redraw for canceled orders."""
    controlled = {c["id"] for c in obs["corps"] if c["number"] in group}
    scheduled = scripted_orders(obs, enc, "both", "cycle", group)
    available = [o for o in proposed if o["c"] not in controlled]
    return (scheduled + available)[:MAX_ORDERS]


@torch.no_grad()
def play(vec, seeds, opening, continuation, policy):
    encs, _ = vec.reset_all(["waterloo"] * len(seeds), list(seeds), [0] * len(seeds))
    memories = [PlanMemory() for _ in seeds]
    rows = [
        {
            "start": fingerprint(slot.obs),
            "opening_orders": 0,
            "later_orders": 0,
            "first_later_turn": None,
            "opening": opening,
            "continuation": continuation,
        }
        for slot in vec.slots
    ]
    live = list(range(len(seeds)))
    while live:
        orders, states = {}, []
        for i in live:
            obs = vec.slots[i].obs
            turn = obs["turn"]
            if turn == 4:
                rows[i]["handoff"] = fingerprint(obs)
            if policy is not None:
                history = memories[i].observe(obs, encs[i])
                memories[i].review_at = turn + 1
                if turn >= 4:
                    states.append(decision_state(obs, encs[i], history, True))
                    continue
            orders[i] = scripted_orders(obs, encs[i], opening, continuation)
        if states:
            picks = policy(
                batch_states(states, torch.device("cpu")), False, sample=lambda x, k, f: x.argmax(-1)
            )
            for i, pick in zip(live, picks["actions"].numpy(), strict=True):
                orders[i] = build_orders_multi(
                    vec.slots[i].obs, encs[i]["corps"], *pick[:-1].reshape(MAX_ORDERS, 3).T
                )
                if continuation.endswith(("_farm", "_defense")):
                    group = FARM if continuation.endswith("_farm") else DEFENSE
                    orders[i] = allocate(vec.slots[i].obs, encs[i], orders[i], group)
        futures = {}
        for i in live:
            t = vec.slots[i].obs["turn"]
            if t >= 4 and orders[i] and rows[i]["first_later_turn"] is None:
                rows[i]["first_later_turn"] = t
            rows[i]["opening_orders" if t <= 3 else "later_orders"] += len(orders[i])
            futures[i] = vec._pool.submit(vec._step_one, i, orders[i], "staff")
        live = []
        for i, f in futures.items():
            result = f.result()
            if len(vec.slots[i].env.last_issued[0]) != len(orders[i]):
                raise ValueError("Engine did not issue all intended orders")
            if result["done"]:
                rows[i].update(result["info"])
            else:
                encs[i] = result["enc"]
                live.append(i)
    return rows


def run(continuation, followup=False):
    if continuation not in (HYBRIDS if followup else CONTINUATIONS):
        raise ValueError("Unexpected continuation")
    seeds = FOLLOWUP_SEEDS if followup else SEEDS
    for seed in seeds:
        validate_seed(seed, training=True)
    assert_disjoint_panels(
        probe=SEEDS,
        followup=FOLLOWUP_SEEDS,
        development=DEV_EVAL_SEEDS,
        locked=LOCKED_TEST_SEEDS,
        reserved_v6=range(114001, 114801),
    )
    torch.set_num_threads(1)
    base = json.loads(BASE.read_text())
    if engine_sha256() != base["engine_sha256"]:
        raise ValueError("Wrong engine")
    policy = sha = None
    if continuation.startswith("v5_"):
        sd = int(continuation.split("_")[1])
        entry = base["models_holdout"][f"v5_s{sd}_ppo_best"]
        policy, cfg, sha = _load_v3_model(ROOT / entry["checkpoint"])
        if (
            sha != entry["weights_sha256"]
            or cfg["arm"] != "waypoint-turn"
            or entry["is_imitation_control"]
        ):
            raise ValueError("Wrong weights")
        policy.eval()
    rows = []
    with VecGrandEnv(8) as vec:
        for opening in ("both",) if followup else OPENINGS:
            for start in range(0, len(seeds), vec.n_envs):
                rows.extend(play(vec, seeds[start : start + vec.n_envs], opening, continuation, policy))
            print(continuation, opening, "complete", flush=True)
    return {"engine_sha256": engine_sha256(), "weights_sha256": sha, "games": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("continuation", choices=sorted(set(CONTINUATIONS + HYBRIDS)))
    parser.add_argument("--followup", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / (("followup-" if args.followup else "") + args.continuation + ".json")
    if dest.exists():
        raise FileExistsError(dest)
    data = run(args.continuation, args.followup)
    with dest.open("x") as fp:
        json.dump(data, fp, allow_nan=False)
