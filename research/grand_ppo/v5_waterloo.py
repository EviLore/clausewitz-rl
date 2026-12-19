"""Explore first-order STOP choices by the frozen v5 Waterloo France policies."""

import argparse
import json
from pathlib import Path

import torch

from research.independent_v2.scenarios import engine_sha256

from .obs import build_orders_multi
from .plans import MAX_ORDERS, PlanMemory, batch_states, decision_state
from .v3_eval import _load_v3_model
from .v5_decode import BASE, FITS, PANELS, ROOT
from .vec_env import VecGrandEnv

RULES = ("greedy", "group", "require")
ARCHIVE = Path(__file__).with_name("results_v5_waterloo.json")


def first_choice(logits, rule):
    """Inputs are already masked by the policy, with STOP at index zero."""
    stop, corps = logits[:, 0], logits[:, 1:]
    best, actor = corps.max(dim=1)
    legal = best > -1e8
    majority = legal & (corps.logsumexp(dim=1) > stop)
    issue = {"greedy": best > stop, "group": majority, "require": legal}[rule] & legal
    return torch.where(issue, actor + 1, 0), legal, majority


@torch.no_grad()
def play(vec, model, seeds, rule):
    encs, _ = vec.reset_all(["waterloo"] * len(seeds), seeds, [0] * len(seeds))
    memories = [PlanMemory() for _ in seeds]
    rows = [{"legal_turns": 0, "majority_turns": 0, "active_turns": 0, "orders": 0} for _ in seeds]
    live = list(range(len(seeds)))
    while live:
        states = []
        for i in live:
            obs = vec.slots[i].obs
            history = memories[i].observe(obs, encs[i])
            memories[i].review_at = obs["turn"] + 1
            states.append(decision_state(obs, encs[i], history, True))

        def select(logits, order, factor, live=live):
            if order or factor:
                return logits.argmax(dim=-1)
            choice, legal, majority = first_choice(logits, rule)
            for i, ok, more in zip(live, legal.tolist(), majority.tolist(), strict=True):
                rows[i]["legal_turns"] += int(ok)
                rows[i]["majority_turns"] += int(more)
            return choice

        picks = model(batch_states(states, torch.device("cpu")), False, sample=select)["actions"].numpy()
        futures = {}
        for i, pick in zip(live, picks, strict=True):
            orders = build_orders_multi(
                vec.slots[i].obs, encs[i]["corps"], *pick[:-1].reshape(MAX_ORDERS, 3).T
            )
            rows[i]["orders"] += len(orders)
            rows[i]["active_turns"] += int(bool(orders))
            futures[i] = vec._pool.submit(vec._step_one, i, orders, "staff")
        live = []
        for i, future in futures.items():
            res = future.result()
            if res["done"]:
                rows[i].update(res["info"])
            else:
                encs[i] = res["enc"]
                live.append(i)
    return rows


def run():
    torch.set_num_threads(1)
    base = json.loads(BASE.read_text())
    if base["engine_sha256"] != engine_sha256():
        raise ValueError("Wrong engine")
    data = {"engine_sha256": engine_sha256(), "fits": {}}
    with VecGrandEnv(8) as vec:
        for sd in FITS:
            entry = base["models_holdout"][f"v5_s{sd}_ppo_best"]
            model, cfg, sha = _load_v3_model(ROOT / entry["checkpoint"])
            if (
                sha != entry["weights_sha256"]
                or cfg["arm"] != "waypoint-turn"
                or entry["is_imitation_control"]
            ):
                raise ValueError("Wrong weights")
            fit = data["fits"][str(sd)] = {"weights_sha256": sha}
            for panel, (seeds, _) in PANELS.items():
                fit[panel] = {}
                for rule in RULES:
                    rows = play(vec, model.eval(), seeds, rule)
                    fit[panel][rule] = rows
                    print(sd, panel, rule, "complete", flush=True)
    return data


def summarize(data):
    totals = {}
    for rule in RULES:
        rows = [row for fit in data["fits"].values() for panel in PANELS for row in fit[panel][rule]]
        keys = ("orders", "active_turns", "turns", "legal_turns", "majority_turns", "collapsed")
        totals[rule] = {key: sum(row[key] for row in rows) for key in keys}
        totals[rule]["wdl"] = [sum(row["reward"] == r for row in rows) for r in (1, 0, -1)]
        totals[rule]["margin"] = sum(row["margin"] for row in rows) / len(rows)
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", type=Path, help="Run the interventions into a new JSON file")
    args = parser.parse_args()
    if args.simulate:
        if args.simulate.exists():
            raise FileExistsError(args.simulate)
        result = run()
        with args.simulate.open("x") as stream:
            json.dump(result, stream, allow_nan=False, indent=2)
            stream.write("\n")
    else:
        result = json.loads(ARCHIVE.read_text())
    print(json.dumps(summarize(result), indent=2))
