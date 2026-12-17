"""Matched Grand PPO v3 factorial experiment against built-in staff.

Each update collects a complete campaign from both seats on all three maps.
Training and development use the same fixed budgets across all four arms.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from research.independent_v2.scenarios import (
    DEV_EVAL_SEEDS,
    GRAND_PPO_TRAIN_START,
    engine_sha256,
)

from .obs import SITES, build_orders_multi
from .plans import (
    DURATIONS,
    MAX_ORDERS,
    GrandPlanPolicy,
    PlanMemory,
    batch_states,
    decision_state,
)
from .train import _sample_isolated
from .vec_env import VecGrandEnv

ARMS = ("flat-turn", "waypoint-turn", "flat-plan", "waypoint-plan")
JOBS = tuple((site, side) for site in SITES for side in (0, 1))
TRAIN_STOP = 115000


def validate_seed(seed, training):
    panel = range(GRAND_PPO_TRAIN_START, TRAIN_STOP) if training else DEV_EVAL_SEEDS
    if seed not in panel:
        raise ValueError(
            f"Seed {seed} outside v3 {'training' if training else 'development'} pool"
        )


def finish_episode(steps, result, gamma=0.995, lam=0.95, pbrs=0.25):
    """Semi-Markov GAE. Discount by actual elapsed turns, including interrupts."""
    next_turn = result["turns"] + 1
    next_value = next_phi = gae = 0.0
    for step in reversed(steps):
        elapsed = next_turn - step["turn"]
        terminal = next_turn == result["turns"] + 1
        reward = result["reward"] * gamma ** (elapsed - 1) if terminal else 0.0
        reward += pbrs * (gamma**elapsed * next_phi - step["phi"])
        delta = reward + gamma**elapsed * next_value - step["value"]
        gae = delta + (gamma * lam) ** elapsed * gae
        step.update(
            advantage=gae,
            ret=step["value"] + gae,
            side=result["side"],
            margin=result["margin"] / 8,
            collapse=float(result["collapsed"]),
        )
        next_turn, next_value, next_phi = step["turn"], step["value"], step["phi"]


@torch.no_grad()
def play_batch(vec, model, arm, seed, *, training, policy_seed=101):
    """Run six matched games. Return decision-level traces only for training."""
    validate_seed(seed, training)
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm}")
    persistent = arm.endswith("-plan")
    waypoints = arm.startswith("waypoint-")
    device = next(model.parameters()).device
    model.eval()
    encs, _ = vec.reset_all(
        [s for s, _ in JOBS], [seed] * len(JOBS), [p for _, p in JOBS]
    )
    memories = [PlanMemory() for _ in JOBS]
    paths = [[] for _ in JOBS]
    records = [
        {
            "decisions": 0,
            "empty_turns": 0,
            "orders": 0,
            "targeted": 0,
            "objectives": 0,
            "repeats": 0,
            "review_intervals": [0] * len(DURATIONS),
        }
        for _ in JOBS
    ]
    live = list(range(len(JOBS)))
    while live:
        review, states = [], []
        orders = {i: [] for i in live}
        for i in live:
            obs = vec.slots[i].obs
            history = memories[i].observe(obs, encs[i])
            if obs["turn"] >= memories[i].review_at:
                review.append(i)
                states.append(decision_state(obs, encs[i], history, waypoints))
        if review:
            # Each site shares the engine seed but has its own action stream.
            slots = [
                SimpleNamespace(
                    seed=seed * len(SITES) + SITES.index(vec.slots[i].site),
                    obs=vec.slots[i].obs,
                )
                for i in review
            ]

            def sample(logits, k, factor, slots=slots):
                return _sample_isolated(
                    logits,
                    deterministic=False,
                    policy_seed=policy_seed,
                    slots=slots,
                    step_k=k,
                    factor=factor,
                )

            out = model(batch_states(states, device), persistent, sample=sample)
            actions = out["actions"].cpu().numpy()
            logps, values = out["logp"].tolist(), out["value"].tolist()
            for j, i in enumerate(review):
                obs = vec.slots[i].obs
                pick = actions[j]
                actors, modes, targets = pick[:-1].reshape(MAX_ORDERS, 3).T
                orders[i] = build_orders_multi(
                    obs, encs[i]["corps"], actors, modes, targets
                )
                memories[i].review_at = obs["turn"] + DURATIONS[pick[-1]]
                records[i]["decisions"] += 1
                records[i]["review_intervals"][pick[-1]] += 1
                current = {c["id"]: c["pending"] or c["order"] for c in obs["corps"]}
                for order in orders[i]:
                    old = current[order["c"]]
                    if (old["mode"], old.get("target", -1)) == (
                        order["mode"],
                        order.get("target", -1),
                    ):
                        records[i]["repeats"] += 1
                if training:
                    paths[i].append(
                        {
                            "state": states[j],
                            "actions": pick,
                            "logp": logps[j],
                            "value": values[j],
                            "phi": encs[i]["public_potential"],
                            "turn": obs["turn"],
                        }
                    )

        futures = {
            i: vec._pool.submit(vec._step_one, i, orders[i], "staff") for i in live
        }
        live = []
        for i, future in futures.items():
            result = future.result()
            rec = records[i]
            goals = {g["i"] for g in vec.slots[i].obs["goals"]}
            if not training:
                rec.setdefault("order_counts", []).append(len(orders[i]))
            rec["empty_turns"] += int(not orders[i])
            rec["orders"] += len(orders[i])
            rec["targeted"] += sum("target" in o for o in orders[i])
            rec["objectives"] += sum(o.get("target") in goals for o in orders[i])
            if result["done"]:
                rec.update(result["info"], interrupts=memories[i].interrupts)
                if training:
                    finish_episode(paths[i], rec)
            else:
                encs[i] = result["enc"]
                live.append(i)
    return [step for path in paths for step in path], records


def update(model, optimizer, arm, steps, generator, *, epochs=2, minibatches=12):
    """Clip the joint plan likelihood. Each decision receives one advantage."""
    device = next(model.parameters()).device
    advantages = np.array([s["advantage"] for s in steps], dtype=np.float32)
    seats = np.array([s["side"] for s in steps])
    for side in (0, 1):
        subset = advantages[seats == side]
        if len(subset) > 1:
            advantages[seats == side] = (subset - subset.mean()) / (subset.std() + 1e-8)
    model.train()
    losses = []
    for _ in range(epochs):
        order = torch.randperm(len(steps), generator=generator)
        for indices in order.tensor_split(min(minibatches, len(steps))):
            batch = [steps[j] for j in indices.tolist()]
            x = batch_states([row["state"] for row in batch], device)

            def field(name, batch=batch):
                return torch.tensor(
                    [row[name] for row in batch], device=device, dtype=torch.float32
                )

            actions = torch.from_numpy(np.stack([row["actions"] for row in batch])).to(
                device
            )
            out = model(x, arm.endswith("-plan"), actions=actions)
            adv = torch.from_numpy(advantages[indices.numpy()]).to(device)
            ratio = (out["logp"] - field("logp")).clamp(-10, 10).exp()
            pg = -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
            vf = F.mse_loss(out["value"], field("ret"))
            aux = F.smooth_l1_loss(out["margin"], field("margin"))
            aux += F.binary_cross_entropy_with_logits(
                out["collapse"], field("collapse")
            )
            loss = pg + 0.5 * vf + 0.25 * aux - 0.001 * out["entropy"].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            losses.append(loss.item())
    return {"optimizer_steps": len(losses), "mean_loss": float(np.mean(losses))}


def summarize(records):
    return {
        "games": len(records),
        "turns": sum(r["turns"] for r in records),
        "decisions": sum(r["decisions"] for r in records),
        "score": float(np.mean([(r["reward"] + 1) / 2 for r in records])),
        "per_game": records,
    }


def train(
    out,
    arm,
    *,
    updates=1,
    width=16,
    eval_seeds=1,
    seed=42,
    train_start=GRAND_PPO_TRAIN_START,
    device="cpu",
    epochs=2,
):
    if arm not in ARMS or width < 8 or width % 8 or updates < 1 or epochs < 1:
        raise ValueError("Invalid arm, width, updates or epochs")
    if not 1 <= eval_seeds <= len(DEV_EVAL_SEEDS):
        raise ValueError("Invalid development seed count")
    validate_seed(train_start, True)
    validate_seed(train_start + updates - 1, True)
    dev = DEV_EVAL_SEEDS[:eval_seeds]
    config = {
        "arm": arm,
        "updates": updates,
        "width": width,
        "seed": seed,
        "epochs": epochs,
        "max_orders": MAX_ORDERS,
        "intervals": list(DURATIONS),
        "train_start": train_start,
        "dev_seeds": list(dev),
        "opponent": "staff",
        "device": str(device),
        "eval_policy_seed": 101,
    }
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "final.pt").exists() or (out / "summary.json").exists():
        raise FileExistsError(f"Choose a fresh output directory for {arm}")
    torch.manual_seed(seed)
    model = GrandPlanPolicy(width).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, eps=1e-5, weight_decay=1e-4
    )
    shuffle = torch.Generator().manual_seed(seed * 1009 + 53)
    history, evaluation = [], []
    start = time.monotonic()
    with VecGrandEnv(len(JOBS)) as vec:
        for i in range(updates):
            steps, records = play_batch(
                vec, model, arm, train_start + i, training=True, policy_seed=seed
            )
            metrics = update(model, optimizer, arm, steps, shuffle, epochs=epochs)
            del steps
            history.append(dict(update=i + 1, **metrics, **summarize(records)))
            print(
                f"{arm} update {i + 1}/{updates}, {history[-1]['decisions']} decisions, {time.monotonic() - start:.1f}s",
                flush=True,
            )
        for game_seed in dev:
            _, records = play_batch(vec, model, arm, game_seed, training=False)
            evaluation.extend(records)
    path = out / "final.pt"
    torch.save({"config": config, "model": model.state_dict()}, path)
    summary = {
        "config": config,
        "params": sum(p.numel() for p in model.parameters()),
        "engine_sha256": engine_sha256(),
        "weights_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "history": history,
        "evaluation": summarize(evaluation),
        "seconds": round(time.monotonic() - start, 2),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"{arm} dev score {summary['evaluation']['score']:.4f}, {summary['seconds']}s",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/grand_ppo_v3"))
    p.add_argument("--arm", choices=(*ARMS, "all"), default="all")
    p.add_argument("--updates", type=int, default=1)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--eval-seeds", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-start", type=int, default=GRAND_PPO_TRAIN_START)
    p.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    args = vars(p.parse_args())
    torch.set_num_threads(min(4, torch.get_num_threads()))
    root, arm = args.pop("out"), args.pop("arm")
    for name in ARMS if arm == "all" else [arm]:
        train(root / name, name, **args)
