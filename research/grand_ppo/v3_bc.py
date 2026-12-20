"""Separate staff imitation warm-start control for Grand PPO v3.1 (ROADMAP.md Decision #1 control)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from research.independent.orders import UNTARGETED
from research.independent_v2.scenarios import (
    DEV_EVAL_SEEDS,
    GRAND_PPO_TRAIN_START,
    LOCKED_TEST_SEEDS,
    assert_disjoint_panels,
    engine_sha256,
)

from .obs import build_orders_multi
from .plans import (
    DURATIONS,
    MAX_ORDERS,
    GrandPlanPolicy,
    PlanMemory,
    batch_states,
    decision_state,
)
from .v3 import ARMS, JOBS, validate_seed
from .v3_train import _fmt_sites, evaluate_vs_staff
from .vec_env import VecGrandEnv


def _pack_state(st: dict) -> dict:
    out = {
        "spatial": st["spatial"].astype(np.float16),
        "glob": st["glob"],
        "corps_pos": st["corps_pos"],
        "corps_mask": st["corps_mask"],
        "history": st["history"].astype(np.float16),
        "support": st["support"].astype(np.float16),
        "destinations_bits": np.packbits(st["destinations"], axis=-1),
        "targeted": st["targeted"],
    }
    if "belief_seq" in st:
        out["belief_seq"] = st["belief_seq"].astype(np.float16)
        out["belief_len"] = np.int16(st["belief_len"])
    return out


def _unpack_state(st: dict) -> dict:
    out = {
        "spatial": st["spatial"].astype(np.float32),
        "glob": st["glob"],
        "corps_pos": st["corps_pos"],
        "corps_mask": st["corps_mask"],
        "history": st["history"].astype(np.float32),
        "support": st["support"].astype(np.float32),
        "destinations": np.unpackbits(st["destinations_bits"], axis=-1).astype(bool),
        "targeted": st["targeted"],
    }
    if "belief_seq" in st:
        out["belief_seq"] = st["belief_seq"].astype(np.float32)
        out["belief_len"] = np.int64(st["belief_len"])
    return out


def _gap_to_duration_idx(gap: int) -> int:
    """Return the largest DURATIONS index d such that DURATIONS[d] <= gap (reachable without interrupt)."""
    best = 0
    for idx, dur in enumerate(DURATIONS):
        if dur <= gap:
            best = idx
    return best


def _count_legal_staff_orders(obs: dict, enc: dict, issued: list[dict], state: dict) -> int:
    """Count distinct legal orders in raw issued staff list before MAX_ORDERS truncation."""
    id_to_slot = {info["corps_id"]: slot for slot, info in enc["corps"].items()}
    legal_dest = state["destinations"]
    seen: set[int] = set()
    legal_count = 0
    for o in issued:
        cid = int(o["c"])
        if cid not in id_to_slot or cid in seen:
            continue
        slot = id_to_slot[cid]
        mode_name = o["mode"]
        if mode_name not in obs["modes"]:
            continue
        if mode_name not in UNTARGETED:
            raw_t = int(o.get("target", -1))
            if raw_t < 0 or not legal_dest[slot, raw_t]:
                continue
        seen.add(cid)
        legal_count += 1
    return legal_count


def encode_staff_action(obs: dict, enc: dict, issued: list[dict], state: dict, dur_idx: int = 0) -> np.ndarray:
    """Convert actual engine-issued staff orders into the 13-element GrandPlanPolicy action vector."""
    id_to_slot = {info["corps_id"]: slot for slot, info in enc["corps"].items()}
    legal_dest = state["destinations"]
    valid_orders: list[tuple[int, int, int]] = []
    seen: set[int] = set()
    for o in issued:
        cid = int(o["c"])
        if cid not in id_to_slot or cid in seen:
            continue
        slot = id_to_slot[cid]
        mode_name = o["mode"]
        if mode_name not in obs["modes"]:
            continue
        m_idx = obs["modes"].index(mode_name)
        tgt = 0
        if mode_name not in UNTARGETED:
            raw_t = int(o.get("target", -1))
            if raw_t < 0 or not legal_dest[slot, raw_t]:
                continue
            tgt = raw_t
        seen.add(cid)
        valid_orders.append((slot, m_idx, tgt))
    # Canonical ordering by corps slot so BC targets have consistent autoregressive order
    valid_orders.sort(key=lambda x: x[0])
    valid_orders = valid_orders[:MAX_ORDERS]

    act = np.zeros(3 * MAX_ORDERS + 1, dtype=np.int64)
    for k, (slot, m_idx, tgt) in enumerate(valid_orders):
        act[3 * k] = slot + 1
        act[3 * k + 1] = m_idx
        act[3 * k + 2] = tgt
    act[-1] = int(dur_idx)
    return act


def collect_staff_demos(
    seeds: list[int],
    *,
    arm: str = "waypoint-turn",
    gamma: float = 0.995,
    n_workers: int = 12,
) -> tuple[list[dict], dict]:
    """Collect public observations and exact engine-issued staff actions strictly on training seeds."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm}")
    for sd in seeds:
        validate_seed(sd, training=True)
    assert_disjoint_panels(bc_train=seeds, dev_eval=DEV_EVAL_SEEDS, locked_test=LOCKED_TEST_SEEDS)

    persistent = arm.endswith("-plan")
    waypoints = arm.startswith("waypoint-")
    batch_seeds = max(1, n_workers // len(JOBS))
    examples: list[dict] = []
    stats = {
        "games": 0,
        "turns": 0,
        "non_empty_turns": 0,
        "capped_turns": 0,
        "decisions": 0,
        "raw_staff_orders": 0,
        "raw_legal_staff_orders": 0,
        "truncated_orders": 0,
        "staff_orders": 0,
        "encoded_orders": 0,
        "event_interrupts": 0,
    }

    def _step_capped(idx: int, obs: dict, enc: dict, state: dict) -> tuple[dict, list[dict], bool, int, int]:
        slot = vec.slots[idx]
        snap = slot.env.save()
        res = vec._step_one(idx, "staff", "staff")
        raw_issued = slot.env.last_issued[slot.side]
        n_raw = len(raw_issued)
        n_raw_legal = _count_legal_staff_orders(obs, enc, raw_issued, state)
        issued = raw_issued
        capped_flag = False
        if n_raw > MAX_ORDERS:
            capped_flag = True
            slot.env.restore(snap, side=slot.side)
            act0 = encode_staff_action(obs, enc, raw_issued, state, dur_idx=0)
            actors, modes, targets = act0[:-1].reshape(MAX_ORDERS, 3).T
            capped_orders = build_orders_multi(obs, enc["corps"], actors, modes, targets)
            res = vec._step_one(idx, capped_orders, "staff")
            issued = capped_orders
        return res, issued, capped_flag, n_raw, n_raw_legal

    with VecGrandEnv(batch_seeds * len(JOBS)) as vec:
        for start in range(0, len(seeds), batch_seeds):
            chunk = seeds[start : start + batch_seeds]
            job_list = [(site, sd, side) for sd in chunk for site, side in JOBS]
            n_g = len(job_list)
            rs = [j[0] for j in job_list]
            rd = [j[1] for j in job_list]
            rp = [j[2] for j in job_list]
            while len(rs) < vec.n_envs:
                rs.append(rs[0])
                rd.append(rd[0])
                rp.append(rp[0])
            encs, _ = vec.reset_all(rs, rd, rp)
            memories = [PlanMemory() for _ in range(n_g)]
            ep_raw: list[list[dict]] = [[] for _ in range(n_g)]
            live = list(range(n_g))
            while live:
                pre_states = {}
                pre_obs = {}
                pre_enc = {}
                pre_interrupted = {}
                for i in live:
                    obs = vec.slots[i].obs
                    # Detect PlanMemory status-change event independently of review_at
                    prev_status = memories[i].previous_status
                    hist = memories[i].observe(obs, encs[i])
                    changed = prev_status is not None and memories[i].previous_status != prev_status
                    pre_interrupted[i] = bool(changed)
                    pre_states[i] = decision_state(obs, encs[i], hist, waypoints)
                    pre_obs[i] = obs
                    pre_enc[i] = encs[i]

                futs = {
                    i: vec._pool.submit(_step_capped, i, pre_obs[i], pre_enc[i], pre_states[i])
                    for i in live
                }
                live = []
                for i, fut in futs.items():
                    res, issued, capped_flag, n_raw, n_raw_legal = fut.result()
                    stats["turns"] += 1
                    stats["raw_staff_orders"] += n_raw
                    stats["raw_legal_staff_orders"] += n_raw_legal
                    stats["truncated_orders"] += max(0, n_raw - len(issued))
                    stats["staff_orders"] += len(issued)
                    if capped_flag:
                        stats["capped_turns"] += 1
                    if issued:
                        stats["non_empty_turns"] += 1
                    ep_raw[i].append(
                        {
                            "turn": int(pre_obs[i]["turn"]),
                            "obs": pre_obs[i],
                            "enc": pre_enc[i],
                            "state": pre_states[i],
                            "issued": issued,
                            "interrupted": pre_interrupted[i],
                        }
                    )
                    if res["done"]:
                        stats["games"] += 1
                        info = res["info"]
                        tot_turns = int(info["turns"])
                        rew = float(info["reward"])
                        margin = float(info["margin"]) / 8.0
                        coll = float(info["collapsed"])
                        traj = ep_raw[i]
                        # For persistent arm, align review turns with scheduled waits and true event interrupts.
                        # Because _gap_to_duration_idx chooses the largest DURATIONS[d] <= gap to the next
                        # non-empty/event turn, every non-empty staff turn is legally reachable!
                        if persistent:
                            review_idx = []
                            next_rev = 1
                            for idx, step in enumerate(traj):
                                if step["turn"] >= next_rev or step["interrupted"]:
                                    if step["interrupted"] and step["turn"] < next_rev:
                                        stats["event_interrupts"] += 1
                                    review_idx.append(idx)
                                    gap = DURATIONS[-1]
                                    for nxt in range(idx + 1, len(traj)):
                                        if traj[nxt]["issued"]:
                                            gap = traj[nxt]["turn"] - step["turn"]
                                            break
                                    d_idx = _gap_to_duration_idx(gap)
                                    next_rev = step["turn"] + DURATIONS[d_idx]
                                    step["dur_idx"] = d_idx
                            chosen_steps = [traj[idx] for idx in review_idx]
                        else:
                            for step in traj:
                                step["dur_idx"] = 0
                            chosen_steps = traj

                        for step in chosen_steps:
                            act = encode_staff_action(
                                step["obs"], step["enc"], step["issued"], step["state"], step["dur_idx"]
                            )
                            n_enc = int((act[:-1:3] > 0).sum())
                            stats["encoded_orders"] += n_enc
                            stats["decisions"] += 1
                            ret = rew * (gamma ** max(tot_turns - step["turn"], 0))
                            examples.append(
                                {
                                    "state": _pack_state(step["state"]),
                                    "actions": act,
                                    "ret": float(ret),
                                    "margin": margin,
                                    "collapse": coll,
                                }
                            )
                        ep_raw[i].clear()
                    else:
                        encs[i] = res["enc"]
                        live.append(i)

    stats["raw_legality_rate"] = round(stats["raw_legal_staff_orders"] / max(stats["raw_staff_orders"], 1), 4)
    stats["encoding_coverage"] = round(stats["encoded_orders"] / max(stats["staff_orders"], 1), 4)
    return examples, stats


def train_bc(
    out_dir: Path,
    *,
    arm: str = "waypoint-turn",
    width: int = 32,
    n_seeds: int = 64,
    train_start: int = GRAND_PPO_TRAIN_START,
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 42,
    val_seeds: list[int] | None = None,
    device: str = "mps",
    n_workers: int = 12,
) -> dict:
    """Supervised behavioral cloning from staff trajectories with calibrated value/aux warm-up."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "bc.pt").exists() or (out_dir / "bc_summary.json").exists():
        raise FileExistsError(f"Choose a fresh output directory for {out_dir}")

    train_seeds = list(range(train_start, train_start + n_seeds))
    val_list = list(val_seeds) if val_seeds is not None else list(DEV_EVAL_SEEDS[:8])
    assert_disjoint_panels(bc_train=train_seeds, bc_val=val_list, locked_test=LOCKED_TEST_SEEDS)

    t0 = time.monotonic()
    examples, demo_stats = collect_staff_demos(train_seeds, arm=arm, n_workers=n_workers)
    t_demo = time.monotonic() - t0
    print(
        f"[v3_bc:{arm}] collected {len(examples)} decisions from {demo_stats['games']} staff games "
        f"in {t_demo:.1f}s (coverage={demo_stats['encoding_coverage']:.4f})",
        flush=True,
    )

    dev = torch.device(device if (device != "mps" or torch.backends.mps.is_available()) else "cpu")
    torch.manual_seed(seed)
    model = GrandPlanPolicy(width=width).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, eps=1e-5, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed * 997 + 13)
    persistent = arm.endswith("-plan")

    n = len(examples)
    n_chunks = max(1, math.ceil(n / batch_size))
    history = []

    for ep in range(1, epochs + 1):
        t_ep = time.monotonic()
        frac = (ep - 1) / max(epochs - 1, 1)
        lr_now = (0.1 * lr) + 0.5 * (0.9 * lr) * (1.0 + math.cos(math.pi * frac))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
        model.train()
        nll_list, vf_list, aux_list = [], [], []
        perm = torch.randperm(n, generator=gen)
        for idxs in perm.tensor_split(n_chunks):
            batch = [examples[j] for j in idxs.tolist()]
            x = batch_states([_unpack_state(row["state"]) for row in batch], dev)
            actions = torch.from_numpy(np.stack([row["actions"] for row in batch])).to(dev)
            ret = torch.tensor([row["ret"] for row in batch], device=dev, dtype=torch.float32)
            margin = torch.tensor([row["margin"] for row in batch], device=dev, dtype=torch.float32)
            collapse = torch.tensor([row["collapse"] for row in batch], device=dev, dtype=torch.float32)

            out = model(x, persistent, actions=actions)
            valid = out["factor_valid"]
            denom = valid.sum(dim=1).clamp_min(1.0)
            # Mean per-factor negative log-likelihood so STOP and multi-order turns share equal weight
            nll = (-(out["factor_logp"] * valid).sum(dim=1) / denom).mean()
            vf = F.mse_loss(out["value"], ret)
            aux = F.smooth_l1_loss(out["margin"], margin) + F.binary_cross_entropy_with_logits(
                out["collapse"], collapse
            )
            loss = nll + 0.5 * vf + 0.25 * aux
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            nll_list.append(float(nll.item()))
            vf_list.append(float(vf.item()))
            aux_list.append(float(aux.item()))

        row = {
            "epoch": ep,
            "lr": round(lr_now, 6),
            "nll": round(float(np.mean(nll_list)), 4),
            "vf_loss": round(float(np.mean(vf_list)), 4),
            "aux_loss": round(float(np.mean(aux_list)), 4),
            "sec": round(time.monotonic() - t_ep, 2),
        }
        history.append(row)
        print(
            f"[v3_bc:{arm}] ep={ep}/{epochs} lr={lr_now:.5f} nll={row['nll']:.4f} "
            f"vf={row['vf_loss']:.4f} aux={row['aux_loss']:.4f} {row['sec']}s",
            flush=True,
        )

    val_stoch = evaluate_vs_staff(model, arm, val_list, deterministic=False, include_per_game=True)
    val_det = evaluate_vs_staff(model, arm, val_list, deterministic=True, include_per_game=True)

    config = {
        "arm": arm,
        "width": width,
        "n_seeds": n_seeds,
        "train_start": train_start,
        "train_seed_range": [train_seeds[0], train_seeds[-1]],
        "dev_seeds": val_list,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "device": str(dev),
        "imitation_source": "built_in_staff",
        "is_imitation_control": True,
    }
    ckpt_path = out_dir / "bc.pt"
    torch.save({"config": config, "model": model.state_dict()}, ckpt_path)
    summary = {
        "config": config,
        "params": sum(p.numel() for p in model.parameters()),
        "engine_sha256": engine_sha256(),
        "weights_sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
        "demo_stats": demo_stats,
        "history": history,
        "val_eval_stoch": val_stoch,
        "val_eval_det": val_det,
        "seconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / "bc_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(
        f"[v3_bc:{arm}] DONE in {summary['seconds']/60:.1f}m | "
        f"val_stoch={val_stoch['score']:.4f} ({_fmt_sites(val_stoch)}) | "
        f"val_det={val_det['score']:.4f} ({_fmt_sites(val_det)})",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", choices=ARMS, default="waypoint-turn")
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--n-seeds", type=int, default=64)
    p.add_argument("--train-start", type=int, default=GRAND_PPO_TRAIN_START)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("cpu", "cuda", "mps"), default="mps")
    args = p.parse_args()
    train_bc(
        args.out,
        arm=args.arm,
        width=args.width,
        n_seeds=args.n_seeds,
        train_start=args.train_start,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
    )
