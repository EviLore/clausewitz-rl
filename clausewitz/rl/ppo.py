"""From-scratch PyTorch PPO with invalid-action masking, GAE, and Continual RL hooks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from clausewitz.cl.methods import (
    CLMethodConfig,
    EWCAnchor,
    PolicyKLAnchor,
    reset_dormant_ffn_neurons,
)
from clausewitz.game import WargameEnv
from clausewitz.obs import encode_observation, from_canonical_action
from clausewitz.opponents import RandomBot, TacticalBot
from clausewitz.rl.models import HexPolicyNet


@dataclass
class PPOConfig:
    rollout_steps: int = 1024
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.20
    vf_coef: float = 0.50
    ent_coef: float = 0.015
    lr: float = 3e-4
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    minibatch_size: int = 128
    shaping_coef: float = 0.25


@dataclass
class RolloutBatch:
    grids: torch.Tensor
    globals_v: torch.Tensor
    doctrines: torch.Tensor
    masks: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    episodes_completed: int
    win_rate: float
    mean_return: float


@torch.no_grad()
def collect_rollout(
    model: HexPolicyNet,
    theater: str,
    prior_theaters: list[str],
    replay_prob: float,
    rollout_steps: int,
    gamma: float,
    gae_lambda: float,
    shaping_coef: float,
    device: torch.device,
    rng: np.random.Generator,
    opponent_kind: str = "tactical",
) -> RolloutBatch:
    """Collect ``rollout_steps`` agent decisions in canonical perspective with potential shaping."""
    model.eval()
    grids_l, globals_l, doctrines_l, masks_l = [], [], [], []
    actions_l, logp_l, values_l, rewards_l, dones_l = [], [], [], [], []

    def _new_episode() -> tuple[WargameEnv, int, object]:
        if prior_theaters and replay_prob > 0.0 and float(rng.random()) < replay_prob:
            th = prior_theaters[int(rng.integers(len(prior_theaters)))]
        else:
            th = theater
        env = WargameEnv(doctrine=th, seed=int(rng.integers(1 << 30)))
        agent_side = int(rng.integers(2))
        if opponent_kind == "random":
            opp = RandomBot(seed=int(rng.integers(1 << 30)))
        else:
            opp = TacticalBot(aggression=1.0, noise=0.20, seed=int(rng.integers(1 << 30)))
        return env, agent_side, opp

    env, agent_side, opp = _new_episode()
    wins = 0.0
    episodes = 0
    ep_returns = []
    cur_ep_ret = 0.0

    def _play_opponent_turns() -> None:
        while not env.done and env.current_player != agent_side:
            env.step(opp.act(env))

    _play_opponent_turns()
    prev_pot = env.potential(agent_side)

    for _ in range(rollout_steps):
        if env.done:
            env, agent_side, opp = _new_episode()
            _play_opponent_turns()
            prev_pot = env.potential(agent_side)
            cur_ep_ret = 0.0

        obs = encode_observation(env, player=agent_side)
        g_t = torch.from_numpy(obs.grid).unsqueeze(0).to(device)
        gv_t = torch.from_numpy(obs.globals).unsqueeze(0).to(device)
        d_t = torch.from_numpy(obs.doctrine).unsqueeze(0).to(device)
        m_t = torch.from_numpy(obs.action_mask).unsqueeze(0).to(device)

        act_c, lp_t, val_t = model.act(g_t, gv_t, m_t, d_t, deterministic=False)
        abs_action = from_canonical_action(int(act_c.item()), agent_side)

        env.step(abs_action)
        _play_opponent_turns()

        cur_pot = env.potential(agent_side)
        reward = shaping_coef * (cur_pot - prev_pot)
        prev_pot = cur_pot
        done = env.done
        if done:
            out = env.outcome(agent_side)
            reward += out
            wins += 1.0 if out > 0 else (0.5 if out == 0 else 0.0)
            episodes += 1
            ep_returns.append(cur_ep_ret + reward)
            cur_ep_ret = 0.0
        else:
            cur_ep_ret += reward

        grids_l.append(obs.grid)
        globals_l.append(obs.globals)
        doctrines_l.append(obs.doctrine)
        masks_l.append(obs.action_mask)
        actions_l.append(int(act_c.item()))
        logp_l.append(float(lp_t.item()))
        values_l.append(float(val_t.item()))
        rewards_l.append(float(reward))
        dones_l.append(1.0 if done else 0.0)

    # Bootstrap final non-terminal state value
    if not env.done:
        obs = encode_observation(env, player=agent_side)
        _, _, next_v_t = model.act(
            torch.from_numpy(obs.grid).unsqueeze(0).to(device),
            torch.from_numpy(obs.globals).unsqueeze(0).to(device),
            torch.from_numpy(obs.action_mask).unsqueeze(0).to(device),
            torch.from_numpy(obs.doctrine).unsqueeze(0).to(device),
        )
        next_val = float(next_v_t.item())
    else:
        next_val = 0.0

    # Generalized Advantage Estimation (GAE)
    T = len(rewards_l)
    advantages = np.zeros(T, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(T)):
        non_term = 1.0 - dones_l[t]
        next_v = next_val if t == T - 1 else values_l[t + 1]
        delta = rewards_l[t] + gamma * next_v * non_term - values_l[t]
        last_gae = delta + gamma * gae_lambda * non_term * last_gae
        advantages[t] = last_gae
    returns = advantages + np.asarray(values_l, dtype=np.float32)

    return RolloutBatch(
        grids=torch.from_numpy(np.stack(grids_l)).to(device),
        globals_v=torch.from_numpy(np.stack(globals_l)).to(device),
        doctrines=torch.from_numpy(np.stack(doctrines_l)).to(device),
        masks=torch.from_numpy(np.stack(masks_l)).to(device),
        actions=torch.tensor(actions_l, dtype=torch.long, device=device),
        old_log_probs=torch.tensor(logp_l, dtype=torch.float32, device=device),
        advantages=torch.from_numpy(advantages).to(device),
        returns=torch.from_numpy(returns).to(device),
        episodes_completed=episodes,
        win_rate=wins / max(episodes, 1),
        mean_return=float(np.mean(ep_returns)) if ep_returns else 0.0,
    )


def ppo_update(
    model: HexPolicyNet,
    optimizer: torch.optim.Optimizer,
    batch: RolloutBatch,
    cfg: PPOConfig,
    cl_cfg: CLMethodConfig,
    ewc_anchor: EWCAnchor | None = None,
    kl_anchor: PolicyKLAnchor | None = None,
    update_step: int = 0,
) -> dict[str, float]:
    """Run clipped PPO epochs with optional EWC, Policy KL Anchor, and periodic CBP resets."""
    model.train()
    device = batch.grids.device
    adv = batch.advantages
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    n = batch.grids.size(0)
    pg_losses, vf_losses, entropies, kls, clips = [], [], [], [], []
    ewc_losses, anchor_kls = [], []

    for _ in range(cfg.ppo_epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, cfg.minibatch_size):
            idx = perm[start : start + cfg.minibatch_size]
            new_lp, ent, vals, _ = model.evaluate_actions(
                batch.grids[idx],
                batch.globals_v[idx],
                batch.masks[idx],
                batch.actions[idx],
                batch.doctrines[idx],
            )
            log_ratio = new_lp - batch.old_log_probs[idx]
            ratio = log_ratio.exp()

            mb_adv = adv[idx]
            surr1 = ratio * mb_adv
            surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * mb_adv
            pg_loss = -torch.min(surr1, surr2).mean()
            vf_loss = F.mse_loss(vals, batch.returns[idx])
            ent_loss = ent.mean()

            loss = pg_loss + cfg.vf_coef * vf_loss - cfg.ent_coef * ent_loss

            if cl_cfg.ewc_coef > 0.0 and ewc_anchor is not None:
                ewc_l = ewc_anchor.penalty(model)
                loss = loss + cl_cfg.ewc_coef * ewc_l
                ewc_losses.append(float(ewc_l.item()))

            if cl_cfg.kl_anchor_coef > 0.0 and kl_anchor is not None:
                ak_l = kl_anchor.kl_loss(model, device=device, batch_size=min(64, idx.numel()))
                loss = loss + cl_cfg.kl_anchor_coef * ak_l
                anchor_kls.append(float(ak_l.item()))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                clip_frac = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean().item()
            pg_losses.append(float(pg_loss.item()))
            vf_losses.append(float(vf_loss.item()))
            entropies.append(float(ent_loss.item()))
            kls.append(float(approx_kl))
            clips.append(float(clip_frac))

    n_dormant_reset = 0
    if cl_cfg.reset_dormant_every > 0 and update_step > 0 and update_step % cl_cfg.reset_dormant_every == 0:
        n_dormant_reset = reset_dormant_ffn_neurons(
            model,
            batch.grids[:128],
            batch.globals_v[:128],
            batch.doctrines[:128],
        )

    return {
        "pg_loss": round(float(np.mean(pg_losses)), 4),
        "vf_loss": round(float(np.mean(vf_losses)), 4),
        "entropy": round(float(np.mean(entropies)), 4),
        "approx_kl": round(float(np.mean(kls)), 5),
        "clip_frac": round(float(np.mean(clips)), 4),
        "ewc_loss": round(float(np.mean(ewc_losses)), 5) if ewc_losses else 0.0,
        "anchor_kl": round(float(np.mean(anchor_kls)), 5) if anchor_kls else 0.0,
        "dormant_reset": n_dormant_reset,
    }


@torch.no_grad()
def evaluate_on_theater(
    model: HexPolicyNet,
    theater: str,
    n_games: int = 20,
    device: torch.device = torch.device("cpu"),
    seed: int = 0,
    opponent_kind: str = "tactical",
) -> dict[str, float]:
    """Evaluate a policy on a theater across balanced P0/P1 sides against a fixed opponent."""
    model.eval()
    rng = np.random.default_rng(seed)
    score_sum = 0.0
    wins = 0
    draws = 0
    losses = 0
    sample_grids, sample_globals, sample_doctrines = [], [], []

    for g_idx in range(n_games):
        env = WargameEnv(doctrine=theater, seed=int(rng.integers(1 << 30)))
        agent_side = g_idx % 2
        opp = (
            RandomBot(seed=int(rng.integers(1 << 30)))
            if opponent_kind == "random"
            else TacticalBot(aggression=1.0, noise=0.10, seed=int(rng.integers(1 << 30)))
        )
        while not env.done:
            if env.current_player == agent_side:
                obs = encode_observation(env, player=agent_side)
                if len(sample_grids) < 128:
                    sample_grids.append(obs.grid)
                    sample_globals.append(obs.globals)
                    sample_doctrines.append(obs.doctrine)
                act_c, _, _ = model.act(
                    torch.from_numpy(obs.grid).unsqueeze(0).to(device),
                    torch.from_numpy(obs.globals).unsqueeze(0).to(device),
                    torch.from_numpy(obs.action_mask).unsqueeze(0).to(device),
                    torch.from_numpy(obs.doctrine).unsqueeze(0).to(device),
                    deterministic=False,
                )
                env.step(from_canonical_action(int(act_c.item()), agent_side))
            else:
                env.step(opp.act(env))

        out = env.outcome(agent_side)
        if out > 0:
            wins += 1
            score_sum += 1.0
        elif out == 0:
            draws += 1
            score_sum += 0.5
        else:
            losses += 1

    plasticity = {}
    if sample_grids:
        plasticity = model.measure_plasticity(
            torch.from_numpy(np.stack(sample_grids)).to(device),
            torch.from_numpy(np.stack(sample_globals)).to(device),
            torch.from_numpy(np.stack(sample_doctrines)).to(device),
        )

    return {
        "win_rate": round(score_sum / max(n_games, 1), 4),
        "wins": wins,
        "draws": draws,
        "losses": losses,
        **plasticity,
    }
