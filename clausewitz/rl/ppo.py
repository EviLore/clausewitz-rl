"""From-scratch PyTorch PPO with invalid-action masking, GAE, and Continual RL hooks."""

from __future__ import annotations

import copy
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
from clausewitz.doctrine import DOCTRINE_DIM, THEATER_ORDER
from clausewitz.game import N_ACTIONS, WargameEnv
from clausewitz.hexgrid import COLS, ROWS
from clausewitz.obs import GLOBAL_DIM, OBS_CHANNELS, encode_observation, from_canonical_action
from clausewitz.opponents import RandomBot, TacticalBot
from clausewitz.rl.models import HexPolicyNet


@dataclass
class PPOConfig:
    rollout_steps: int = 2048
    num_envs: int = 32
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.20
    vf_coef: float = 0.50
    ent_coef: float = 0.010
    lr: float = 5e-4
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    minibatch_size: int = 256
    shaping_coef: float = 1.00
    target_kl: float | None = None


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


class FrozenPolicyOpponent:
    """Lightweight frozen copy of a ``HexPolicyNet`` for batched Self-Play League rollouts."""

    def __init__(self, model: HexPolicyNet, device: torch.device | None = None, deterministic: bool = False) -> None:
        self.device = device or torch.device("cpu")
        self.model = copy.deepcopy(model).to(self.device)
        self.model.eval()
        self.deterministic = deterministic

    @torch.no_grad()
    def act(self, env: WargameEnv) -> int:
        return self.act_batch([env], [env.current_player])[0]

    @torch.no_grad()
    def act_batch(self, envs: list[WargameEnv], sides: list[int]) -> list[int]:
        k = len(envs)
        b_g = np.empty((k, OBS_CHANNELS, ROWS, COLS), dtype=np.float32)
        b_gv = np.empty((k, GLOBAL_DIM), dtype=np.float32)
        b_d = np.empty((k, DOCTRINE_DIM), dtype=np.float32)
        b_m = np.empty((k, N_ACTIONS), dtype=bool)
        for idx, (env, side) in enumerate(zip(envs, sides)):
            obs = encode_observation(env, player=side)
            b_g[idx] = obs.grid
            b_gv[idx] = obs.globals
            b_d[idx] = obs.doctrine
            b_m[idx] = obs.action_mask
        act_c, _, _ = self.model.act(
            torch.from_numpy(b_g).to(self.device),
            torch.from_numpy(b_gv).to(self.device),
            torch.from_numpy(b_m).to(self.device),
            torch.from_numpy(b_d).to(self.device),
            deterministic=self.deterministic,
        )
        act_np = act_c.cpu().numpy()
        return [from_canonical_action(int(a), side) for a, side in zip(act_np, sides)]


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
    num_envs: int = 32,
    board_shape: str = "austerlitz",
    league_pool: list[object] | None = None,
    league_self_play_prob: float = 0.50,
) -> RolloutBatch:
    """Collect ``rollout_steps`` canonical agent decisions across ``num_envs`` batched environments."""
    model.eval()
    n_envs = max(1, min(int(num_envs), int(rollout_steps)))
    steps_per_env = (rollout_steps + n_envs - 1) // n_envs

    grids_buf = np.empty((steps_per_env, n_envs, OBS_CHANNELS, ROWS, COLS), dtype=np.float32)
    globals_buf = np.empty((steps_per_env, n_envs, GLOBAL_DIM), dtype=np.float32)
    doctrines_buf = np.empty((steps_per_env, n_envs, DOCTRINE_DIM), dtype=np.float32)
    masks_buf = np.empty((steps_per_env, n_envs, N_ACTIONS), dtype=bool)
    actions_buf = np.empty((steps_per_env, n_envs), dtype=np.int64)
    logp_buf = np.empty((steps_per_env, n_envs), dtype=np.float32)
    values_buf = np.empty((steps_per_env, n_envs), dtype=np.float32)
    rewards_buf = np.empty((steps_per_env, n_envs), dtype=np.float32)
    dones_buf = np.empty((steps_per_env, n_envs), dtype=np.float32)

    def _advance_all_opponents(indices: list[int]) -> None:
        """Advance opponent turns across ``indices``, batching FrozenPolicyOpponent calls on GPU/MPS."""
        while True:
            neural_groups: dict[int, tuple[FrozenPolicyOpponent, list[int]]] = {}
            any_step = False
            for idx in indices:
                env = envs[idx]
                side = agent_sides[idx]
                opp = opps[idx]
                if isinstance(opp, FrozenPolicyOpponent):
                    if not env.done and env.current_player != side:
                        oid = id(opp)
                        if oid not in neural_groups:
                            neural_groups[oid] = (opp, [])
                        neural_groups[oid][1].append(idx)
                        any_step = True
                else:
                    while not env.done and env.current_player != side:
                        env.step(opp.act(env))
            if not any_step:
                break
            for opp_obj, grp_indices in neural_groups.values():
                grp_envs = [envs[idx] for idx in grp_indices]
                grp_sides = [envs[idx].current_player for idx in grp_indices]
                acts = opp_obj.act_batch(grp_envs, grp_sides)
                for idx, a in zip(grp_indices, acts):
                    envs[idx].step(a)

    def _new_episode() -> tuple[WargameEnv, int, object, float]:
        while True:
            if theater == "all":
                th = THEATER_ORDER[int(rng.integers(len(THEATER_ORDER)))]
            elif prior_theaters and replay_prob > 0.0 and float(rng.random()) < replay_prob:
                th = prior_theaters[int(rng.integers(len(prior_theaters)))]
            else:
                th = theater
            env = WargameEnv(doctrine=th, seed=int(rng.integers(1 << 30)), board_shape=board_shape)
            agent_side = int(rng.integers(2))
            if opponent_kind == "random":
                opp: object = RandomBot(seed=int(rng.integers(1 << 30)))
            elif opponent_kind == "league" and league_pool and float(rng.random()) < league_self_play_prob:
                opp = league_pool[int(rng.integers(len(league_pool)))]
            else:
                if opponent_kind == "league":
                    noise = 0.08
                    agg = float(rng.uniform(0.95, 1.15))
                else:
                    noise = 0.20
                    agg = 1.0
                opp = TacticalBot(aggression=agg, noise=noise, seed=int(rng.integers(1 << 30)))
            while not env.done and env.current_player != agent_side:
                env.step(opp.act(env))
            if not env.done:
                return env, agent_side, opp, env.potential(agent_side)

    envs: list[WargameEnv] = []
    agent_sides: list[int] = []
    opps: list[object] = []
    prev_pots = np.zeros(n_envs, dtype=np.float32)
    cur_ep_rets = np.zeros(n_envs, dtype=np.float32)
    for _ in range(n_envs):
        e, s, o, pot = _new_episode()
        envs.append(e)
        agent_sides.append(s)
        opps.append(o)
        prev_pots[len(envs) - 1] = pot

    wins = 0.0
    episodes = 0
    ep_returns: list[float] = []

    for t in range(steps_per_env):
        for i in range(n_envs):
            if envs[i].done:
                envs[i], agent_sides[i], opps[i], prev_pots[i] = _new_episode()
                cur_ep_rets[i] = 0.0
            obs = encode_observation(envs[i], player=agent_sides[i])
            grids_buf[t, i] = obs.grid
            globals_buf[t, i] = obs.globals
            doctrines_buf[t, i] = obs.doctrine
            masks_buf[t, i] = obs.action_mask

        g_t = torch.from_numpy(grids_buf[t]).to(device)
        gv_t = torch.from_numpy(globals_buf[t]).to(device)
        d_t = torch.from_numpy(doctrines_buf[t]).to(device)
        m_t = torch.from_numpy(masks_buf[t]).to(device)

        act_c, lp_t, val_t = model.act(g_t, gv_t, m_t, d_t, deterministic=False)
        act_np = act_c.cpu().numpy()
        lp_np = lp_t.cpu().numpy()
        val_np = val_t.cpu().numpy()

        actions_buf[t] = act_np
        logp_buf[t] = lp_np
        values_buf[t] = val_np

        for i in range(n_envs):
            abs_action = from_canonical_action(int(act_np[i]), agent_sides[i])
            envs[i].step(abs_action)

        _advance_all_opponents(list(range(n_envs)))

        for i in range(n_envs):
            env = envs[i]
            side = agent_sides[i]
            cur_pot = env.potential(side)
            reward = shaping_coef * (cur_pot - float(prev_pots[i]))
            prev_pots[i] = cur_pot
            done = env.done
            if done:
                out = env.outcome(side)
                reward += out
                wins += 1.0 if out > 0 else (0.5 if out == 0 else 0.0)
                episodes += 1
                ep_returns.append(float(cur_ep_rets[i]) + reward)
                cur_ep_rets[i] = 0.0
            else:
                cur_ep_rets[i] += reward

            rewards_buf[t, i] = reward
            dones_buf[t, i] = 1.0 if done else 0.0

    # Batched bootstrap for final non-terminal environment states
    next_vals = np.zeros(n_envs, dtype=np.float32)
    alive_idx = [i for i in range(n_envs) if not envs[i].done]
    if alive_idx:
        b_g = np.empty((len(alive_idx), OBS_CHANNELS, ROWS, COLS), dtype=np.float32)
        b_gv = np.empty((len(alive_idx), GLOBAL_DIM), dtype=np.float32)
        b_d = np.empty((len(alive_idx), DOCTRINE_DIM), dtype=np.float32)
        b_m = np.empty((len(alive_idx), N_ACTIONS), dtype=bool)
        for k, i in enumerate(alive_idx):
            obs = encode_observation(envs[i], player=agent_sides[i])
            b_g[k] = obs.grid
            b_gv[k] = obs.globals
            b_d[k] = obs.doctrine
            b_m[k] = obs.action_mask
        _, _, next_v_t = model.act(
            torch.from_numpy(b_g).to(device),
            torch.from_numpy(b_gv).to(device),
            torch.from_numpy(b_m).to(device),
            torch.from_numpy(b_d).to(device),
        )
        next_vals[alive_idx] = next_v_t.cpu().numpy()

    # Vectorized per-environment Generalized Advantage Estimation (GAE)
    advantages = np.zeros((steps_per_env, n_envs), dtype=np.float32)
    last_gae = np.zeros(n_envs, dtype=np.float32)
    for t in reversed(range(steps_per_env)):
        non_term = 1.0 - dones_buf[t]
        next_v = next_vals if t == steps_per_env - 1 else values_buf[t + 1]
        delta = rewards_buf[t] + gamma * next_v * non_term - values_buf[t]
        last_gae = delta + gamma * gae_lambda * non_term * last_gae
        advantages[t] = last_gae
    returns = advantages + values_buf

    total = steps_per_env * n_envs
    keep = rollout_steps
    return RolloutBatch(
        grids=torch.from_numpy(grids_buf.reshape(total, OBS_CHANNELS, ROWS, COLS)[:keep]).to(device),
        globals_v=torch.from_numpy(globals_buf.reshape(total, GLOBAL_DIM)[:keep]).to(device),
        doctrines=torch.from_numpy(doctrines_buf.reshape(total, DOCTRINE_DIM)[:keep]).to(device),
        masks=torch.from_numpy(masks_buf.reshape(total, N_ACTIONS)[:keep]).to(device),
        actions=torch.from_numpy(actions_buf.reshape(total)[:keep]).to(device),
        old_log_probs=torch.from_numpy(logp_buf.reshape(total)[:keep]).to(device),
        advantages=torch.from_numpy(advantages.reshape(total)[:keep]).to(device),
        returns=torch.from_numpy(returns.reshape(total)[:keep]).to(device),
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
        epoch_kls: list[float] = []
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
            epoch_kls.append(float(approx_kl))
            clips.append(float(clip_frac))
        if cfg.target_kl is not None and epoch_kls and float(np.mean(epoch_kls)) > 1.5 * cfg.target_kl:
            break

    n_dormant_reset = 0
    if cl_cfg.reset_dormant_every > 0 and update_step > 0 and update_step % cl_cfg.reset_dormant_every == 0:
        n_dormant_reset = reset_dormant_ffn_neurons(
            model,
            batch.grids[:128],
            batch.globals_v[:128],
            batch.doctrines[:128],
            optimizer=optimizer,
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
    eval_batch_size: int = 32,
    board_shape: str = "austerlitz",
) -> dict[str, float]:
    """Evaluate a policy on a theater across balanced P0/P1 sides using batched inference."""
    model.eval()
    rng = np.random.default_rng(seed)
    score_sum = 0.0
    wins = 0
    draws = 0
    losses = 0
    sample_grids: list[np.ndarray] = []
    sample_globals: list[np.ndarray] = []
    sample_doctrines: list[np.ndarray] = []

    batch_sz = max(1, min(int(eval_batch_size), max(n_games, 1)))
    for chunk_start in range(0, n_games, batch_sz):
        chunk_end = min(chunk_start + batch_sz, n_games)
        envs: list[WargameEnv] = []
        agent_sides: list[int] = []
        opps: list[object] = []
        for g_idx in range(chunk_start, chunk_end):
            envs.append(WargameEnv(doctrine=theater, seed=int(rng.integers(1 << 30)), board_shape=board_shape))
            agent_sides.append(g_idx % 2)
            opps.append(
                RandomBot(seed=int(rng.integers(1 << 30)))
                if opponent_kind == "random"
                else TacticalBot(aggression=1.0, noise=0.10, seed=int(rng.integers(1 << 30)))
            )

        active = list(range(len(envs)))
        while active:
            # Advance opponent turns first
            next_active: list[int] = []
            for i in active:
                env = envs[i]
                side = agent_sides[i]
                opp = opps[i]
                while not env.done and env.current_player != side:
                    env.step(opp.act(env))
                if not env.done:
                    next_active.append(i)
            active = next_active
            if not active:
                break

            k_n = len(active)
            b_g = np.empty((k_n, OBS_CHANNELS, ROWS, COLS), dtype=np.float32)
            b_gv = np.empty((k_n, GLOBAL_DIM), dtype=np.float32)
            b_d = np.empty((k_n, DOCTRINE_DIM), dtype=np.float32)
            b_m = np.empty((k_n, N_ACTIONS), dtype=bool)
            for k, i in enumerate(active):
                obs = encode_observation(envs[i], player=agent_sides[i])
                b_g[k] = obs.grid
                b_gv[k] = obs.globals
                b_d[k] = obs.doctrine
                b_m[k] = obs.action_mask
                if len(sample_grids) < 128:
                    sample_grids.append(obs.grid)
                    sample_globals.append(obs.globals)
                    sample_doctrines.append(obs.doctrine)

            eval_gen = torch.Generator()
            eval_gen.manual_seed(int(seed) * 1009 + len(sample_grids) + sum(e.n_decisions for e in envs))
            act_c, _, _ = model.act(
                torch.from_numpy(b_g).to(device),
                torch.from_numpy(b_gv).to(device),
                torch.from_numpy(b_m).to(device),
                torch.from_numpy(b_d).to(device),
                deterministic=False,
                generator=eval_gen,
            )
            act_np = act_c.cpu().numpy()
            still_active: list[int] = []
            for k, i in enumerate(active):
                envs[i].step(from_canonical_action(int(act_np[k]), agent_sides[i]))
                if not envs[i].done:
                    still_active.append(i)
            active = still_active

        for env, side in zip(envs, agent_sides):
            out = env.outcome(side)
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
