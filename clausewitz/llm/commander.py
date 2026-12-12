"""Hierarchical Clausewitzian General Staff (Qwen3 via MLX) + Corps Executor.

Implements *Auftragstaktik* (mission-type command):
  1. Once per friendly turn, an open-weight LLM (e.g. ``mlx-community/Qwen3-1.7B-4bit`` or
     ``mlx-community/Qwen3-4B-4bit`` with optional Continual-RL LoRA adapters) reads the
     Fog-of-War Staff Briefing and outputs ``<think>...</think><order>{...}</order>``.
  2. A fast Corps Executor—either a trained ``HexPolicyNet`` checkpoint with mission-bias
     logit steering or a combined-arms corps heuristic—executes individual unit moves
     consistent with the Staff's posture, Schwerpunkt sector, and arm priority.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from clausewitz.doctrine import Terrain, UnitType
from clausewitz.game import HOLD, N_ACTIONS, WargameEnv
from clausewitz.hexgrid import DISTANCE, N_HEX, to_rowcol
from clausewitz.llm.prompting import (
    SYSTEM_PROMPT,
    OperationalOrder,
    parse_operational_order,
    serialize_staff_briefing,
)
from clausewitz.obs import encode_observation, from_canonical_action, to_canonical_action
from clausewitz.opponents import TacticalBot
from clausewitz.rl.models import HexPolicyNet


class StaffBackend(Protocol):
    """Protocol for any text generation backend driving the General Staff."""

    name: str

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 192,
        temperature: float = 0.6,
    ) -> str: ...


class MLXStaffBackend:
    """Apple Silicon MLX inference backend for open-weight models (Qwen3 / Qwen3.5 / Gemma 4)."""

    def __init__(
        self,
        model_id: str = "mlx-community/Qwen3-1.7B-4bit",
        adapter_path: str | Path | None = None,
        enable_native_thinking: bool = False,
    ) -> None:
        from mlx_lm import load  # lazy import so core engine works without MLX

        self.model_id = model_id
        self.adapter_path = str(adapter_path) if adapter_path is not None else None
        self.enable_native_thinking = enable_native_thinking
        self.name = f"{Path(model_id).name}" + (f"+{Path(self.adapter_path).name}" if self.adapter_path else "")
        self.model, self.tokenizer = load(self.model_id, adapter_path=self.adapter_path)

    def format_prompt(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=self.enable_native_thinking,
                )
            except TypeError:
                try:
                    return self.tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                except TypeError:
                    pass
        return f"System:\n{system_prompt}\n\nUser:\n{user_prompt}\n\nAssistant:\n"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 192,
        temperature: float = 0.6,
    ) -> str:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        prompt = self.format_prompt(system_prompt, user_prompt)
        sampler = make_sampler(temp=float(temperature))
        return str(
            generate(
                self.model,
                self.tokenizer,
                prompt=prompt,
                max_tokens=int(max_tokens),
                sampler=sampler,
                verbose=False,
            )
        )


class RuleBasedStaffBackend:
    """Deterministic Clausewitzian mock Staff backend for fast offline testing."""

    def __init__(self) -> None:
        self.name = "ClausewitzMockStaff"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 192,
        temperature: float = 0.6,
    ) -> str:
        if "CRITICAL: ENEMY OCCUPIES OUR HQ" in user_prompt:
            return (
                "<think>Our Command HQ is contested; concentrate every corps immediately to expel the enemy.</think>"
                '<order>{"posture": "ASSAULT_HQ", "sector": "CENTER", "priority": "INFANTRY"}</order>'
            )
        if "culmination_dist=4" in user_prompt or "attrition=1.6" in user_prompt:
            return (
                "<think>Winter attrition and short magazine reach demand securing supply depots before advancing.</think>"
                '<order>{"posture": "MAGAZINE_RAID", "sector": "CENTER", "priority": "HUSSAR"}</order>'
            )
        if "Twin Bridges" in user_prompt or "Causeway" in user_prompt:
            return (
                "<think>River crossing choke points favor artillery preparation and securing bridgeheads.</think>"
                '<order>{"posture": "ARTILLERY_PREP", "sector": "WEST", "priority": "ARTILLERY"}</order>'
            )
        return (
            "<think>Seize initiative by driving cavalry and line formations toward the decisive flank.</think>"
            '<order>{"posture": "FLANK_ENVELOP", "sector": "EAST", "priority": "CAVALRY"}</order>'
        )


def _sector_cols(sector: str) -> tuple[int, int]:
    if sector == "WEST":
        return (0, 3)
    if sector == "EAST":
        return (8, 11)
    return (4, 7)


_PRIORITY_TO_UTYPE: dict[str, UnitType] = {
    "INFANTRY": UnitType.INFANTRY,
    "CAVALRY": UnitType.CAVALRY,
    "ARTILLERY": UnitType.ARTILLERY,
    "HUSSAR": UnitType.HUSSAR,
    "TIRAILLEUR": UnitType.TIRAILLEUR,
}


def compute_order_action_bias(env: WargameEnv, order: OperationalOrder) -> np.ndarray:
    """Translate a high-level ``OperationalOrder`` into per-action logit biases (absolute hexes + HOLD)."""
    bias = np.zeros(N_ACTIONS, dtype=np.float32)
    u = env.active_unit()
    if u is None or env.done:
        return bias

    move_mask, atk_mask = env.legal_masks()
    player = u.owner
    other = 1 - player
    enemy_hq = env.layout.hq[other]
    c_lo, c_hi = _sector_cols(order.sector)
    unowned_mags = [h for h in env.layout.supply_nodes if env.depot_owner[h] != player]
    prio_utype = _PRIORITY_TO_UTYPE.get(order.priority)
    arm_mult = 1.35 if (prio_utype is not None and u.utype == prio_utype) else 1.0

    # Sector pull on legal moves
    for h in np.flatnonzero(move_mask):
        h_int = int(h)
        _, col = to_rowcol(h_int)
        in_sector = c_lo <= col <= c_hi
        if in_sector:
            bias[h_int] += 0.45 * arm_mult

        if order.posture == "ASSAULT_HQ":
            delta_hq = int(DISTANCE[u.pos, enemy_hq]) - int(DISTANCE[h_int, enemy_hq])
            bias[h_int] += 0.55 * delta_hq * arm_mult
        elif order.posture == "FLANK_ENVELOP":
            if in_sector:
                bias[h_int] += 0.65 * arm_mult
            delta_hq = int(DISTANCE[u.pos, enemy_hq]) - int(DISTANCE[h_int, enemy_hq])
            bias[h_int] += 0.30 * delta_hq
        elif order.posture == "MAGAZINE_RAID":
            if unowned_mags:
                cur_d = min(int(DISTANCE[u.pos, m]) for m in unowned_mags)
                new_d = min(int(DISTANCE[h_int, m]) for m in unowned_mags)
                bias[h_int] += 0.85 * (cur_d - new_d) * arm_mult
            if h_int in unowned_mags:
                bias[h_int] += 1.60 * arm_mult
        elif order.posture == "ARTILLERY_PREP":
            if u.utype == UnitType.ARTILLERY and env.terrain[h_int] == Terrain.RIDGE:
                bias[h_int] += 1.40 * arm_mult
            if u.utype == UnitType.HUSSAR:
                delta_hq = int(DISTANCE[u.pos, enemy_hq]) - int(DISTANCE[h_int, enemy_hq])
                bias[h_int] += 0.40 * delta_hq
        elif order.posture == "DEFEND_SQUARE":
            if env.terrain[h_int] in (Terrain.COVER, Terrain.RIDGE):
                bias[h_int] += 0.60
        elif order.posture == "CONSOLIDATE":
            sd = int(env.supply_dist[player][h_int])
            if sd < 0:
                bias[h_int] -= 1.25
            elif sd <= env.doctrine.culmination_dist:
                bias[h_int] += 0.50

    # Combat biases on legal attacks
    for h in np.flatnonzero(atk_mask):
        h_int = int(h)
        target = env.unit_at(h_int)
        if target is None:
            continue
        if order.posture == "ASSAULT_HQ":
            bias[h_int] += 0.70 * arm_mult
        elif order.posture == "ARTILLERY_PREP" and u.utype == UnitType.ARTILLERY:
            bias[h_int] += 1.30 * arm_mult
        elif order.posture == "FLANK_ENVELOP" and (env.is_flanked(target) or target.is_shaken):
            bias[h_int] += 1.00 * arm_mult
        elif order.posture == "MAGAZINE_RAID" and target.pos in env.layout.supply_nodes:
            bias[h_int] += 1.10 * arm_mult

    # HOLD / Square / Rally biases
    if order.posture == "DEFEND_SQUARE":
        if u.utype == UnitType.INFANTRY or u.is_shaken:
            bias[HOLD] += 1.45 * arm_mult
    elif order.posture == "CONSOLIDATE":
        if u.is_shaken or (u.in_supply and u.hp_frac < 0.7):
            bias[HOLD] += 1.35 * arm_mult

    return bias


@dataclass
class HierarchicalStaffAgent:
    """Once-per-turn LLM General Staff paired with a fast ``HexPolicyNet`` (or heuristic) Corps."""

    backend: StaffBackend
    corps_checkpoint: Path | None = None
    bias_strength: float = 1.25
    temperature: float = 0.5
    max_tokens: int = 192
    deterministic_corps: bool = False
    seed: int = 42

    def __post_init__(self) -> None:
        self._policy_net: HexPolicyNet | None = None
        if self.corps_checkpoint is not None and Path(self.corps_checkpoint).exists():
            ckpt = torch.load(self.corps_checkpoint, map_location="cpu", weights_only=True)
            net = HexPolicyNet(
                d_model=int(ckpt.get("d_model", 96)),
                n_transformer_layers=int(ckpt.get("n_transformer_layers", 2)),
                n_heads=int(ckpt.get("n_heads", 4)),
                condition_on_doctrine=bool(ckpt.get("condition_on_doctrine", False)),
            )
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            self._policy_net = net
        self._reset_episode()

    def for_episode(self, seed: int) -> HierarchicalStaffAgent:
        """Share inference weights but isolate decision state and random streams."""
        agent = copy(self)
        agent.seed = seed
        agent._reset_episode()
        return agent

    def _reset_episode(self) -> None:
        self._fallback_bot = TacticalBot(aggression=1.0, noise=0.10, seed=self.seed)
        self._rng = np.random.default_rng(self.seed)
        self._last_turn_key: tuple[int, int, int] | None = None
        self.current_order: OperationalOrder = OperationalOrder()

    def issue_turn_order(self, env: WargameEnv, player: int) -> OperationalOrder:
        briefing = serialize_staff_briefing(env, player=player)
        raw = self.backend.generate(
            SYSTEM_PROMPT,
            briefing,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        order = parse_operational_order(raw)
        self.current_order = order
        if env.record_history:
            env.history.append({
                "type": "staff_order",
                "turn": env.turn,
                "player": player,
                "posture": order.posture,
                "sector": order.sector,
                "priority": order.priority,
                "think": order.thinking[:220],
                "valid": order.valid_format,
                "model": self.backend.name,
            })
        return order

    def act_with_order(self, env: WargameEnv, order: OperationalOrder) -> int:
        """Select a single unit action guided by a supplied ``OperationalOrder``."""
        side = env.current_player
        abs_bias = compute_order_action_bias(env, order) * self.bias_strength

        if self._policy_net is not None:
            obs = encode_observation(env, player=side)
            with torch.no_grad():
                logits, _, _ = self._policy_net(
                    torch.from_numpy(obs.grid).unsqueeze(0),
                    torch.from_numpy(obs.globals).unsqueeze(0),
                    torch.from_numpy(obs.action_mask).unsqueeze(0),
                    torch.from_numpy(obs.doctrine).unsqueeze(0),
                )
            logits_np = logits.squeeze(0).numpy()
            # Map absolute bias into canonical action perspective
            canon_bias = np.zeros(N_ACTIONS, dtype=np.float32)
            for abs_a in range(N_ACTIONS):
                if abs_bias[abs_a] != 0.0:
                    canon_bias[to_canonical_action(abs_a, side)] = abs_bias[abs_a]
            guided = logits_np + canon_bias
            guided[~obs.action_mask] = -1e9
            if self.deterministic_corps:
                act_c = int(np.argmax(guided))
            else:
                shifted = guided - guided.max()
                probs = np.exp(shifted)
                probs[~obs.action_mask] = 0.0
                probs /= probs.sum()
                act_c = int(self._rng.choice(N_ACTIONS, p=probs))
            return from_canonical_action(act_c, side)

        # Fallback: score legal actions via heuristic + order bias
        mask = env.action_mask()
        base_act = self._fallback_bot.act(env)
        scores = abs_bias.copy()
        scores[base_act] += 0.90
        scores[~mask] = -1e9
        return int(np.argmax(scores))

    def act(self, env: WargameEnv) -> int:
        side = env.current_player
        turn_key = (id(env), env.turn, side)
        if self._last_turn_key != turn_key:
            self.issue_turn_order(env, side)
            self._last_turn_key = turn_key
        return self.act_with_order(env, self.current_order)
