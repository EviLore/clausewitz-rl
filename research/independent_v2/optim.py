"""Persistent FP32-master AdamW optimizer for MLX with differential group LRs.

Fixes three v1 bugs simultaneously:
  1. Persists momentum/variance across episodes (no per-game reset).
  2. Applies exact Adam bias correction (eliminating MLX's default 3.16x step-1 SignSGD).
  3. Keeps FP32 master weights for BF16 parameters (such as the visual projector),
     eliminating BF16 quantization stalling and ULP snapping.
"""
from __future__ import annotations

import math
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten


def param_group(key: str) -> str:
    if key.startswith("base.vision_tower.merger."):
        return "projector"
    if key.startswith("base.language_model.") and "lora_" in key:
        return "lora"
    if not key.startswith("base."):
        return "heads"
    raise ValueError(f"Unexpected trainable parameter key: {key}")


class MasterAdamW:
    def __init__(
        self,
        model,
        lrs: dict[str, float] | None = None,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        projector_warmup_steps: int = 8,
    ) -> None:
        self.lrs = dict(lrs or dict(heads=3e-4, lora=1e-4, projector=2e-5))
        self.b1, self.b2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.projector_warmup_steps = int(projector_warmup_steps)
        self.step_count = 0
        self.group_steps = {"heads": 0, "lora": 0, "projector": 0}

        flat = dict(tree_flatten(model.trainable_parameters()))
        self.dtypes = {k: v.dtype for k, v in flat.items()}
        self.master = {k: v.astype(mx.float32) for k, v in flat.items()}
        self.m = {k: mx.zeros_like(v) for k, v in self.master.items()}
        self.v = {k: mx.zeros_like(v) for k, v in self.master.items()}
        mx.eval(self.master, self.m, self.v)

    def step(self, model, grads_tree, max_norm: float = 1.0) -> dict[str, float]:
        self.step_count += 1
        grads = dict(tree_flatten(grads_tree))

        # Global FP32 gradient norm clipping across active groups
        sq_norms = {}
        total_sq = mx.array(0.0, dtype=mx.float32)
        for k, g in grads.items():
            grp = param_group(k)
            if grp == "projector" and self.step_count <= self.projector_warmup_steps:
                continue
            gf = g.astype(mx.float32)
            s = mx.sum(gf * gf)
            sq_norms[grp] = sq_norms.get(grp, mx.array(0.0, dtype=mx.float32)) + s
            total_sq = total_sq + s
        total_norm = mx.sqrt(total_sq)
        scale = mx.minimum(mx.array(1.0, dtype=mx.float32), mx.array(max_norm, dtype=mx.float32) / (total_norm + 1e-6))

        active_groups = set()
        for k in self.master:
            grp = param_group(k)
            lr = 0.0 if (grp == "projector" and self.step_count <= self.projector_warmup_steps) else self.lrs[grp]
            if lr > 0.0 and k in grads:
                active_groups.add(grp)
        for grp in active_groups:
            self.group_steps[grp] += 1

        new_params = []
        delta_sq = {"heads": mx.array(0.0, dtype=mx.float32),
                    "lora": mx.array(0.0, dtype=mx.float32),
                    "projector": mx.array(0.0, dtype=mx.float32)}

        for k, w_old in self.master.items():
            grp = param_group(k)
            lr = 0.0 if (grp == "projector" and self.step_count <= self.projector_warmup_steps) else self.lrs[grp]
            if lr <= 0.0 or k not in grads:
                new_params.append((k, w_old.astype(self.dtypes[k])))
                continue
            g_step = self.group_steps[grp]
            bc1 = 1.0 - (self.b1 ** g_step)
            bc2 = 1.0 - (self.b2 ** g_step)
            g = grads[k].astype(mx.float32) * scale
            m_t = self.b1 * self.m[k] + (1.0 - self.b1) * g
            v_t = self.b2 * self.v[k] + (1.0 - self.b2) * (g * g)
            m_hat = m_t / bc1
            v_hat = v_t / bc2
            # Decoupled AdamW weight decay (skip 1D norms/biases)
            wd = self.weight_decay if w_old.ndim >= 2 else 0.0
            w_new = w_old * (1.0 - lr * wd) - lr * (m_hat / (mx.sqrt(v_hat) + self.eps))
            self.m[k] = m_t
            self.v[k] = v_t
            self.master[k] = w_new
            diff = w_new - w_old
            delta_sq[grp] = delta_sq[grp] + mx.sum(diff * diff)
            new_params.append((k, w_new.astype(self.dtypes[k])))

        model.update(tree_unflatten(new_params))
        mx.eval(model.trainable_parameters(), self.master, self.m, self.v, total_norm, delta_sq, sq_norms)
        return dict(
            step=self.step_count,
            grad_norm=float(total_norm.item()),
            grad_heads=float(mx.sqrt(sq_norms.get("heads", mx.array(0.0))).item()),
            grad_lora=float(mx.sqrt(sq_norms.get("lora", mx.array(0.0))).item()),
            grad_projector=float(mx.sqrt(sq_norms.get("projector", mx.array(0.0))).item()),
            delta_heads=float(mx.sqrt(delta_sq["heads"]).item()),
            delta_lora=float(mx.sqrt(delta_sq["lora"]).item()),
            delta_projector=float(mx.sqrt(delta_sq["projector"]).item()),
        )

    def save(self, path: Path) -> None:
        state = {"__step__": mx.array(self.step_count, dtype=mx.int32)}
        for grp, cnt in self.group_steps.items():
            state[f"__gstep::{grp}"] = mx.array(cnt, dtype=mx.int32)
        for k in self.master:
            state[f"w::{k}"] = self.master[k]
            state[f"m::{k}"] = self.m[k]
            state[f"v::{k}"] = self.v[k]
        mx.save_safetensors(str(path), state)

    def load(self, path: Path, model) -> None:
        state = mx.load(str(path))
        self.step_count = int(state["__step__"].item())
        for grp in self.group_steps:
            key = f"__gstep::{grp}"
            if key in state:
                self.group_steps[grp] = int(state[key].item())
        new_params = []
        for k in self.master:
            self.master[k] = state[f"w::{k}"].astype(mx.float32)
            self.m[k] = state[f"m::{k}"].astype(mx.float32)
            self.v[k] = state[f"v::{k}"].astype(mx.float32)
            new_params.append((k, self.master[k].astype(self.dtypes[k])))
        model.update(tree_unflatten(new_params))
        mx.eval(model.trainable_parameters(), self.master, self.m, self.v)
