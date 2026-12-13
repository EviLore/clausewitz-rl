"""One Qwen image token per cell and one shared scalar readout for legal moves."""

import hashlib
import math
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from clausewitz.game import HOLD
from clausewitz.llm.policy_gradient import snapshot
from clausewitz.obs import to_canonical_hex
from research.direct.games import legal
from research.intervention.vision import render
from research.selective.learn import model

SEED = 621
BETA = 0.03
LR = {"vision_tower": 3e-6, "language_model": 3e-6, "move_head": 0.001}


def cells(env):
    """The active square is occupied, so it can uniquely encode hold."""
    origin = env.active_unit().pos
    indices = [to_canonical_hex(origin if a == HOLD else a, env.current_player) for a in legal(env)]
    if len(set(indices)) != len(indices) or any(i < 0 or i >= 144 for i in indices):
        raise ValueError("Non-bijective action map")
    return indices


PALE = (230, 227, 220)
GREEN = (183, 207, 181)


def swap_colors(board):
    """Change just the visible open and cover swatches, without changing game state."""
    rgb = np.asarray(board)
    out = rgb.copy()
    out[np.all(rgb == PALE, axis=2)] = GREEN
    out[np.all(rgb == GREEN, axis=2)] = PALE
    return Image.fromarray(out)


def image(env, masked=False):
    board = render(env).resize((384, 384), Image.Resampling.NEAREST)
    if env.current_player:
        board = board.transpose(Image.Transpose.ROTATE_180)
    if masked == "swap":
        board = swap_colors(board)
    elif masked:
        board = Image.new("RGB", (384, 384), "#8291a2")
        draw = ImageDraw.Draw(board)
        for h in range(144):
            x, y = h % 12 * 32, h // 12 * 32
            draw.rectangle((x, y, x + 31, y + 31), outline="#627184")
        origin = to_canonical_hex(env.active_unit().pos, env.current_player)
        x, y = origin % 12 * 32, origin // 12 * 32
        draw.ellipse((x + 5, y + 5, x + 26, y + 26), fill="#1053ae")
        draw.ellipse((x + 2, y + 2, x + 29, y + 29), outline="#ffdb00", width=4)
    draw = ImageDraw.Draw(board)
    for h in cells(env):
        x, y = h % 12 * 32, h // 12 * 32
        draw.rectangle((x + 1, y + 1, x + 30, y + 30), outline="#00d5a5", width=2)
    return board


def prompt(env):
    return (
        f"Hex game. Campaign {env.doctrine.key}. Turn {env.turn}. "
        "Play blue from the bottom. Green frames are legal. Yellow marks hold. "
        "Choose the cell that maximizes the final game score."
    )


def signature(env, masked=False):
    return hashlib.sha256(prompt(env).encode() + image(env, masked).tobytes()).hexdigest()


def create():
    import mlx.core as mx
    import mlx.nn as nn

    policy, _ = model("joint")
    net = policy.model
    mx.random.seed(SEED)
    net.move_head = nn.Linear(net.config.text_config.hidden_size, 1, bias=False)
    initial = snapshot(net)
    mx.eval(initial)
    if set(k.split(".")[0] for k in initial) != set(LR):
        raise ValueError("Unexpected trainable groups")
    return policy, initial


def prepare(policy, env, masked=False):
    return prepare_image(policy, env, image(env, masked))


def prepare_image(policy, env, board):
    from mlx_vlm.utils import prepare_inputs

    net = policy.model
    # Put the public context BEFORE the image tokens in the causal decoder.
    text = prompt(env) + "\n<|vision_start|><|image_pad|><|vision_end|>"
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "board.png"
        board.save(path)
        batch = prepare_inputs(
            policy.backend.processor,
            images=[str(path)],
            prompts=text,
            image_token_index=net.config.image_token_index,
            return_tensors="mlx",
        )
    idx = np.flatnonzero(np.asarray(batch["input_ids"][0]) == net.config.image_token_index)
    if (
        batch["image_grid_thw"].tolist() != [[1, 24, 24]]
        or len(idx) != 144
        or not np.all(np.diff(idx) == 1)
    ):
        raise ValueError("Expected a contiguous 12 by 12 block of image tokens")
    return batch, (idx[0] + np.array(cells(env))).tolist()


def features(net, inputs):
    import mlx.core as mx

    batch, indices = inputs
    ids = batch["input_ids"]
    mask = batch.get("attention_mask", mx.ones_like(ids))
    emb = net.get_input_embeddings(
        ids, batch["pixel_values"], mask=mask, image_grid_thw=batch["image_grid_thw"]
    )
    hidden = net.language_model.model(
        ids, inputs_embeds=emb.inputs_embeds, mask=mask, position_ids=emb.position_ids
    )
    x = hidden[0, mx.array(indices)].astype(mx.float32)
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-6)


def predict(policy, env, masked=False):
    x = features(policy.model, prepare(policy, env, masked))
    return policy.model.move_head(x)[:, 0].tolist()


def objective(scores, returns):
    import mlx.core as mx
    import mlx.nn as nn

    logp = nn.log_softmax(scores)
    p = mx.exp(logp)
    kl = mx.sum(p * (logp + math.log(scores.size)))
    value = mx.sum(p * mx.array(returns, dtype=mx.float32))
    return BETA * kl - value, (value, kl)


class Adam:
    """Separate rates and unit-norm clipping per group, with float32 copies."""

    def __init__(self, initial, head_only, *, rates=LR):
        import mlx.core as mx
        import mlx.optimizers as optim

        self.groups = ["move_head"] if head_only else list(rates)
        self.optim = {g: optim.Adam(learning_rate=rates[g]) for g in self.groups}
        self.masters = {
            g: {k: v.astype(mx.float32) for k, v in initial.items() if k.startswith(g + ".")}
            for g in self.groups
        }
        self.initial = initial

    def step(self, net, grad):
        import mlx.core as mx
        import mlx.optimizers as optim
        from mlx.utils import tree_unflatten

        norms, weights = {}, {}
        if set(grad) != set().union(*(set(v) for v in self.masters.values())):
            raise ValueError("Gradient keys changed")
        for g, master in self.masters.items():
            group = {k: grad[k].astype(mx.float32) for k in master}
            clipped, norm = optim.clip_grad_norm(group, max_norm=1.0)
            norms[g] = float(norm.item())
            if not np.isfinite(norms[g]):
                raise FloatingPointError(norms)
            self.masters[g] = self.optim[g].apply_gradients(clipped, master)
            weights.update({k: v.astype(self.initial[k].dtype) for k, v in self.masters[g].items()})
            mx.eval(self.masters[g], self.optim[g].state)
        net.update(tree_unflatten(list(weights.items())))
        mx.eval(net.trainable_parameters())
        return norms


def update(net, optimizer, batch, *, loss_fn=objective, all_outputs=False):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    only = optimizer.groups == ["move_head"]

    def loss(student, x, q):
        logits = student(x) if only else student.move_head(features(student, x))
        return loss_fn(logits if all_outputs else logits[:, 0], q)

    student = net.move_head if only else net
    grad_fn = nn.value_and_grad(student, loss)
    acc, metrics = {}, []
    net.train()
    try:
        for inputs, q in batch:
            x = features(net, inputs) if only else inputs
            (v, (value, kl)), grads = grad_fn(student, x, q)
            mx.eval(v, value, kl, grads)
            metrics.append([v.item(), value.item(), kl.item()])
            for k, g in tree_flatten(grads):
                key = "move_head." + k if only else k
                acc[key] = acc.get(key, 0) + g.astype(mx.float32) / len(batch)
            mx.eval(acc)
        norms = optimizer.step(net, acc)
    finally:
        net.eval()
    if not np.isfinite(metrics).all():
        raise FloatingPointError(metrics)
    return dict(norms=norms, metrics=metrics)
