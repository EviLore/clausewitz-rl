"""One Monte Carlo self-play update with per-plan importance weighting."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .observation import terrain_image
from .rollout import DEFAULT, REVISION, save_json
from .verify import verify


def indices(total, count, seed):
    if not 1 <= count <= total:
        raise ValueError("Sample size must be between one and the episode length")
    return sorted(np.random.default_rng(seed).choice(total, count, replace=False).tolist())


def log_prob(outputs, trace):
    import mlx.core as mx
    import mlx.nn as nn

    return sum(nn.log_softmax(outputs[p.head][p.actor, mx.array(p.valid)])[p.choice] for p in trace)


def groups(flat):
    result = {"projector": [], "lora": [], "heads": []}
    for k, v in flat.items():
        name = ("projector" if k.startswith("base.vision_tower.merger.") else
                "lora" if k.startswith("base.language_model.") else "heads")
        result[name].append(v)
    return result


def norms(flat):
    import mlx.core as mx

    return {k: float(mx.sqrt(sum(mx.sum(v.astype(mx.float32)**2) for v in vs)).item())
            for k, vs in groups(flat).items()}


def train(root, count, weights=None, rate=1e-5):
    episode = root/"episode.json"
    doc = json.loads(episode.read_text())
    cfg = doc["config"]
    if cfg["base"] != REVISION or cfg["parent"] != (
            hashlib.sha256(weights.read_bytes()).hexdigest() if weights else None):
        raise ValueError("Wrong rollout weights")
    # Uniform turn subsampling is independent of the moves, reward and position.
    keep = indices(len(doc["turns"]), count, cfg["game_seed"] + 1987)
    terrain, decisions = verify(doc, keep)
    digest = hashlib.sha256(episode.read_bytes()).hexdigest()
    if not any(doc["returns"]):
        if (root/"update.safetensors").exists():
            raise ValueError("Unexpected checkpoint in draw folder")
        save_json(root/"update.json", dict(episode=digest, status="draw", decisions=[],
                                           weights=cfg["parent"]))
        print("Verified draw. Carrying forward the unchanged policy.", flush=True)
        return weights

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map
    from clausewitz.llm.policy_gradient import snapshot
    from clausewitz.llm.route_learning import restore, save
    from .qwen import inputs, load
    board = terrain_image(terrain["tiles"], decisions[0][0]["width"])
    backend, net, counts = load(cfg["init"])
    if weights:
        restore(net, mx.load(str(weights)))
    before = snapshot(net)
    if counts != doc["trainable"]:
        raise ValueError("Trainable groups changed")

    def loss(model, batch, trace, outcome, behavior):
        # The training recurrence and attention can differ numerically from
        # fused inference. Correct the action distribution at the sampled state.
        lp = log_prob(model(batch), trace)
        ratio = mx.exp(lp - behavior)
        return -outcome * ratio, (lp, ratio)

    grad = nn.value_and_grad(net, loss)
    acc = None
    records = []
    # Keep the policy identical to rollout until every sample has contributed.
    for obs, trace, recorded in decisions:
        batch = inputs(backend, obs, board, terrain["limit"])
        reward = doc["returns"][obs["side"]]
        lp = log_prob(net(batch), trace)
        if not np.isclose(lp.item(), recorded, atol=2e-4, rtol=1e-5):
            raise ValueError(f"Off-policy action likelihood {lp.item()} vs {recorded}")
        # Qwen's fused inference kernel has no backward pass.
        net.train()
        try:
            (_, (train_lp, ratio)), delta = grad(net, batch, trace, reward, recorded)
            mx.eval(train_lp, ratio, delta)
        finally:
            net.eval()
        if not np.isfinite(ratio.item()) or ratio.item() <= 0:
            raise ValueError("Invalid action importance weight")
        # Accumulate in FP32, including the original BF16 visual projector.
        scaled = tree_map(lambda x: x.astype(mx.float32)/len(decisions), delta)
        acc = scaled if acc is None else tree_map(lambda a, b: a+b, acc, scaled)
        mx.eval(acc)
        records.append(dict(side=obs["side"], turn=obs["turn"], reward=reward, logp=lp.item(),
                            train_logp=train_lp.item(), ratio=ratio.item()))
        print("gradient", records[-1], flush=True)

    grad_norms = norms(dict(tree_flatten(acc)))
    if not all(np.isfinite(x) and x > 0 for x in grad_norms.values()):
        raise ValueError(f"Invalid gradients {grad_norms}")
    clipped, norm = optim.clip_grad_norm(acc, max_norm=1.)
    optimizer = optim.Adam(learning_rate=rate)
    updated = optimizer.apply_gradients(clipped, net.trainable_parameters())
    net.update(tree_map(lambda x, old: x.astype(old.dtype), updated, net.trainable_parameters()))
    mx.eval(net.trainable_parameters())
    after = snapshot(net)
    changes = norms({k: a.astype(mx.float32)-before[k].astype(mx.float32) for k,a in after.items()})
    if not all(np.isfinite(x) and x > 0 for x in changes.values()):
        raise ValueError(f"Invalid update {changes}")
    for row, (obs, trace, _) in zip(records, decisions):
        out = net(inputs(backend, obs, board, terrain["limit"]))
        row["new_logp"] = float(log_prob(out, trace).item())
    report = dict(episode=digest, status="updated", rate=rate,
                  parameters=counts, gradients=grad_norms, norm=float(norm.item()), changes=changes,
                  decisions=records, peak_bytes=mx.get_peak_memory())
    path = root/"update.safetensors"
    save(net, path)
    report["weights"] = hashlib.sha256(path.read_bytes()).hexdigest()
    save_json(root/"update.json", report)
    print("Verified changes", changes, flush=True)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    train(args.root, args.count, args.weights)
