"""An extra scalar value output per legal cell, sharing the trainable Qwen features."""

import numpy as np

from clausewitz.llm.policy_gradient import snapshot
from research.direct.games import legal
from research.direct.play import activate
from research.direct.policy import create, features, prepare_image
from research.transfer.learn import OUT as GUIDED
from research.transfer.learn import signature, view

RATES = {"vision_tower": 1e-6, "language_model": 1e-6, "move_head": 0.0002}
PARENT = "dab8be59c357d004be3481fafdbbfd06e08617ac758aabcad5b5a333064ee547"
VALUE_SCALE = 2.0
BETA = 0.25


def model():
    import mlx.core as mx
    import mlx.nn as nn

    policy, _ = create()
    if activate(policy, GUIDED, "guided", 3) != PARENT:
        raise ValueError("Different parent")
    net = policy.model
    old = net.move_head.weight
    net.move_head = nn.Linear(old.shape[1], 2, bias=False)
    net.move_head.weight = mx.concatenate([old, mx.zeros_like(old)])
    net.eval()
    initial = snapshot(net)
    mx.eval(initial)
    return policy, initial


def inputs(policy, env):
    return prepare_image(policy, env, view(env, "guided"))


def scores(x):
    import mlx.core as mx

    values = mx.sigmoid(x[:, 1])
    return x[:, 0] + VALUE_SCALE * (values - 0.5), values


def query(policy, env):
    net = policy.model
    logits, values = scores(net.move_head(features(net, inputs(policy, env))))
    actions = legal(env)
    pred = logits.tolist()
    return dict(
        inputs=signature(env, view(env, "guided")),
        actions=actions,
        logits=pred,
        values=values.tolist(),
        pick=actions[int(np.argmax(pred))],
    )


def validate(env, row):
    if (
        row["actions"] != legal(env)
        or row["inputs"] != signature(env, view(env, "guided"))
        or len(row["logits"]) != len(row["actions"])
        or len(row["values"]) != len(row["actions"])
        or not np.isfinite(row["logits"]).all()
        or not all(0 <= v <= 1 for v in row["values"])
        or row["actions"][int(np.argmax(row["logits"]))] != row["pick"]
    ):
        raise ValueError("Different model input or decision")


def softmax(x):
    w = np.exp(np.asarray(x) - np.max(x))
    return w / w.sum()


def loss(x, target):
    import mlx.core as mx
    import mlx.nn as nn

    logits, _ = scores(x)
    ids, returns, teacher, base, coef = target
    q = mx.array(returns, dtype=mx.float32)
    idx = mx.array(ids)
    # A flat board supplies no move preference but still supervises the value row.
    adv = mx.maximum(q - mx.mean(q), 0)
    weight = adv / mx.maximum(mx.sum(adv), 1.0)
    actor = -mx.sum(weight * nn.log_softmax(logits[idx]))
    z = x[idx, 1]
    bce = mx.mean(mx.logaddexp(z, mx.zeros_like(z)) - q * z)
    logp = nn.log_softmax(logits)
    imitation = -mx.sum(mx.array(teacher) * logp)
    ref = mx.array(base)
    kl = mx.sum(ref * (mx.log(mx.maximum(ref, 1e-30)) - logp))
    return actor + 0.5 * bce + 0.15 * imitation + coef * kl, (bce, kl)
