"""Small gradient checks that require MLX but no downloaded models."""

import pytest

mx = pytest.importorskip("mlx.core", exc_type=ImportError)
import mlx.nn as nn
import mlx.optimizers as optim

from clausewitz.llm.grpo_cl import LLM_CL_METHODS
from clausewitz.llm.policy_gradient import reference_logps, sample_reply, snapshot, update_group


def test_sampled_tokens_retain_eos_and_temperature():
    class Tokens:
        eos_token_id = 1

        def decode(self, ids):
            assert ids == [0]
            return "answer"

    def stream():
        for token in (0, 1, 0):
            yield token, mx.log(mx.array([[0.25, 0.75]]))

    raw, sample = sample_reply(Tokens(), stream(), 0.5)
    assert raw == "answer" and sample["stop"] == "eos"
    assert sample["token_ids"] == [0, 1]
    assert sample["logps"] == pytest.approx(mx.log(mx.array([0.1, 0.9])).tolist())


def test_update_moves_rewarded_token_and_preserves_references():
    model = nn.Linear(1, 2, bias=False)
    model.weight = mx.zeros((2, 1))
    base = snapshot(model)
    optimizer = optim.AdamW(learning_rate=0.01)
    cfg = LLM_CL_METHODS["base_kl_grpo"]

    def score(m, i):
        logits = m(mx.ones((1, 1)))
        return nn.log_softmax(logits, axis=-1)[:, i]

    samples = [{"reward": value, "logps": score(model, i).tolist()}
               for i, value in enumerate((1, -1))]
    info = update_group(model, optimizer, score, samples, cfg, base, base, 1)
    assert info["clip_fraction"] == 0 and info["grad_norm"] > 0
    assert info["base_kl"] == info["prior_kl"] == 0
    assert score(model, 0).item() > score(model, 1).item()
    assert mx.all(base["weight"] == 0).item()
    saved = snapshot(model)
    samples = [{"reward": value, "logps": score(model, i).tolist()}
               for i, value in enumerate((1, -1))]
    info = update_group(model, optimizer, score, samples, cfg, base, saved, 1)
    assert info["base_kl"] > 0 and info["prior_kl"] == 0
    assert mx.all(base["weight"] == 0).item()
    assert not mx.array_equal(saved["weight"], model.weight).item()
    saved = snapshot(model)
    with pytest.raises(RuntimeError):
        def fail(*args):
            raise RuntimeError("simulate failed teacher")
        reference_logps(model, base, fail, 2)
    assert mx.all(saved["weight"] == model.weight).item()
    samples[0]["reward"] = -1
    assert update_group(model, optimizer, score, samples, cfg, base, None, 1)["skip"]
    assert mx.all(saved["weight"] == model.weight).item()


def test_exact_two_choice_objective():
    from clausewitz.llm.route_learning import objective

    def value(delta):
        return objective(delta, 0., [1., 0.], 0.05)[0]

    assert value(mx.array(0.)).item() == pytest.approx(-0.5)
    assert mx.grad(value)(mx.array(0.)).item() == pytest.approx(-0.25)
    assert objective(mx.array(1.), 0., [0., 1.], 0.5)[1][1].item() > 0
    assert objective(mx.array(1.), None, [0., 1.], 0.5)[1][1].item() == 0


def test_counterbalanced_update_cancels_letter_bias():
    from clausewitz.llm.route_learning import update

    class Policy:
        def __init__(self):
            self.model = nn.Linear(1, 1)
            self.model.weight = mx.zeros((1, 1))
            self.model.bias = mx.array([20.])

        def margin(self, model, x):
            return model(mx.array([[x]], dtype=mx.float32)).reshape(())

    p = Policy()
    opt = optim.Adam(learning_rate=0.01)
    gray = [((1., -1.), None, [0.5, 0.5])] * 2
    assert update(p, opt, gray, 0.05)["norm"] == 0.
    assert p.model.weight.item() == 0.
    pair = [((1., -1.), None, [1., 0.]), ((-1., 1.), None, [0., 1.])]
    stats = update(p, opt, pair, 0.05)
    assert stats["expected"] == pytest.approx(0.5)
    assert p.model.weight.item() > 0. and p.model.bias.item() == 20.
    assert not p.model.training
