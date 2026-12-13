"""Keep the arena's map overlays tied to the policy's actual input position."""

import json
from pathlib import Path

import pytest
import torch

from clausewitz.game import HOLD, WargameEnv
from clausewitz.obs import to_canonical_action
from clausewitz.rl.models import HexPolicyNet
from clausewitz.server import AgentRegistry


def test_policy_seats_share_weights_but_keep_independent_decisions(tmp_path, monkeypatch):
    model = HexPolicyNet(d_model=32)
    torch.save({"d_model": 32, "state_dict": model.state_dict()}, tmp_path / "test.pt")
    factory = AgentRegistry(checkpoints_dir=tmp_path).get("ckpt:test").factory
    blue, red = factory(1, False), factory(2, False)
    assert blue.model is red.model
    env = WargameEnv(doctrine="schwerpunkt", seed=7)
    while env.current_player == 0:
        env.step(HOLD)

    # Simulate a tail sample rather than relying on repeated random draws.
    sampled = {}

    def sample(dist):
        index = dist.probs.masked_fill(dist.probs == 0, float("inf")).argmin(dim=-1)
        sampled["canonical"] = index.item()
        sampled["probability"] = dist.probs[0, index.item()].item()
        return index

    monkeypatch.setattr(torch.distributions.Categorical, "sample", sample)
    chosen = red.act(env)
    policy = red.last_telemetry
    assert blue.last_telemetry is None
    assert policy["origin"] == env.active_unit().pos
    assert policy["decision"] == env.n_decisions + 1
    assert policy["chosen"] == chosen
    assert chosen not in {a["action"] for a in policy["top_actions"]}
    assert policy["chosen_prob"] == pytest.approx(sampled["probability"], abs=1e-6)
    assert to_canonical_action(chosen, 1) == sampled["canonical"]
    legal = {HOLD}
    for mask in env.legal_masks():
        legal.update(mask.nonzero()[0].tolist())
    assert chosen in legal
    assert {a["action"] for a in policy["top_actions"]} <= legal


def test_recorded_overlay_examples():
    samples = json.loads((Path(__file__).parents[1] / "docs/data/policy.json").read_text())
    kinds = set()
    previous = 0
    for frame in samples:
        board, policy = frame["board"], frame["policy"]
        assert policy["decision"] > previous
        previous = policy["decision"]
        assert len(board["terrain"]) == 144
        unit = next(u for u in board["units"] if u["pos"] == board["active_pos"])
        assert policy["origin"] == unit["pos"]
        assert policy["player"] == unit["owner"]
        assert policy["unit"] == f"{unit['type']}#{unit['uid']}"
        assert frame["series"][-1]["turn"] == policy["turn"]
        assert policy["chosen"] in {a["action"] for a in policy["top_actions"]}
        for option in policy["top_actions"]:
            kinds.add(option["kind"])
            assert 0 < option["prob"] <= 1
            target = option["action"]
            if option["kind"] == "hold":
                assert target == HOLD
            else:
                assert divmod(target, 12) == (option["r"], option["c"])
                assert board["terrain"][target] != 4
            if target == policy["chosen"]:
                assert policy["chosen_prob"] == pytest.approx(option["prob"], abs=.00051)
    assert kinds == {"hold", "move", "attack"}
