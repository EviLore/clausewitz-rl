import copy
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from clausewitz.grand import GrandEnv
from research.independent.observation import prompt, terrain_image
from research.independent.orders import components, decode, categorical, MAX_CORPS, MAX_UNITS, CELLS, HORIZON
from research.independent.rollout import INIT, REVISION
from research.independent.series import run
from research.independent.train import indices, train
from research.independent.verify import verify, trace_for

node = pytest.mark.skipif(not shutil.which("node"), reason="GrandEnv needs Node")
PILOT = Path(__file__).resolve().parents[1]/"research"/"independent"/"pilot"


@node
def test_draw_is_recorded_and_resumable_without_an_update(tmp_path):
    root = tmp_path/"51001"
    root.mkdir()
    shutil.copy(PILOT/"51001"/"episode.json", root)
    assert train(root, 4) is None
    assert (root/"update.json").read_bytes() == (PILOT/"51001"/"update.json").read_bytes()
    assert not (root/"update.safetensors").exists()
    assert run(tmp_path, "waterloo", 51001, 1, 4) is None
    with pytest.raises(ValueError, match="protocol"):
        run(tmp_path, "waterloo", 51001, 1, 8)
    with (root/"episode.json").open("a") as f:
        f.write(" ")
    with pytest.raises(ValueError, match="Invalid update"):
        run(tmp_path, "waterloo", 51001, 1, 4)


def test_waterloo_pilot_checkpoint_chain():
    parent = None
    updates = 0
    for seed in range(51001, 51009):
        folder = PILOT / str(seed)
        episode = json.loads((folder / "episode.json").read_text())
        report = json.loads((folder / "update.json").read_text())
        assert episode["config"] == dict(site="waterloo", game_seed=seed, init=INIT,
                                         base=REVISION, parent=parent)
        assert len(episode["turns"]) == 108
        if report["status"] == "updated":
            assert len(bytes.fromhex(report["weights"])) == 32
            updates += 1
        else:
            assert report["status"] == "draw" and report["weights"] == parent
        parent = report["weights"]
    assert updates == 7


@node
@pytest.mark.parametrize("seed", range(51001, 51009))
def test_pilot_games_and_credit_assignment(seed):
    path = PILOT / str(seed) / "episode.json"
    doc = json.loads(path.read_text())
    log = json.loads(path.with_name("update.json").read_text())
    assert doc["config"]["game_seed"] == seed
    assert log["episode"] == hashlib.sha256(path.read_bytes()).hexdigest()
    keep = indices(len(doc["turns"]), 4, seed+1987)
    _, decisions = verify(doc, keep)
    if not any(doc["returns"]):
        assert log["status"] == "draw"
        assert log["weights"] == doc["config"]["parent"]
        assert not log["decisions"]
        return
    assert log["status"] == "updated" and log["weights"] != doc["config"]["parent"]
    assert log["parameters"] == doc["trainable"]
    assert len(log["decisions"]) == len(decisions) == 8
    for row, (obs, _, lp) in zip(log["decisions"], decisions, strict=True):
        assert (row["turn"], row["side"]) == (obs["turn"], obs["side"])
        assert row["reward"] == doc["returns"][obs["side"]]
        assert np.isclose(row["logp"], lp, atol=2e-4, rtol=1e-5)
        assert np.isclose(row["ratio"], np.exp(row["train_logp"] - lp), rtol=1e-5)
        assert np.isfinite(row["new_logp"])
    for group in ("lora", "projector", "heads"):
        for field in ("gradients", "changes"):
            assert np.isfinite(log[field][group]) and log[field][group] > 0


def test_hex_components_do_not_cross_blocked_cells():
    cells, region = components([{"cost": v} for v in [1,0,1,1,0,1]], 3)
    assert region.tolist() == [0,-1,2,0,-1,2]
    assert cells[2].tolist() == [2,5]


def test_uniform_selection_has_no_action_or_score_input():
    assert indices(108, 4, 9) == indices(108, 4, 9)
    assert len(set(indices(108, 4, 9))) == 4
    assert indices(6, 6, 3) == list(range(6))


@node
def test_public_encoding_ignores_staff_hints_and_global_metadata():
    with GrandEnv() as env:
        obs = env.reset(seed=713)
        altered = copy.deepcopy(obs)
        for c in altered["corps"]:
            c["goal"] = 333
            c["name"] = "hidden"
        altered["winner"] = 1
        altered["score"] = [99,99]
        altered["strategy"]["result"] = {"unavailable": True}
        altered["seed"] = 5
        assert prompt(obs,108) == prompt(altered,108)
        routes = components(env.terrain["tiles"],64)
        choose = lambda head, actor, mask: len(mask) - 1
        left, _ = decode(obs, routes, 108, choose)
        right, _ = decode(altered, routes, 108, choose)
        assert left == right
        assert len(left) == obs["capacity"]
        assert all("unit" in o and o["at"] == 108 for o in left)
        env.step(left, opponent=[])


@node
@pytest.mark.parametrize("site", ["waterloo","austerlitz","leipzig"])
def test_random_grammar_crosses_map_boundaries_and_round_trips(site):
    rng = np.random.default_rng(92)
    n = MAX_CORPS + MAX_UNITS
    logits = {k: np.zeros(s) for k,s in dict(kind=(1,3),actor=(1,n),mode=(n,7),
              date=(n,HORIZON),target=(n,CELLS),later=(n,2)).items()}
    with GrandEnv() as env:
        a = env.reset(site=site, seed=9981)
        limit = env.terrain["limit"]
        assert terrain_image(env.terrain["tiles"],64).shape == (64,64,3)
        routes = components(env.terrain["tiles"],64)
        doc = dict(config=dict(site=site,game_seed=9981), turns=[])
        modes = set()
        while not a["done"]:
            pair = []
            for obs in (a,env.view(1)):
                lp = []
                orders,trace = decode(obs,routes,limit,categorical(logits,rng,lp))
                assert np.isclose(sum(lp),-sum(np.log(len(p.valid)) for p in trace))
                assert 0 <= len(orders) <= obs["capacity"]
                modes.update(o["mode"] for o in orders)
                pair.append(dict(orders=orders,logp=sum(lp),factors=len(trace)))
            a,r,done = env.step(pair[0]["orders"],opponent=pair[1]["orders"])
            doc["turns"].append(pair)
            assert done or r == 0
        assert modes == set(a["modes"])
        doc.update(returns=[r,-r],score=[s["score"] for s in a["strategy"]["result"]["sides"]])
    _, kept = verify(doc, [0])
    assert [o["side"] for o,_,_ in kept] == [0,1]
    doc["returns"]=[5,5]
    with pytest.raises(ValueError,match="reward"):
        verify(doc)
    doc["turns"][0][0]["orders"]="staff"
    with pytest.raises(ValueError,match="explicit orders"):
        verify(doc)


@node
def test_reject_overwrites_and_extra_fields():
    with GrandEnv() as env:
        obs=env.reset()
        routes=components(env.terrain["tiles"],64)
        hold={"c":0,"mode":"hold"}
        for bad in [[hold,hold],[dict(hold,unit=0),hold],[dict(hold,expert=True)]]:
            with pytest.raises(ValueError):
                trace_for(obs,routes,108,bad)
        assert len(trace_for(obs,routes,108,[]))==1


@node
def test_paired_evaluator_symmetry_and_summary():
    from research.independent.evaluate import _transform_image, play_match, summarize_pairs
    from PIL import Image

    n = MAX_CORPS + MAX_UNITS
    logits = {k: np.zeros(s) for k, s in dict(kind=(1, 3), actor=(1, n), mode=(n, 7),
              date=(n, HORIZON), target=(n, CELLS), later=(n, 2)).items()}

    def uniform_policy(obs, board, limit, routes, seed):
        rng = np.random.default_rng([seed, obs["turn"], obs["side"]])
        lp = []
        orders, trace = decode(obs, routes, limit, categorical(logits, rng, lp))
        return dict(orders=orders, logp=sum(lp), factors=len(trace))

    # Identical policies must reproduce identical trajectories across legs.
    leg0 = play_match("waterloo", 52001, uniform_policy, uniform_policy, dict(leg="challenger_as_0"))
    leg1 = play_match("waterloo", 52001, uniform_policy, uniform_policy, dict(leg="challenger_as_1"))
    assert leg0["turns"] == leg1["turns"]
    assert leg0["returns"] == leg1["returns"]
    assert leg0["score"] == leg1["score"]

    summary = summarize_pairs([dict(seed=52001, challenger_as_0=leg0, challenger_as_1=leg1)])
    assert summary["pairs"] == 1 and summary["games"] == 2
    assert np.isclose(summary["paired_mean_score"], 0.5)
    assert np.isclose(summary["paired_mean_margin"], 0.0)

    # Visual ablation transforms preserve dimensions and alter pixels deterministically.
    img = Image.fromarray(np.arange(384 * 384 * 3, dtype=np.uint8).reshape(384, 384, 3))
    blank = _transform_image(img, "blank", 52001, 1, 0)
    shuf1 = _transform_image(img, "shuffled", 52001, 1, 0)
    shuf2 = _transform_image(img, "shuffled", 52001, 1, 0)
    assert blank.size == (384, 384) and np.all(np.asarray(blank) == 96)
    assert shuf1.size == (384, 384) and np.array_equal(np.asarray(shuf1), np.asarray(shuf2))
    assert not np.array_equal(np.asarray(img), np.asarray(shuf1))
