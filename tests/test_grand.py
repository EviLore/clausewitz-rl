import shutil

import pytest

from clausewitz.grand import GrandEnv

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node required for GrandEnv")


def test_grand_branch_and_invalid_batch():
    with GrandEnv() as env:
        obs = env.reset(site="austerlitz", side=1)
        assert len(env.terrain["tiles"]) == 4096
        assert obs["units"] and all(u["side"] == 1 for u in obs["units"])
        assert all(u["side"] == 0 for u in env.view(0)["units"])
        assert not obs["contacts"]
        orders = [dict(c=obs["corps"][0]["id"], mode="march", target=obs["goals"][0]["i"])]
        state = env.save()
        with pytest.raises(ValueError, match="unavailable"):
            env.step(orders, opponent=orders)
        assert state == env.save()
        first = env.step(orders)
        assert first[1:] == (0, False)
        assert first[0]["corps"][0]["pending"]
        assert env.restore(state, side=1) == obs
        assert env.step(orders) == first


def test_grand_terminal_reward():
    with GrandEnv() as env:
        env.reset(site="leipzig", size=32, seed=11)
        done = False
        while not done:
            obs, reward, done = env.step("staff")
            if not done:
                assert reward == 0
        assert reward == {0: 1, -1: 0, 1: -1}[obs["winner"]]
        with pytest.raises(ValueError, match="ended"):
            env.step([])


def test_waterloo_historical_controls_and_separate_pilot():
    with GrandEnv() as env:
        obs = env.reset()
        assert obs["clock"] == "11:30"
        assert obs["scoring"] == "sustained"
        victory = obs["strategy"]["victory"]
        assert (victory["start"], victory["required"], victory["window"]) == (103, 4, 6)
        assert victory["observations"] == []
        assert [army["name"] for army in obs["strategy"]["armies"]] == ["France"]
        assert obs["strategy"]["result"] is None
        assert env.terrain["metresPerHex"] == 87.5
        state = env.save()
        obs, reward, done = env.step("historical", opponent="historical")
        assert (obs["clock"], reward, done) == ("11:35", 0, False)
        env.restore(state)
        obs, _, _ = env.step({"focus": obs["goals"][1]["i"], "at": 5})
        assert obs["corps"][0]["pending"]["at"] == 5
        assert env.reset(edition="sustained")["scoring"] == "sustained"
        assert env.reset(edition="logistics")["scoring"] == "strategic"
        assert env.reset(edition="control")["scoring"] == "final"
        assert env.reset(edition="pilot")["clock"] == "11:00"


def test_waterloo_collapse_and_terminal_report():
    with GrandEnv() as env:
        env.reset(seed=1815, side=1)
        done = False
        while not done:
            obs, reward, done = env.step("historical", opponent="historical")
            if not done:
                assert obs["strategy"]["result"] is None
                assert reward == 0
        result = obs["strategy"]["result"]
        assert reward == 1 and result["winner"] == obs["winner"] == 1
        assert [s["standing"] for s in result["sides"]] == [False, True]
        assert len(obs["strategy"]["armies"]) == 3
        assert [row["turn"] for row in result["observations"]] == list(range(103, 109))
        assert [s["score"] for s in result["sides"]] == [0, 8]
        france = obs["strategy"]["armies"][0]
        assert france["brokenAt"] == 108
        assert france["ready"] == 0
        assert france["readiness"]["ready"] > 0
        assert france["readiness"]["cohesion"] <= 40


def test_waterloo_reserves_are_private_and_legacy_runs_remain_available():
    with GrandEnv() as env:
        obs = env.reset(side=1)
        logistics = obs["strategy"]["logistics"]
        assert [h["side"] for h in logistics["commands"]] == [1]
        assert all(u["stock"] == logistics["rules"]["capacity"] for u in obs["units"])
        assert all("stock" not in u for u in obs["contacts"])
        assert "logistics" not in env.reset(edition="strategic")["strategy"]
