"""Frozen protocol, simulator pairing and memory checks for the full roadmap."""

import json

import numpy as np

from clausewitz.llm.commander import HierarchicalStaffAgent, RuleBasedStaffBackend
from research.roadmap.learn import CAPACITY, Reservoir, fingerprint, plan
from research.roadmap.matches import interval, natural, play, scenarios
from research.roadmap.panel import panel, simulate, training


def test_campaign_and_seat_strata():
    cases = list(scenarios())
    assert len(cases) == 32
    for a,b in zip(cases[::2],cases[1::2],strict=True):
        assert a.seed == b.seed and a.side == 0 and b.side == 1
        x,y = natural(a), natural(b)
        assert x.units == y.units and np.array_equal(x.terrain,y.terrain)
    assert interval([1.,0.]*16) == [.5,.5,.5]
    assert interval([0.]*8 + [1.]*24) == [.75,.75,.75]


def test_incumbent_trace_replays_both_seats():
    agent = HierarchicalStaffAgent(RuleBasedStaffBackend())
    for case in list(scenarios())[:2]:
        result = play(case,"incumbent","WEST","CENTER",agent,agent)
        assert result["orders"]
        assert play(case,"incumbent","WEST","CENTER",agent,agent,result["orders"]) == result
        altered = [list(x) for x in result["orders"]]
        altered[0][0] += 1
        assert play(case,"incumbent","WEST","CENTER",agent,agent,altered) != dict(result,orders=altered)


def test_panel_holdout_and_route_placements():
    cases = panel()
    train = training()+training(True)+training(fresh=True)
    assert len(cases) == 32 and sum(t.ordinary for t in cases) == 16
    assert not {t.seed for t in cases}.intersection(t.seed for t in train)
    for trial in cases + train:
        a,b = trial.worlds()
        for i,env in enumerate((a,b)):
            assert env.current_player == trial.side
            assert env.action_mask().any()
            for row in (5,6):
                assert tuple(np.flatnonzero(env.layout.playable.reshape(12,12)[row])) == trial.gaps(i)
        if trial.ordinary:
            assert not np.array_equal(a.terrain[:60],b.terrain[:60]) or a.units != b.units
        else:
            assert a.units == b.units
            assert set(np.flatnonzero(a.terrain != b.terrain)//12) == {5,6}
    item = fingerprint(train[0], False)
    assert json.loads(json.dumps(item)) == fingerprint(train[0], False)
    assert item != fingerprint(train[0], True)


def test_order_duration_is_measured_in_friendly_turns(monkeypatch):
    agent = HierarchicalStaffAgent(RuleBasedStaffBackend())
    original = HierarchicalStaffAgent.act_with_order
    observed = {}

    def record(self, world, order):
        observed[world.turn] = self.bias_strength
        return original(self, world, order)

    monkeypatch.setattr(HierarchicalStaffAgent, "act_with_order", record)
    for t in (panel()[0],panel()[2]):
        for horizon in (0,1,3):
            observed.clear()
            simulate(t.worlds()[0], t.side, agent, "CENTER", horizon, 13)
            assert observed and all(bool(b) == (not horizon or turn<=horizon)
                                    for turn,b in observed.items())


def test_reservoir_is_bounded_and_deterministic():
    def draws(name):
        memory = Reservoir(242)
        seen = set()
        sampled = []
        for step,(stage,idx,earlier) in enumerate(plan(name,42)):
            if earlier is None:
                memory.add(stage,dict(seed=idx))
                seen.add(idx)
            else:
                assert earlier < stage
                score = (lambda v: float(v["seed"])) if name=="priority" else None
                selected, candidates = memory.draw(earlier, score)
                assert selected["seed"] in seen
                if score:
                    assert selected["seed"] == max(map(int,candidates))
                sampled.append(selected["seed"])
        assert all(len(v)==CAPACITY for v in memory.slots.values())
        assert len(set(sampled))==6
        return sampled
    assert draws("uniform") == draws("fresh") == draws("anchor")
    assert draws("priority") == draws("priority")
    assert list(plan("balanced",42)) != list(plan("reverse",42))
    assert list(plan("balanced",42)) != list(plan("balanced",43))


def test_bootstrap_and_counterfactual_metrics():
    from research.roadmap.analysis import ci, values

    v = np.arange(32).reshape(4,8)
    draws = np.random.default_rng(2026).integers(8, size=(20000,4,8))
    bootstrap = v[np.arange(4)[:,None],draws].mean(axis=(1,2))
    assert np.allclose(ci(v),[v.mean(),*np.percentile(bootstrap,[2.5,97.5])])
    q = np.tile(np.array([[1.,0.,.5],[0.,1.,.5]]),(32,1,1))
    rows = [dict(seed=t.seed,member=i,margins=[1.-i,i],choice=i,style="marked")
            for t in panel() for i in range(2)]
    result = values(rows,q)
    assert result.shape == (4,8,9)
    assert np.all(result[:,:,0]==1) and np.all(result[:,:,2]==1)
    assert np.all(result[:,:,6]==.5)
    gray = [dict(r,style="gray",choice=0,margins=[0.,0.]) for r in rows]
    assert np.all(values(gray,q,"gray")[:,:,2]==0)


def test_retention_gate_separates_improvement_and_forgetting():
    from research.roadmap.analysis import endpoint

    def choices(style, good):
        rows = []
        for t in panel():
            for member in (0,1):
                pick = member if good else 0
                rows.append(dict(seed=t.seed, member=member, style=style,
                                 margins=[1.-pick,pick], choice=pick))
        return rows

    sees = choices("marked", True)
    blind = choices("marked", False)
    controls = choices("gray", False) + choices("tint", True)
    # Always picking center preserves matched score on this synthetic panel,
    # but destroys the advantage over swapping the two choices.
    q = np.tile(np.array([[1.,0.,.5],[.5,.5,.5]]),(3,32,1,1))
    lost = endpoint([sees]*4+[blind+controls],"balanced",q)
    assert lost["hidden_forgetting"] and lost["unstable"]
    assert lost["decision_changes"]["regressed"] == 32
    assert lost["retention_strata"]["ordinary"]["V"][0] == -.5
    learned = endpoint([blind]*4+[sees+controls],"merger43",q)
    assert not learned["unstable"] and not learned["hidden_forgetting"]
    assert learned["both_correct"] == [1.,1.,1.]
    assert learned["decision_changes"]["unchanged_score"] == 32
