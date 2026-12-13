"""Regression tests for the adaptive reward allocation and the held-out tournament."""

from itertools import product

import numpy as np
import pytest

from research.midgame.games import cases, stream
from research.qwenrl.games import panel as retired
from research.switch.analysis import compare_estimates, summarize
from research.switch.games import AUDIT, PER, estimate, extend, panel, seed, split, subset
from research.switch.learn import BETA, OFFSET, choose, objective
from research.switch.score import PLAYERS, SAMPLE, calibrate, decide, required


def test_maps_trials_and_actor_randomness_are_separate():
    keys = {t["seed"] for t in panel()}
    assert len(keys) == 800 and keys.isdisjoint(t["seed"] for t in retired()+cases("train"))
    assert sum(split(i) == "fit" for i,t in subset()) == 160
    assert sum(split(i) == "calibration" for i,t in subset()) == 80
    assert min(AUDIT) >= 32
    all_seeds = [seed(i,side,draw)+k for i,t in subset()
                 for side,draw,k in product(range(2),range(4,36),range(4))]
    assert len(all_seeds) == len(set(all_seeds))
    other = {stream(t,side,j)+k for t in cases("train")+panel()
             for side,j,k in product(range(2),range(-1,6),range(4))}
    assert other.isdisjoint(all_seeds)


def test_adaptive_rule_and_symmetric_shrinkage():
    win = np.array([[0.,1.]]*8)
    close = np.array([[0.,1.],[1.,0.]]*4)
    assert not extend(np.zeros_like(win)) and not extend(win)
    assert extend(close) and extend(np.tile(close,(2,1)))
    assert not extend(np.tile(close,(4,1)))
    assert estimate(close)[2] == 0.
    m,s,w = estimate(win)
    assert m == .8 and 0 < s < m and 0 < w < 1
    assert estimate(win[:,::-1]) == pytest.approx((-m,s,w))
    one = np.zeros_like(win)
    one[0,1] = 1.
    assert not extend(one)


def test_training_pairs_balance_signs_when_possible():
    targets = {k:(k-7)/10 for k in range(20) if k != 7}
    def select(n):
        return choose(list(targets),n,targets,np.random.default_rng(10))
    assert select(12) == select(12)
    assert sum(targets[k]>0 for k in select(12)) == 6
    assert len(set(select(18))) == 18
    with pytest.raises(ValueError):
        select(20)


def test_cuts_use_calibration_only_keep_ties_and_allow_constant_policies():
    z = np.array([-4.,-3.,-2.,-1.])
    q = np.array([[1.,0.],[1.,0.],[0.,1.],[0.,1.]])
    fit = calibrate(z,q,[0.])
    assert fit["selected"]["score"] == .8
    assert fit["selected"]["cut"] == -2.5
    assert decide(np.array([-2.5,-2.49]),fit["selected"]).tolist() == [False,True]
    assert calibrate(z,np.ones_like(q),[])["selected"]["count"] == 0
    assert calibrate(z,np.tile([0.,1.],(4,1)),[])["selected"]["name"] == "switch"


def test_audit_is_independent_of_selection_and_charges_for_draws():
    fit = np.array([[0.,1.]]*4+[[1.,0.]]*4)
    fresh = np.array([[1.,0.]]*4)
    groups = [(2*i,fit,fresh) for i,t in subset() if split(i)=="fit"]
    audit = compare_estimates(groups,20)
    assert audit["methods"]["adaptive"]["pairs"] == 1280
    assert audit["methods"]["four"]["metrics"]["gain"] == [-1.]*3
    assert audit["paired"]["gain_vs_four"] == [1.]*3


def test_no_action_imputed_for_skipped_scores():
    tied = dict(pairs=[[dict(score=0),dict(score=0)]])
    assert required(0,tied) and not required(SAMPLE,tied)
    assert not required(0,dict(early={}))
    n = len(panel())*2
    q = np.tile([[0.,1.],[1.,0.],[1.,0.],[0.,1.]],(n//4,1))
    skip = np.arange(n)//2%PER >= SAMPLE
    q[skip] = .5
    logits = np.tile((q[:,1]-q[:,0])[:,None],(1,3))
    logits[skip] = np.nan
    rules = {k:calibrate(np.array([-1.,1.]),np.array([[1.,0.],[0.,1.]]),[]) for k in PLAYERS}
    legal = np.ones(n,dtype=bool)
    out = summarize(q,legal,logits,rules,20)
    assert out["stats"]["advantage"][0] == pytest.approx(.6)
    assert out["stats"]["advantage_auc"] == [1.]*3
    assert out["actions"]["advantage"]["sample"] == 160
    logits[0,0] = np.nan
    with pytest.raises(ValueError):
        summarize(q,legal,logits,rules,20)


def test_mlx_objective_direction_and_kl():
    mx = pytest.importorskip("mlx.core")
    for arm,factor in [("preference",.5),("advantage",.25)]:
        for target in (-.2,.2):
            grad = mx.grad(lambda m:objective(arm,m,OFFSET,target,BETA)[0])
            # Margin is keep minus switch, so descent on a positive target reduces it.
            assert grad(mx.array(OFFSET)).item() == pytest.approx(target*factor,abs=1e-6)
            loss,(_,kl) = objective(arm,mx.array(OFFSET),OFFSET,target,BETA)
            assert abs(kl.item()) < 1e-6
            assert np.isfinite(loss.item())
