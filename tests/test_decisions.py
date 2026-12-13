"""Protocol checks for the four-action experiment. No model files required."""

from collections import Counter

import numpy as np

from clausewitz.llm.commander import HierarchicalStaffAgent, RuleBasedStaffBackend
from research.decisions.analysis import fit, policies, reversals, score
from research.decisions.games import SPLITS, cases, choices, play, streams
from research.roadmap.panel import simulate


def test_disjoint_rollouts_and_balanced_boards():
    seeds = set()
    for split in SPLITS:
        trials = cases(split)
        counts = Counter((t.theater, t.side, t.variant) for t in trials)
        assert len(counts) == 16
        assert set(counts.values()) == ({2} if split == "train" else {1})
        for t in trials:
            groups = streams(t, split)
            assert list(map(len, groups.values())) == ([8] if split == "train" else [8, 16])
            for group in groups.values():
                for seed in group:
                    triplet = {seed, seed + 7, seed + 11}
                    assert not seeds.intersection(triplet)
                    seeds.update(triplet)
            for member, env in enumerate(t.worlds()):
                mask = env.layout.playable.reshape(12, 12)
                for row in (5, 6):
                    assert tuple(np.flatnonzero(mask[row])) == t.gaps(member)
                assert env.current_player == t.side
    assert len(seeds) == 3 * 1024


def test_common_actions_reproduce_previous_simulator():
    agent = HierarchicalStaffAgent(RuleBasedStaffBackend())
    for t in (cases("controlled")[0], cases("ordinary")[3]):
        env = t.worlds()[1]
        for action, sector in zip(choices(t)[:3], (*t.sectors, None), strict=True):
            expected = simulate(env, t.side, agent, sector, 0, 181)
            assert play(env, t.side, agent, action, 181) == expected
        assert agent.bias_strength == 1.25 and env.n_decisions == 0


def test_policy_uses_only_predicted_state_and_training_scores():
    q = np.array([[[0., 0., 1., .5], [0., 0., .5, 1.]]])
    labels = np.array([[0, 1]])
    fitted = fit(q, labels)
    assert fitted["fixed"] == 2
    assert [r["action"] for r in fitted["table"]] == [2, 3]
    missed = fit(q, np.zeros_like(labels))
    assert missed["table"][1]["n"] == 0
    assert missed["table"][1]["action"] == missed["fixed"]
    models = dict(base=missed, projector=fitted)
    picks = policies(models, dict(projector=labels, base=np.zeros_like(labels)))
    assert score(q, picks["projector"]).item() == 1.
    assert score(q, picks["fixed"]).item() == .75
    assert score(q, picks["swapped"]).item() == .5
    assert score(q, picks["base"]).item() == .75
    assert score(q, picks["follow"]).item() == 0.


def test_confirmation_must_preserve_the_selected_contrast():
    screen = np.array([[[.5, .5, .625, .5], [.5, .5, .5, .625]]])
    assert reversals(screen, screen, 2)["selected"] == 0
    assert reversals(screen, screen, 4)["repeated"] == 1
    # Opposite preference or a stronger reversal on different actions does not count.
    confirm = screen[:, ::-1].copy()
    confirm[0, 0, 0] = confirm[0, 1, 1] = 1.
    result = reversals(screen, confirm, 4)
    assert result["selected"] == 1 and result["repeated"] == 0
    assert result["cases"][0]["actions"] == [2, 3]


def test_campaign_tables_retain_seen_rules_and_never_look_ahead():
    from research.decisions.analysis import campaign_report, campaign_rules

    q = np.zeros((16, 2, 4))
    for campaign in range(4):
        q[4*campaign:4*campaign+4, :, campaign] = 1.
    labels = np.tile([0, 1], (len(q), 1))
    stages = campaign_rules(q, labels)
    assert stages[0]["separate"] == [[0, 0]] * 4
    assert stages[1]["separate"] == [[0, 0], [1, 1], [0, 0], [0, 0]]
    assert stages[-1]["current"] == [[3, 3]] * 4
    assert stages[-1]["pooled"] == [[0, 0]] * 4
    report = campaign_report(stages, [(q, labels)]*2)
    assert report["current"]["retention"][0] == -1.
    assert report["separate"]["retention"][0] == 0.
    assert report["separate"]["vs_pooled"][0] == .75


def test_bootstrap_refits_preserve_pairs_and_handle_absent_label():
    from research.decisions.analysis import stability

    q = np.zeros((32, 2, 4))
    q[:, 0, 2] = 1.
    q[:, 1, 3] = 1.
    labels = np.tile([0, 1], (len(q), 1))
    summary = stability(q, labels, fit(q, labels))
    assert summary["fixed"] == [0., 0., 1., 0.]
    assert summary["table"] == [[0., 0., 1., 0.], [0., 0., 0., 1.]]
    assert summary["table_match"] == 1.
    missing = np.zeros_like(labels)
    summary = stability(q, missing, fit(q, missing))
    assert summary["table"][1] == summary["fixed"]


def test_recheck_preserves_action_orientation_and_has_disjoint_streams():
    from research.decisions.recheck import SELECTED, seeds_for, summary

    used = {s + offset for split in SPLITS for t in cases(split)
            for group in streams(t, split).values() for s in group for offset in (0, 7, 11)}
    for seed, actions in SELECTED.items():
        draws = seeds_for(seed)
        extra = {s + offset for s in draws for offset in (0, 7, 11)}
        assert len(extra) == 64 * 3 and not extra.intersection(used)
        used.update(extra)
        record = dict(seed=seed, draws=draws, actions=actions,
                      scores=np.repeat(np.eye(2)[:, :, None], 64, axis=2))
        assert summary(record) == dict(gaps=[[1.] * 3] * 2, repeated=True)
        record["scores"] = record["scores"][::-1]
        assert not summary(record)["repeated"]
