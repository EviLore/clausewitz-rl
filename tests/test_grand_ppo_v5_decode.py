"""Controls for the full-campaign v5 decoder experiment."""

import copy
import gzip
import json

import pytest
import torch

from research.grand_ppo.v5_decode import (
    ALL,
    BASE,
    FACTORS,
    FITS,
    JOBS,
    PANELS,
    Decoder,
    check_cell,
    select_factor,
)
from research.grand_ppo.v5_decode_report import ARCHIVE, effect, load_cells, report
from research.independent_v2.scenarios import LOCKED_TEST_SEEDS, assert_disjoint_panels


class TinyDecoder(torch.nn.Module):
    def forward(self, state, persistent, *, sample):
        # Changing an actor changes later mode logits, as in the real decoder.
        for_order = []
        for k in range(4):
            actor = sample(state, k, 0)
            mode = sample(torch.stack([actor.float(), 1 - actor.float()], -1), k, 1)
            point = sample(state, k, 2)
            for_order.extend((actor.item(), mode.item(), point.item()))
        return for_order


@pytest.mark.parametrize("mask", range(8))
def test_selective_decoder_calls_only_enabled_draws_on_all_orders(mask):
    calls = []

    def sample(logits, k, f):
        calls.append((k, f))
        return 1 - logits.argmax(dim=-1)

    decoder = Decoder(TinyDecoder(), mask)
    values = decoder(torch.tensor([[2.0, 0.0]]), False, sample=sample)
    assert calls == [(k, f) for k in range(4) for f in range(3) if mask & (1 << f)]
    a = int(bool(mask & 1))
    assert values == [a, (1 - a) ^ int(bool(mask & 2)), int(bool(mask & 4))] * 4
    with pytest.raises(ValueError, match="single-turn"):
        decoder(None, True, sample=sample)


def test_selection_uses_both_fits_and_prespecified_tie_break():
    screen = {sd: {m: [{"collapsed": False}] * 3 for m in (7, 6, 5, 3)} for sd in FITS}
    assert select_factor(screen) == 0
    screen[42][6] = [{"collapsed": True}] * 3
    screen[137][5] = [{"collapsed": True}] * 2
    assert select_factor(screen) == 2
    screen[137][3] = [{"collapsed": True}] * 3
    assert select_factor(screen) == 1


def test_cluster_effect_preserves_six_seats_and_joint_factor_backgrounds():
    # On each seed half the seats improve and half worsen. Row-wise
    # resampling would incorrectly produce a nonzero width interval.
    rows = [
        {"collapsed": bool(side), "reward": side, "margin": side} for _ in range(8) for _, side in JOBS
    ]
    other = list(reversed(rows))
    extreme = [{"collapsed": False, "reward": 1, "margin": 1}] * len(rows)
    delta = effect({7: rows, 6: other, 3: rows, 2: extreme}, 1, [7, 3])
    assert delta["collapse_reduction"] == {"mean": 0.25, "ci95": [0.25, 0.25]}
    assert delta["score_gain"]["mean"] == 0.125
    assert delta["margin_gain"]["mean"] == 0.25


def test_archived_factorial_replays_controls_and_rejects_corruption():
    assert_disjoint_panels(
        screen=PANELS["screen"][0], repeat=PANELS["repeat"][0], locked=LOCKED_TEST_SEEDS
    )
    data = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    screen, repeat, selected = load_cells(data)
    assert selected == select_factor(screen)
    summary = report(data)
    assert summary["games"] == 1056
    for sd in FITS:
        assert set(repeat[sd]) == {0, ALL, ALL ^ (1 << selected)}
        assert set(summary["screen"][sd]["marginal"]) == set(FACTORS)
    with pytest.raises(ValueError, match="Duplicate cell"):
        load_cells({**data, "cells": data["cells"] + [data["cells"][0]]})
    with pytest.raises(ValueError, match="Missing cell"):
        load_cells({**data, "cells": data["cells"][1:]})
    base = json.loads(BASE.read_text())
    raw = next(c for c in data["cells"] if c["panel"] == "screen" and c["mask"] == 7)
    for corrupt in (
        lambda c: c.update(policy_seed=-1),
        lambda c: c.update(weights_sha256="bad"),
        lambda c: c["games"].reverse(),
        lambda c: c["games"][0].update(orders=10000),
        lambda c: c["games"][0].update(reward=0 if c["games"][0]["reward"] else 1),
    ):
        bad = copy.deepcopy(raw)
        corrupt(bad)
        with pytest.raises(ValueError):
            check_cell(bad, "screen", bad["fit"], 7, base)


def test_waterloo_first_choice_keeps_mask_and_handles_split_mass():
    from research.grand_ppo.v5_waterloo import first_choice

    logits = torch.tensor(
        [
            [0.41, 0.26, 0.33],  # STOP is largest, but movement has more total mass
            [0.60, 0.30, 0.10],
            [1, 0, 0],
            [0.5, 0.5, 0],
            [0.2, 0.8, 0],
        ]
    ).log()
    logits[2, 1:] = -1e9
    expected = {"greedy": [0, 0, 0, 0, 1], "group": [2, 0, 0, 0, 1], "require": [2, 1, 0, 1, 1]}
    for rule, actions in expected.items():
        choice, legal, majority = first_choice(logits, rule)
        assert choice.tolist() == actions
        assert legal.tolist() == [True, True, False, True, True]
        assert majority.tolist() == [True, False, False, False, True]


def test_waterloo_archive_replays_matched_french_games():
    from research.grand_ppo import v5_waterloo as wf

    base = json.loads(BASE.read_text())
    result = json.loads(wf.ARCHIVE.read_text())
    assert result["engine_sha256"] == base["engine_sha256"]
    screen, repeat, _ = load_cells(json.loads(gzip.decompress(ARCHIVE.read_bytes())))
    for sd in FITS:
        fit = result["fits"][str(sd)]
        assert fit["weights_sha256"] == base["models_holdout"][f"v5_s{sd}_ppo_best"]["weights_sha256"]
        for panel, cells in [("screen", screen), ("repeat", repeat)]:
            reference = [r for r in cells[sd][0] if (r["site"], r["side"]) == ("waterloo", 0)]
            assert set(fit[panel]) == set(wf.RULES)
            for rule, rows in fit[panel].items():
                for row, original in zip(rows, reference, strict=True):
                    assert (row["site"], row["side"], row["seed"]) == ("waterloo", 0, original["seed"])
                    assert 0 <= row["majority_turns"] <= row["legal_turns"] <= row["turns"]
                    assert 0 <= row["active_turns"] <= row["legal_turns"]
                    assert row["active_turns"] <= row["orders"] <= 4 * row["active_turns"]
                    assert row["margin"] == row["own_score"] - row["opp_score"]
                    assert row["reward"] in (-1, 0, 1)
                    assert row["standing"] is not row["collapsed"]
                    if rule == "greedy":
                        assert row["active_turns"] == original["turns"] - original["empty_turns"]
                        assert all(row[k] == original[k] for k in row.keys() & original.keys())
                    elif rule == "group":
                        assert row["active_turns"] == row["majority_turns"]
                    else:
                        assert row["active_turns"] == row["legal_turns"]
