"""CPU invariants for the matched visual study."""

import hashlib

import numpy as np
import pytest
from PIL import Image

from clausewitz.doctrine import Terrain
from clausewitz.llm.choice_probe import STYLES, decision, question, render
from clausewitz.llm.grounding import BANKS, reversal, score_matrix, trials
from clausewitz.llm.grounding_metrics import measure, paired_scores


def test_world_banks_are_disjoint_and_layout_is_only_intervention():
    seen = set()
    states = set()
    for bank in BANKS:
        assert len(trials(bank)) == 32
        for trial in trials(bank):
            assert trial.seed not in seen
            seen.add(trial.seed)
            a, b = trial.worlds()
            assert a.current_player == b.current_player == trial.side
            assert a.units == b.units and a.layout.depots == b.layout.depots
            assert np.array_equal(a.visible_units(trial.side), b.visible_units(trial.side))
            diff = np.flatnonzero(a.terrain != b.terrain)
            assert set(diff // 12) == {5, 6}
            for i, world in enumerate((a, b)):
                key = (world.terrain.tobytes(), world.occ.tobytes())
                assert key not in states
                states.add(key)
                assert np.array_equal(world.layout.playable, world.terrain != Terrain.VOID)
                assert np.all(world.occ[diff] == -1) and world.action_mask().any()
                assert not set(diff).intersection(world.layout.depots)
                for row in (5, 6):
                    assert tuple(np.flatnonzero(world.layout.playable.reshape(12, 12)[row])) == trial.gaps(i)
            for style in STYLES:
                for task in ("read", "play"):
                    for reverse in (True, False):
                        prompts = [question(trial, w, task, style, reverse) for w in (a, b)]
                        assert (prompts[0] == prompts[1]) == (style != "full")


def test_matched_image_sizes_and_negative_controls(tmp_path):
    for t in trials("dev")[:4]:
        for style in ("mask", "tint", "gray"):
            hashes = set()
            for w in t.worlds():
                p = render(w, t.side, tmp_path / "probe.png", style)
                with Image.open(p) as img:
                    assert img.size == (384, 384)
                hashes.add(hashlib.sha256(p.read_bytes()).hexdigest())
            assert len(hashes) == (1 if style == "gray" else 2)


def test_counterbalancing_and_reversal():
    assert decision([3, 2]) == 0 and decision([-4, -3]) == 1
    assert decision([5, 5]) == 0
    q = score_matrix([[[1, 0], [-1, 0]], [[1, -1], [1, 1]]])
    assert np.allclose(q, [[0.75, 0.25], [0.5, 1.0]])
    assert reversal(q) and reversal(q[:, ::-1])
    assert not reversal(np.array([[0.51, 0.5], [0.5, 0.85]]))
    assert paired_scores(q, [0, 1])["benefit"] == 0.5
    assert paired_scores(q, [1, 0])["benefit"] == -0.5
    assert paired_scores(q, [1, 1])["benefit"] == 0


def test_inconsistent_logs_are_rejected():
    rows = [dict(style="mask", task=task, member=i, prompts=["x","y"], image=str(i),
                 margins=[1 - i, i], choice=i)
            for task in ("read", "play") for i in (0, 1)]
    q = np.eye(2)
    assert measure(rows, q, "mask")["both"] == 1
    rows[0]["choice"] = 1
    with pytest.raises(ValueError, match="decision"):
        measure(rows, q, "mask")
    rows[0]["prompts"] = ["leak"]
    with pytest.raises(ValueError, match="prompt"):
        measure(rows, q, "mask")


def test_replay_and_unpaired_budgets():
    from clausewitz.llm.route_study import ARMS, schedule, step_groups

    def examples(arm):
        plans = list(schedule(ARMS[arm]))
        return [[(stage, bank, t.seed, m, rev) for stage, bank, t, members, rev in group
                 for m in members] for group in step_groups(plans, arm == "unpaired")]

    seq = examples("sequential")
    unpaired = examples("unpaired")
    assert all(g[0][2] == g[1][2] for g in seq)
    assert all(g[0][2] != g[1][2] for g in unpaired)
    assert sorted(sum(seq, [])) == sorted(sum(unpaired, []))
    assert examples("strong_kl") == seq == examples("both") == examples("gray")
    memory = set()
    replacements = 0
    for exact, fresh in zip(examples("replay"), examples("fresh"), strict=True):
        if exact != fresh:
            replacements += 1
            for old, new in zip(exact, fresh, strict=True):
                assert old[1:] in memory
                assert new[1] == "fresh" and new[2] - old[2] == 1000 and new[3:] == old[3:]
        memory.update(x[1:] for x in exact)
    assert replacements == 6


def test_schematic_highlights_only_open_sectors():
    from clausewitz.llm.routes import route_image, route_prompt

    for t in trials("dev"):
        a, b = t.worlds()
        for member, env in enumerate((a, b)):
            image = route_image(env, t.side, "marked")
            row = [image.getpixel((24*i + 12, 132)) for i in range(12)]
            gold = [i for i, color in enumerate(row) if color == (255, 220, 0)]
            assert tuple(gold) == t.gaps(member)
            sectors = [{"WEST": 0, "CENTER": 1, "EAST": 2}[s] for s in t.sectors]
            assert sectors[member] in {c//4 for c in gold}
            assert sectors[1-member] not in {c//4 for c in gold}
        assert route_image(a, t.side, "gray").tobytes() == route_image(b, t.side, "gray").tobytes()
        for rev in (True, False):
            assert route_prompt(t, rev, "marked", 0) == route_prompt(t, rev, "gray", 1)


def test_shape_holdout_and_seat_swaps():
    from clausewitz.llm.route_games import novel_trials

    old = {t.gaps(m) for t in trials("train") for m in (0, 1)}
    cases = novel_trials()
    assert len({t.world_seed for t in cases}) == 16
    for first, second in zip(cases[::2], cases[1::2], strict=True):
        assert (first.side, second.side) == (0, 1)
        assert first.world_seed == second.world_seed
        for i, (a, b) in enumerate(zip(first.worlds(), second.worlds(), strict=True)):
            assert np.array_equal(a.terrain, b.terrain) and a.units == b.units
            assert a.current_player == b.current_player == 0
            assert first.gaps(i) not in old
            sectors = {("WEST","CENTER","EAST")[c//4] for c in first.gaps(i)}
            assert first.sectors[i] in sectors and first.sectors[1-i] not in sectors
            assert not set(np.flatnonzero(a.terrain == Terrain.VOID)).intersection(a.layout.depots)


def test_calibrated_probability_invariant_to_letter_bias():
    from clausewitz.llm.route_report import probability_correct

    row = {"member": 0, "margins": [1., -1.]}
    p = probability_correct(row)
    assert p == pytest.approx(1 / (1 + np.exp(-1)))
    assert probability_correct(dict(row, margins=[8., 6.])) == pytest.approx(p)
    assert probability_correct(dict(row, member=1)) == pytest.approx(1 - p)
    assert probability_correct(dict(row, margins=[2., 2.])) == 0.5
