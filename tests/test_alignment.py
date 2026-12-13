"""CPU-only tests for the visual alignment experiment."""

from copy import deepcopy

import numpy as np
import pytest
from PIL import Image

from clausewitz.llm.spatial import separate_halves
from research.alignment.analysis import GUTTERS, choose, difference, passes, validate
from research.alignment.controls import strip_cases
from research.alignment.probe import BACKGROUND, PROJECTOR, VLM, item, signature, transform
from research.alignment.worlds import candidate


def sample():
    return Image.fromarray(np.random.default_rng(501).integers(0, 256, (288, 288, 3), dtype=np.uint8))


@pytest.mark.parametrize("variant", list(GUTTERS))
def test_gutter_is_lossless_and_matches_control_cost(variant):
    board = sample()
    gap, control = GUTTERS[variant]
    a = np.asarray(transform(board, variant))
    b = np.asarray(transform(board, control))
    assert a.shape == b.shape == (288, 288+gap, 3)
    assert np.all(a[:, 144:144+gap] == BACKGROUND)
    assert np.array_equal(np.concatenate((a[:, :144], a[:, 144+gap:]), axis=1), board)
    assert np.array_equal(b[:, gap//2:-gap//2], board)
    assert item(board, variant)[1] == item(board, control)[1] == item(board, "plain")[1]


def test_invalid_board_or_spacing_rejected():
    for size, gap in [((11, 12), 32), ((12, 12), 0), ((12, 12), -1)]:
        with pytest.raises(ValueError):
            separate_halves(Image.new("RGB", size), gap)


def test_fixed_row_and_translations_keep_board_pixels():
    cases = strip_cases()
    assert len(cases) == 32
    for j in range(8):
        series = cases[4*j:4*j+4]
        origin = np.asarray(series[0][1])
        for (key, image) in series[1:]:
            y, x = np.where(np.any(origin != np.asarray(image), axis=-1))
            assert set(y//24) == {j+2}
            assert set(x//24+1) == {5, key[1]}
            for variant, left in (("east", 28), ("west", 4), ("pad_x", 16)):
                assert np.array_equal(np.asarray(transform(image, variant))[:, left:left+288], image)


def test_seed_windows_and_content_independent_tie_break():
    assert len({candidate(i, j).seed for i in range(32) for j in range(1000)}) == 32000
    assert choose(dict(gap=40, gap64=44, gap96=44)) == dict(
        totals=dict(gap=40, gap64=44, gap96=44), selected="gap64", width=64, control="wide")


def test_paired_gate_refuses_a_neighbor_regression_or_a_tie():
    a = np.ones((32, 4))
    b = a.copy()
    b[:, 2] = 0
    d = difference(a, b)
    assert passes(d) and d["both"] == [1.]*3
    assert d["gains"] == [0, 0, 32, 0]
    assert not passes(difference(b, b))
    a[0, 1] = 0
    assert not passes(difference(a, b))


def test_mirror_reverses_the_label_and_rejects_changed_tokens():
    case = [([100, 7], sample())]
    row = dict(key=[100, 7], grid=[1, 18, 18], size=[288, 288], tokens=81,
               margins=[2., -2.], choice=0, inputs=signature(item(case[0][1], "mirror")))
    record = dict(config=dict(model=VLM.name, projector=PROJECTOR, variant="mirror"), rows=[row])
    correct, _ = validate(record, case, "mirror", 1)
    assert correct.item() == 1.
    for field, wrong in [("tokens", 80), ("choice", 1), ("inputs", [])]:
        bad = deepcopy(record)
        bad["rows"][0][field] = wrong
        with pytest.raises(ValueError):
            validate(bad, case, "mirror", 1)


def test_locate_ring_uses_both_orders_and_preserves_training_state():
    from clausewitz.llm.spatial import locate_ring

    class Net:
        training = True

        def eval(self):
            self.training = False

        def train(self, state):
            self.training = state

    class Fake:
        model = Net()

        def __init__(self):
            self.queries = []

        def inputs(self, text, path):
            with Image.open(path) as image:
                self.queries.append((text, image.copy()))
            return len(self.queries)

        def margin(self, net, batch):
            assert not net.training
            return np.array([1., 3.][batch-1])

    policy = Fake()
    board = sample()
    assert locate_ring(policy, board) == "right" and policy.model.training
    expected, questions = item(board, "gap64")
    assert [q for q, _ in policy.queries] == questions
    assert all(np.array_equal(x, expected) for _, x in policy.queries)
    with pytest.raises(ValueError):
        locate_ring(policy, board.crop((0, 0, 287, 288)))


def test_original_and_crossing_checkpoints_cannot_be_interchanged():
    board = sample()
    row = dict(key=[100, 7], grid=[1, 18, 22], size=[352, 288], tokens=99,
               margins=[2., -2.], choice=0, inputs=signature(item(board, "gap64")))
    record = dict(config=dict(model=VLM.name, projector=None, variant="gap64"), rows=[row])
    validate(record, [([100, 7], board)], "gap64", 1, original=True)
    with pytest.raises(ValueError):
        validate(record, [([100, 7], board)], "gap64", 1)


def test_retest_tracks_original_mistakes_and_checkpoint_ids():
    from research.alignment.retest import history

    seeds, samples, lock, errors, common = history("gap64")
    assert len(seeds) == 16 and len(lock) == 30
    assert common == {(s, 1) for s in (140900, 150800, 160600, 160800, 170600)}
    assert all(common <= errors[name] for name in lock)
    assert all(im.size == (352, 288) for pair in samples.values() for im, _ in pair)


def test_single_order_requires_the_correct_letter_mapping_and_separate_seeds():
    from research.alignment.order import FIRST, compare

    margins = [[1, -1], [0, -2], [-1, 0], [-1, -3]] * 32
    result = compare(margins)
    assert result["counts"]["left_first"] == [32]*4
    assert result["counts"]["right_first"] == [32, 32, 32, 0]
    assert result["improves"] and result["errors_disagree"] == 32
    assert result["errors_agree"] == 0 and result["losses"] == []
    assert candidate(31, 999).seed < candidate(0, 0, FIRST).seed
