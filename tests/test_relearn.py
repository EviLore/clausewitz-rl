"""Weight-free tests for learned localization and matched game scoring."""

import numpy as np
import pytest
from PIL import Image

from research.alignment.probe import item
from research.intervention.skills import PROJECTOR, VLM, signature
from research.relearn.analysis import comparisons, verify_rows
from research.relearn.games import case, config
from research.relearn.learn import right, summarize, threshold
from research.relearn.readout import fit, predict, targets


def test_balance_and_random_streams():
    cases = [case(i, 0) for i in range(128)]
    assert len({(t.campaign, t.site, t.side, config(i)["target"])
                for i, t in enumerate(cases)}) == 128
    assert all(case(i, 999).seed < case(i+1, 0).seed for i in range(127))
    assert case(127, 999).seed < case(0, 0, True).seed
    assert len({k for repeat in (False, True) for i in range(128)
                for k in config(i, repeat)["streams"]}) == 2*128*16


def test_threshold_calibrates_one_dimension_without_changing_ranks():
    rows = [{"margins": [8, -8]}, {"margins": [6, -4]}]*8
    scores = right(rows)
    assert threshold(scores) == -6.5
    assert summarize(rows)["errors"] == 8
    assert threshold(np.array([-1, 2, -.1, .1])) == 0.
    assert threshold(np.zeros(6)) == 0.


def test_checkpoint_and_observation_binding():
    image = Image.new("RGB", (288, 288))
    cfg = dict(model=VLM.name, arm="start", hash=PROJECTOR)
    row = dict(index=0, inputs=signature(item(image, "plain")), size=[288, 288],
               grid=[1, 18, 18], tokens=81, margins=[-1., 3.], choice=1)
    data = dict(config=cfg, rows=[row])
    assert verify_rows(data, "start", PROJECTOR, [image]).item() == 2
    for key, wrong in (("index", 1), ("choice", 0), ("tokens", 99), ("margins", [0, np.nan])):
        with pytest.raises(ValueError):
            verify_rows(dict(data, rows=[dict(row, **{key: wrong})]), "start", PROJECTOR, [image])
    with pytest.raises(ValueError):
        verify_rows(data, "start", "changed", [image])


def test_correct_identification_can_hurt_game_score():
    # West wins, east loses, unguided draws regardless of the marker.
    runs = [[[dict(score=s, moves=[0, j]) for j, s in enumerate([1., 0., .5])]
             for _ in range(3)] for _ in range(128)]
    scores = {"start": np.tile([-1., -1., -1., 1.], 32),
              "ce": np.tile([-1., -1., 1., 1.], 32)}
    r = comparisons(scores, {"start": 64, "ce": 64}, runs)
    assert r["perception"]["ce"]["clean"]
    assert r["perception"]["ce"]["counts"] == [32]*4
    assert r["play"]["ce"]["vs_start"] == [-.25]*3
    assert r["play"]["ce"]["vs_unguided"] == [0.]*3
    assert r["play"]["ce"]["worse"] == 96
    assert r["play"]["ce"]["changes"] == 32
    assert r["play"]["ce"]["points_from_corrections"] == -96
    assert r["play"]["ce"]["points_from_regressions"] == 0
    assert r["influence"] == dict(first=0, turn=384, terminal=384, draws=384)
    assert not comparisons(scores, {"start": 64, "ce": 63}, runs)["perception"]["ce"]["clean"]
    scores["ce"][1] = 1.
    assert not comparisons(scores, {"start": 64, "ce": 64}, runs)["perception"]["ce"]["clean"]


def test_readout_uses_shared_row_weights_with_no_runtime_coordinates():
    images = []
    for x, y in ((132, 12), (156, 243)):
        image = Image.new("RGB", (288, 288))
        image.putpixel((x, y), (255, 219, 0))
        images.append(([1, x//24+1], image))
    y = targets(images)
    assert y.sum() == 2 and y[0, 0, 0] and y[1, 7, 1]
    x = y.copy()
    params = fit(x, y, .01)
    assert predict(x[:, ::-1], *params).argmax(axis=1).tolist() == [0, 1]
    assert predict(x[1], *params).argmax() == 1
