"""Invariants for out-of-distribution visual decisions."""

from collections import Counter

import numpy as np
import pytest

from clausewitz.game import HOLD
from clausewitz.maps import TRANSFER_SITES
from clausewitz.obs import to_canonical_hex
from research.direct.games import SITES, THEATER_ORDER, legal, world
from research.direct.policy import image, swap_colors
from research.transfer.analysis import interval
from research.transfer.games import cases, choice, tasks
from research.transfer.learn import schedule, signature, view


def test_panels_are_disjoint_and_paired():
    rows = list(cases())
    assert len(rows) == 320
    assert len({(r[2]["seed"], r[3]) for r in rows}) == 320
    assert set(TRANSFER_SITES).isdisjoint(SITES)
    for split, sites, n in (("new", TRANSFER_SITES, 2), ("familiar", SITES, 1)):
        counts = Counter((t["campaign"], t["site"]) for t in tasks(split))
        assert counts == {(c, s): n for c in THEATER_ORDER for s in sites}
    # Opposite outcomes by seat must be kept together in every draw.
    assert interval([1, 0] * 120) == [0.5] * 3


def test_preserve_zero_based_schedule(tmp_path):
    from clausewitz.llm.route_study import write

    folder = tmp_path / "replay"
    folder.mkdir()
    rows = [dict(stage=i, pair=[i, i]) for i, n in enumerate((11, 12, 9, 10)) for _ in range(n)]
    write(folder / "steps.json", rows)
    plan = schedule(tmp_path)
    assert [s for s, p, f in plan] == [r["stage"] for r in rows]
    assert plan == schedule(tmp_path)
    write(folder / "steps.json", rows[11:])
    with pytest.raises(ValueError):
        schedule(tmp_path)


def test_palette_intervention_and_goal_orientation():
    env = world(tasks("new")[0])
    for side in (0, 1):
        while env.current_player != side:
            env.step(HOLD)
        original = view(env, "original")
        assert original.tobytes() == image(env).tobytes()
        pattern = view(env, "pattern")
        assert pattern.tobytes() == view(env, "guided").tobytes()
        assert pattern.tobytes() == swap_colors(view(env, "guided", True)).tobytes()
        assert original.tobytes() != pattern.tobytes()
        for owner, pos in enumerate(env.layout.hq):
            h = to_canonical_hex(pos, side)
            pixel = pattern.getpixel((h % 12 * 32 + 4, h // 12 * 32 + 4))
            assert pixel == ((0, 57, 170) if owner == side else (181, 0, 47))
        row = dict(
            actions=legal(env),
            logits=list(range(len(legal(env)))),
            pick=HOLD,
            inputs=signature(env, pattern),
        )
        choice(env, row, "guided")
        with pytest.raises(ValueError):
            choice(env, row, "original")
        with pytest.raises(ValueError):
            choice(env, dict(row, pick=row["actions"][0]), "guided")


def test_course_and_archive_share_all_positions():
    import base64
    import io
    import json
    from pathlib import Path
    from zipfile import ZipFile

    from PIL import Image

    from research.direct.policy import cells
    from research.transfer.salamanca import K

    root = Path("transfer25")
    lesson = Path("docs/data/transfer.js").read_text()
    data = json.loads(lesson.removeprefix("const transfer = ").removesuffix(";\n"))
    assert len(data["records"]) == 320
    with ZipFile("research/data/transfer.zip") as archive:

        def get(name):
            return json.loads(archive.read(str(root / name)))

        assert get("summary.json") == data["summary"]
        win = get("exhibition/001.json")
        assert win["score"] == 1 and len(data["win"]) == 141
        for frame, prediction in zip(data["win"], win["choices"], strict=True):
            assert prediction["actions"][frame["index"]] == prediction["pick"]
            assert len(frame["cells"]) == len(frame["probs"]) == len(prediction["actions"])
            assert np.isclose(sum(frame["probs"]), 1)
        keys = get("alternatives/summary.json")["keys"]
        assert len(archive.namelist()) == len(set(archive.namelist())) == 2895 + 54 + 1 + len(keys)
        for rec, (split, k, task, side, arms) in zip(data["records"], cases(), strict=True):
            assert rec["seed"] == task["seed"] and rec["side"] == side
            assert rec["site"] == task["site"] and rec["campaign"] == task["campaign"]
            assert ("pair" in rec) == (split == "new" and k in keys)
            assert ("rollouts" in rec) == (split == "new" and k == K)
            for name in ("champion", *arms):
                runs = get(f"{split}/{name}/{k:03}.json")
                assert rec["outcomes"][name] == [r["score"] for r in runs["games"]]
                if name == "champion":
                    continue
                ans = get(f"{split}/answers/{name}/{k:03}.json")
                if not ans["rows"]:
                    assert "players" not in rec
                    continue
                raw = [ans["rows"][0]]
                if split == "new":
                    raw.append(ans["swapped"])
                for row, trial in zip(raw, rec["players"][name], strict=True):
                    assert len(rec["cells"]) == len(trial["probs"]) == len(row["actions"])
                    assert row["actions"][trial["index"]] == row["pick"]
                    assert np.isclose(sum(trial["probs"]), 1)
            if k == K and split == "new":
                from research.direct.games import replay

                env = replay(task, get(f"new/starts/{K:03}.json")["prefix"], side)
                assert rec["cells"] == cells(env)
                board = Image.open(io.BytesIO(base64.b64decode(rec["images"]["pattern"]))).convert("RGB")
                assert board.tobytes() == view(env, "guided").tobytes()
                assert len(rec["rollouts"]) == 54
                assert rec["rollouts"] == [
                    np.mean([g["score"] for g in get(f"salamanca/{i:03}.json")["games"]])
                    for i in range(54)
                ]
