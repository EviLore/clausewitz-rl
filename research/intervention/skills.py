"""Test interference in the actual Qwen visual projector using same-board ring swaps."""

import argparse
import hashlib
import tempfile
import time
from pathlib import Path

import numpy as np

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.llm.choice_probe import ChoiceModel, decision
from clausewitz.llm.evaluation import runtime_versions
from clausewitz.llm.route_learning import restore, save, update
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from clausewitz.llm.routes import route_image, route_prompt
from research.decisions.games import cases as previous
from research.decisions.perception import PROJECTOR, WEIGHTS
from research.intervention.games import OUT
from research.intervention.vision import boards, render
from research.roadmap.learn import attach_merger
from research.roadmap.matches import VLM, digest
from research.roadmap.panel import training

ARMS = ("sequential", "replay", "exposure")


def ring_pair(env):
    friends = env.alive_units(env.current_player)
    halves = [[u for u in friends if u.pos % 12 // 6 == i] for i in (0, 1)]
    if not all(halves):
        return None
    chosen = [min(group, key=lambda u: u.uid) for group in halves]
    images = [render(env, u.uid) for u in chosen]
    diff = np.any(np.array(images[0]) != np.array(images[1]), axis=-1)
    changed = set(np.flatnonzero(diff.reshape(12, 24, 12, 24).any(axis=(1, 3))))
    if changed != {u.pos for u in chosen}:
        raise ValueError("Uncontrolled marker change")
    return images


def ring_prompt(reverse):
    a, b = ("right", "left") if reverse else ("left", "right")
    return (f"Which half of the board contains the yellow ring around a blue disc?\n"
            f"A. {a} half\nB. {b} half\nReply A or B.")


def ring_cases(root, split, rng):
    by_campaign = {c: [] for c in THEATER_ORDER}
    count = 4 if split == "train" else 8
    for case, env, _ in boards(root, split):
        images = ring_pair(env)
        if images:
            by_campaign[case.campaign].append((case.seed, images))
    selected = []
    for rows in by_campaign.values():
        if len(rows) < count:
            raise ValueError("Not enough eligible boards")
        selected.extend(rows[i] for i in rng.permutation(len(rows))[:count])
    return selected


def dataset(root):
    rng = np.random.default_rng(410)
    new = ring_cases(root, "train", rng)
    held = ring_cases(root, "test", rng)
    prior = [training()[9*i] for i in range(4)]
    old = previous("controlled") + previous("ordinary")
    items = {}
    for seed, images in new + held:
        items[seed] = [(im, [ring_prompt(rev) for rev in (False, True)]) for im in images]
    for t in prior + old:
        items[t.seed] = [(route_image(world, t.side, "marked"),
                          [route_prompt(t, rev, "marked", i) for rev in (False, True)])
                         for i, world in enumerate(t.worlds())]
    keys = dict(new=[seed for seed, _ in new], old=[t.seed for t in prior],
                ring=[seed for seed, _ in held], route=[t.seed for t in old])
    if sum(map(len, keys.values())) != len(items):
        raise ValueError("Overlapping cases")
    return keys, items


def schedule(arm, keys):
    for i in range(4):
        current = keys["new"][4*i:4*i+4]
        if arm == "replay":
            current[-1] = keys["old"][i]
        elif arm == "exposure":
            current.pop()
        yield current


def signature(item):
    im, prompts = item
    return [hashlib.sha256(p.encode() + im.tobytes()).hexdigest() for p in prompts]


def inputs(policy, item):
    im, prompts = item
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "map.png"
        im.save(path)
        return [policy.inputs(text, path) for text in prompts]


def evaluate(policy, ids, data):
    policy.model.eval()
    rows = []
    for seed in ids:
        for i, item in enumerate(data[seed]):
            logits = [float(policy.margin(policy.model, b).item()) for b in inputs(policy, item)]
            if not np.isfinite(logits).all():
                raise ValueError("Nonfinite margin")
            rows.append(dict(seed=seed, member=i, inputs=signature(item),
                             margins=logits, choice=decision(logits)))
    return rows


def evaluate_tasks(policy, keys, data, short):
    return {name: evaluate(policy, keys[name][::4] if short else keys[name], data)
            for name in ("ring", "route")}


def run_arm(policy, initial, folder, arm, keys, data, refs):
    import mlx.core as mx
    import mlx.optimizers as optim

    folder.mkdir(exist_ok=False)
    started = time.monotonic()
    restore(policy.model, initial)
    optimizer = optim.Adam(learning_rate=1e-5)
    log = []
    for i, group in enumerate(schedule(arm, keys), 1):
        for seed in group:
            batch = []
            rows = refs[seed]
            for member, item in enumerate(data[seed]):
                row = rows[member]
                if row["inputs"] != signature(item):
                    raise ValueError("Wrong training reference")
                a, b = row["margins"]
                batch.append((inputs(policy, item), (a-b)/2, np.eye(2)[member].tolist()))
            stats = update(policy, optimizer, batch, .10)
            log.append(dict(seed=seed, stage=i, **stats))
            write(folder / "history.json", log)
            print(arm, i, seed, round(stats["expected"], 4), flush=True)
        save(policy.model, folder / f"stage{i}.safetensors")
        scores = evaluate_tasks(policy, keys, data, short=i != 4)
        write(folder / f"stage{i}.json", scores)
    restore(policy.model, initial)
    path = folder / "stage4.safetensors"
    restore(policy.model, mx.load(str(path)))
    for task in scores:
        if evaluate(policy, keys[task][:1], data) != scores[task][:2]:
            raise ValueError("Checkpoint reload failed")
    write(folder / "done.json", dict(reload=True, seconds=time.monotonic()-started,
                                     checkpoint=digest(path), peak=mx.get_peak_memory()))
    print("Complete", arm, flush=True)


def main():
    import mlx.core as mx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    args = parser.parse_args()
    folder = args.root / "skills"
    folder.mkdir(exist_ok=True)
    if digest(WEIGHTS) != PROJECTOR:
        raise ValueError("Wrong opening projector")
    keys, data = dataset(args.root)
    cfg = dict(model=VLM.name, projector=PROJECTOR, versions=runtime_versions(), keys=keys,
               lr=1e-5, beta=.1)
    if (folder / "config.json").exists() and read(folder / "config.json") != cfg:
        raise ValueError("Configuration changed")
    write(folder / "config.json", cfg)
    policy = ChoiceModel(str(VLM))
    attach_merger(policy.model)
    initial = mx.load(str(WEIGHTS))
    restore(policy.model, initial)
    if not (folder / "reference.json").exists():
        reference = evaluate(policy, keys["new"] + keys["old"], data)
        write(folder / "reference.json", reference)
    reference = read(folder / "reference.json")
    refs = {seed: [r for r in reference if r["seed"] == seed] for seed in keys["new"] + keys["old"]}
    if not (folder / "stage0.json").exists():
        write(folder / "stage0.json", evaluate_tasks(policy, keys, data, short=False))
    print("Starting projector verified", flush=True)
    for arm in args.arms:
        if not (folder / arm / "done.json").exists():
            run_arm(policy, initial, folder / arm, arm, keys, data, refs)


if __name__ == "__main__":
    main()
