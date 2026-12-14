"""Count where Qwen received direct move supervision and where it had to play.

Run python -m research.review.coverage from the repository root for the
archive-only analysis. Add --teacher to score the latest learner's saved
boards with the local frozen Champion checkpoint.
"""

import argparse
import json
from collections import Counter
from zipfile import ZipFile

from clausewitz.game import HOLD
from research.direct.games import legal, replay, world
from research.value.play import arena


def read(z, name):
    return json.loads(z.read(name + ".json"))


def training_rows(study, player):
    with ZipFile(f"research/data/{study}.zip") as z:
        guided = study == "transfer"
        root = "transfer25" if guided else study
        steps = read(z, f"{root}/{player}/steps")
        indices = [
            i
            for step in steps
            for i in ([x["k"] for x in step["examples"]] if guided else step["pair"])
        ]
        if guided:
            # Transfer reused the positions from the direct-action archive.
            with ZipFile("research/data/direct.zip") as direct:
                for k in sorted(set(indices)):
                    row = read(direct, f"direct/train/{k:03}")
                    env = replay(row["task"], row["prefix"], row["side"], k % 3)
                    assert legal(env) == row["actions"]
                    yield env, 1 + k % 3
            return
        for k in sorted(set(indices)):
            row = read(z, f"{root}/train/{k:03}")["start"]
            env = replay(row["task"], row["moves"], row["side"])
            pos = 1
            if study == "value":
                example = read(z, f"value/{player}/examples/{k:03}")
                for move in example["rows"]:
                    assert legal(env) == move["actions"]
                    env.step(move["pick"])
                    pos += 1
                actions = example["decision"]["actions"]
            else:
                actions = read(z, f"credit/reference/{k:03}")["base"]["actions"]
            assert not env.done and env.current_player == row["side"] and legal(env) == actions
            yield env, pos


def games(study, player):
    with ZipFile(f"research/data/{study}.zip") as z:
        keys = sorted(n for n in z.namelist() if n.startswith(f"{study}/matches/{player}/"))
        assert len(keys) == (32 if study == "value" else 16)
        for key in keys:
            row = json.loads(z.read(key))
            env = (arena if study == "value" else world)(row["task"])
            side, counts, i = row["side"], Counter(), 0
            for move in row["moves"]:
                if env.current_player == side:
                    counts[env.turn] += 1
                    if player != "champion":
                        obs = row["choices"][i]
                        assert move == obs["pick"] and legal(env) == obs["actions"]
                    yield env, counts[env.turn], move
                    i += 1
                env.step(move)
            assert env.done and (1 + env.outcome(side)) / 2 == row["score"]
            assert player == "champion" or i == len(row["choices"])


def measure(rows, teacher=None):
    totals, types, slots = Counter(), Counter(), Counter()
    for env, pos, *actions in rows:
        totals["decisions"] += 1
        totals["before_turn_3" if env.turn < 3 else "turn_3" if env.turn == 3 else "after_turn_3"] += 1
        totals["turn_3_first"] += env.turn == 3 and pos == 1
        totals["turn_3_first_three"] += env.turn == 3 and pos <= 3
        types[env.active_unit().utype.name] += 1
        slots[pos] += 1
        if actions:
            move = actions[0]
            move_mask, occupied = env.legal_masks()
            totals["hold"] += move == HOLD
            totals["rival_available"] += int(occupied.any())
            totals["rival_chosen"] += int(move != HOLD and occupied[move])
            goal = env.layout.hq[1 - env.current_player]
            totals["goal_available"] += int(move_mask[goal])
            totals["goal_chosen"] += int(move == goal and move_mask[goal])
            if teacher:
                # Same positions, no sampling or additional moves.
                probs = teacher(env)
                best = legal(env)[probs.index(max(probs))]
                totals["same_pick"] += best == move
                totals["teacher_hold"] += best == HOLD
                totals["teacher_rival"] += int(best != HOLD and occupied[best])
                totals["teacher_goal"] += int(best == goal and move_mask[goal])
                totals["both_goal"] += int(best == move == goal and move_mask[goal])
    return dict(totals, piece_types=dict(types), slots=dict(sorted(slots.items())))


def report(teacher=None):
    train = {
        player: measure(training_rows(study, player))
        for study, player in (("transfer", "guided"), ("value", "combined"),
                              ("credit", "champion_target"), ("credit", "qwen_target"))
    }
    matches = {
        study: {
            name: measure(games(study, name), teacher if name == "qwen_target" else None)
            for name in players
        }
        for study, players in (
            ("value", ("champion", "guided", "combined")),
            ("credit", ("champion", "guided", "champion_target", "qwen_target")),
        )
    }
    return dict(training=train, matches=matches)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--teacher", action="store_true")
    scorer = None
    if cli.parse_args().teacher:
        from research.direct.games import initialize
        from research.transfer.learn import teacher

        initialize()
        scorer = teacher
    print(json.dumps(report(scorer), indent=2))
