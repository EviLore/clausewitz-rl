"""Paired complete games against the actual incumbent with CPU-verifiable order logs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.game import WargameEnv
from clausewitz.llm.choice_probe import ChoiceModel, decision
from clausewitz.llm.commander import HierarchicalStaffAgent, MLXStaffBackend, RuleBasedStaffBackend
from clausewitz.llm.evaluation import checkpoint_info, runtime_versions
from clausewitz.llm.grounding import CHECKPOINT, ROOT, Trial, order
from clausewitz.llm.prompting import OperationalOrder, parse_operational_order
from clausewitz.llm.route_learning import attach, restore
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from clausewitz.llm.routes import example
from clausewitz.llm.vision import MLXVLMStaffBackend, VisionStaffAgent

OUT = Path("results/roadmap")
CACHE = Path.home()/".cache/huggingface/hub"
VLM = CACHE/"models--mlx-community--Qwen3.5-4B-MLX-4bit/snapshots/32f3e8ecf65426fc3306969496342d504bfa13f3"
LLM = CACHE/"models--mlx-community--Qwen3-4B-4bit/snapshots/4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25"
INCUMBENT = Path("results/llm_4b/adapters/Qwen3-4B-4bit_base_kl_grpo_seed42")
WINNER = ROOT/"study/sequential/stage4.safetensors"
RIVERS = ("berezina", "aspern_essling")
OPPONENTS = ("incumbent", "frozen_route", "champion", "fixed", "frozen_map")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scenarios():
    for i, theater in enumerate(THEATER_ORDER):
        for j in range(4):
            for side in (0, 1):
                yield Trial(theater, side, "river", j % 2, 91000+4*i+j)


def natural(t):
    return WargameEnv(t.theater, seed=t.seed, board_shape=RIVERS[t.seed % 4 // 2])


def key(t):
    return f"{t.seed}_{t.side}"


def predict(policy, t, env, style):
    margins, hashes = [], []
    for rev in (False, True):
        batch, sha = example(policy, t, env, 0, style, rev)
        margins.append(float(policy.margin(policy.model, batch).item()))
        hashes.append(sha)
    return dict(margins=margins, inputs=hashes, sector=t.sectors[decision(margins)])


def openings(folder):
    import mlx.core as mx
    lock = read(ROOT/"confirmation/selection.json")
    if lock["selected"] != "sequential" or digest(WINNER) != lock["adapter_sha256"]:
        raise ValueError("Wrong selected checkpoint")
    policy = ChoiceModel(str(VLM))
    out = {}
    for name in ("frozen", "trained"):
        if name == "trained":
            attach(policy.model, "language", 42)
            restore(policy.model, mx.load(str(WINNER)))
            policy.model.eval()
        for t in scenarios():
            env = natural(t)
            row = out.setdefault(key(t), {})
            for style in (("marked",) if name == "frozen" else ("marked", "gray", "tint")):
                row[name+"_"+style] = predict(policy, t, env, style)
    write(folder/"openings.json", out)


def fixed_order(sector):
    return parse_operational_order(order(sector))


def factory(opponent):
    if opponent == "incumbent":
        backend = MLXStaffBackend(model_id=str(LLM), adapter_path=INCUMBENT)
        return HierarchicalStaffAgent(backend, CHECKPOINT, temperature=0, max_tokens=192)
    if opponent == "frozen_map":
        return VisionStaffAgent(MLXVLMStaffBackend(str(VLM)), CHECKPOINT, temperature=0, max_tokens=192)
    return HierarchicalStaffAgent(RuleBasedStaffBackend(), CHECKPOINT)


def play(t, opponent, sector, frozen_sector, player, rival, replay=None):
    env = natural(t)
    player = player.for_episode(t.seed*10+1)
    rival = rival.for_episode(t.seed*10+2)
    if opponent == "champion":
        rival.bias_strength = 0.
    own_order = fixed_order(sector)
    opp_order = fixed_order(frozen_sector if opponent == "frozen_route" else "CENTER")
    trace = []
    last = None
    while not env.done:
        if env.current_player == t.side:
            env.step(player.act_with_order(env, own_order))
        else:
            if opponent in ("incumbent", "frozen_map") and last != env.turn:
                last = env.turn
                if replay is None:
                    opp_order = rival.issue_turn_order(env, env.current_player)
                else:
                    event = replay[len(trace)]
                    opp_order = OperationalOrder(*event[1:4], valid_format=event[4])
                trace.append([env.turn,opp_order.posture,opp_order.sector,opp_order.priority,
                              opp_order.valid_format])
            env.step(rival.act_with_order(env, opp_order))
    return dict(seed=t.seed, side=t.side, theater=t.theater, site=env.layout.board_shape,
                sector=sector, opponent=opponent, orders=trace, decisions=env.n_decisions,
                score=(env.outcome(t.side)+1)/2)


def run(folder, opponent, verify=False):
    path = folder/f"{opponent}.json"
    saved = read(path) if path.exists() else {}
    data = read(folder/"openings.json")
    player = factory("fixed")
    rival = player if verify else factory(opponent)
    for t in scenarios():
        k = key(t)
        row = data[k]
        if not verify and k in saved:
            continue
        games = {}
        for style in ("marked", "gray"):
            pred = row[f"trained_{style}"]
            sector = t.sectors[decision(pred["margins"])]
            if pred["sector"] != sector:
                raise ValueError("Inconsistent sector")
            if not verify and style == "gray" and sector == games["marked"]["sector"]:
                games[style] = games["marked"]
            else:
                orders = saved[k][style]["orders"] if verify else None
                games[style] = play(t, opponent, sector, row["frozen_marked"]["sector"],
                                    player, rival, orders)
        if verify:
            if games != saved[k]:
                raise ValueError(f"Replay failed for {opponent} {k}")
        else:
            saved[k] = games
            write(path, saved)
            print(opponent, k, *(g["score"] for g in games.values()), flush=True)


def interval(values):
    """Stratified by four campaigns. Both color assignments stay together."""
    x = np.array(values).reshape(4,4,2).mean(axis=2)
    idx = np.random.default_rng(2026).integers(4, size=(20000,4,4))
    means = x[np.arange(4)[:,None],idx].mean(axis=(1,2))
    return [float(x.mean()), *np.percentile(means, [2.5,97.5]).tolist()]


def metrics(folder):
    results = {}
    for name in OPPONENTS:
        games = read(folder/f"{name}.json")
        a,b = [np.array([games[key(t)][s]["score"] for t in scenarios()]) for s in ("marked","gray")]
        orders = [o for case in games.values() for o in case["marked"]["orders"]]
        results[name] = dict(score=interval(a), versus_even=interval(a-.5), gray=interval(b),
                             image_gain=interval(a-b), valid=sum(o[-1] for o in orders),
                             orders=len(orders), wdl=[int((a==v).sum()) for v in (1,.5,0)])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT/"matches")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--only", choices=OPPONENTS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    folder = args.folder
    if args.verify:
        if read(folder/"config.json")["sha256"] != checkpoint_info(CHECKPOINT)["sha256"]:
            raise ValueError("Wrong executor")
    else:
        folder.mkdir(exist_ok=True, parents=True)
        config = dict(**checkpoint_info(CHECKPOINT), vlm=VLM.name, llm=LLM.name,
                      adapter=digest(WINNER), incumbent=digest(INCUMBENT/"adapters.safetensors"),
                      adapter_config=digest(INCUMBENT/"adapter_config.json"), versions=runtime_versions())
        if (folder/"config.json").exists() and read(folder/"config.json") != config:
            raise ValueError("Run configuration changed")
        write(folder/"config.json", config)
        if not (folder/"openings.json").exists():
            openings(folder)
    for opponent in ([args.only] if args.only else OPPONENTS):
        run(folder, opponent, args.verify)
    if not args.only:
        result = metrics(folder)
        if args.verify and read(folder/"summary.json") != result:
            raise ValueError("Summary did not match")
        if not args.verify:
            write(folder/"summary.json", result)
        print(json.dumps(result))


if __name__ == "__main__":
    main()
