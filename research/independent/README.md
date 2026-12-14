# Can Qwen learn to play from the game itself?

The primary experiment starts with the unmodified Qwen3.5-4B-MLX-4bit base weights. It gets a board, rules, its side's observations and the ability to issue legal orders. It plays both seats in self-play. The two seats have separate views and sampling streams. The only return is the engine's final +1, 0 or −1. The previous search is an external benchmark. No searched schedules, demonstrations, opponent scripts, old adapters, trained projectors or shaped rewards enter this pipeline.

## Waterloo pilot

The [research handoff](../../HANDOFF.md) covers the completed run, local checkpoint and proposed evaluation. All eight games are training data.

Both seats use the same policy throughout a game. The policy starts with initialization seed 511. A game seed determines simulator randomness and separate sampling streams for each turn and seat. The score column is descriptive. The update uses only the return.

| Game | Turns | French / Coalition orders | Score | Returns | Training |
| --- | ---: | ---: | ---: | ---: | --- |
| [51001](pilot/51001/episode.json) | 108 | 106 / 115 | 3–3 | 0, 0 | [Weights unchanged](pilot/51001/update.json) |
| [51002](pilot/51002/episode.json) | 108 | 94 / 122 | 0–8 | −1, +1 | [One update](pilot/51002/update.json) |
| [51003](pilot/51003/episode.json) | 108 | 107 / 141 | 0–5 | −1, +1 | [One update](pilot/51003/update.json) |
| [51004](pilot/51004/episode.json) | 108 | 234 / 204 | 0–4 | −1, +1 | [One update](pilot/51004/update.json) |
| [51005](pilot/51005/episode.json) | 108 | 139 / 173 | 3–6 | −1, +1 | [One update](pilot/51005/update.json) |
| [51006](pilot/51006/episode.json) | 108 | 110 / 148 | 0–6 | −1, +1 | [One update](pilot/51006/update.json) |
| [51007](pilot/51007/episode.json) | 108 | 116 / 83 | 0–4 | −1, +1 | [One update](pilot/51007/update.json) |
| [51008](pilot/51008/episode.json) | 108 | 93 / 95 | 0–8 | −1, +1 | [One update](pilot/51008/update.json) |

The first two games were played **before the first weight update**. The second game's eight sampled plans came from turns 2, 35, 46 and 101. Four plans stopped immediately. The probability ratios used in that update ranged from 0.984 to 1.036. The update changed all three trainable parameter groups.

After the update all four sampled French plans became less likely. Two of the four Coalition plans became more likely. Both Coalition decisions to stop immediately became less likely even though that side won. For instance, on turn 2 the probability of stopping fell from 48.5% to 45.2% for the Coalition and from 48.3% to 42.6% for France. The two seats share weights, so one gradient step can change both policies in the same direction. The agent might simply issue more orders. Measuring that tendency alongside out-of-sample results will help distinguish it from strategic improvement.

The trainable parts are the visual projector (27,271,680 parameters), rank-4 LoRA in the last two language layers (497,920) and fresh action heads (8,253,728). The remaining base weights stay frozen. Qwen supplies a joint image and text representation. At initialization, its random heads have never learned which output index corresponds to which board location or piece. This is a demanding starting point even for a pretrained model.

## What the agent sees and chooses

- [Observation](observation.py) renders the 64×64 odd-row map into a 384-pixel image from terrain and the acting side's observation. It marks sight, contacts, supplied and unsupplied friendly pieces, and goals. Text describes the rules, clock, public goals and friendly groups. Current orders, pending orders and stale contacts give a limited history. There is no separate recurrent memory. The text deliberately drops the engine's suggested group targets, historical identities, seed and private state.
- [Order sampler](orders.py) first samples end planning, group or piece. It then selects an available actor, an order mode, a reachable target when required and immediate or scheduled execution. It can submit zero to five orders each turn. All seven modes are available. It excludes writes that would erase an earlier order in the same plan. The one-turn distribution factors these choices. This is an architectural assumption. It assigns no preferred objective, timing, role or strategy.
- [Qwen policy](qwen.py) runs the vision and language model once per side per turn. Its final hidden state feeds a fresh random action readout. This is a policy network, without a list of expert actions or a generated chain of thought. Actor-specific heads share the same visual context. Choices within one turn share logits, with masks updated after each choice. The heads have limited spatial structure and must learn the meaning of their output slots.
- [Rollout](rollout.py) reads both views before submitting either plan to the existing simulator. It saves only sampled orders, log probabilities, factor counts, metadata and final results. The model receives no episode file. [Verification](verify.py) replays both seats and reconstructs the masked choices from scratch. An interrupted rollout can resume with the same arguments and unchanged code.
- [Update](train.py) samples four turns uniformly without replacement, taking both seats at each. It reconstructs the boards and checks the inference probability of each selected plan against its rollout probability before updating. The opponent's sampled moves are treated as fixed for each seat's gradient. There is no intermediate credit, demonstration target or value model. A draw gives no update. Gradient accumulation uses FP32 and global norm clipping at one. Each invocation starts a fresh Adam optimizer. A follow-up episode can start from the saved trainable weights.

### How the policy gradient handles numerical differences

MLX uses a fast inference kernel for Qwen's gated recurrence that cannot backpropagate. Its differentiable implementation gives slightly different probabilities even with the same weights. The pilot logs both. For a sampled plan at a given observation, let `b` be the original inference probability, `p` the training probability and `R` the seat's final return. We minimize the mean of `−R × exp(log p − log b)`, keeping `b` fixed. The gradient is the REINFORCE gradient weighted by `p/b`. Each plan includes every sampled choice, including stopping early.

This corrects for the action distribution at that observation. It does not correct for differences in which observations the two implementations might visit over a whole game. A single return is noisy and gives the same credit to good and bad choices in a winning game. Inspect the ratios and the variance across games before drawing conclusions. Repeated games and evaluation on unseen seeds are essential.

## Running locally

Use a source checkout with Node and the project's vision dependencies. The MLX runner needs Apple Silicon and a cached copy of the pinned [base model](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit/tree/32f3e8ecf65426fc3306969496342d504bfa13f3). The CPU replay check only needs Python, NumPy and Node.

```sh
python -m research.independent.verify --root research/independent/pilot/51001
python -m pytest -q tests/test_independent.py
export HF_HUB_OFFLINE=1
python -m research.independent.series --root results/selfplay --start 51001 --games 8
python -m research.independent.audit --root results/selfplay/51001
python -m research.independent.audit --root results/selfplay/51002
```

Use an empty folder for a new [series](series.py). Repeat the command with a larger total game count to continue with consecutive seeds. Each game starts from the previous policy, including after a draw. The runner verifies completed episodes and checkpoint hashes when resuming. For individual games use `research.independent.rollout` and `research.independent.train` with the same `--root` and parent `--weights` if any. Pass that same parent to the [audit](audit.py). It samples the selected plans again with the original RNG streams and checks the saved model's probabilities after reloading the local checkpoint. CPU verification alone checks legality and outcomes, without authenticating the model. The JSON records are portable. The trainable tensors stay under the local results folder.

## Evidence needed before claiming learning

This pilot tests mechanics. A policy can win from the easier seat without learning anything. A gradient update can change its actions without improving play. A visual input can be present without the model using it productively.

For the main study, freeze initialization and evaluation seeds before training. Compare pre- and post-training weights from both sides, against a frozen copy of the starting policy and separately held-out opponents. Evaluate the searched policy only as an external reference. Keep those games and histories out of all updates. Report paired outcomes with uncertainty, survival, score distributions and illegal-action rates. Include matched evaluations with the board blanked and shuffled. Test transfer and forgetting across maps only after basic learning is measurable. The search results should have no influence on which game states are sampled, when episodes end or how the learner is rewarded.
