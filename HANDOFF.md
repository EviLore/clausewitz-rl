# Clausewitz II research handoff · 14 December 2026

**Next experiment — can the final Qwen policy beat its own starting policy on unseen Waterloo games?** The eight-game training job finished and exited successfully. No evaluation or further training is queued. Preserve the final checkpoint before changing the learner.

## What we are trying to learn

The goal is to see whether a vision-language model can discover strategies from its own play, use the board image to make better decisions, then learn new maps while retaining old skills. Keep one [campaign engine](docs/grand/engine.js) and one victory rule across Waterloo, Austerlitz and Leipzig. The browser and [Python environment](clausewitz/grand.py) use that same simulator.

Earlier work showed that [better scores on individual decisions can coexist with weaker autonomous play](research/review/README.md). The [94/128 Waterloo result](research/grand/phase5.md) came from searching scripted schedules against a particular opponent. It established that France could win in that setting. Keep scripts, demonstrations, prior adapters and search outcomes out of the learner's inputs, action selection, curriculum and rewards. Champion belongs to the earlier 12×12 arena. A direct comparison requires a compatible player on the same task.

## What just happened

The [pilot report and eight game records](research/independent/README.md) cover seeds 51001–51008. Qwen3.5-4B in 4-bit MLX fits the local 32 GB M1 Max. Peak recorded MLX memory during updates was 16.1 GB. We have no comparison showing which model family works best.

1. Each turn the same frozen policy saw two separate fog-of-war views. It sampled legal orders for both seats before either plan entered the engine. The image and text feed fresh action heads. This is independent play within a human-designed order grammar.
2. Each seat received only its terminal win, draw or loss return. Four turns were sampled uniformly per decisive game, keeping both seats. A single importance-weighted policy gradient step updated the visual projector, rank-4 language LoRA and action heads. Weights carried forward. Adam state reset each game.
3. France drew once and lost seven times. The draw left weights unchanged. Seven updates used **56 of 1,728 seat decisions**, including 21 that issued no new orders. The training-to-inference probability ratios ranged from 0.713 to 1.157. [The estimator](research/independent/train.py) corrects at each sampled observation only.

**No playing-strength result yet.** Both sides changed together. Every positive sample came from the Coalition. The model could learn a seat preference or a change in order frequency. The final weights were produced *after* game eight and have played zero games. One map also gives no evidence about continual learning or forgetting.

## Where to resume

- Training code and engine at [2a4b55a](https://github.com/EviLore/clausewitz-rl/tree/2a4b55a). The [pilot archive](research/independent/pilot) in Git contains orders, outcomes and update reports. The reports link episodes and checkpoints by SHA-256.
- Local run in `results/selfplay/`. The final trainable weights are `results/selfplay/51008/update.safetensors`, SHA-256 `08e6f108cbae98609910df9ba4e023aefc2a99bd4203ade0cdddf077042d256c`. The local tensors and cached base are outside Git. A fresh clone needs those weights for exact evaluation. A rerun can produce different tensors.
- Use [load(511)](research/independent/qwen.py) for the original policy, including its seeded random heads. Restore the final tensors into a second instance for the challenger. The [audit](research/independent/audit.py) shows how to restore. Its `--weights` argument takes the **parent** because it reproduces the moves before checking the updated model.
- Run environment used Python 3.12.11, Node 26.11.0, MLX 0.32.5, mlx-vlm 0.8.4, Transformers 5.27.0, NumPy 2.5.5 and Pillow 13.0.0.

From the repo root, the first command replays all eight archived games on CPU with Node. The second needs the local Mac, cached base and last two checkpoints. It reproduced all eight sampled plans for game eight and verified their probabilities after reloading the final weights.

```sh
.venv/bin/python -m pytest -q tests/test_independent.py
HF_HUB_OFFLINE=1 .venv/bin/python -m research.independent.audit \
  --root results/selfplay/51008 --weights results/selfplay/51007/update.safetensors
```

## Proposed next experiment

1. Implement a frozen two-policy evaluator. Reuse [choose](research/independent/rollout.py) with a separate model per seat. The existing [series runner](research/independent/series.py) trains one shared policy. Keep evaluation records in a separate directory. Check identical weights reproduce the same trajectories and evaluation leaves both sets of weights unchanged.
2. Fix a fresh seed list and game budget before seeing results. For each seed, run final versus initial twice, swapping seats. Keep simulator and seat sampling streams paired. Score a win as 1, a draw as ½ and a loss as 0. Average the two challenger scores per seed and compare the mean with ½. Report uncertainty by resampling whole seed pairs. If the Coalition always wins, each policy scores exactly ½.
3. Report results by seat, score margins, collapse frequency, and how often each player stops immediately. Record failures. Keep these evaluation seeds out of training. If the result is inconclusive, report that and separate any new tuning from a fresh confirmation set.
4. Test visual dependence with matched intact, blank and shuffled boards while keeping text and legal masks fixed. Once improvement is measurable, train sequentially across maps and retest every earlier map after each stage. Compare replay with sequential learning under equal budgets. Add a worked example to the [interactive course](docs/learn.html) as findings emerge.
