# Can Qwen learn when to switch?

Fixed before collecting the new games. This is one paired pilot, with the same turn-three decision, observations, prompted answer order reversal, starting crossing projector, Qwen3.5-4B and stochastic Champion as [the first study](../qwenrl/protocol.md). The prior test panel stays retired.

## Estimating a useful reward

Within each campaign and site, reserve training map indices 0–3 for fitting and 4–5 for calibration from the original midgame training set. Keep both seats together. Use the four original paired trials and four new pairs per eligible position. Calibration always stops at eight. Do not reuse the prior audit. Give every training position four additional, fixed, independent pairs for an audit. Never use audit outcomes for allocation, learning or calibration.

Use d = switch score minus keep score for each pair. At 8 and 16, form a regularized mean m and standard error s by adding one +1 and one −1 to the differences and dividing the resulting population standard deviation by the square root of the augmented count. Extend to twice the current number, up to 32, when at least two pairs differ, |m|/s < 2 and |m| + s ≥ 0.08. This spends effort where outcomes can change and uncertainty still matters. Use w = |m|/(|m|+s) as a reliability weight. This is a heuristic, not a sequential confidence interval.

Compare the 4, 8 and adaptive strategies on identical training positions using fresh audit pairs. Measure signed advantage estimation error, and realized gain over always keeping when the estimated gap is positive. Replay each strategy on the same audit games. Report game costs. Do not pick an allocation scheme from the audit.

## Adapting the model

From the same starting model, compare frozen calibration, reward-weighted preference learning, and advantage-based RL. Train both arms with identical boards and optimizer settings, carrying Adam and weights across four campaigns. Use 8 updates of two positions per campaign. Sample 16 new positions in the first stage and 12 new plus four previously trained positions thereafter. Choose nonzero advantages without replacement within each stage, prioritizing reliability times absolute advantage and balancing signs where available. Replay from up to 48 earlier positions. Seed 20261214. Use a shared per-stage plan. Both methods train the projector and rank-4 LoRA on the final two language layers, with FP32 Adam states and master weights and the original forward precision. Clip global gradient norm to 1. Use learning rate 0.000003. Compare the first real update with direct low-precision storage on the identical gradient.

Let z be the average switch-minus-keep logit over both answer orders, adjusted by adding 3.3125 (the negative median switch logit on the previous study's score-relevant starting predictions). Freeze that offset before this run. Set p = sigmoid(z), p0 the same policy at initialization. Maximize weighted preferred-action log probability or weighted expected improvement over keeping, respectively, each less 0.04 KL(p || p0). For preference use weight w times |m|. For advantage use w times m times p. Save every stage. Final models only for evaluation.

Fit a separate deterministic cutoff for each of the three models using only calibration games. Compare the unadjusted choice, always keep, and switching above the 87.5th, 75th, 50th, 25th and 0th percentiles of calibration switch logits, with an explicit always-switch option. Use strict greater-than, maximize score, break ties toward fewer switches then earlier entries. Also report fixed zero and median-cutoff behavior to distinguish a shift in bias from an improvement in ranking.

## Held-out games

Use 800 new maps starting at 130000000, 20 per campaign and site, both seats. Play two paired trials, scoring a win 1, draw 0.5, loss 0. Count each early ending once. Primary player is calibrated advantage RL. Require its 95% lower bound to exceed 50% against Champion, and paired gains to clear zero against both constant strategies and calibrated frozen Qwen before claiming learned superiority. Preference learning is a secondary comparison. Evaluate all score-relevant positions and every eligible board from the first four maps per cell. Identical average returns count under every method with no action imputed. Estimate switch frequency on this prespecified subset independent of returns, and report exact counts on unequal-return positions separately.

Resample maps within each campaign and site with both seats and all players together, 20,000 paired bootstrap draws, seed 2026. Check preference ranking on pairs of opposite empirical winners matched on campaign, site and seat. Report the change from frozen and absolute ranking accuracy. Intervals condition on a single training run. No threshold or checkpoint selection on the test panel.
