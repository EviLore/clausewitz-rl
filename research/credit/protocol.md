# Which moves can Qwen follow up?

Lock these comparisons before scoring. The [previous study](../value/results.md) found a gain on isolated decisions and a large decline in autonomous games. All new openings and continuation seeds here are independent of that panel. Keep every early ending. Use deterministic Qwen picks, a sampling Champion rival and paired 95% bootstrap intervals over whole maps within campaigns (20,000 draws, seed 2026). Report descriptive uncertainty from one training run per method.

## Diagnosis on common positions

Take the first friendly decision on turn three after a sampled Champion opening. Cross four original campaigns with four original layouts, both seats (32 starts, seeds 300000000 onward). Restore Guided, the six Combined checkpoints, and the final Combined checkpoint with either no value contribution or a recalibrated contribution. Each controls ten friendly decisions, followed by four fresh Champion endings. The rival’s seed and environment are paired. Each intervention starts from the same position. One draw of the intervening rival moves limits generalization.

* **Continuation mismatch.** Cross the first picks of Guided and Combined with two follow-up players, Combined and Champion. Hold each first move fixed and vary only who plays the next nine friendly decisions. The primary interaction is the change in the advantage of the Combined pick over the Guided pick when Combined replaces Champion for follow-up. Negative favors the mismatch hypothesis. Include ties. Also report the average effect of switching follow-up players across both opening choices. Poor subsequent play alone cannot establish a reversal of first-move preferences.
* **Calibration.** Fit one logistic recalibration of Combined values on the previous study's 47 decision probes. Score it out of sample using four new paired Champion continuations for every legal action. Compare mean squared errors against individual game scores. Separately compare the raw, recalibrated and disabled value term over ten moves at identical weights. This cannot reverse effects of shared gradients during training.
* **Interference.** For each of the first four campaigns, compare ten-move performance immediately after that stage with the final checkpoint and with Guided. Measure both last-minus-immediate and last-minus-parent. Also track the trajectory over all stages. This can identify loss on previously learned tasks, but cannot attribute a loss uniquely to later data rather than other training changes.

## Prospective training test

Return to Guided. Use 24 other starts (310000000 onward), in three waves of eight across the original campaigns, and four legal candidates per eligible board. Compare identical updates with one difference in return targets. After forcing a move, have either Champion or the current Qwen policy take the next 1, 3, then 10 friendly decisions across the three waves. Champion finishes the game from four paired streams. Train the move score, projector and language LoRA with the value contribution disabled. Hold the anchor and replay schedule fixed. The two methods use the same candidate actions and training positions.

Primary gameplay endpoint is the extended Qwen continuation model minus the matched Champion continuation model from the opening, both seats on eight new maps across four campaigns (16 starts at 320000000). Include unchanged Guided and matched stochastic Champion. Report the locked final models regardless of probe performance. This is a small pilot. Require lower bounds above both 50% and the matched Champion control to claim superiority.

## Implementation details fixed before comparing outcomes

The two transfer layouts are Ligny and Corunna. Crossing each with all four campaign rules gives eight map and campaign pairs. These layouts appeared in the earlier transfer benchmark. Only the seeds are entirely new.

Rank the four candidates by inclusion priority. Take Guided’s best, the teacher’s best, then Guided’s best occupied and best empty destination. Remove duplicates and fill with a seeded permutation. Each wave freezes its starting player while collecting targets. Store the original labels for replay. For each wave replay four uniformly sampled earlier boards (current boards for the first wave), filling short waves with repeats of fresh boards. Shuffle and train six batches of two per wave. Use identical schedules in both arms.

Center the four returns within a board, clip negative advantages to zero and divide by the larger of one and their sum. Weight the candidate log probabilities by those advantages. Add 0.30 times KL from Guided to the learner and 0.10 times Champion cross-entropy on the full legal set. Use Adam with unit gradient clipping per group, learning rates 4e-7 for the visual merger and language adapters and 5e-5 for the move head. Keep the value row zero throughout. Check all three trainable groups for actual changes at each checkpoint.

## Exploratory follow-up after the primary crossover

The initial interaction was −13.67 points, while the separate immediate-handoff comparison showed only a small advantage for Combined’s pick. To check dependence on the intervening random stream, repeat the full crossover on three fresh sets of draws. Keep the same 32 positions, two first choices and weights. Reset environment randomness immediately before the first move. Use disjoint seeds starting at 330000000 for the environment, rival and subsequent endings. Give each unfinished branch four endings. Report each repeat, their average and the average across all four draws, keeping all draws for a position together during resampling. These are repeated simulations on the original boards. They cannot establish generalization to new boards.
