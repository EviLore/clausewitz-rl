# Does adapting Qwen itself improve game reward?

Recorded after a one-board gradient smoke test and starting reference collection, before generating any evaluation games. Compare the final checkpoint only. Keep all results even if the player learns to always select one option.

## Training

Reuse the [turn-three training sample](../midgame/results.md). The player uses stochastic Champion with the default center order through turn two. At the first friendly decision on turn three it can continue that policy or switch to unguided greedy Champion until the end. The opponent uses the frozen stochastic Champion checkpoint. Score a win as 1, a draw as ½ and a loss as 0. Use the average terminal return from the four paired training continuations for each action. No test or audit draws enter training.

Start at the crossing-trained projector with Qwen3.5-4B MLX 4-bit and zero-output rank-4 LoRA adapters on its last two language layers. Update all six projector tensors and both LoRA factors in each adapted module. Freeze the rest. Use the public board, campaign and seat in a fixed prompt. Subtract the A-minus-B logit gap with the choices reversed from the normal gap and divide by two. This margin favors keeping center when positive. Use a sigmoid of the margin divided by 3 to form the binary training policy. Maximize exact expected return minus 0.08 times KL to the starting binary policy with the same temperature. Use Adam at 0.000003 with global gradient norm clipping at 1. Carry weights and optimizer state through four campaigns.

Use 16 steps per campaign, two positions per step. Draw from positions with unequal empirical rewards, without replacement per campaign. Use 32 new positions for the first campaign. In each subsequent campaign use 24 new positions and eight past positions from a 48-map [agreement-weighted memory](../priority/protocol.md). Only previously trained positions may enter replay. Draw and memory seed 20261213, LoRA initialization seed 42. Use no separate prediction head. Check gradient norms, changes in each parameter group, and round-trip all four checkpoints.

## Test

Play on 800 independent maps starting at 110,000,000, 20 within each campaign and site, both seats, two paired continuations per eligible position as in the mid-game study. Count early endings for every player. The trained model chooses on the actual public turn-three board. Use the deterministic larger counterbalanced logit, keeping center on exact ties. No exposure to returns, seed, site name or hidden game state.

Primary endpoint is the final player's score against 50%. To attribute stronger play to training, compare with the starting Qwen policy, both constant actions and the prior cached-feature agreement learner (forward order, seed 41). To test the contribution of the particular image, exchange choices among eligible boards in the same campaign, site and seat, averaging over all other boards. Require positive lower bounds of two-sided 95% intervals for gains. Report changes from acquisition to the end on the first three campaigns separately. These are retention diagnostics for one training run, without a causal comparison to disabling replay.

Use the final model on all eligible boards. For other checkpoints, the common score on positions with equal average rewards can be recorded without inference. Such scores always count and no action can change them. Never infer a decision or behavioral change from a skipped comparison. Report the number evaluated. Resample whole maps within campaign and site 20,000 times with seed 2026, keeping both seats, draws and all policies together and recomputing image exchanges inside each draw. Intervals condition on the trained models. Do not select checkpoints or prompts on these games.
