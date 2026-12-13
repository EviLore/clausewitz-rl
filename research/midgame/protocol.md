# Can replay preserve good mid-game decisions?

Recorded during training collection, before fitting policies or generating test games. The earlier [opening selector](../selector/results.md) struggled to beat a constant center order. Here the selector can reconsider after two turns. The new question is whether replaying outcomes and anchoring old predictions helps the player retain score on earlier campaigns.

## Games

Use fresh seeds starting at 70,000,000 for training and 80,000,000 for testing, with offsets of 100,000 per campaign and 1,000 per site. Use 10 training and 16 test maps per campaign and site, all four campaigns, all ten sites and both seats. Begin with the same stochastic Champion and default center order (strength 1.25) against unguided stochastic Champion as before. At the first friendly decision of turn three either keep center guidance or switch to unguided greedy Champion for the rest of the game. If the game already ended, count that result for all policies and omit the example from training.

For each eligible position draw four independent continuations during training and two in evaluation. Reset simulator and both actor streams at the fork, pairing initial randomness between the options within a draw. Subsequent random calls can diverge. Use win 1, draw ½, loss 0. Learn the average paired difference, greedy minus center. Keep all draws and both seats together in evaluation. Check whether the advantage from the first two training draws predicts the advantage on the other two. Repeat with one draw per half on the test maps. No test outcomes enter the policy.

## Continual update

Use the frozen Qwen features, visual normalization, campaign and seat from the opening study. A 32-unit tanh hidden layer and linear output predict the difference by mean squared error. Switch if predicted advantage exceeds 0.025. Train 128 steps per campaign with Adam at 0.003. Carry weights between campaigns, resetting the optimizer. Average scores of five separate learners (seeds 41–45), with the original and reversed campaign orders reported separately.

The primary learner stores at most 48 paired maps uniformly sampled without replacement from the stream using random priorities. At the end of each campaign cache predictions for new memory entries and keep the original predictions of surviving entries. From campaign two use batches of 32 current and 16 remembered examples. In addition to fitting the observed rewards add 0.02 times mean Bernoulli KL on the replay slots from the stored to current prediction, using sigmoid of predicted advantage divided by 0.1. Evaluate deterministic decisions, not sampled probabilities.

Compare with plain replay, sequential fine-tuning without memory (48 current examples), campaign-and-seat only with the same replay and KL, and a reference retrained from scratch on all data seen so far. Give the joint reference 128 steps per campaign seen. Use 48 current examples per batch at the first campaign. Evaluate all four checkpoints after locking training.

## Decision rules

The primary contrast is forward-order retention for replay + KL minus sequential fine-tuning. Retention is the mean of final score minus acquisition score on the first three campaigns. Report final scores and acquisition alongside it, since a policy that learns little can look stable. Measure how often decisions change on eligible earlier boards. Compare plain replay, joint training and reverse order as diagnostics. Report retention differences with uncertainty.

To claim stronger play require the forward primary's final score to clear 50%, always-center and always-switch. To attribute an improvement to the board require gains over the campaign-and-seat control and over changing the board within campaign, site and seat. For that control, average the primary learner's decisions on all other eligible images in the cell, retaining the original decision if no alternative exists. Early terminals remain unchanged.

Use 20,000 percentile bootstrap draws of complete maps within each of the 40 campaign and site cells, seed 2026. Recompute matched image controls within each draw. Require positive lower bounds of two-sided 95% intervals. These intervals condition on the training sample and five learner seeds. Report all results and keep secondary contrasts descriptive.
