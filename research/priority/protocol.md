# Does value-aware replay preserve game score?

Written after the [mid-game study](../midgame/results.md), before training new policies, drawing audit continuations or collecting new evaluation maps. Freeze the prior training set and policy settings. The old test set will not be used for inference.

## Comparison

Retain 48 paired maps by weighted sampling without replacement. Assign every map an independent uniform number U using the previous seed and keep the smallest keys −log(1−U)/weight among retained and current maps. This can be updated online without revisiting discarded examples. All methods give every map a chance. Give early seats zero priority signal and use the stronger signal of the two seats for each map.

For a seat let A and B be the mean advantages of greedy over center in the first and second pairs of training draws. Compare three rules.

* **Uniform** uses weight 1, matching the earlier anchored replay baseline.
* **Magnitude** uses 1 + 8 × |(A+B)/2|. It can favor lucky wins.
* **Agreement** uses 1 + 8 × √max(0, A×B). It gives extra weight only when independent halves strictly favor the same choice. This is the primary rule.

Control everything else as in the [earlier protocol](../midgame/protocol.md). All methods use the same maps, four training draws per eligible seat and option, Qwen features, initial networks and current batches. They take 128 Adam steps of 48 examples per campaign with 16 uniformly sampled replay slots after campaign one and the same KL penalty. Match priority computation and teacher inference budgets across rules. Report timing separately. The change is which maps enter memory. No extra game calls are made by any learner.

## Evaluation

Evaluate all 24 campaign orders and seeds 41–45 under each method. Only the training targets above influence training. Use new evaluation maps with seeds starting at 100,000,000, 20 per campaign and site, 800 total, both seats, two paired draws per eligible position. Apply the same turn-three decision, early-game accounting, actor streams and score as the mid-game study. Keep all learning settings frozen.

Primary endpoint is agreement minus uniform in mean score retention, averaging over seeds and orders within each map. For each order measure final minus acquisition score on the first three campaigns, equally weighted. Also report acquisition, final performance, absolute score on earlier campaigns at the end, frequency of changed decisions and the magnitude control. Report head-to-head score against stochastic Champion, both fixed choices, and the forward order separately. Do not promote any secondary metric to primary. Resample complete maps within the 40 campaign-by-site cells 20,000 times (seed 2026), retaining both seats, draws, orders, methods and training seeds together. Use two-sided percentile 95% intervals and require a positive lower bound for a gain. Orders reuse the same games.

## Memory audit

Independently replay the 400 original training maps with two new continuation pairs per eligible seat using draw indices 4 and 5. Keep this file separate from all training code. For every retained seat, use the sign of its four-draw training advantage to orient its fresh advantage. Positive scores mean the choice favored in training still helps on new randomness. Ties and early games contribute zero. Average over both seats in the 48 maps used before campaigns 2–4, all orders and seeds. Report the apparent absolute training advantage alongside this independent estimate. Treat the audit as descriptive and conditional on the stored sample. It tests repeatability on familiar positions. The primary measure of learning still uses new maps.
