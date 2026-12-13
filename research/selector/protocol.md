# Can a visual decision policy beat Champion head to head?

Recorded during training collection, before test collection. Preliminary training returns and the scale of training features were visible. This is an opening decision in a full game. Do not reuse the turn-four test positions.

## Data

Use the tournament's stochastic Champion PPO, seed 42, as opponent. On each of the four campaigns and ten map shapes draw 12 training maps and 16 independent test maps. Test both seats. Use a distinct seed for each map and each seat's action stream. Start from turn one. At the first friendly decision take the public schematic. If playing second, Champion has already played its turn. No game is discarded. Evaluate all five options through game end on the same opening, with the same initial RNG streams. A win earns one, a draw half and a loss zero. Once play diverges the random draws need not remain aligned.

The options are unchanged Champion, greedy Champion, stochastic Champion steered by the existing default center order with bias 1.25, stochastic Champion with three extra logits for TacticalBot's suggested legal move at each decision, and TacticalBot alone (noise 0.10). Commit to that option for the whole game. The selector cannot see opponents' private state, seeds, site names, returns or future moves. Lower-level players retain their usual game observations. Deferring in both seats must replay the identical Champion self-play trajectory and total one point.

## Learning

Use the frozen crossing projector and the frozen row classifier from the previous study. Pool the 9 × 9 visual tokens into 3 × 3 regions, compress the channels with a fixed 48-dimensional sign projection, center over regions, and normalize to unit length. Add the two classifier scores scaled by 0.4. Append an intercept, campaign and seat indicators scaled by 0.4 and 0.25 respectively. All preprocessing is per image.

The primary policy is a full-feedback contextual bandit with ridge action-value estimates. Subtract the mean of the five terminal rewards within each training position. Fit a linear function per option with ridge penalty eight and take the largest estimate, breaking ties in listed order. Process each campaign once. Carry only feature covariance and feature-return sums into the next block. Save a policy after every block. Confirm that the last model agrees with a joint fit and reverse order. Compare with fitting only the newest block, and with retaining 24 random paired maps per completed campaign (five memory seeds). Also compare a replay policy directly maximizing expected reward using policy gradients. Report average score change on the first three campaigns from acquisition to the end. Evaluation matrices are computed only after the training lock. Compare reverse order separately.

## Evaluation

The primary endpoint is final head-to-head score versus 50%. For the stronger claim that learned selection adds value, require an advantage over the fixed option with the highest pooled training score. To attribute a gain specifically to images, check against a campaign-and-seat-only learner and shuffled images. Also report a public-context policy given map shape, a version with the exact active half, a vision-only version, and every constant mode. Shuffle controls replace each decision with the average over other boards of the same campaign and seat, then within the same site as a stricter test. These are diagnostics. No refitting on test rewards.

For paired score contrasts resample 16 complete maps with replacement within each campaign × site, keeping both seats and all modes together. Use 20,000 draws, seed 2026, and percentile 95% intervals. Recompute the shuffle comparison inside each draw. Require a strictly positive lower bound to claim a gain. A strong fixed option can win matches without demonstrating a value for vision. Report all results regardless. This study tests the hybrid player against the specified checkpoint, not a standalone language model or a general Elo rating.
