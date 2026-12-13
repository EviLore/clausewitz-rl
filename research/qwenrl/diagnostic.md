# Training-board diagnostic

Added during the second training campaign before scoring any Qwen checkpoint on test games. The primary comparison and training settings remain fixed.

On the 104 distinct positions used in training, score the original weights, the final joint checkpoint and two versions of that same checkpoint with one component reset to its initial weights. Use all four paired training continuations to measure the apparent reward change and the two reserved [memory audit](../priority/protocol.md) draws to check that choice on new randomness. Weight each position once, including positions replayed during training. Report changes in binary actions and mean absolute change in counterbalanced log odds. These are post-training component removal checks. They cannot tell us how separately training either component alone would have performed. Audit games were available from the earlier study but never used as optimizer inputs.

## Does the model learn anything below the decision threshold?

Added while collecting final-model predictions, before inspecting any test margins, actions or scores. These exploratory checks leave the locked deterministic endpoint unchanged.

* Evaluate the exact expected game score of sampling the binary action at the training temperature of 3, using the measured outcome for each option. Measure its gain over the starting policy at that temperature and over exchanging final probabilities among other eligible boards within campaign, site and seat. Ties in mean reward cancel in the starting score. All eligible final probabilities contribute to exchanges.
* Within each campaign, site and seat, pair each board where switching scored higher with every board where staying scored higher. What fraction of pairs did Qwen rank correctly by propensity to switch? Count tied margins as half. Pool pairs, report both checkpoints and their difference, and use the same paired map bootstrap, recomputing the pair counts in each resample. Chance ranking scores 50%. This tests whether the model separates the observed winners within a fixed prompt. The two measured continuations can be noisy labels for long-run action quality.

Use no threshold fitting, model changes or selection on this panel.

Also count how many saved scalar values in each tensor differ numerically from initialization at each checkpoint. This descriptive check was added after inspecting the saved projector and some final-model predictions. Trainable parameter counts alone do not establish actual numerical changes. An equal value at the end can reflect zero gradient, finite precision or a return to its starting value.
