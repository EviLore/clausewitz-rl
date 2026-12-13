# Does the true-half penalty repeat?

In the primary test, the true-half policy scored 1.34 percentage points below the starting projector. That comparison is a diagnostic, discovered before seeing any trained projector test results. A better measurement of location might be strategically unhelpful, or the game sample might be noisy.

Before sampling additional games, fix a replication on another 128 natural turn-four positions from seeds 620000 onward with disjoint continuation streams. Keep the same strata, controller, 16 paired draws, outcome metric and resampling procedure. Check true-half minus starting score. Require the upper paired 95% bound to be negative to conclude the penalty repeated. Repeat the original cross-entropy versus starting comparisons on the same new games as secondary diagnostics. Use the same locked weights, no changes to the decision rule and no pooling with the first sample.
