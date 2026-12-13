# Does seeing the opening change the best decision?

Protocol recorded before collecting the scores for this pilot. The [previous projector](../roadmap/results.md) learned to read the highlighted opening. Now keep its seed-42 weights fixed. Change the decision rule to maximize terminal game score. This is a fully observed action-reward table for a one-decision contextual bandit.

## Sampling and decisions

Use 32 new controlled training pairs, 16 controlled test pairs and 16 ordinary test pairs. Allocate equal numbers to all four campaigns, both seats and both offered flanks. Use case IDs 101000–101031, 102000–102015 and 103000–103015 respectively. No pair is filtered. Controlled siblings differ only in the opening mask. The two ordinary layouts have independently generated backgrounds and are informative about transfer, not isolated effects of geometry.

The four actions in tie-breaking order are the previous center order, the previous offered-flank order, unguided Champion and the game's default center order. The sector of the second action follows the offered flank in the prompt. Keep the decision active for the full game. Use the previous Champion checkpoint and TacticalBot with noise 0.10. Score win/draw/loss as 1/0.5/0. Use the same initial random streams across all branches within a pair. Store all terminal outcomes. Use eight paired draws for learning or screening and 16 new paired draws for testing. Test screening draws have no role in learning.

## Analysis

Fit a single best fixed action on training scores. Fit a table selecting the best action separately for each of the projector's two predicted opening labels on those same training games. Use the previous two-prompt decision with both label assignments. Freeze both policies before evaluating test scores. Report opening-following, swapped prediction, unguided, true opening and all four constant policies. Also report the same fit using the base model as a sensitivity check.

Primary contrast is the projector-conditioned policy minus the fixed policy on all 32 test pairs. Resample whole pairs within campaign and source, retaining both members and all draw outcomes, with 20,000 bootstrap draws and seed 2026. Report 95% percentile intervals conditional on the learned policies. Break down controlled and ordinary results. A positive lower bound is the advancement criterion for this policy. Otherwise keep the fixed policy as the benchmark and identify the limiting factor. This is a pilot against a single opponent.

Separately screen decision reversals on each held-out pair. Among ordered pairs of different actions, choose the one with the largest minimum advantage across the two layouts, applying the first action to the first layout and the second to the second. Require at least 12.5 percentage points on each. Check that exact ordered contrast at the same threshold on the 16 fresh draws. Compare with the original center/flank-only screen. Report the full denominator, selected and replicated counts by source. A local reversal by itself does not establish a useful general policy.

## Secondary campaign diagnostic

Added during collection, before fitting policies or inspecting test scores. For each training campaign in order, fit the same two-row table on that campaign alone and on all examples seen so far. Compare these with storing a separate table per seen campaign, falling back to the cumulative table for unseen campaigns. Score the three approaches on all four test campaigns after each stage. Measure final score minus score immediately after first exposure for the first three campaigns, averaged equally. Compare pooled and campaign-specific choices on held-out games, and inspect action disagreement. This is a diagnostic of task conflict and estimation noise. The current-only table discards all older observations by definition and the separate tables have additional capacity. There are no weight updates to Qwen, so this cannot establish neural forgetting.

## Exploratory stability check

After seeing the closely spaced training scores and before reading the test scores, add a sensitivity check. Refit both policies on 20,000 resamples of the training pairs within campaign. Report the frequency with which each fitted decision and the entire table are recovered. Keep the original policy lock unchanged.

## Exploratory third check on controlled pairs

Added after the 16 controlled pairs finished. The expanded screen found nine candidates, of which two met the threshold again on 16 new draws. Recheck both repeated comparisons (102001 and 102010) using 64 new draws apiece, with offsets starting at 10,000 in a separate seed range based at 2,000,000,000. Keep the selected action order, threshold and all simulator settings fixed. Report both differences and intervals, with no reselection. Ordinary backgrounds differ between layouts and cannot isolate the opening itself, so keep them out of this geometry check.
