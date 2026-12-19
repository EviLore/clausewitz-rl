# Does changing two groups together improve Waterloo search?

## Design fixed before generating the grids

The [opening experiment](V5_OPENINGS.md) showed a large gain with both groups on one fixed schedule. That comparison cannot tell us whether changing both groups in one search step helps. A search can also accumulate one-group changes over several steps. This study tests that distinction on training games.

### Shared plan space

Repeat the combined French opening of the earlier study, against ordinary staff, with at most four corps orders per turn. From turn 4 each plan pairs a schedule for the farm group with a time for the defense group to halt. Fixed schedules may use the public turn, corps availability, pending orders, current orders and objective locations. No policy receives the simulator seed, a state digest or the opponent's private state. The opening, groups, objectives and schedule family are hand-designed. Results measure assisted planning in this menu, with no neural training.

| Index | Farm schedule | First defense halt turn |
|---:|---|---:|
| 0 | Keep the opening order | Never |
| 1 | Halt from turn 10 | 6 |
| 2 | Halt from turn 10, resume continuous Press on turn 29 | 8 |
| 3 | Halt from turn 10, then Press four turns in every nine from turn 29 | 12 |
| 4 | As above with five Press turns | 14 |
| 5 | As above with six Press turns | 16 |

Indices are independent. The known fixed schedule is (4, 3). Keep it available like all other pairs, without giving it extra search weight. Use it as a separate benchmark. The defense halt can require a second turn under the order cap.

### Planning and evaluation

* Verify the adapter against all 32 previously archived combined-opening games with no further orders and with the full schedule. Require agreement on terminal outcomes, score, French standing, turn counts and order totals. These replay games do not enter selection or evaluation.
* Generate all 36 pairs on ordinary staff training seeds 114841–114864. Split consecutive seeds into six independent planning blocks of four. Within a block every candidate is judged on the same four games. The search can only query the specified pairs. Log realized query sequences and choices, counting a full game for every requested seed even when the grid is reused.
* Each method gets the same starting pair and six additional distinct queries. Coordinate search alternates changing just the farm or just the defense from the best pair so far. Joint search changes both from the best pair. Uniform random search can choose any unqueried pair. Use a common shuffled preference order for each step. Within each block, average uniformly over all 36 starts, both coordinate orders and four proposal shuffles per start and order. Resolve ties by keeping the first candidate seen. Rank by total match points (win 1, draw 0.5), then total margin, then number of games standing. Also repeat with match points alone to test sensitivity to intermediate feedback.
* Freeze all choices and the training grid digest before any transfer simulations. Generate the complete response grid on 114881–114912 against ordinary staff and against staff that skips turn 1 only. Do not revise any selection from these outcomes. A chosen plan runs unchanged across all evaluation games. The full grid also supports retrospective diagnostics. Keep 82001–82016 and 92001–92016 untouched.
* **Primary contrast** is joint minus coordinate mean match points on the new ordinary games, using the ranked score and seven queries. Use 5,000 paired bootstrap draws over the six planning blocks and 32 evaluation seeds independently, after averaging the matched searches within each block. Report the estimate and 95% percentile interval. A directional advantage requires an interval excluding zero. Treat other comparisons as exploratory, including the late opponent, discovery of a winning training game, differences from random search and the effect of dropping the tie-breakers. Count simulators and logical queries separately. Repeated searches on a shared grid do not create new independent games.
* As a mechanism check, contrast the full schedule's gain from changing defense timing under farm schedule 4 versus farm schedule 0. Also compare the training-grid best pair with independently maximizing each group's marginal mean, then test both choices on the new seeds. This separates non-additive outcomes from the usefulness of a particular search algorithm. An exhaustive fixed choice is a higher-budget diagnostic. No method is allowed to pick the best pair separately for each evaluation seed.

## Results

**The preferred search rule changed with the information used to break ties.** Under the primary ranking rule, changing one group per step scored 7.24 percentage points higher than changing both against ordinary staff. With match points alone, changing both scored 7.04 points higher. The reversal was also present against delayed staff.

Each method's score below is the expected fraction of match points after choosing one fixed plan per search. The difference is joint minus coordinate in percentage points. Intervals resample planning blocks and evaluation seeds as specified above. Draws count half.

| Opponent | Feedback in search | Coordinate | Joint | Random | Difference [95% interval] |
|---|---|---:|---:|---:|---:|
| Ordinary | Points, margin, standing | 46.77% | 39.53% | 41.10% | −7.24 [−10.29, −4.51] |
| Ordinary | Points alone | 34.94% | 41.98% | 40.72% | +7.04 [+4.60, +9.55] |
| Delayed | Points, margin, standing | 43.30% | 37.27% | 38.57% | −6.03 [−8.48, −3.68] |
| Delayed | Points alone | 32.59% | 39.77% | 38.43% | +7.18 [+4.97, +9.57] |

For ordinary staff, adding both tie-breakers improved coordinate search by 11.83 points [8.60, 15.05] and reduced joint search by 2.45 points [0.99, 3.84]. The resulting change in the joint advantage was −14.28 points [−17.78, −10.82]. Under the primary rule, coordinate search also beat uniform sampling by 5.67 points [3.18, 8.26]. Uniform sampling provides a useful control because it can change either or both groups.

### Why the comparison reversed

Only nine of the 36 pairs earned any match points in the planning grid. They combined one of the three periodic farm schedules with one of the three later defense halts. These same nine cells earned points on each fresh grid. The table gives the mean **training** margin for all pairs. Defense columns show the first halt turn.

| Farm | Never | 6 | 8 | 12 | 14 | 16 |
|---|---:|---:|---:|---:|---:|---:|
| Persist | −9.0 | −9.0 | −9.0 | −3.4 | −3.0 | −3.1 |
| Halt | −9.0 | −9.0 | −9.0 | −3.0 | −3.0 | −3.0 |
| Resume continuously | −8.9 | −8.8 | −9.0 | −3.7 | −3.7 | −3.7 |
| Press 4 of 9 | −8.0 | −7.2 | −6.4 | −1.1 | −0.3 | +0.1 |
| Press 5 of 9 | −6.9 | −4.1 | −3.6 | +1.2 | +0.9 | +1.0 |
| Press 6 of 9 | −6.6 | −4.1 | −3.6 | −0.2 | +0.2 | −1.2 |

For example, starting from both groups persisting, a defense halt on turn 12 improved margin from −9.0 to −3.4 while losing every game. Margin allowed the search to retain that change and try a different farm schedule. With points alone the unchanged incumbent wins every such tie. A coordinate search that starts with two unproductive components can therefore get stuck. A proposal that changes both can escape in one step, but it must also discard a useful component when it proposes the next pair.

| Ranking | Coordinate searches finding a win | Joint | Random |
|---|---:|---:|---:|
| Points, margin, standing | 98.50% | 86.75% | 88.83% |
| Points alone | 74.77% | 91.61% | 88.83% |

These are fractions of searches with at least one win among 28 planning games. They are separate from the fresh-game scores. In a **post hoc** replay on the same grids, points followed only by margin gave coordinate search a 7.71-point lead over joint on ordinary staff. Points followed only by standing gave joint a 4.97-point lead. This implicates margin as the useful feedback in the tested menu. The tie-breakers affect both exploration and final selection.

### Coordination and the fixed benchmark

With farm schedule 4, changing the defense from persist to halt on turn 12 gained 62.50 points on ordinary staff. With farm schedule 0, the same change gained zero. The paired interaction was +62.50 points [43.75, 78.13] and +51.56 [34.38, 68.75] on delayed staff. The two groups do interact in game outcomes. That does not imply that every search proposal should change both.

The exhaustive planning winner, the combination of independently best marginal choices and the known schedule all selected (4, 3). It scored 62.50% on ordinary and 51.56% on delayed staff. The exhaustive and marginal diagnostics used all 864 planning games. This agreement with a known schedule is a limit on the novelty of the plans. The new finding concerns search feedback. The [clock control](V5_CLOCK.md) tests whether a student needs any tactical observation to reproduce that schedule.

### Limits, cost and reproduction

These results are conditional on the opening, schedule menu, strict proposal rules and fixed random draws. There are six independent planning blocks. Both opponent starts share the same evaluation seeds. Bootstrap intervals quantify variation in the two panels, with no adjustment for the exploratory comparisons. No neural policy improvement, performance on other maps or general superiority of one search method follows from this study.

The [archive](results_v5_joint.json.gz) includes every terminal record, the two original ranking rules' query transcripts and the choices frozen before evaluation. All 32 historical replay checks matched. The planning grid used 864 games and the two transfer grids used 2,304. Including parity checks, 3,200 games ran for 345,600 turns. The two registered ranking rules each used 1,728 searches per method with seven queries and four seeds per query. That represents 48,384 logical games per method and rule, or 290,304 across the six conditions, via table lookup. Each query cost exactly 432 simulator turns in this grid. The secondary analyses use the same recorded outcomes.

From the repository root, regenerate the results without model checkpoints. The report reconstructs all choices from the planning grid before scoring transfer outcomes.

```sh
.venv/bin/python -m research.grand_ppo.v5_joint_report
.venv/bin/python -m pytest -q tests/test_grand_ppo_v5_joint*.py
```

To regenerate the campaigns, use a fresh folder with Node 22+ on PATH. The second command verifies all training-only choices, writes their digest and then starts the separate opponent evaluations.

```sh
out=results/v5_joint_rerun
.venv/bin/python -m research.grand_ppo.v5_joint_grid "$out" --workers 4
.venv/bin/python -m research.grand_ppo.v5_joint "$out" --workers 4 --archive "$out/replay.gz"
.venv/bin/python -m research.grand_ppo.v5_joint_report --archive "$out/replay.gz"
```
