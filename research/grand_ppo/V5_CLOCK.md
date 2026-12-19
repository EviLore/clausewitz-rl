# Can a clock alone reproduce a winning schedule?

## Protocol decided before the student runs

The [search study](V5_JOINT.md) optimizes over a hand-designed library. A good result on this map could come entirely from memorizing when to issue orders. Test that possibility directly by distilling a training-selected plan into a policy with no tactical inputs. This is a positive control for sequence imitation and a negative control for claims about using battlefield information.

Use the exhaustive training-grid winner fixed before transfer testing. Regenerate its actual order bundles from turn 1 through termination on the original 24 planning seeds against ordinary staff. Cross-check each demonstration against the recorded outcome, order totals and length. The supervised target is the complete ordered list of zero to four commands for that turn. Derive the vocabulary from training bundles only. Use no reward weighting or lookahead. Training is explicitly assisted by the schedule family and the selected teacher.

Fit the same small two-layer neural classifier with three alternative inputs of width 108. Use the one-hot turn, a single linearly scaled turn padded with zeros, or constant zeros. Use identical initializations (42, 137, 271) across inputs, 32 hidden tanh units, full-batch cross-entropy and 300 Adam steps at 0.02. Train through all steps with no early stopping. Evaluate each final network by compiling its 108 greedy predicted bundles. Separately report performance on all training labels and on nonempty training labels. Test both the number of distinct learned schedules and the outcomes of every fit.

Freeze predictions before evaluation. Play each distinct schedule on 32 disjoint training seeds 114921–114952 against ordinary staff and again with a one-turn delay. Use both opponent starts for the original teacher too. No teacher calls, feedback or simulator search during student play. The execution layer may omit a command for an unavailable corps and must report each omission. Do not force the opening. Compare paired score, margin, collapse, issued orders and matching endings. All students use a turn index or less, so success cannot be evidence of adaptive tactics. These games do not test a new map, weather regime or adversarial opponent.

## Results

**A turn lookup reproduced the teacher's terminal results in all 64 games.** The classifier with a separate input for each turn won 24 of 32 games against ordinary staff and 19 of 32 against delayed staff. All three initializations compiled to the same schedule. Neither the single scaled turn nor the constant input produced any orders in greedy play.

The exhaustive planning winner was the earlier scripted schedule (4, 3). The student saw seven distinct order bundles in 2,592 teacher turns. An empty bundle was the correct answer on 2,044 of those turns. A model can therefore achieve 78.86% training accuracy while failing to issue a single command.

| Input | Correct labels | Correct on nonempty labels | Ordinary W–D–L | Delayed W–D–L |
|---|---:|---:|---:|---:|
| Separate input per turn | 2,588 / 2,592 | 548 / 548 | 24–0–8 | 19–0–13 |
| Scaled turn | 2,044 / 2,592 | 0 / 548 | 0–0–32 | 0–0–32 |
| Constant | 2,044 / 2,592 | 0 / 548 | 0–0–32 | 0–0–32 |
| Teacher | — | — | 24–0–8 | 19–0–13 |

The one-hot network and the teacher matched for each seed and opponent on the winner, both standing flags, both scores and terminal turn. The execution layer skipped 6 of 1,664 proposed orders against ordinary staff and 8 of 1,664 against delayed staff. It never substituted a new command. The four training label errors were extra commands on turns when the teacher ordered nothing. Matching terminal fields does not prove identical trajectories.

| Opponent | Turn-only mean margin | Turn-only collapses | Score gain over constant [95% interval] |
|---|---:|---:|---:|
| Ordinary | +1.50 | 5 / 32 | +75.00 pp [59.38, 87.50] |
| Delayed | −0.03 | 6 / 32 | +59.38 pp [40.63, 75.00] |

The intervals use 5,000 paired resamples of the simulator seeds. The same 32 seeds were used for both opponents. Identical schedules were evaluated once and shared by all equivalent fits. The two weaker networks never collapsed, despite losing every game. The clock encoding changes the effective flexibility of the model even with identical parameter counts. These results do not rule out another training procedure learning the schedule from the scalar turn.

### Interpretation and next experiment

This is a **script-assisted imitation control**. Its score is evidence that an exact turn representation can memorize an effective schedule in this scenario. The policy makes no use of the evolving battlefield beyond rejecting unavailable commands. The result sets a baseline for evaluating memory or adaptation. In particular, a first French win against ordinary staff is insufficient to establish either capability.

The next comparison should vary the opponent's actions after a shared opening. Include an opponent that never attacks and opponents that begin pressure on different turns, with different formations and durations. Freeze the mixture before fitting. Compare the best training-selected schedule, a turn-only student, a current-report student and a history model using the same order vocabulary and training budget. Require paired gains over both static controls on unseen combinations. Check whether scrambling earlier reports removes a history advantage while preserving the current report. Keep assisted and demonstration-free results separate.

## Reproducibility

The [archive](results_v5_clock.json.gz) stores all 24 teacher demonstrations, the vocabulary, greedy predictions for every initialization, unique schedule identifiers, and outcomes for the teacher and two distinct student schedules. The simulation cost was 24 teacher replays (2,592 turns) plus 192 evaluation games (20,736 turns), additional to the [planning study](V5_JOINT.md). The nine fits used 2,700 full-batch optimizer steps in total. No game was drawn from the development or locked panels.

Replay the report and optionally retrain all nine students, checking every predicted bundle.

```sh
.venv/bin/python -m research.grand_ppo.v5_clock_report
.venv/bin/python -m research.grand_ppo.v5_clock_report --refit
```

To regenerate the campaign archive, use a fresh directory and Node 22+.

```sh
out=results/v5_clock_rerun
.venv/bin/python -m research.grand_ppo.v5_clock "$out" --workers 4 --archive "$out/replay.gz"
.venv/bin/python -m research.grand_ppo.v5_clock_report --archive "$out/replay.gz" --refit
```
