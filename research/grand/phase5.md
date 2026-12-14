# Waterloo · France breaks the 4–5 ceiling

[Replay a 4–1 win](../../docs/grand.html?history=1&plan=47&seed=2503241318&report=1) · [Compare a 4–5 loss](../../docs/grand.html?history=1&plan=47&seed=1218498043&report=1) · [Reproduce the analysis](phase5-summary.cjs) · [Previous study](phase4.md)

**France won 94 of 128 games against ordinary Coalition staff.** A second opponent that waited one turn before delegating lost 93 of the same 128 games. The scenario, engine, victory conditions and RL rewards stayed fixed. This is a search over game order schedules. No neural network was trained.

## Final comparison

We froze the original finalist and a challenger chosen against two opponent starts. Then we used [128 new seeds](phase5-confirm.cjs) for every row. The late opponent skips its first order phase, then delegates every turn. The two sets of results are paired by seed.

| Coalition start | French plan | W / D / L | France broke | Anglo-Allied army broke | Plancenoit scored | Mean French ready share | Mean French margin on points |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | Ordinary staff | 0 / 0 / 128 | 35 | 0 | 0 | 31.8% | −6.86 |
| Ordinary | First finalist | 68 / 1 / 59 | 40 | 96 | 80 | 31.2% | +1.88 |
| Ordinary | Challenger | **94 / 1 / 33** | 19 | 105 | 101 | 39.1% | +2.13 |
| Late | First finalist | 61 / 0 / 67 | 51 | 87 | 70 | 26.7% | +1.82 |
| Late | Challenger | **93 / 0 / 35** | 27 | 113 | 96 | 35.7% | +2.46 |

Ready share counts all games. The margin excludes games decided by collapse. Against [ordinary staff](phase5-confirm-staff.json), the challenger converted 46 non-wins into wins and lost 20 previous wins. It avoided 35 French collapses but caused 14 new ones. Of 74 pairs that went to points twice, 18 improved, 14 worsened and 42 had the same margin. Against the [late start](phase5-confirm-late.json), it gained 50 wins and gave up 18.

### Why four points can win or lose

In all 94 ordinary-start victories the French scored Plancenoit and the Anglo-Allied army broke. Prussia stayed organized, so the Coalition remained in the game. The Anglo-Allied collapse alone was insufficient. It happened 105 times. France won 87 games by 4–1, yet in four losses it scored the same two objectives and lost 4–5. Of 33 defeats, 19 were collapses and 14 went to points.

Open the paired examples above and inspect the gold Press strip and both cohesion traces. **Before collapse** jumps to the last decision before the break. **Take command** lets you play from there without overwriting the campaign. The completed report reveals both sides' data. The French scripts never observe opposing cohesion. To see a direct comparison on the same seed, try [the first finalist](../../docs/grand.html?history=1&plan=42&seed=49006&report=1) and [the challenger](../../docs/grand.html?history=1&plan=47&seed=49006&report=1).

## How the search worked

The [policy](../../docs/grand/cycles.js) selects corps-level Press, March and Hold orders through the standard planning API. It checks current orders, pending deliveries, available formations and the five-order budget. No policy reads the seed. The first finalist assigns I and Guard to La Haye Sainte and the other French groups to Plancenoit. The farm group rests from turn 10 and resumes at turn 28, alternating five turns of Press with four turns of Hold. The challenger waits until turn 2 to start, first rests on turn 10 and resumes on turn 29. Both repeat the same cycle. The timing strip shows scheduled turns. Delivery, setbacks and unit overrides can affect execution.

1. **Discovery.** Exploratory routes toward Mont-Saint-Jean produced no wins. A [480-plan grid](phase5-pilot.json) on seed 1815 varied assignments, first rest and subsequent cycles. Three won and one drew. All four shared a six-turn cycle. [Replay the first 3–1 win](../../docs/grand.html?history=1&plan=41&seed=1815&report=1).
2. **Selection.** Four [generations](phase5-search.cjs) of 32 plans used seeds 35001–35008. The first batch included the four non-losing plans. The next batches mutated the six highest-ranked plans seen so far. Ranking gave two points per win and one per draw, then used wins, cumulative margin and survival to break ties. Collapse outcomes count as ±10 only for that tie-break. The top eight competed on 36001–36024. The [first finalist](phase5-validation.json) won 20, drew one and lost three.
3. **First test.** On [41001–41064](phase5-test.json) the first finalist went 39/1/24. The discovery plan won 11. Ordinary staff and the previous early split won zero. The split still held Plancenoit all 64 times. Among 32 pairs decided on points with both ordinary staff and the finalist, the finalist improved the margin every time.
4. **Opponent variation.** On the same 32 seeds 46001–46032, the first finalist won 17 against ordinary staff, seven when staff started one turn late, 16 when staff reviewed every other turn and 23 against the historical timetable. The late-start drop motivated a second search. The size of that drop did not repeat on every subsequent batch.
5. **Second search.** [Thirty nearby schedules](phase5-robust.cjs) varied the opening wait, first rest and restart. We ranked by the lower of the two match-point totals across ordinary and late starts, breaking ties with pooled results. Eight seeds per start from 47001 screened candidates. Five plans went to 16 validation seeds per start from 48001. The challenger topped validation. On [49001–49048](phase5-robust-test.json) it won 38 games against the ordinary start and 32 against the late start. The first finalist won 23 and 27. No more selections used the final 128 seeds.

## What matters about the cycle?

- **Timing.** On [42001–42032](phase5-sensitivity.json), the first finalist won 21. Moving the restart one turn earlier or later gave 19 or 21. Shortening the Press phase from five turns to four gave eight wins and one collapse. Extending it to six gave 15 wins and 14 collapses.
- **Feedback.** We tried twelve temporary Hold rules based on French cohesion and optional ownership of the farm. After selection on 43001–43024, the rule that paused at 42% or lower won 34 of [64 new games](phase5-feedback-test.json) starting at 44001. The fixed schedule won 36. The rule reduced French collapses from 14 to 11, a modest survival gain with two fewer wins.
- **Order frequency.** A corps order clears individual overrides on arrival. We tested whether refreshing orders at the same scheduled switches could explain the result. On [45001–45048](phase5-timing.json) the finalist won 27. One contiguous block with the same 45 scheduled Press turns after restarting won zero, even with refreshes. Repeating continuous Press on the switch dates also won zero. Alternating four and six Press turns per nine-turn cycle, then finishing with five, gave 22 or 30 wins depending on which duration came first. This supports an effect of spacing within this simulator. It does not isolate a single cause such as fatigue.

The evidence covers one map and a small set of scripted opponents. It does not establish balance, historical accuracy, transfer to other maps or performance against humans. The next learning question is whether a policy trained on observations can recognize when to abandon a schedule as the opponent changes. Keep this fixed schedule as a benchmark and preserve the current campaign verdict.

## Reproduce

The [summary](phase5-summary.cjs) checks 4,928 recorded games including repeated controls. These are not 4,928 independent seeds. It reconstructs the search path and verifies the two selected schedules against the replay presets, checks scores from qualified objectives and validates seed membership. The initial exploratory waypoint trials are outside this count. The final seed list uses unique 32-bit hashes above the earlier ranges. Seed generation and results are deterministic.

Run from the repository root. The summary and tests use the recorded JSON files in this directory. The full rerun writes fresh result files and caches completed games under the ignored local results directory. Run one batch command at a time. If interrupted, rerun the same command to resume.

```sh
node research/grand/phase5-summary.cjs
node --test tests/grand.test.cjs research/grand/*.test.cjs

# Full simulation rerun
cd research/grand
node phase5-search.cjs
node phase5-testset.cjs
node phase5-sensitivity.cjs
node phase5-feedback.cjs
node phase5-timing.cjs
node phase5-opponents.cjs
node phase5-robust.cjs
node phase5-confirm.cjs
node phase5-summary.cjs
```
