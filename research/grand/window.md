# When does waiting cost an objective?

**Waterloo, 17 December 2026.** When the Coalition moved toward the rear early, delaying the same French ridge order by 18 turns cut the match score from **83.2% to 15.2%**. Against two opponents whose intentions were still hidden, a new observation helped both late decision rules. The early ridge order was already strong against both opponents. Neither learned timing rule reliably improved on it.

**Keep the turn-38 ridge order as the baseline for this opening.** The main evaluation covered 384 games on 64 new seeds. The best possible decision rule using these two dates and these public observations had only 4.6 percentage points of room to improve on that order, even with hindsight.

[Roadmap](../../ROADMAP.md) · [Screen](window-screen.json) · [Evaluation games](window-v1.json) · [Reproduce the analysis](window-report.cjs) · [Protocol](#study-design)

## Results

Both training sets selected the same scheduled rule. Redirect I Corps and Guard from Papelotte to Mont-Saint-Jean on turn 38 regardless of the observation. This was also the best unconditional order on both training sets. Training A and B used disjoint campaigns. Each pair of rows below uses the same evaluation games.

| Panel | Fit | Turn 38 | Turn 47 | Turn 56 | Turn 65 | Turn 74 | Learned timing | Gain over 38, points [95% interval] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | A | 89.8% | 81.6% | 68.5% | 65.9% | 54.2% | 89.6% | −0.3 [−2.3, +1.7] |
| Main | B | 89.8% | 81.6% | 64.8% | 62.2% | 51.8% | 87.5% | −2.3 [−5.5, +0.8] |
| Changed dates | A | 86.5% | 88.5% | 70.8% | 63.5% | 64.1% | 81.3% | −5.2 [−12.0, +1.0] |
| Changed dates | B | 86.5% | 88.5% | 69.8% | 63.0% | 62.5% | 76.0% | −10.4 [−18.2, −2.6] |

On the main panel the turn-38 rule finished with 335 wins, 20 draws and 29 losses. Fit A finished 338/12/34 and fit B finished 335/2/47. The mean margins on objective points were +2.72, +2.78 and +2.73 respectively. France lost organization in 21, 20 and 32 games. Fit A won three more games but gave up eight draws. The primary metric gives half credit for a draw.

### What waiting cost

Against the opponent that changed on turn 13, **both fits always acted early**. Of 128 paired campaigns, France scored the ridge in 53 when it redirected on turn 38 and just three when it redirected on turn 56. The Coalition scored the ridge twice after an early French order and 109 times after a delayed one. The match-score advantage of acting early was 68.0 points [59.4, 76.2]. It was positive on both independent future draws.

The early order also had a cost. France lost organization in 16 of those 128 games, compared with three if it delayed. It secured Plancenoit less often as well. Several objectives changed together. The intervention measures the effect of moving the order date and cannot assign the full match-score change to a single flag.

### What the player could learn by waiting

The two remaining opponents began the game identically. At the start of turn 47 they still produced identical observations on every matched draw. Only then did one turn toward the rear and the other toward the east. On these 256 games, the turn-38 ridge order scored **93.2%**. Delaying the same order until turn 56 scored **84.2%**. Both rules trained to act late with only the early view also chose the ridge. The price of waiting was therefore 9.0 points before seeing the new evidence.

| Late choice on the hidden pair | Fit A | Fit B |
| --- | ---: | ---: |
| Use the turn-38 view | 84.2% | 84.2% |
| Use the turn-56 view | 95.1% | 89.6% |
| Use the other opponent's turn-56 view | 37.3% | 37.9% |
| Gain from the new view at the same execution date | +10.9 [6.6, 15.4] | +5.5 [0.4, 10.4] |
| Net gain over acting early | +2.0 [−1.6, +5.5] | −3.5 [−8.2, +1.2] |

Both late rules inspected fresh contacts within six hexes of Papelotte. With at most two reports, redirect to the ridge. With three or more, A chose the farm. B chose the farm unless there were at least 19 fresh reports near it, in which case it kept the eastern assignment. The gains from new evidence were +12.5 and +9.4 points on the two future draws for A, and +7.8 and +3.1 for B. The information test passed. The reversal and timing tests failed.

The timing rules differed. A waited when French cohesion was 84 to 88 inclusive. B waited with at most five fresh reports near the ridge. A waited on 192 of the 256 hidden games, B on 252. Reassigning the decision dates among all three opponents reduced the overall scores by 11.4 and 14.0 points. Preserving those dates but withholding the later observation reduced scores by 5.7 [2.9, 8.7] and 3.4 [0.0, 6.6] points. Beating randomly assigned dates is compatible with losing to a single early order.

In hindsight A acted early in 90 of the 103 games where its early rule would earn more, and waited in 14 of the 26 games where its late rule would earn more. B made the corresponding choices in 90 of 117 and 22 of 24 games. The two scheduled choices tied in the remaining 255 and 243 games. These categories require knowing both results and cannot be used by a live player.

### Four turns changed the result

In the stress test the two late opponents switched on 51, leaving five turns to observe them. Against the late rear switch both scheduled turn-56 rules fell from 95.3% on the main panel to 53.1% on the changed dates. On the changed hidden pair, using new reports instead of the blind late rule cost A 4.7 points and B 6.3 points. Both intervals included zero. The benefit of fresh reports did not transfer reliably. This comparison also uses different opening seeds.

### How much improvement was possible?

The best realized score at each fixed date, even giving each opening and draw its own hindsight choice subject to identical public histories, was 89.8%, 81.8%, 71.9%, 68.2% and 59.2% in chronological order. The unconditional turn-38 ridge order reached its full sample ceiling.

After scoring, we calculated a tighter bound for **any timing rule** using the available observations. Group all games by identical public histories, including across different seeds. Within each group compare committing everyone to a common destination with waiting and then choosing by the next observation. Repeat backward. This permits an arbitrarily complex rule optimized with knowledge of every outcome in the sample. It has no estimate of generalization.

| Permitted reviews | Best possible points out of 384 | Score | Room over the ridge order |
| --- | ---: | ---: | ---: |
| 38 only | 345 | 89.8% | 0.0 points |
| 38 and 56 | 362.5 | 94.4% | 4.6 points |
| All five dates | 379 | 98.7% | 8.9 points |

Even the five-date bound falls short of the roadmap's ten-point gain over the best preselected fixed plan on this sample. This limit applies to the three destinations, the sampled public fields and the single irreversible choice. It does not restrict a player able to change its assignments again.

**Next experiment.** Give I Corps and Guard independent initial assignments and allow one later correction. Screen for settings where the best common early order performs poorly against at least one still-hidden response. Estimate the upper bound before training. Compare against the best rigid schedule from the same expanded menu and a correction chosen without the new reports. Reserve new openings and opponent behaviors for checking the result.

## Study design

We used the [previous review experiment](review.md) to identify a weakness of the original benchmark. Staying on its farm path was often cheap. Here we vary the order already in force and ask whether the same player should sometimes abandon it early and sometimes keep it long enough to learn more.

### Development screen

Six new hashed opening seeds, three French starting assignments and nine Coalition policies generated 162 positions. The French Phase 5 opening is unchanged until turn 29. I Corps and Guard then start a Press cycle toward La Haye Sainte (farm), Mont-Saint-Jean (ridge) or Papelotte (east). Beginning on turn 38, France may redirect the two corps once or stay on course. Orders, delays, the four-order French cap, the Coalition staff and scoring rules follow the [original benchmark](adaptive.md). Changing the target does not guarantee capturing that objective.

The [screen](window-screen.cjs) considered 162 combinations of opening, one opponent that changed priorities on turn 13, two opponents still identical at the first decision, and a later review. It scored each time using the destination with the highest average score for each distinguishable opponent group, optimistically assuming perfect identification after a switch. It ranked combinations by the smaller of two gains. The first was the gain from deciding early against the visible change and late against the hidden pair relative to the best of **all five** scheduled times. The second was the gain on the hidden pair from knowing the opponent at the late review instead of choosing one common late destination. Ties favored higher overall gain, then higher conditional score, then enumeration order. These estimates select a candidate only.

The winner started toward **Papelotte** and decided on **38 or 56**. Two opponents changed to rear priority on 13 or 47, and the third changed to eastern priority on 47. The turn-65 alternative tied on the screen. Each review precedes orders for that turn. The two late opponents remain indistinguishable through the start of turn 47.

### Frozen evaluation protocol

The following design and criteria were fixed before reading any new evaluation games. All games are development evidence. No locked seeds are used.

* The [panel file](window-panels.json) specifies two independent fits of 32 seeds apiece, a common check of 64 fresh seeds with two new future streams per seed, and a separate 32-seed stress test. The stress test moves both opponent change dates four turns later. Use equal weights for the three variants. Hash independent stream identifiers for every opening and continuation. Resample from turn 38 and share that draw across opponents and actions. Check that draws agree on the first view, and that both hidden opponents have identical views until the change.
* Fit depth-two destination trees independently for turns 38, 47, 56, 65 and 74 using each turn's ten public fields. Choose the scheduled baseline by four-fold validation grouped by seed. Fit a second depth-two tree to choose on turn 38 between acting then and waiting to 56. Train this timing rule on the actual returns of the two held-out destination choices. Use the **same** destination trees for scheduled and conditional play. Acting closes the decision. Waiting continues the eastern cycle until 56. All reward comes from the final game verdict.
* For a timing advantage, require positive lower limits of paired 95% intervals against the preselected scheduled baseline and against both endpoint rules on **both** fits. Report all five dates, the best single unconditional order selected in training, a timing permutation within each opening and draw, and the performance of the learned policy when early or late alone would have been preferable. Check both draw indices separately for consistent direction. Report the changed dates separately and never use them to choose a fit.
* Require an early advantage for the visible change and a late advantage on the indistinguishable pair. Use the same positive interval criterion and check signs separately on the two future draws. Separate the cost of delay from the value of information using four arms. E makes the early choice, S executes that same destination at 56, B chooses on the early view with a tree optimized for execution at 56, and L uses the fresh view at 56. Thus L − E equals (L − B) + (B − S) − (E − S). For evidence of useful new information require a positive L − B and a loss when swapping the two hidden opponents' complete turn-56 observations. Check qualified goals and organization separately for E versus S on the visible opponent.
* Scores count a draw as half a win. Use 5,000 paired bootstrap samples of entire opening seeds with all draws and opponents together. These intervals condition on the fitted rules and selected scenario. The same evaluation rows serve both fits. No pooling of fits as extra independent evidence. No broader transfer claim follows from a win on this deliberately selected mixture.

Two additional diagnostics were specified while the simulations were running. First, restrict the waiting player to the turn-38 view while retaining its chosen decision time and use the blind late rule if it waits. Second, give each scheduled rule the best possible choice in hindsight within each opening and draw, subject to identical public histories receiving the same action. This second number is an upper bound at that date for the three destinations and the history of the ten public fields sampled at review times. It even allows outcomes to guide the choice separately for every opening and draw. It says nothing about a different date, a broader menu of orders or a richer history. Neither diagnostic chooses the model.

### Controls and records

Each tree has a minimum leaf size of 10% of its training rows, rounded up to at least two. Ties go to the first of farm, ridge, east for a destination and to acting immediately for the timing rule. Cross-validation ties go to the earlier date. The [learning code](window-policy.cjs) shares the previous review study's tree and fold implementations. The [simulation](window-game.cjs) exposes counts of current contacts, current horse contacts and stale contacts, French cohesion, and ownership and nearby fresh contacts at each of the three objectives.

The timing permutation averages all assignments of the trio's chosen dates within each seed and draw. Each recipient uses its own destination rule for the assigned date. The hidden-pair swap uses the other opponent's entire ten-field observation for the scheduled late rule on both games, regardless of the actual timing decision. The control that withholds the new view from the conditional policy only changes decisions when it waits.

A row in the [screen archive](window-screen.json) or [evaluation archive](window-v1.json) has one unchanged path and two redirections per review. The unchanged path is stored as `stay`. The two entries in each `alternatives` pair follow the order farm, ridge, east with the incumbent omitted. The five entries of `goals` give the side that qualified for each objective, in map order from Hougoumont to Plancenoit. France is 0, Coalition is 1 and an unscored objective is −1. Qualification requires sustained control at the close. The victory rule gives priority to loss of organization.

| Panel | Opening seeds | Opponents | Future draws | French openings | Continuations |
| --- | ---: | ---: | ---: | ---: | ---: |
| Screen | 6 | 9 | 1 | 3 | 1,782 |
| Fit A | 32 | 3 | 1 | 1 | 1,056 |
| Fit B | 32 | 3 | 1 | 1 | 1,056 |
| Main check | 64 | 3 | 2 | 1 | 4,224 |
| Changed dates | 32 | 3 | 1 | 1 | 1,056 |

## Reproduction

Use Node 22 or later from the repository root. The first two commands reconstruct the screen ranking and the fitted comparisons from the saved outcomes.

```sh
node research/grand/window-screen.cjs
node research/grand/window-report.cjs
node --test tests/grand.test.cjs research/grand/*.test.cjs
```

To rerun all 9,174 continuations on local CPU workers and compare the archives byte for byte, use new output paths.

```sh
out=$(mktemp -d)
node research/grand/window-run.cjs --screen --workers 7 --out "$out/screen.json"
node research/grand/window-run.cjs --config research/grand/window-panels.json --workers 6 --out "$out/run.json"
cmp research/grand/window-screen.json "$out/screen.json"
cmp research/grand/window-v1.json "$out/run.json"
node research/grand/window-report.cjs "$out/run.json"
```
