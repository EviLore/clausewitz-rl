# Waterloo · Why France lost Plancenoit

[Ordinary staff](../../docs/grand.html?history=1&plan=34&seed=30016&report=1) · [Early split](../../docs/grand.html?history=1&plan=36&seed=30016&report=1) · [Switch at 14:00](../../docs/grand.html?history=1&plan=37&seed=30016&report=1) · [One-point defeat](../../docs/grand.html?history=1&plan=40&seed=30016&report=1) · [Previous study](phase3.md)

**France can keep Plancenoit and stay organized against ordinary Coalition staff.** On 64 fresh seeds the opening split produced 64 French defeats by 3–6. Ordinary staff lost the village every time, broke in 22 games and lost the other 42 by at least five points. The opening improved the margin in every pair where both games ended on points.

## Two areas decide one objective

The [flag rule](../../docs/grand/engine.js) compares weighted presence within three hexes. The center hex counts twice. A challenger must exceed the owner's presence by more than 15% on two consecutive checks. The [scoring rule](../../docs/grand/cohesion.js) also requires supplied ready strength within six hexes, at least half the opposing total. The flag and support conditions must both hold on four of the last six checks, including the last.

We replayed 88 [Phase 3](phase3.md) staff games and 64 fresh controls. In all 152, every nearby French formation still had supplies at the first loss of secure control. The median flag change was 17:25 in each sample. Losing control can happen long before the closing window.

| First failed check after securing the village | Previous 88 | Fresh 64 |
| --- | ---: | ---: |
| Lost flag while still meeting the wider strength requirement | 79 | 54 |
| Lost flag and failed the strength requirement on the same check | 9 | 9 |
| Failed the wider requirement with the flag still French | 0 | 1 |

The [exception](../../docs/grand.html?history=1&plan=34&seed=30037&report=1) lost the flag five minutes later. The distinction explains how France can still have supplied formations nearby and lose control. These observations do not establish that the size of either area is historically correct.

Open the field report on seed 30016. The two lines show supplied ready strength near the village. The strip underneath shows the owner. Click **First challenge** to return to 17:00 and **Take command** to play from there. The full two-sided chart appears only after the game. **Compare on seed 30016** changes one French script and keeps Coalition staff fixed.

## How much did the opening matter?

All seven plans lost all 64 games. Ready share averages French ready strength divided by deployed strength over all seeds, including collapses. Deficits include only games decided on points. A small conditional deficit can hide frequent collapses.

| French plan | Collapses | Scored village | Scored village and farm | Ready share | Mean deficit on points |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary staff | 22 | 0 | 0 | 28.7% | 6.8 |
| Plancenoit only | 0 | 64 | 0 | 78.4% | 3.0 |
| Plancenoit and Hougoumont from 11:30 | 0 | 64 | 0 | 65.0% | 3.0 |
| Same split after ordinary staff until 14:00 | 45 | 0 | 0 | 12.6% | 8.6 |
| Plancenoit and La Haye Sainte together | 42 | 22 | 0 | 15.4% | 3.0 |
| La Haye Sainte group starts at 11:40 | 50 | 14 | 4 | 10.2% | 2.4 |
| La Haye Sainte group starts at 14:45 | 9 | 55 | 2 | 41.8% | 2.9 |

**The 14:00 switch.** The same assignments performed differently after 30 turns of ordinary play. At least one Plancenoit order was delayed on every late switch. A follow-up removed that one-turn delay only for French orders to the village on turn 31. The opposing orders and both sides' submissions matched through the switch. France scored the village zero times again. Seven collapses were avoided and eleven new ones occurred, for 49 total. Delays affected trajectories but cannot explain the gap alone. Position, strength and earlier orders all differ by 14:00.

**The farm timing comparison.** With five French commands starting at Plancenoit on turn one, changing the other three commands' starting time from 11:40 to 14:45 prevented 42 collapses and introduced one. Among the 13 seeds that stayed organized under both, the later start worsened three margins and improved none. Both groups follow the same rule for when to stop, relative to their own start. The two plans that produced 4–5 defeats did so on six runs across five distinct seeds. These are rare outcomes.

**[Phase 5 follow-up](phase5.md).** Automated search found repeatable wins against ordinary staff on unseen seeds.

**What this means for learning.** An agent maximizing survival alone could send everything to one objective and be rewarded for a guaranteed defeat in this sample. A win-only signal is constant across all 448 fresh games. Keep the common terminal outcome. Use these traces to test whether a model can predict loss of control, survival and sustained points separately. The next useful benchmark is whether a policy can earn an additional objective while preserving the village against the same opponent on unseen seeds. None of these experiments trained a model.

## Protocol and replication

An exploratory screen of 400 assignment and timing combinations on seed 10001 informed plan selection. That seed is part of the prior audit. Only seeds 30001–30064 count toward the new comparison. The delay test reused those seeds after observing the results. The opponent follows the same policy and responds to changed states. These are simulator results against a single scripted policy.

The [shared browser and Node plans](../../docs/grand/plancenoit.js) use ordinary Press orders in roster order with five dispatches per turn. Eleven turns after each group's scheduled start, it begins requesting Hold if its flag is French or the army has left steady status. Otherwise existing orders continue. The simultaneous plans need two turns to issue eight orders. Staggered plans send the five village orders on the first turn. The diagnostic delay override exists only in the [research runner](phase4.cjs). No changes to mechanics, default staff, scoring or rewards were made.

The observer starts after the first resolved turn. It skips initial lack of support until the first secure observation. Timestamps denote the next decision or the closing clock. The observer checks every secure reading against the engine and stores the flag and independent strength check separately. The summary matches the previous controls by seed and checks that the repeated delay controls agree with the main comparison.

```sh
cd research/grand
node phase4-summary.cjs
node --test phase4.test.cjs
# Regenerate the archived controls, new trials and follow-up
node phase4.cjs 10001 24 audit > phase4-10001.json
for start in 18001 23001; do
  node phase4.cjs "$start" 32 audit > "phase4-$start.json"
done
for start in 30001 30017 30033 30049; do
  node phase4.cjs "$start" 16 > "phase4-$start.json"
  node phase4.cjs "$start" 16 delay > "phase4-delay-$start.json"
done
node phase4-summary.cjs
```
