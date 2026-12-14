# Waterloo fidelity audit · Archived control rules

The [logistics study](logistics.md) covers the current game. This page describes the previous version, available through the Python environment with `edition="control"`. Browser links open the current game.

[Play Waterloo](../../docs/grand.html) · [Historical walkthrough](../../docs/grand.html?history=1) · [Scenario](../../docs/grand/waterloo.js) · [Engine](../../docs/grand/engine.js) · [Results](waterloo-audit.json)

**Verdict.** The game can now stage a recognizable sequence of events on the Waterloo field. It cannot yet explain the defeat. Across 24 simulations the final Guard group reached the ridge every time. In zero runs did the surviving French army retreat in a body. In 240 paired changes of orders, the winning side never changed. The current walkthrough is useful for testing historical hypotheses and finding missing mechanics. Its winner is a poor measure of strategic skill.

## What happened in the default walkthrough?

All times use the five-minute simulation clock. Open **Timeline** to jump, **Report** to compare the simulated record at that instant with the historical account, and **Take command** to play a temporary branch from either perspective. The branch switches the opponent to ordinary staff. Returning to the campaign leaves its original save intact.

| Event | Historical expectation | Seed 1815 simulation |
| --- | --- | --- |
| Opening | Wellington holds three forward outposts. The ground is wet. | All three start occupied. Reille’s group makes contact near Hougoumont by 11:40. |
| Early afternoon | D’Erlon advances toward the ridge and is checked. | The first counter reaches the ridge area at 13:55. A later withdrawal is scripted. The check is only partly simulated. |
| Mounted formations | Several attacks and counters occur during the afternoon. | One French horse group reaches the ridge area by 16:10. There is no formation change system to reproduce the historical response. |
| Eastern intervention | Bülow comes into action late in the afternoon. | First entry at 16:30, first observed adjacent contact by 17:00. Entering the map and becoming engaged are different events. |
| Western outpost | Hougoumont stays in Allied hands. | No transfer. |
| Centre | La Haye Sainte falls to France around 18:00. | French control begins at 18:00. The game lacks the documented depletion mechanism. |
| East | Plancenoit falls, is recovered by France, then falls again. | Coalition at 17:40, France at 18:35, Coalition at 19:30. |
| Last commitment | The Guard is repulsed and a wider collapse follows. | Late Guard group reaches the ridge by 19:45. No member of that group rallies or disperses. Zero of 27 surviving French counters move three rows south between 19:30 and 20:30. |
| End | Coalition victory with a French retreat and subsequent pursuit. | Coalition wins 8–1 on location values. Play ends at 20:30. Pursuit is outside the scenario. |

Historical references include [Wellington’s dispatch of 19 June](https://en.wikisource.org/wiki/Wellington%27s_Waterloo_dispatch_to_Lord_Bathurst%2C_19_June_1815), [Brown University’s illustrated timeline](https://library.brown.edu/cds/askb/waterloo/battle.html) and the [National Army Museum’s account](https://www.nam.ac.uk/explore/battle-waterloo). The sources disagree on times. In particular Wellington places the opening around 10:00, Brown at 11:20, and the museum at 11:30. The game follows the museum’s opening and treats the rest as approximate windows. A minute on the game clock is a convention. It gives no extra precision to historical evidence.

## Field and forces

**What is measured.** Twelve location anchors use a local tangent-plane approximation centered at 50.6715° N, 4.4136° E, with north up. The 64-column field spans approximately 5.6 km east to west. Centers are 87.5 m apart and adjacent rows are about 75.8 m apart. The maximum distance from an input anchor to its assigned hex center is **42.86 m** at this scale. This only measures grid rounding. It says nothing about errors in the source coordinates, lane alignments, woodland extent, heights or unit placement. The map intentionally omits off-field towns such as Waterloo and Genappe. Terrain logic stays fixed across random seeds.

| Reference point | Input latitude, longitude | Center rounding at 64 |
| --- | --- | ---: |
| Hougoumont | 50.6706306, 4.3948000 | 17.74 m |
| La Haye Sainte | 50.6780600, 4.4118528 | 31.19 m |
| Papelotte | 50.6802800, 4.4338900 | 42.86 m |
| Mont-Saint-Jean farm | 50.6856100, 4.4099200 | 29.10 m |
| Plancenoit | 50.6606611, 4.4295111 | 32.53 m |

The [battlefield gazetteer](https://en.wikipedia.org/wiki/List_of_Waterloo_Battlefield_locations) supplies the general anchors and [the farm’s own published coordinates](https://fermedemontsaintjean.be/en/contact/) supply Mont-Saint-Jean. The [Library of Congress survey of period maps](https://blogs.loc.gov/maps/2020/12/waterloo-selected-maps-of-napoleons-final-battle/) identifies Craan’s 1816 map. The [National Army Museum’s period sketch](https://collection.nam.ac.uk/detail.php?acc=1963-03-113-1) and [Waterloo Uncovered’s archaeology report](https://www.waterloouncovered.com/wp-content/uploads/2025/05/Waterloo-Uncovered-2018-Activity-Report.pdf#page=7) help distinguish ridge, garden and farm features. **No period map has yet been registered and independently checked against the field.** The roads are hand-drawn centerlines, the relief is a dimensionless approximation, and the illustrated field boundaries are decorative. A plausible rendering can conceal errors in sight and travel time. The next mapping pass should register a period survey using some landmarks and evaluate residuals on withheld landmarks, trace the road and field network, then test crest visibility against documented observations. Modern topography needs correction for later earthworks.

**Forces.** The [National Army Museum](https://www.nam.ac.uk/explore/battle-waterloo) gives approximately 72,000 French, 68,000 Anglo-Allied and 48,000 Prussians. The model distributes those totals among 41, 40 and 26 counters respectively. Individual allocations, formations and positions are approximations. The 20 commands mix corps, detachments, temporary groups and garrisons. Counter strength is an abstract fraction weighted by allocated headcount. It cannot be interpreted as a casualty estimate. There is no brigade-level source reconciliation. The same side commands Wellington’s and Blücher’s troops. The separate command problem and Zieten’s decision to support the Allied left are missing.

**Arrival convention.** [The battle synthesis and its cited sources](https://en.wikipedia.org/wiki/Battle_of_Waterloo#Arrival_of_the_Prussians) distinguish Bülow’s initial engagement from later arrivals by Zieten and elements of Pirch. The model adds Prussian groups on the east edge at 16:30, 17:10, 18:00 and 18:00. Their allocation, the 17:10 split and the damp-ground cutoff at 14:00 are model assumptions. A force that historically came into contact around 16:30 would have been approaching earlier. Our observed lag is evidence for separating approach, deployment and first contact in the next version.

## Tests of historical fit

The [walkthrough](../../docs/grand/waterloo.js) submits ordinary legal commands through the same simulator as the player. It never assigns a winner, changes a location’s owner, injects losses or forces a retreat. It **does** prescribe when groups move, approximate destinations, the order of arrivals and the original deployment. A historical order entered on cue counts as an input. Only its consequences count as observations.

- [Location audit](waterloo.json) uses development seeds 1–24 and a fresh check on 1501–1548. In the fresh set, all 48 scripted games kept Hougoumont, transferred La Haye Sainte to France between 17:30 and 18:30, changed Plancenoit at least twice and ended in a Coalition victory. Ordinary staff also won all 48 as the Coalition but matched that joint sequence in **zero** games. The historical script supplies much of the apparent fidelity.
- [Phase audit](waterloo-audit.json) uses seeds 1001–1024, plus illustrative seeds 1 and 1815. For direct comparison we reused the 24 seeds from the [earlier engine audit](waterloo-before.json). These are development comparisons. The 48 fresh trials above test only the coarser criteria. Neither study can validate the game externally against a second historical battle.
- **No scripted game in the 24-run audit passed all twelve checks.** The checks are engineering diagnostics. They do not form a historically calibrated accuracy percentage.

| Phase check in [the audit code](waterloo-audit.cjs) | Earlier, out of 24 | Current, out of 24 |
| --- | ---: | ---: |
| Reille in adjacent contact near the farm by 12:15 | 24 | 24 |
| Hougoumont never changes hands | 7 | 24 |
| D’Erlon within one hex of the modeled crest during the first advance | 0 | 24 |
| Uxbridge reaches the valley window | 24 | 24 |
| French horse reaches the crest area between 16:00 and 18:00 | 24 | 24 |
| Prussian adjacent contact by 17:00 | 24 | 24 |
| First French capture of La Haye Sainte within 30 minutes of 18:00 | 24 | 24 |
| Plancenoit changes at least three times and finishes Coalition-held | 19 | 24 |
| Late Guard group reaches the crest area | 0 | 24 |
| At least one of four late Guard counters rallies or disperses | 0 | 9 |
| At least half the surviving French counters fall back three rows after 19:30 | 0 | 0 |
| Coalition wins | 23 | 24 |

The last two movement checks are deliberately permissive. A single rally can occur without a repulse. Moving three rows south, about 227 m, can occur without an army rout. Yet no surviving French counter met that southward displacement test in any of these 24 games. Between 83 and 88 of 107 counters ever entered adjacent contact. No Zieten counter entered adjacent contact. The model captures arrival more readily than intervention.

**What changed during evaluation.** Previously each counter required every step to decrease terrain distance. On seed 1, all four late Guard counters stopped behind friendly traffic even with an open path to their target. The new bounded search can temporarily move sideways or away, carries its short route across turns, and uses only friendly positions beyond the immediate neighborhood. We also moved the first D’Erlon destination from the farm to the crest area and assigned four of the second IV group’s seven counters to Plancenoit. These changes were evaluated together. The differences in the table cannot all be attributed to pathfinding. The commitment split was chosen during calibration. The full-group comparison below shows why independent order-of-battle data matters.

## Which orders actually matter?

The [paired experiment](waterloo-audit.cjs) changed one part of the schedule on each of 24 matched seeds. In the withholding trials the affected formations still exist, remain on the board and can react in contact. They receive no replacement plan. This is a test of order sensitivity under a fixed continuation. An opponent adapting to the change might produce another result. Events can consume random draws in a different order even with the same initial seed.

| Change from the walkthrough | Runs with different ownership history, including timing | Runs with different final score | Winner flips |
| --- | ---: | ---: | ---: |
| Withhold Reille’s western orders | 24 | 0 | 0 |
| Skip the first central advance | 24 | 0 | 0 |
| Withhold Uxbridge’s orders | 22 | 0 | 0 |
| Withhold the two French mounted groups’ orders | 23 | 0 | 0 |
| Skip the renewed central order | 24 | 24 | 0 |
| Leave Prussian groups at their arrival positions | 24 | 24 | 0 |
| Withhold the Guard’s eastern commitment | 24 | 0 | 0 |
| Withhold the final Guard commitment | 0 | 0 | 0 |
| Withhold the last Allied advance | 0 | 0 | 0 |
| Commit all seven counters of the second IV group at Plancenoit | 24 | 0 | 0 |

**The victory rule makes some central historical decisions irrelevant to the result.** In the reference France holds La Haye Sainte for one point. Even if Prussia stays at the edge and France retains Plancenoit, the result is still 4–5. The Coalition’s remaining holdings outweigh them. In the full second-wave variant, the historical exchange of Plancenoit disappears in all 24 runs. Withholding the final Guard order changes remaining strength, but even the timing of objective transfers stays identical. There is no general retreat, and a broken army has no distinct terminal status. A passive opponent can still lose to France, as checked in the engine tests. The problem is the narrow range of outcomes under plausible play.

## Clausewitz as a design test

The starting framework comes from [On War, Books I and III](https://www.gutenberg.org/files/1946/1946-h/1946-h.htm) and the treatment of [culmination in Book VII](https://oll-resources.s3.us-east-2.amazonaws.com/oll3/store/titles/2052/Clausewitz_1380.03_Bk.pdf#page=66). Each row is a design interpretation, not a claim to have converted a historical text into complete rules.

| Strategic idea | What a player can do now | What prevents a convincing test |
| --- | --- | --- |
| Concentration in space and time | Assign a main effort, give several groups the same execution time and override detached elements. | Arrival times are uncertain, but there is no subordinate initiative, frontage or command span to govern coordinated movement. |
| Reserves and economy of force | Mark a command Reserve to keep it out of delegation, then commit it elsewhere. Use relief at a walled farm. | No formation-level cohesion cost for repeated reorganization. Withholding the final commitment has no effect on the outcome in the paired study. |
| Information, surprise and deception | Use ridge and woods to conceal movement. Screen, draw attention, withdraw and act on aging reports. | Staff mostly follows objectives. It barely models beliefs or deception. The historical schedule never adapts to observed threats. |
| Defense, culmination and withdrawal | Hold supplied positions, manage fatigue, use Withdraw and Rally and interrupt supply through the map. | A local retreat is one hex followed by automatic recovery. Neighboring commands do not break together. There is no rout, pursuit or safe exit. |
| Moral forces and leadership | Nearby support mitigates morale loss and long orders can arrive late. | Leaders have names but no evolving state. A loss of confidence does not propagate across a command. |
| Purpose and center of gravity | Choose the priority objective and decide which positions to yield. | Static points predetermine which losses matter. Preserving an army, maintaining an exit or preventing a coalition linkup cannot be independently specified as the political objective. |
| Independent allied commands | View either side and see Prussian arrivals. | Coalition command is unified. Liaison uncertainty, competing aims, multi-day maneuvers, diplomacy and political settlement remain outside this single-day scenario. |

## What I would build next

1. **Make defeat observable.** Track formation cohesion and army confidence separately from physical strength. Give units a recoverable state of disorder, the ability to relinquish ground, and a route to leave the field. Record how a local break affects nearby formations. Test the same rule on both sides. Never use a named unit’s loss or a clock time to force the historical ending.
2. **Replace the single score test with explicit battle aims.** Report field control, organized force remaining, continuity of retreat and whether the opposing army can still contest the field. Compare results with the current scoring rule on saved trajectories before changing rewards. Require that both sides can win from contested states and that preserving the army can change the result even at identical location totals.
3. **Give formations meaningful choices.** Add frontage, depth, readiness and time to change posture, finite endurance at isolated farms, and distinct group support. Validate that fresh reserves, timely relief, delay and an early withdrawal have measurable opportunity costs. The current five counter types and automatic adjacent exchanges cannot express much of Waterloo’s tactical variety.
4. **Validate the historical field independently.** Trace contemporary roads and enclosed ground, check sight across the ridge, reconcile unit assignments and strengths with a documented order of battle, and give Prussian leadership separate decisions. Compare the arrival route of Zieten and the timing at Plancenoit against the chronology before widening the map set.
5. **Repeat a blind audit.** Freeze the timetable, calibrate using separate seeds, reserve new seeds and an independent historical source, then measure both phase agreement and sensitivity to plausible alternate orders. A useful research environment should distinguish good decisions from poor ones even when a script resembles history. Wait on new Qwen training until the terminal signal passes that test.

## Reproduce

Run from the repository root with Node 22 or newer.

```sh
node --test tests/grand.test.cjs
node research/grand/waterloo.cjs > /tmp/waterloo.json
node research/grand/waterloo-audit.cjs --before > /tmp/waterloo-before.json
node research/grand/waterloo-audit.cjs > /tmp/waterloo-audit.json
```

The [Python bridge](../../clausewitz/grand.py) accepts the same orders. To reproduce the walkthrough, step both seats with `historical`. Use `env.save()` before branching and keep the privileged snapshot out of agent observations.

```python
from clausewitz.grand import GrandEnv

with GrandEnv() as env:
    obs = env.reset(site="waterloo", size=64, seed=1815, edition="control")
    while not obs["done"]:
        obs, reward, done = env.step("historical", opponent="historical")
    print(obs["clock"], obs["score"], reward)
```

In the raw files, transfer times are the numbers of completed turns. Add five minutes per turn to 11:30. Score arrays list France first. A change in ownership history may be only a five-minute shift. Trial counts are descriptive, and neither repeated seeds nor correlated variations are independent replications of a historical event.
