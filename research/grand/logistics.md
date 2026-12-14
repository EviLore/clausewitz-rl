# Waterloo · Can France win without disabling headquarters?

**Archived v5 results.** The walkthrough links now replay these orders under [universal victory](universal.md). The outcomes and scores below use the former weighted rule.

**Yes, against some opponents.** France gained 32 wins in 48 matched games against a Coalition that stopped advancing when its armies wavered. France secured ground in every win. The advantage disappeared when the Coalition could also regroup and resume play. The strongest evidence here is a decision that works against a particular opponent.

## Watch the same game three ways

In seed 9002, Anglo-Allied command orders Hold at 13:40 and France follows at 13:55. The first two games share the same orders until the end of the French regrouping period. Use **Timeline** to rewind or **Take command** to branch. The final reports open directly.

| Simulation | French outcome | Why |
| --- | --- | --- |
| [Both hold when wavering](../../docs/grand.html?history=1&edition=sustained&plan=10&seed=9002&report=1) | Loss, 7.1–8.7 | France finishes without a secured objective. |
| [France regroups and resumes](../../docs/grand.html?history=1&edition=sustained&plan=12&seed=9002&report=1) | Win, 7.6–5.9 | France secures La Haye Sainte, leads 6–3 on flag values and has 32,909 ready strength near objectives versus 29,495. No army breaks. |
| [Both regroup and resume](../../docs/grand.html?history=1&edition=sustained&plan=14&seed=9002&report=1) | Loss | The Anglo-Allied army breaks first. France breaks on turn 102. Prussia remains organized. |

## Matched decision test

Each row uses seeds 9001–9048. Both French policies start with ordinary staff, skipping orders aimed at enemy headquarters. When the French army first wavers or becomes critical, staff start issuing Hold orders within the existing dispatch limit. **Hold** stays there. **Regroup** waits six turns from the switch and then allows each corps to send one ready formation at a time toward a nearby unowned objective. Eligibility requires supply, morale of at least 60, fatigue of at most 40 and no disorder. The policy uses friendly state and public flags. The Coalition variants run the same decisions independently for each army.

| Coalition policy and raw data | French wins with Hold | French wins with Regroup | Gained / lost wins | Regroup wins leading on flags, secured points and field strength |
| --- | ---: | ---: | ---: | ---: |
| [Ordinary adaptive staff](logistics-recovery-staff.json) | 42 | 45 | 4 / 1 | 0 |
| [Hold when wavering](logistics-recovery-protect.json) | 1 | 33 | 32 / 0 | 19 |
| [Regroup when wavering](logistics-recovery-recover.json) | 1 | 1 | 1 / 1 | 0 |
| [Historical orders](logistics-recovery-historical.json) | 0 | 0 | 0 / 0 | 0 |

The two French policies first switched on the same turn for each matched pair. For every Regroup game the logs show zero turns with Coalition headquarters disrupted, zero end-of-turn occupations of active Prussian entry hexes by France, and zero end-of-turn stock exhaustion among organized Coalition formations. Brief local disconnections remain possible. No victory coefficients changed.

- **Against Hold**, France led on raw flag values in 32 of its 33 wins. It led on secured points in 26 and on both secured points and ready field strength in 20. The 19 wins leading on all three are the strongest cases. On the same 48 seeds, ordinary French staff excluding HQ targets won zero and switching to Hold at turn 40 won four.
- **Against ordinary staff**, France never led on raw flag values despite its 45 wins and one draw. It led on both secured points and field strength in 36 wins. The Hold baseline won 31 games without securing any ground. The game now explicitly warns when field strength alone wins with zero secured points.
- **When both could resume**, France broke in 47 of 48 games. Its [only win](../../docs/grand.html?history=1&edition=sustained&plan=14&seed=9013&report=1) came with a 2–7 flag deficit. The same rule on both sides does not imply equal starting positions, reinforcement schedules or opportunities to regroup.
- **Against historical orders**, France stayed organized in all 48 Regroup games but won none. Another French opening did better against that script.

These are deterministic, hand-coded policies. They do not establish learned play or historical odds. The same seeds are reused across comparisons and the opponent variants are related. Matching seeds controls the initial random stream, though divergent moves can consume different draws.

## What led to this experiment?

1. **Repeat the previous audit.** On [1001–1024](logistics.json) and [3001–3024](logistics-fresh.json) the historical script yielded 48 French retreats and 48 Coalition wins. The last Guard group reached the ridge in 38, with zero local rally or dispersal checks. Zero passed all twelve checks. Of the original ten order changes only withholding Prussian orders changed winners, producing 25 French wins and two draws. The [broader check](logistics-field.json) reproduced the four broad historical markers in 46/48 scripted games and 0/48 staff games.
2. **Repeat the old exploit.** [Redirecting Reille](logistics-response.json) to Mont-Saint-Jean previously gave France [17 wins in 24](strategic.md) on seeds 4001–4024. Now it gives zero. Across all 72 matched redirects without an explicit reserve response, the rear base opened in all 72 games, the Coalition recovered the flag in all 72, and the Anglo-Allied army never broke. [All five destinations](logistics-redirect.json) gave zero French wins on the original 48 seeds.
3. **Try different French decisions.** A [32-opening screen](logistics-search.json) on seed 5001 chose the highest strategic margin. This split the eight French commands between Papelotte and Plancenoit. On [6001–6024](logistics-plans.json) it won 18/24 against the script, leading on secured points and field strength in all 18. Sending everyone to Plancenoit won 15 with two draws. Sending everyone to Papelotte won none. The split won zero when Wellington’s reserve responded to losing Papelotte, and zero against ordinary adaptive staff. No change to the victory rules was made to select the opening.
4. **Test when to stop.** After trying several switch times on seeds 7001–7003, we tested turn 40 and the first cohesion warning on 8001–8024. Against [ordinary staff](logistics-staff.json), turn 40 won 23 and the warning won 21. All 21 warning wins had zero flags. Against [cautious staff](logistics-protect.json) the same policies won two and zero. Against [historical orders](logistics-historical.json) they won eight and zero. That motivated the fresh 48-seed test above.

## What changed in the game?

The [logistics module](../../docs/grand/logistics.js) runs on Waterloo in v5 and v6. These are provisional gameplay parameters.

- Each formation carries 12 five-minute turns of stock. When disconnected it spends one per resolved turn. Its readiness multiplier falls gradually toward 0.65. Supplies last until the stock runs out. Empty, disconnected formations lose their supply benefits and scoring eligibility. Reconnection immediately restores supply and replenishes two units per turn.
- Enemy occupation of headquarters disrupts new movement orders. They take one turn longer than immediate delivery, subject to the existing one-turn delay cap. Standing orders continue. Local Hold, Rally and Reserve remain immediate. After four disrupted turns a passable rear position can reopen supply and command if free. If both bases are blocked, reserves continue to drain. Two consecutive turns clear restore the primary headquarters.
- Prussian groups can route couriers through another available Prussian entry. Allied supply can flow from active entry points. Unarrived formations retain full stock. Supply overlays, observations and save restoration never spend or replenish stock.
- Open **Army cohesion** to inspect connectivity, minimum stock per command and HQ recovery. The supply overlay marks the rear position with **R**. The historical report lists changes in command status. Opposing command details stay private during normal play.
- Use `edition="logistics"` in Python to reproduce v5. Use `"strategic"` for the previous v4 model, `"control"` for the flag audit and `"pilot"` for the original Decision Lab. Version 4 snapshots restore under their previous rules.

## Reproduce

Run from the repository root. The files contain 2,386 game records including shared controls and exploratory cases. The [summary script](logistics-summary.cjs) checks pair alignment and prints wins and robustness measures from the saved runs.

```sh
node --test tests/grand.test.cjs
node research/grand/waterloo-audit.cjs --logistics > research/grand/logistics.json
node research/grand/waterloo-audit.cjs --logistics --fresh > research/grand/logistics-fresh.json
node research/grand/waterloo.cjs --logistics > research/grand/logistics-field.json
node research/grand/waterloo-redirect.cjs --logistics > research/grand/logistics-redirect.json
node research/grand/waterloo-response.cjs --logistics > research/grand/logistics-response.json
node research/grand/waterloo-plans.cjs --search > research/grand/logistics-search.json
node research/grand/waterloo-plans.cjs > research/grand/logistics-plans.json
for opponent in staff protect historical; do
  node research/grand/waterloo-adaptation.cjs "$opponent" > "research/grand/logistics-$opponent.json"
done
for opponent in staff protect; do
  node research/grand/waterloo-adaptation.cjs "$opponent" --followup > "research/grand/logistics-recovery-$opponent.json"
done
for opponent in recover historical; do
  node research/grand/waterloo-adaptation.cjs "$opponent" --followup --pair > "research/grand/logistics-recovery-$opponent.json"
done
node research/grand/logistics-summary.cjs
```

The [scoring study](scoring.md) now reports the fixed-board comparison.
