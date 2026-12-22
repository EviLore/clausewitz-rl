# CLAUSEWITZ-RL

**A Digital *Kriegsspiel* Wargame & Research Platform for Continual RL, Open-Weight MLX LoRA-GRPO, and Vision-Language Strategy**

<p>
  <a href="https://github.com/EviLore/clausewitz-rl/actions/workflows/ci.yml"><img src="https://github.com/EviLore/clausewitz-rl/actions/workflows/ci.yml/badge.svg" alt="CI" height="20" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776ab" alt="Python 3.11+" height="20" /></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-MPS%20%7C%20CUDA%20%7C%20CPU-ee4c2c" alt="PyTorch" height="20" /></a>
  <a href="https://github.com/ml-explore/mlx"><img src="https://img.shields.io/badge/Apple%20MLX-LoRA--GRPO%20%7C%20VLM-111827" alt="Apple MLX" height="20" /></a>
</p>

## [Clausewitz II · Grand Campaign](docs/grand.html)

The [research roadmap](ROADMAP.md) asks whether a player can recognize when its plan needs to change. In the [Waterloo roster study](research/grand/roster.md), remembering one earlier count of contacts near La Haye Sainte improved two **linear** players by 2.54 and 2.73 percentage points against six new opponents. All six attacked the farm. In [nonlinear checks added during review](research/grand/roster.md#nonlinear-controls-added-during-review), both quadratic players gained from memory on the four familiar opponents, but neither gained reliably on the six new opponents.

An earlier [turn-47 rule](research/grand/spatial.md) scored 94.4% against two opponents but [failed when an attack was temporary](research/grand/pressure.md). The opposing plans looked identical at that point. [Waiting for a fresh report](research/grand/reconsider.md) helped. A [simple rule using two observations](research/grand/recall.md) returned to the farm on turn 56 if the count had fallen by 18 or more since turn 47. It scored 90.10% against the six new opponents, close to both learned players.

The player still uses a scripted opening and a fixed review date. The [five-turn split advantage](research/grand/position.md) failed to replicate. [Training on both endings](research/grand/credit-live.md) showed no reliable advantage over unbranched PPO in the one-decision test. The earlier [assignment study](research/grand/assignment.md) and [two-choice replication](research/grand/pair.md) explain how the menu was selected.

Earlier experiments tested [which opponent changes a player can see](research/grand/adaptive.md), [when to act](research/grand/review.md) and [what waiting costs](research/grand/window.md). The separate [Grand PPO v3 pilot](research/grand_ppo/V3.md) tests whether a player can discover strategies from scratch with public waypoints and learned review intervals.

Command a **64×64 hex field**. Waterloo begins with 41 French and 40 Anglo-Allied counters. Another 26 Prussian counters enter in four groups. Waterloo, Austerlitz and Leipzig each pose a different problem of command. Orders can arrive late, sightings go stale and exhausted formations can fall back before the score reveals the cost.

![Clausewitz II on the Waterloo field](docs/figures/grand-campaign.jpg)

Open `docs/grand.html` directly in a browser. Select a blue counter, choose March, then click a destination. Delegate fills remaining orders. End turn resolves both armies. The menu opens the field manual, a new campaign or the [Decision Lab](docs/grand.html#lesson). In the lab, try to predict which order wins when you change how often the staff can revise a plan.

Open the [Waterloo walkthrough](docs/grand.html?history=1) to compare a historical account with simulated orders, inspect the Field report or take command at any phase. In **Timeline → Close of play → Report**, compare the historical orders, Reille’s redirect and Wellington’s response on the same seed.

**One victory rule across all three maps.** At the close, the only organized side wins. If both stand, each objective scores once when secured on at least four of the final six turns, including the last. Equal scores or mutual collapse give a draw. Open the Army report for a live support estimate and the final six checks.

**Can Qwen discover a strategy on its own?**
- **Pilot v1 audit & closeout** ([report](research/independent/README.md), [eval JSON](research/independent/pilot_eval_51008.json)): Eight Waterloo self-play games produced seven updates, yet in a locked 12-game seat-swapped match against its own untrained start (`load(511)`), checkpoint `51008` scored **37.50%** (`95% CI [20.8%, 50.0%]`, margin `−0.92`). Auditing the code exposed four concrete causes: per-game fresh MLX `Adam(bias_correction=False)` creating `3.16×` SignSGD shocks on the BF16 vision projector, multi-order plan-length gradient domination, unbaselined seat-confounded Waterloo rewards, and `~47%` random future-turn scheduling.
- **Post-audit matched controls benchmark (384 full games on disjoint dev panel `[82001–82004]`, [phase2_dev_controls.json](research/independent_v2/phase2_dev_controls.json)):** After fixing every Issue #1 code defect (per-episode KL terrain, full-state `MasterAdamW` resume, seat-specific `!standing` collapse, real `staff` orders from `worker.cjs`, weather vocab, disjoint seed panels, pinned PFSP, isolated RNGs, and 12×12 fog/Arena/benchmark/EWC bugs), re-evaluating all existing checkpoints against cheap controls exposed a crucial benchmark-design finding:
  - **Tempo-matched random beats R14 against `init`:** A 100% random legal policy matched to R14’s low stop rate (`tempo_matched_random`, `p_stop=0.05`) scored **`75.00%` (`+4.50` margin)** against passive `vlm_init`, significantly outperforming 42-game trained `VLM R14 intact` (**`66.67%`**, `+1.08`; paired difference **`−8.33%`**, seed-clustered 95% CI `[−14.6%, −2.1%]`; **`−3.42` margin**, CI `[−5.00, −1.83]`). Aligned 4-seed `R14` visual ablations (`intact 66.7%` vs `shuffled 60.4%` / `blank 56.2%`) had CIs spanning zero (`+6.25%` `[−8.3%, +20.8%]` and `+10.42%` `[0.0%, +20.8%]`, margin diff `+0.04`).
  - **External `staff` check (24 games each):** `tempo_matched_random (0.05)` (`12.50%`) and `uniform_factors` (`10.42%`) outperformed every trained VLM checkpoint (`CL Naive 8.33%`, `init 4.17%`, `R4/R8 2.08%`, `R14 0.00%`), even though trained VLMs cut true seat-specific `lost_org` sharply (`CL Naive 8%` vs random’s `71–83%`). Only `Grand PPO v2 u160` (`16.67%`, Waterloo `50.0%`) edged above random controls vs `staff`. Per Issue #1’s decision gate, we paused VLM continual-learning retraining until a learner beats tempo-matched random controls.
- **Post-audit `Grand PPO v2.1` & 912-game unseen holdout audit ([results_v21.json](research/grand_ppo/results_v21.json)):** Retraining our `1.62M`-parameter spatial PyTorch PPO specialist on fixed code (`2,547` campaigns, `engine_v2` weather, public-potential PBRS `0.25`, per-seat advantage standardization, cosine LR, disjoint `100001–102559` train / `82001–82008` val / `82009–82016` holdout, `LOCKED_TEST_SEEDS` untouched) peaked at **`19.79%`** on `val` (`u175`, including `25.0%` Leipzig and `3.1%` Austerlitz). On the completely unseen 48-game holdout (`82009–82016`), `v2.1 best_val` decisively crushed native 4-order uniform random head-to-head (**`66.67%`**, `95% CI [58.3%, 74.0%]`, `+1.73` margin, `Austerlitz 75%`, `Leipzig 75%`), beat pre-fix `Grand PPO v2` head-to-head deterministically (**`59.38%`**, `CI [52.1%, 64.6%]`), beat `v2` on score margin vs. `staff` (**`+1.25`**, `CI [+0.42, +2.06]`), and slashed deterministic `lost_org` from `79%` (random) to **`2.1%–8.3%`**. Yet against built-in `staff`, unseen holdout win rates plateaued at **`15.62%`** (`final u200`, Waterloo Coalition `87.5%`) / **`14.58%`** (`best_val det`, Leipzig Coalition `37.5%`) / **`12.50%`** (`best_val stoch`, best margin `−5.17`) vs. `12.50%` stop-matched random and `10.42%` pre-fix `v2` / native random (`0%` Waterloo France, `0%` Austerlitz) — exposing both validation selection regression (`19.8% → 12.5%`) and the flat `4,096`-hex pure-RL offensive ceiling against `staff`.
- **Scaled `Grand PPO v3.1` 4-arm factorial & separate imitation control ([V3.md](research/grand_ppo/V3.md#scaled-v31-four-arm-factorial-and-separate-imitation-control--18-december-2026), [results_v31.json](research/grand_ppo/results_v31.json)):** Testing `435k`-parameter `GrandPlanPolicy(width=32)` across `6,700+` campaigns with per-factor clipped PPO, normalized entropy, and finite-horizon (`γ=1.0, λ=0.995`) Semi-Markov GAE cleanly separated architectural capacity from pure-RL exploration on unseen `82009–82016` (`92001–92016` untouched). As a **separate imitation control** (strictly non-independent), `BC-only` (`288` 4-order-capped `staff` games, `100%` waypoint legality) → `BC + KL-PPO` reached **`47.92%` det** (`−0.69` margin, **Austerlitz `62.5%`** with France `93.8%` `7W-1D-0L`) and **`42.71%` stoch** (`−0.88` margin, **Leipzig `59.4%`** with Coalition `81.2%` `6W-1D-1L`), beating matched order-count random controls by **`+30.2pp` to `+37.5pp`** and crushing `v2.1` **`79.2%`** head-to-head. In the **demonstration-free 4-arm matched factorial** (`1,200` games / `2,400` optimizer steps per arm + `seed=137` replicate), all random-init arms stalled at `1.04%–17.71%` vs. `staff` (near matched random controls; `0%` Waterloo France / Austerlitz France), proving the remaining barrier to independent discovery is multi-corps exploration rather than network capacity or waypoint expressivity.
- **Search-guided `Grand ExIt v4` ([V4.md](research/grand_ppo/V4.md), [results_v4.json](research/grand_ppo/results_v4.json)):** Replacing unguided PPO with parallel public-waypoint Expert Iteration (search during training only; **zero search at evaluation**) broke the demonstration-free matched-control barrier on unseen `82009–82016`. Two independent demo-free seeds replicated AlphaZero-style search compounding (`51.7% → 68.3%` on `s42`, `45.8% → 66.7%` on `s137`), lifting zero-search unseen holdout to **`20.83%`** (`−3.56` margin, **`+15.6pp` above matched order-count control** `CI [+7.3%, +24.0%]`, first demo-free unseen Austerlitz France win `12.5%`), beating `v3.1` pure PPO deterministically across both seeds (`+14.6pp` / `+10.4pp`, CIs `> 0`; stochastic contrasts span zero: `+2.1pp`, `−1.0pp`, `+4.2pp`), and crushing 4× larger `v2.1` **`62.5%–72.9%`** H2H deterministically (`0–6%` collapse). On the separate imitation+ExIt control, search hit **`79.8%`** overall and **`29.2%` Waterloo France score** (`96.7%` on the other 5 seats), pushing zero-search `exit_bc_super_iter2` to new all-time unseen stochastic (**`43.75%`**) and margin (**`−0.56`**) records (`62.5%` on both Leipzig seats; **`90.6%` H2H vs `v2.1`**).
- **Mode-consistent `Grand ExIt v5` + Demo-Free KL-PPO ([V5.md](research/grand_ppo/V5.md), [results_v5.json](research/grand_ppo/results_v5.json)):** Replacing per-factor `/denom` supervised NLL (which biased `actor_0` `12×` toward `STOP`) with true joint-MLE plan NLL, filtering unverified off-review DAgger orders, fresh-init re-distilling, and refining with `360–600` games of **100% demonstration-free fixed-H1 On-Policy KL-PPO** delivered a replicated zero-search breakthrough on unseen `82009–82016` (`92001–92016` untouched). **`v5_s42_ppo_best`** jumped to **`39.58%` det** (**`−1.35` margin** beating `BC-only`'s `−1.40`, **`18.8%` `lost_org`**, **`+25.0pp` over matched control**, **super-staff `62.5%` on BOTH unseen Leipzig seats**) and **`27.08%` stoch** (`+17.7pp` over control); independent seed **`v5_s137_ppo_best`** replicated at **`33.33%` det** (`−2.42` margin, **`+25.0pp` over control**, winning across **all 5 winnable seats** including **`43.8%` Austerlitz France**). Stage A2 KL-PPO lifted ExIt-only by **`+22.9pp` to `+25.0pp`** det across both seeds (all CIs `> 0`), beat `v4` by `+14.6pp` to `+29.2pp` det and `v3.1` pure PPO by `+29.2pp` to `+35.4pp` det, and crushed 4× larger `v2.1` H2H in **both** det (**`71.9%–80.2%`**) and stoch (**`68.8%–76.0%`**).
- **Recurrent Temporal Belief & Causal Scrambling `Grand ExIt v6` ([V6.md](research/grand_ppo/V6.md), [results_v6.json](research/grand_ppo/results_v6.json)):** Attaching a strictly public `[32, 24]` GRU belief encoder (`GrandRecurrentPlanPolicy`, `474,896` params) in a 2-seed × 3-arm **100% demonstration-free factorial** raised unseen stochastic holdout monotonically on both seeds (`markov_sharp → current_only → recurrent`: `26.0% → 33.3% →` **`38.54%`** on `s42`, **`−0.88` margin** beating `BC-only` with zero demos and `+12.5pp` `[+3.1, +24.0]` over Markov; `22.9% → 26.0% → 29.17%` stoch and `19.8% → 25.0% → 33.33%` det on `s137`, `84.4%` H2H vs `v2.1`). On strictly separated **Track B** (`is_imitation_control=True`), ExIt + recurrent KL-PPO achieved the repository's **first overall super-staff (`>50%`) and positive-margin** zero-search grand policies (**`v6_wf_recurrent_ppo_best`: `57.29%` stoch, `+0.17` margin, `20.8%` collapse, `92.71%` H2H vs `v2.1`**; `v6_wf_current_only_ppo_det`: **`55.21%` det**; `v6_wf_current_only_ppo_best`: first active unseen Waterloo France win `12.5%` on seed `82010`, `228` orders, `0/8` idle). Within-weights causal ablations exposed a clean double dissociation: `current_only` significantly hurt stochastic play (`−7.3pp` to `−8.3pp`, CIs `> 0`), while `scrambled_past` hurt zero models — proving cumulative past-summary use rather than strict chronological order tracking against stationary staff.
- **Stage C 100% Demo-Free Super-Staff Push & Order-Sensitive Memory `Grand ExIt v7` ([V7.md](research/grand_ppo/V7.md), [results_v7.json](research/grand_ppo/results_v7.json)):** One fresh demo-free recurrent ExIt round (`55.21%` search on both seeds) + firmer-KL (`0.10→0.03`) Recurrent KL-PPO set **new all-time 100% demo-free records** on unseen `82009–82016` (`92001–92016` untouched): **`v7_s137_ppo_best`** reached **`43.75%` det** (`8.3%` `lost_org`, `+26.0pp` over control, **`41.93%` det zero-shot on unseen-pivot `T29` deceptive opponents**) and **`41.67%` stoch** (`+37.5pp` over control, surpassing `BC-only` `39.58%` with zero demos); **`v7_s42_ppo_best`** replicated **`41.67%` stoch** (`−1.15` margin) and **`36.46%` det** (`−1.02` margin); demo-free H2H vs. `v2.1` hit **`87.50%` det** (`v7_s137_ppo_det`) and **`86.46%` det** (`v7_s42_ppo_best`, `+4.98` margin). In the matched 50%-staff / 50%-deceptive factorial (`Track C2`), parameter-matched `v7_ns_current_only_final` collapsed (`3.12%` det `staff` / `9.38%` det `NS-29`) while `v7_ns_recurrent_final` held (`28.12%` / `26.56%`; **`+25.0pp` / `+17.2pp`** det, CIs `> 0`), and deterministic within-weights scrambling produced the repository’s **first significant chronological order drops** (`+17.71pp` `[+4.2, +31.2]` on `v7_s137_ppo_best` vs. `staff`, `+4.95pp` `[+0.8, +9.4]` on `v7_ns_recurrent_final` vs. `NS-29`, `+6.77pp` `[+2.6, +11.5]` on `v6_s42_anchor` vs. `NS-29`; stochastic scramble CIs still span zero).
- **Stage D Demo-Free Waterloo Discovery, Rhythmic Restraint Transfer & Multi-Theater Generalization `Grand ExIt v8` ([V8.md](research/grand_ppo/V8.md), [results_v8.json](research/grand_ppo/results_v8.json)):** Keeping `docs/grand/*` and `92001–92016` strictly untouched, map-agnostic 8-gen rhythmic evolution (`1,600` rollouts, zero human scripts, zero `staff` demos) cracked unseen Waterloo France at **`50.00%`** (`4W/0D/8g`, `0.0%` collapse; `68.75%` train / `62.50%` val). Every-turn masked-KL DAgger (`5,292` WF states, `nll=0.135`) still scored `0.00%` on Waterloo France in flat per-turn `GrandRecurrentPlanPolicy` (isolating a missing persistent macro-option head), yet its absorbed quiet-turn & press-hold discipline produced **`v8_wf_dagger_r2`**: **`47.92%` unseen historical stoch** (**first positive demo-free margin `+0.40`**, `22.9%` collapse), **`52.34%` det (`+0.25`) / `50.26%` stoch (`+0.15`) zero-shot on 192g `NS-29`** (first demo-free winning record & positive margin on `NS-29`), **`87.50%` stoch H2H vs. `v2.1`**, and **`31.25%` stoch / `29.69%` det on 8 unseen procedural `64×64` theaters (`7100–7499`) at just `3.1%` collapse** (`v8_wf_ppo_det` hit **`37.50%` proc stoch**, `+14.1pp` `[+4.7, +26.6]` over `v7_s137`). On Track D1, online 50/50 procedural PPO degraded both seeds, whereas Iter-2 Pure Multi-Theater ExIt (`v8_exit2_s137`) set new demo-free deterministic records — **`44.79%` hist det**, **`89.58%` det H2H vs. `v2.1` (`+5.00` margin)**, `46.35%` det `NS-29`, and `31.25%` stoch / `28.12%` det unseen proc (`+21.9pp` `[+7.8, +34.4]` over `v6_s137`) — with `62.5%` proc collapse and seed variance on `s42`.
- **Pre-audit historical 64×64 archives:** Earlier Dec 15 exploratory runs ([Grand PPO v1](research/grand_ppo/results.json) / [v2](research/grand_ppo/results_v2.json), [Independent v2 R4/R8/R14](research/independent_v2/README.md), [3-arm CL](research/independent_v2/final_eval_4seed.json)) remain archived and labeled as pre-Issue-#1 historical baselines. See [HANDOFF.md](HANDOFF.md) and Issue #1 for details.

**Separate scripted benchmark.** The [automated search](research/grand/phase5.md) found a schedule that won 94 of 128 games against ordinary Coalition staff and 93 against a one-turn delay. The same four points can yield a [4–1 win](docs/grand.html?history=1&plan=47&seed=2503241318&report=1) or a [4–5 defeat](docs/grand.html?history=1&plan=47&seed=1218498043&report=1). Compare the cohesion charts and take command before the collapse.

**Why did France break?** In the [Phase 2 simulations](research/grand/phase2.md), French collapses fell from 24 to 7 in 24 ordinary staff games, yet the Coalition still won all 24. Compare [a local Guard fallback](docs/grand.html?history=1&plan=0&seed=1005&report=1) with [a blocked one](docs/grand.html?history=1&plan=0&seed=1815&report=1). Expand **At collapse** in the Field report to inspect readiness before retreat.

**How close was a loss?** In [88 matched Waterloo positions](research/grand/phase3.md), holding prevented 16 French collapses. Of 62 pairs decided on points in both games, eight margins worsened and none improved. [Compare the two endings](docs/grand.html?history=1&plan=21&seed=18013&report=1), revisit the warning and take command. The study also corrects the earlier cautious opponent’s order limit.

**Why did France lose Plancenoit?** Across [152 ordinary staff games](research/grand/phase4.md), French formations still had supplies when control failed. An earlier opening kept the village in all 64 fresh games but lost 3–6. [Replay the flag change](docs/grand.html?history=1&plan=34&seed=30016&report=1) or [compare a 4–5 finish](docs/grand.html?history=1&plan=40&seed=30016&report=1).

**Archived Phase 1 experiment.** On seed 10001, [keep holding](docs/grand.html?history=1&edition=sustained&plan=10&seed=10001&report=1), [resume at 20:00](docs/grand.html?history=1&edition=sustained&plan=18&seed=10001&report=1) or [resume at 20:10](docs/grand.html?history=1&edition=sustained&plan=19&seed=10001&report=1). Compare La Haye Sainte in the Field report. The [simulation report](research/grand/universal.md) covers matched replays, timing, historical accuracy and cross-map balance.

The [Waterloo scoring lab](docs/grand/scoring.html) compares alternative rules on 384 recorded games. The [research review](research/grand/scoring.md) connects these experiments to strategy games, AlphaZero, KataGo and AlphaStar. The [v5 logistics experiments](research/grand/logistics.md) introduced carried supplies, command disruption and rear headquarters after the [v4 study](research/grand/strategic.md) exposed a single-headquarters exploit.

The [pilot research notes](research/grand/README.md) include the earlier design sources, 36 baseline matches, 864 follow-up trials and a Python environment. The Decision Lab retains that pilot ruleset for reproducibility. These results use scripted staff. The original 25 battlefields, four continual learning campaigns, trained policies and Qwen experiments remain available in the [research arena](docs/arena.html).

---

## [Learn how a game teaches Qwen](https://www.tylermalka.com/clausewitz-rl/learn.html)

Follow a real board from pixels to reward and a weight update. Two optional primers and eight core lessons cover probability, neural networks, logits, expected value, backpropagation, shared weights, LoRA, the visual projector, continual learning and evaluation. Try the [two-board gradient example](https://www.tylermalka.com/clausewitz-rl/learn.html#shared).

The next seven lessons let you [allocate more games](https://www.tylermalka.com/clausewitz-rl/learn.html#allocation), compare two training objectives, see how precision and calibration affect decisions, and [try all 16 first moves on one board](https://www.tylermalka.com/clausewitz-rl/learn.html#moves).

The final sixteen lessons cover both the `12×12` move-level policy ([inspect Qwen’s move scores](https://www.tylermalka.com/clausewitz-rl/learn.html#spatial) and [step through eight full games](https://www.tylermalka.com/clausewitz-rl/learn.html#autonomy)) and the **`64×64` Clausewitz II v2 / v3.1 / v5 / v6 / v7 / v8** breakthroughs: [auditing Pilot v1’s 3.16× Adam shock](https://www.tylermalka.com/clausewitz-rl/learn.html#grand-audit), the [2D spatial visual pointer](https://www.tylermalka.com/clausewitz-rl/learn.html#spatial-pointer), [full-game GAE & critic baselines](https://www.tylermalka.com/clausewitz-rl/learn.html#ppo-gae), [64×64 baselines & visual ablations](https://www.tylermalka.com/clausewitz-rl/learn.html#grand-baselines), the [3×3 sequential continual-learning matrix](https://www.tylermalka.com/clausewitz-rl/learn.html#continual-maps), [fighting forgetting & PFSP self-play](https://www.tylermalka.com/clausewitz-rl/learn.html#forgetting-fix), [matched controls, selection regression & the 4,096-hex holdout audit](https://www.tylermalka.com/clausewitz-rl/learn.html#controls-holdout), [separating network capacity from random-init exploration](https://www.tylermalka.com/clausewitz-rl/learn.html#capacity-exploration), [breaking the exploration wall with Grand ExIt v5 + KL-PPO](https://www.tylermalka.com/clausewitz-rl/learn.html#expert-iteration), [recurrent temporal belief, super-staff play & causal history scrambling in Grand ExIt v6](https://www.tylermalka.com/clausewitz-rl/learn.html#recurrent-belief), [demo-free super-staff scaling & chronological order memory against deceptive opponents in Grand ExIt v7](https://www.tylermalka.com/clausewitz-rl/learn.html#nonstationary-memory), and [demo-free Waterloo discovery, rhythmic restraint transfer & multi-theater generalization in Grand ExIt v8](https://www.tylermalka.com/clausewitz-rl/learn.html#multitheater-generalization). Try all **66 practice questions** across 33 lessons (progress saves in your browser). Open **Learn** in the local Arena or [download the 21-page 12×12 PDF archive](docs/qwen-learning.pdf).

## Quick Launch (Try It in 30 Seconds)

Clone, install, and start the interactive browser Arena (play as Human vs. AI, or watch AI vs. AI):

```bash
git clone https://github.com/EviLore/clausewitz-rl.git
cd clausewitz-rl
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/clausewitz-arena --port 8767
```

Open in your browser:
- **Clausewitz II** opens at `http://127.0.0.1:8767/`
- **Live Arena (Human vs. AI / AI vs. AI):** `http://127.0.0.1:8767/arena.html` *(zero-install browser demo via GitHub Pages: `docs/arena.html` with built-in JS `TacticalBot`)*
- **Replay Archive (Trained Campaign Replays):** `http://127.0.0.1:8767/index.html`
- **Benchmarks Explorer (All Plots & Elo Tables):** `http://127.0.0.1:8767/benchmarks.html`
- **Full Technical Report:** [`REPORT.md`](REPORT.md)

> **Optional — In the original research arena, play against local `Qwen3-4B` or `Qwen3.5-4B Vision` on Apple Silicon:**
> ```bash
> uv pip install --python .venv/bin/python -e ".[dev,llm,vision]"
> .venv/bin/clausewitz-arena --port 8767 \
>   --llm-model mlx-community/Qwen3-4B-4bit \
>   --vlm-model mlx-community/Qwen3.5-4B-MLX-4bit
> ```

The docked **Command & RL Lab** sits open beside the battlefield by default (collapse/expand anytime with **`R`**) — switch between Human play, `PPO vs Bot`, and `Qwen3 vs VLM` duels in 1 click while inspecting live Critic Value `V(s)`, Policy Entropy `H(π)`, top-3 action probabilities, General Staff `<think>` dispatches, and the 12-commander benchmark leaderboards:

![Digital Kriegsspiel Command & RL Lab — Live Elo Leaderboard & Continual RL Benchmarks](docs/figures/arena_research_lab.png)

---

## Current evaluation protocol

**[Who gets credit for the win?](https://www.tylermalka.com/clausewitz-rl/credit.html)** · [Controlled follow-up study](research/credit/results.md) · [Replay archive](research/data/credit.zip)

We trained two visual Qwen players on the same candidate moves, changing who played the next 1, 3 and 10 decisions when assigning rewards. Training on Qwen’s own follow-ups won **4 of 16** full games, compared with **3** for Champion follow-ups, **1** for Guided and **11** for the matched Champion control. The one-win gap is inconclusive. [Swap the follow-up player](https://www.tylermalka.com/clausewitz-rl/credit.html#follow) and see how the same opening move earned different rewards.

**[Better at one move, worse at a whole game](https://www.tylermalka.com/clausewitz-rl/value.html)** · [Six-stage report](research/value/results.md) · [Game records](research/data/value.zip)

We continued training Qwen from Guided with a value output, adaptive counterfactual simulations and four memory rules. Combined replay and KL anchoring raised the one-move score from **50.78% to 58.59%**. In 32 matched full games its score fell from **37.50% to 10.94%**. Guided remains the stronger baseline. [Inspect the first disagreement](https://www.tylermalka.com/clausewitz-rl/value.html#games) and try giving control back to Champion at different points.

[![Score by number of autonomous moves](docs/data/value.png)](https://www.tylermalka.com/clausewitz-rl/value.html#games)

**[Can Qwen play on unfamiliar ground?](https://www.tylermalka.com/clausewitz-rl/transfer.html)** · [Transfer report](research/transfer/results.md) · [Records](research/data/transfer.zip)

We held 15 of the 25 layouts out of training. Across 240 matched starts, the guided visual policy improved from **36.46% to 45.68%** against Champion when it controlled three moves. Champion scored **48.18%** in the same role. Swapping two terrain colors changed 31 first picks for Guided and 196 for Original. In eight separate games from the opening, Guided won four. [Replay its first win](https://www.tylermalka.com/clausewitz-rl/transfer.html#win). [Inspect all 54 choices at Salamanca](https://www.tylermalka.com/clausewitz-rl/transfer.html?seed=200002030&side=1#position) and see why even 1,728 simulations can leave a learner without a useful preference.

**[What happens when Qwen chooses the moves?](https://www.tylermalka.com/clausewitz-rl/learn.html#spatial)** · [Technical report](research/direct/results.md) · [Protocol](research/direct/protocol.md) · [Recorded games, training metrics and logits](research/data/direct.zip)

Qwen3.5-4B scored every legal move from pixels. On 40 new maps across both seats, the player scored **51.25%** with one Qwen decision, **38.44%** with three, and **56.56%** with Champion playing throughout. We trained the visual projector, language LoRA and a shared scoring layer with game rewards and rehearsal. Qwen also played all 334 friendly decisions in [eight separate full games](https://www.tylermalka.com/clausewitz-rl/learn.html#autonomy), losing all eight.

[![Scores against Champion and a controlled change to the board colors](research/data/direct.png)](https://www.tylermalka.com/clausewitz-rl/learn.html#spatial)

**[Can better rewards teach Qwen when to switch?](https://www.tylermalka.com/clausewitz-rl/learn.html#evidence)** · [Technical report](research/switch/results.md) · [Protocol](research/switch/protocol.md) · [Game and training records](research/data/switch.zip)

The Qwen3.5-4B player trained with continual advantage RL scored **52.88%** against stochastic Champion on 800 new maps (95% interval 51.06% to 54.70%). Always keeping center scored **53.05%**. Calibration got Qwen to switch on 39 of 303 sampled positions. We found no gain over the fixed strategy. [Replay the moves](https://www.tylermalka.com/clausewitz-rl/learn.html#branches) to see how much of each game Champion still plays.

[![Independent reward checks and game scores for two trained players and three controls](research/data/switch.png)](https://www.tylermalka.com/clausewitz-rl/learn.html#evidence)

**[Can Qwen learn to beat Champion?](https://www.tylermalka.com/clausewitz-rl/qwenrl.html)** · [Technical report](research/qwenrl/results.md) · [Protocol](research/qwenrl/protocol.md) · [Game and training records](research/data/qwenrl.zip)

We trained Qwen3.5-4B’s visual projector and language LoRA directly on game rewards. The median switch probability rose from 24.90% to 33.92% on boards where the choices scored differently. Qwen kept the center strategy on all 1,507 eligible test boards and scored 51.23% against Champion (95% interval 49.45% to 52.97%). The fixed strategy earned the same score.

[![Qwen’s preferences and the gameplay test](research/data/qwenrl.png)](https://www.tylermalka.com/clausewitz-rl/qwenrl.html)

**[Which games should a player remember?](https://www.tylermalka.com/clausewitz-rl/priority.html)** · [Technical report](research/priority/results.md) · [Protocol](research/priority/protocol.md) · [New evaluation data](research/data/priority.zip)

When two pairs of training games agreed on a choice, prioritizing that map for replay selected more repeatable decisions. On 800 new maps, the estimated retention difference versus uniform replay was −0.025 percentage points (95% interval −0.226 to +0.180). Explore all 48 memory slots, compare fresh outcomes with training draws, and see which parts of the Qwen pipeline took the most time.

[![Replay selection, independent reward checks and game scores](research/data/priority.png)](https://www.tylermalka.com/clausewitz-rl/priority.html)

**[Does replay preserve mid-game decisions?](https://www.tylermalka.com/clausewitz-rl/midgame.html)** · [Technical report](research/midgame/results.md) · [Protocol](research/midgame/protocol.md) · [Data and decision checkpoints](research/data/midgame.zip)

A Qwen-based player with a 48-map memory and a penalty for changing old predictions flipped 37.42% of its earlier choices, down from 48.59% without replay. The estimated gain in retained game score was 0.32 points (95% interval −0.41 to +1.05). Explore all 24 campaign orders and inspect the turn-three decisions on 640 new maps.

[![Replay, decision changes and score retention in four campaigns](research/data/midgame.png)](https://www.tylermalka.com/clausewitz-rl/midgame.html)

**[Can a vision policy beat Champion?](https://www.tylermalka.com/clausewitz-rl/selector.html)** · [Technical report](research/selector/results.md) · [Protocol](research/selector/protocol.md) · [Replication](research/selector/replication.md) · [Data for offline verification](research/data/selector.zip)

We trained a policy on Qwen3.5-4B visual features and final game rewards across four campaigns. An image-only selector scored 53.09% against Champion, then 49.77% on 960 fresh maps. Fixed center guidance scored 52.34% on those same maps. Inspect all 3,200 held-out openings, compare the five outcomes and trace what each learner retained as the campaigns changed.

[![Two independent tests of visual decision policies against Champion PPO](research/data/selector.png)](https://www.tylermalka.com/clausewitz-rl/selector.html)

**[Does learning the boundary help Qwen play?](https://www.tylermalka.com/clausewitz-rl/relearn.html)** · [Technical report](research/relearn/results.md) · [Protocol](research/relearn/protocol.md) · [Data for offline verification](research/data/relearn.zip)

Training on adjacent columns gave Qwen3.5-4B 13 more correct column-seven answers on each of two independent panels. A small classifier on frozen visual features got 124/128 and 127/128 correct. Across 12,288 game continuations, routing an order to the predicted side showed no game-score gain. Inspect a position and compare the outcomes of all three choices under matched seeds.

[![Qwen column-six and column-seven accuracy alongside the change in game score](research/data/relearn.png)](https://www.tylermalka.com/clausewitz-rl/relearn.html)

**[Why does Qwen miss column seven?](https://www.tylermalka.com/clausewitz-rl/alignment.html)** · [Technical report](research/alignment/results.md) · [Protocol](research/alignment/protocol.md) · [Data for offline verification](research/data/alignment.zip)

On 32 new boards, Qwen3.5-4B located the ring in the first column on the right 7 times. Adding 64 pixels of padding at the edges gave 6 correct. Moving the same pixels to the middle gave **30 correct**. The crossing-trained visual projector amplified a leftward bias. Inspect every board and switch on the vision grid to see what changed.

[![Qwen ring localization with the original image, outer padding and a center gutter](research/data/alignment.png)](https://www.tylermalka.com/clausewitz-rl/alignment.html)

**[Thirty checkpoints, five stubborn mistakes](https://www.tylermalka.com/clausewitz-rl/selective.html)** · [Technical report](research/selective/results.md) · [Protocol](research/selective/protocol.md) · [Data for offline verification](research/data/selective.zip)

All 30 trained checkpoints retained the previous crossing skill and missed the same five ring placements. On 16 fresh boards, Qwen3.5-4B answered “right” correctly 4 times in column seven and 13 times in column eight. The interactive report lets you change the center guide, inspect all 16 boards and compare four replay strategies.

[![Accuracy in columns six, seven and eight](research/data/seventh-column.png)](https://www.tylermalka.com/clausewitz-rl/selective.html)

**[One word exposed seven mistakes](https://www.tylermalka.com/clausewitz-rl/intervention.html)** · [Technical report](research/intervention/results.md) · [Protocol](research/intervention/protocol.md) · [Data for offline verification](research/data/intervention.zip)

After Qwen3.5-4B learned to locate a ring, it missed seven of 128 fresh crossing questions. Each time, changing “right” to “left” restored the correct answer on identical pixels. Rehearsing four old examples preserved all 128 answers. The game-score gain over training on 16 new examples was +0.38 percentage points (95% interval −0.01 to +0.79) in one training sequence.

[![Crossing accuracy for four checkpoints on the same images and prompts](research/data/forgetting.png)](https://www.tylermalka.com/clausewitz-rl/intervention.html#questions)

**[Learning decisions from game outcomes](research/decisions/results.md)** · [Protocol](research/decisions/protocol.md) · [Game and decision logs](research/data/decision-logs.zip)

On 64 fresh test boards the frozen visual projector identified every opening. Choosing among four actions using a table learned from game outcomes scored 61.96% against TacticalBot. The best fixed choice selected on training data scored 62.30%. The paired difference was −0.34 percentage points (95% interval −3.56 to +2.69).

**[Visual grounding roadmap results](research/roadmap/results.md)** · [Follow-up protocol](research/roadmap/protocol.md) · [Reproducible game and training logs](research/data/roadmap-logs.zip)

The locked Qwen3.5 route policy went 15–17 against Qwen3-4B GRPO on 16 natural river boards with both seats played. Training the full projector raised route accuracy from 40/64 to 64/64 and game score against TacticalBot from 60.64% to 63.28% with Champion executing orders. In an exploratory match on the original boards the projector went 13–1–18 against the incumbent. The study found little forgetting across four campaigns that shared the same visual task.

**[First visual study and held-out results](research/grounding-results.md)** · [Protocol](research/grounding-protocol.md) · [Experiment logs](research/data/grounding-logs.zip)

On 16 new boards, matching the map to the position improved the game score by 6.45 percentage points over swapping maps when a sector choice persisted for the whole game. The strongest fixed candidate scored within one point of both models. Training improved route identification by two answers out of 64 on these boards. It did not establish a game-strength gain over frozen Qwen.

See the [paired frozen baseline and visual pilot](research/phase0-results.md), [research review](research/visual-grounding.md) and [audit of the earlier experiments](research/visual-grounding-audit.md). The original leaderboard, figures and training tables below are historical. The old tournament tied side to campaign, the dormant-neuron reset did not write back, and the VLM sampling and rollout protocol could introduce spurious reward differences. Those runs cannot isolate the effects of the projector, continual learning or neuron recycling.

## Historical Research Questions & Key Takeaways

All experiments ran locally on a single **Apple M1 Max (32 GB)** using PyTorch MPS (`num_envs=32`) and Apple MLX (`mlx-lm` / `mlx-vlm`).

| Research Question | Headline Result | Key Takeaway |
| :--- | :--- | :--- |
| **1. Which Continual RL method retains skill best across 4 shifting campaigns?** | **🔁 `Replay PPO`: 49.6% WR**<br/>**🎛 `Doctrine-FiLM`: 47.9% WR** *(3 seeds)* | Both beat 🌱 `Naive PPO` (39.6%) and ⚓ `EWC` (34.2%). Replay minimizes forgetting (`5.0%`); FiLM adapts fastest to unseen doctrines (`+38.3%` FWT). |
| **2. Can hierarchical LLM/VLM Staff + RL Corps beat our hand-crafted heuristic?** | **🧠 `Qwen3-4B GRPO`: 1209.5 Elo**<br/>**👁 `Qwen3.5-4B VLM`: 1010.3 Elo**<br/>*(both beat 🧭 `TacticalBot` = 1000)* | Pairing strategic LLM/VLM General Staff with **`🏆 Champion PPO`** (`63.3%` WR vs. `TacticalBot` across 192g) dethrones `TacticalBot` to #3 and adds **+229 Elo** over standalone neural RL. |
| **3. Did a rendered map help in the historical comparison?** | Six sites, 120 games, **31.7% → 36.7%** | The result varied by site. The five-site subset excluding Wagram gave 26% → 40%. |
| **4. What happened during continual VLM training?** | Vision score fell from 9/16 to 4/16 | Evaluation boards changed between stages. The role of visual forgetting remains open. |

---

## How It Works

### Two-Level *Auftragstaktik* Architecture

Strategic intent (once-per-turn General Staff LLM/VLM) is separated from hex-level execution (masked PPO Corps policy):

```mermaid
flowchart LR
    ENV["12×12 Kriegsspiel Env<br/>4 Campaigns · 25 Battle Sites<br/>Fog of War · Friction · Logistics"]
    BRIEF["Fog-of-War Briefing<br/>+ Rendered Map PNG"]
    STAFF["Strategic General Staff<br/>Qwen3-4B (MLX LoRA-GRPO)<br/>Qwen3.5-4B (MLX VLM)"]
    CORPS["Tactical Corps Executor<br/>HexPolicyNet: Hex-CNN + Transformer<br/>+ FiLM Doctrine Conditioning"]
    ARENA["Live Arena & Research Lab<br/>docs/arena.html · /api/*"]

    ENV -->|"180° Egocentric Obs Tensor"| CORPS
    ENV -->|"Once-per-Turn Intel"| BRIEF
    BRIEF --> STAFF
    STAFF -->|"JSON Order (posture, sector, priority)"| CORPS
    CORPS -->|"Masked 145-Action Pointer Policy"| ENV
    ENV <-->|"Human / AI Play & Live Telemetry"| ARENA
```

### Combined Arms & Sequential Campaigns

| Icon | Code | Formation | Role & Clausewitzian Mechanic |
| :---: | :---: | :--- | :--- |
| <img src="docs/icons/inf.svg" width="24" height="24" alt="INF" /> | **`INF`** | **Line Infantry** | Holds ground; `HOLD` forms **Infantry Square (*Le Carré*)** (`0.45×` vs. Cavalry, `1.45×` vulnerable to Artillery). |
| <img src="docs/icons/cav.svg" width="24" height="24" alt="CAV" /> | **`CAV`** | **Heavy Cuirassiers** | Open-ground shock & **Pursuit** (`1.45×` vs. Shaken troops `< 30%` morale, `1.60×` vs. Artillery); penalized in woods. |
| <img src="docs/icons/art.svg" width="24" height="24" alt="ART" /> | **`ART`** | **Gribeauval Artillery** | Range `2–4` (`+1` on Ridges); shatters Squares & morale; requires forward spotting at range `≥ 3`. |
| <img src="docs/icons/hus.svg" width="24" height="24" alt="HUS" /> | **`HUS`** | **Hussar Vedettes** | Fast recon piercing **Fog of War** (vision `4–5`), spotting concealed woods units & Artillery targets, raiding Magazines. |
| <img src="docs/icons/tir.svg" width="24" height="24" alt="TIR" /> | **`TIR`** | **Tirailleurs / Jäger** | Loose-order skirmishers thriving in woods & villages (`1.25–1.45×` bonus, move cost `1`) with range-2 fire. |

| Stage | Campaign | Operational Shift |
| :---: | :--- | :--- |
| **C1** | **`schwerpunkt`** *(1805 Open Maneuver)* | Rolling plains & heights; low friction (`4%`), long supply reach (`9` hex), Heavy Cavalry + Artillery mass. |
| **C2** | **`kleinkrieg`** *(Villages & Squares)* | `44%` cover (`0.45×` def); Cavalry stalls (`0.40×` atk, cost `3`); Squares & Tirailleurs dominate. |
| **C3** | **`nebel_vedettes`** *(1806 Deep Fog)* | `-1` base vision, heavy morale shock (`1.40×`), lethal flanks (`1.40×`) & pursuit (`1.60×`). |
| **C4** | **`kulminationspunkt`** *(1812 Winter)* | Severe courier Friction (`18%`), short Culminating Point (`4` hex), brutal out-of-supply attrition. |

### Play all 25 maps

Each campaign supports all 25 layouts. The original ten remain the training pool for `--board-shape random`. Use `--board-shape random_all` for all 25, or pass a site key such as `quatre_bras`. The Arena offers both random pools and lets you pick any site directly.

**Original ten** · Austerlitz, Somosierra, Waterloo, Borodino, Aspern-Essling, Berezina, Friedland, Leipzig, Jena-Auerstedt and Wagram.

**Fifteen transfer maps** · The [transfer study](research/transfer/protocol.md) reserves these for evaluation. Each borrows a terrain feature from a real battle or siege. The symmetric hex geometry, landmarks and seeded terrain are game designs. Select a title to play or follow its source to explore the history.

| Play in the Arena | Year | Terrain inspiration | History |
| --- | --- | --- | --- |
| [Lodi](https://www.tylermalka.com/clausewitz-rl/arena.html?site=lodi) | 1796 | A narrow bridge over the Adda connects two broad banks. | [Source](https://www.napoleon.org/en/magazine/places/lodi-2) |
| [Arcole](https://www.tylermalka.com/clausewitz-rl/arena.html?site=arcole) | 1796 | The marshes by the Alpone become two raised paths that meet on a short crossing. | [Source](https://www.napoleon-series.org/military-info/virtual/c_arcola.html) |
| [Rivoli](https://www.tylermalka.com/clausewitz-rl/arena.html?site=rivoli) | 1797 | A stepped edge and a ridge trace the rim of the plateau over the Adige. | [Source](https://empirenapoleon.com/en/batailles/rivoli) |
| [Pyramids](https://www.tylermalka.com/clausewitz-rl/arena.html?site=pyramids) | 1798 | A long open strip runs beside a curved boundary inspired by the Nile at Embabeh. | [Source](https://empirenapoleon.com/en/batailles/pyramides) |
| [Marengo](https://www.tylermalka.com/clausewitz-rl/arena.html?site=marengo) | 1800 | Short gaps across the plain suggest bends in the Fontanone stream. | [Source](https://empirenapoleon.com/en/batailles/marengo) |
| [Eylau](https://www.tylermalka.com/clausewitz-rl/arena.html?site=eylau) | 1807 | Two open patches stand for frozen ponds between parallel ridges. | [Source](https://empirenapoleon.com/en/batailles/eylau) |
| [Vimeiro](https://www.tylermalka.com/clausewitz-rl/arena.html?site=vimeiro) | 1808 | A coastal ridge stretches from the edge of the board towards Vimeiro. | [Source](https://peninsularwar.org/vimeiro.htm) |
| [Corunna](https://www.tylermalka.com/clausewitz-rl/arena.html?site=corunna) | 1809 | A ridge runs down to a pocket of village cover inspired by Elviña. | [Source](https://www.peninsularwar.org/coruna.htm) |
| [Talavera](https://www.tylermalka.com/clausewitz-rl/arena.html?site=talavera) | 1809 | A hill on one side of a broad field becomes a raised spur on each half. | [Source](https://durhamrecordoffice.org.uk/catalogue-item/?ImagesOnly=&ItemID=169785&PageNum=53&Variations=) |
| [Buçaco](https://www.tylermalka.com/clausewitz-rl/arena.html?site=busaco) | 1810 | A continuous diagonal crest recalls the long Buçaco ridge. | [Source](https://collection.nam.ac.uk/detail.php?acc=1951-02-36--1) |
| [Salamanca](https://www.tylermalka.com/clausewitz-rl/arena.html?site=salamanca) | 1812 | Two compact patches of high ground recall the twin Arapiles hills. | [Source](https://www.nam.ac.uk/explore/battle-salamanca) |
| [Badajoz](https://www.tylermalka.com/clausewitz-rl/arena.html?site=badajoz) | 1812 | The fortified city on the Guadiana inspires two angular enclosures with narrow gates. | [Source](https://www.napoleon-series.org/military-info/battles/1812/Peninsula/Badajoz/c_salaberry.html) |
| [Dresden](https://www.tylermalka.com/clausewitz-rl/arena.html?site=dresden) | 1813 | Blocks of urban cover follow a bend inspired by the Elbe through Dresden. | [Source](https://www.historyofwar.org/articles/battles_dresden_26_aug.html) |
| [Quatre Bras](https://www.tylermalka.com/clausewitz-rl/arena.html?site=quatre_bras) | 1815 | Two intersecting strips of open ground mark the crossroads at Quatre Bras. | [Source](https://www.napoleon-series.org/military-info/battles/1815/hundred/c_chapter3.html) |
| [Ligny](https://www.tylermalka.com/clausewitz-rl/arena.html?site=ligny) | 1815 | Small patches of cover mark a chain of villages along a winding brook. | [Source](https://www.napoleon-empire.org/en/battles/ligny.php) |

---

## Meet the 12 Commanders

Every commander in our benchmarks and live Arena belongs to one of four clear families:

### 1. Heuristic Reference Baselines (Non-Learned)
- 🎲 **`RandomBot`**: Uniformly samples any legal move, attack, or `HOLD` order. Serves as a lower-bound sanity check.
- 🧭 **`TacticalBot` *(1000 Elo Reference Anchor)***: Hand-crafted Napoleonic combined-arms heuristic—advances on objectives, forms Infantry Squares against nearby Cavalry, screens with Hussars, and targets high-expected-damage flanks. Serves as the fixed training opponent and the `1000 Elo` tournament calibration anchor.

### 2. Neural Continual RL Policies (`HexPolicyNet` + PPO)
All five share the exact same from-scratch PyTorch neural architecture—a **Residual Hex-CNN + 2-layer Transformer** over all 144 hexes with an invalid-action-masked 145-action pointer head—trained sequentially on Campaigns `C1 → C2 → C3 → C4` with PPO. They differ **only** in how they combat catastrophic forgetting and loss of plasticity:
- 🌱 **`Naive PPO`**: Plain sequential PPO with no continual-learning mechanism. Measures baseline forgetting when campaign rules shift.
- 🔁 **`Replay PPO` *(Episodic Experience Replay)***: Mixes live rollouts from previously completed campaigns back into current-campaign training so earlier doctrines stay sharp.
- ⚓ **`EWC + KL PPO` *(Elastic Weight Consolidation + Policy KL Anchor)***: Estimates which weights were critical on past campaigns (diagonal Fisher information) and penalizes moving them, paired with a KL penalty toward past action distributions. Tests classic weight-rigidity CL in RL.
- 🧬 **`CBP / S&P PPO` *(Continual Backprop / ReDo + Shrink-and-Perturb)***: Targets *loss of plasticity* rather than forgetting—periodically finds "dormant" neurons whose activations have died (`ReDo` / *Nature* 2024 Continual Backprop) and resets them, plus gently shrinks and perturbs weights between campaigns.
- 🎛 **`Doctrine-FiLM PPO` *(Feature-wise Linear Modulation + Replay + KL)***: Feeds the active campaign's 30-dimensional Clausewitzian briefing vector (friction rate, cover defense, supply range, roster, etc.) into **FiLM** layers that scale and shift (`γ·h + β`) the spatial board features—allowing a single shared network to adapt its tactical posture on cue when the campaign doctrine changes, combined with replay and gentle KL anchoring.

### 3. Generalization, Self-Play & Champion RL Variants
- 🏆 **`Champion PPO (FiLM + Replay + League)`**: Two-stage AlphaGo/AlphaStar-style neural commander (`HexPolicyNet`, `d=128`, 3 Transformer layers, FiLM doctrine conditioning): Stage 1 distills multi-doctrine combined-arms fundamentals across all 4 campaigns × 10 battle sites (`46.9%` WR vs. `TacticalBot`), then Stage 2 runs **KL-safe trust-region PPO** (`target_kl=0.015`, Cosine LR, soft teacher KL anchor, WR-gated Self-Play League) to surpass its teacher—hitting **`63.3%` WR across 192 games** (`70.8%` *Schwerpunkt*, `66.7%` *Kleinkrieg*, `61.5%` *Nebel*, `54.2%` *Kulminationspunkt*; **`+16.4%`** pure RL gain over Stage-1 distillation).
- 🗺 **`Doctrine-FiLM PPO (10-Sites)`**: Identical `Doctrine-FiLM PPO` architecture, but trained with domain randomization across **all 10 battle-site geometries** (`--board-shape random`) instead of only 12×12 *Austerlitz*—testing spatial generalization to rivers, bridges, and mountain gorges.
- 🏟 **`Doctrine-FiLM PPO (League)`**: Cold-start **Self-Play League** variant trained 50% against `TacticalBot` and 50% against a rolling pool of frozen past snapshots of itself across all 10 sites—testing whether early self-play strengthens or dilutes learning under a fixed 60-update budget.

### 4. Hierarchical Open-Weight LLM & Vision-Language Commanders (*Auftragstaktik*)
Rather than asking an LLM to pick raw hex coordinates on every unit micro-step, these commanders mirror Prussian mission-type command: once per turn, the model reads a Fog-of-War intelligence briefing and issues a structured JSON operational directive (`posture`, `sector`, `priority`, plus `<think>` reasoning), which biases the action logits of the underlying **`🏆 Champion PPO`** Corps executor:
- 🧠 **`Qwen3-4B GRPO (Base-KL)` *(plus `Qwen3-1.7B` scaling study)***: Open-weight 4B language model post-trained locally on Apple Silicon via **MLX LoRA-GRPO** (Group Relative Policy Optimization on verifiable wargame rollouts) with zero-memory **Base+Prior KL anchoring**—simultaneously tethering the LoRA adapter to the pretrained base model (preventing alignment collapse) and the prior campaign's adapter (preventing forgetting).
- 👁 **`Qwen3.5-4B Vision VLM`**: Open-weight 4B multimodal Vision-Language Model (`mlx-vlm`) that sees a **rendered top-down Fog-of-War hex map PNG** alongside the text briefing every turn—evaluated zero-shot (Elo tournament & 120-game choke-point ablation) and post-trained across all 4 campaigns via **Continual VLM-GRPO**.

---

## Detailed Experimental Results

> **Quick Metric Glossary:**
> **Final Avg WR** = mean win rate across all 4 campaigns *after* finishing Campaign 4 · **Immediate WR** = win rate on each campaign right after training on it · **BWT (Backward Transfer)** = change in earlier campaigns after learning later ones (`+` = improved, `-` = forgot) · **Forgetting** = average drop from each campaign's peak win rate · **FWT (Forward Transfer)** = zero-shot boost on unseen campaigns vs. untrained baseline · **Dormant (C4)** = % of dead `ReDo` FFN neurons after Campaign 4 · **Bradley-Terry Elo** = order-independent tournament skill rating (`+100 Elo ≈ 64%` expected win rate).

### 1. Cross-Paradigm Round-Robin Elo Tournament

- The historical tournament alternated sides while cycling through four campaigns. The new schedule plays both seats on the same world before moving to the next campaign.
- **Result:** **Both hierarchical LLM/VLM commanders dethroned 🧭 `TacticalBot` (`1000 Elo` → #3)!** **`🧠 Qwen3-4B GRPO (Base-KL)`** dominated at **`1209.5 Elo` (`86.4%` WR, `38W–6L`)**, beating `TacticalBot` `3–1` and adding **`+229.2 Elo`** over its standalone **`🏆 Champion PPO`** Corps (`980.3 Elo`, `5–3` vs. `TacticalBot` in tournament and `63.3%` WR over 192 out-of-sample games). **`👁 Qwen3.5-4B Vision VLM`** took **#2 at `1010.3 Elo` (`65.9%` WR)**.

| Rank | Commander | Paradigm | Elo | Overall WR | W-D-L |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **1** | **🧠 `Qwen3-4B GRPO (Base-KL)`** | **Hierarchical LLM Staff → Champion PPO** | **1209.5** | **86.4%** | **38-0-6** |
| **2** | **👁 `Qwen3.5-4B Vision VLM`** | **Hierarchical Vision VLM → Champion PPO** | **1010.3** | **65.9%** | **29-0-15** |
| **3** | 🧭 `TacticalBot` | Heuristic Anchor | **1000.0** | 67.5% | 54-0-26 |
| **4** | **🏆 `Champion PPO (FiLM+Replay+League)`** | **Distill → KL-Safe League RL (10-Site)** | **980.3** | **65.0%** | **52-0-28** |
| 5 | 🧬 `CBP / S&P PPO` | Neural Continual RL (ReDo) | 937.4 | 59.4% | 47-1-32 |
| 6 | 🔁 `Replay PPO` | Neural Continual RL (Replay) | 881.5 | 51.9% | 41-1-38 |
| 7 | 🌱 `Naive PPO` | Sequential PPO Baseline | 867.5 | 50.0% | 40-0-40 |
| 8 | 🎛 `Doctrine-FiLM PPO` | Neural Continual RL (FiLM) | 858.2 | 48.8% | 39-0-41 |
| 9 | 🗺 `Doctrine-FiLM PPO (10-Sites)` | Multi-Shape Continual RL | 839.3 | 46.2% | 37-0-43 |
| 10 | ⚓ `EWC + KL PPO` | Neural Continual RL (EWC) | 810.4 | 42.5% | 34-0-46 |
| 11 | 🏟 `Doctrine-FiLM PPO (League)` | Cold-Start Self-Play League | 790.5 | 40.0% | 32-0-48 |
| 12 | 🎲 `RandomBot` | Uniform Legal Random | -345.5 | 0.0% | 0-0-80 |

> The historical 229.2 Elo gap compares two complete systems. It cannot isolate the effect of learned choices from the order bias or the evaluation schedule.

![Round-Robin Bradley-Terry Elo Leaderboard](docs/figures/elo_leaderboard.png)

---

### 2. 3-Seed × 5-Method Neural Continual RL Benchmark

- **Setup:** Sequential training (`C1 → C2 → C3 → C4`) across **3 seeds (`42, 43, 44`, 15 runs ≈ 7.4M steps)** vs. `TacticalBot` (`60` updates × `2,048` steps/campaign, `num_envs=32`, 20 eval games/campaign).
- **Result:** **`Replay PPO`** achieved the highest final retention (`0.496 ± 0.075`) and lowest forgetting (`0.050 ± 0.071`); **`Doctrine-FiLM PPO`** achieved the highest immediate mastery (`0.442 ± 0.012`) and forward transfer (`+0.383 ± 0.119`); **`EWC + KL PPO`** suffered negative backward transfer (`-0.050`).

| Method | Final Avg WR | Immediate WR | BWT | Forgetting | Forward Transfer | Dormant (C4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **🔁 `replay_ppo`** | **0.496 ± 0.075** | 0.412 ± 0.077 | **+0.111 ± 0.119** | **0.050 ± 0.071** | +0.317 ± 0.041 | 36.5 ± 4.9% |
| **🎛 `doctrine_conditioned_ppo`** | **0.479 ± 0.091** | **0.442 ± 0.012** | +0.050 ± 0.106 | 0.078 ± 0.069 | **+0.383 ± 0.119** | 32.7 ± 6.2% |
| 🧬 `cbp_ppo` | 0.429 ± 0.024 | 0.350 ± 0.044 | +0.105 ± 0.091 | 0.072 ± 0.051 | +0.278 ± 0.070 | 37.5 ± 1.3% |
| 🌱 `naive_ppo` | 0.396 ± 0.072 | 0.346 ± 0.056 | +0.067 ± 0.167 | 0.072 ± 0.067 | +0.300 ± 0.027 | 39.6 ± 2.9% |
| ⚓ `ewc_kl_ppo` | 0.342 ± 0.041 | 0.379 ± 0.016 | -0.050 ± 0.036 | 0.100 ± 0.024 | +0.289 ± 0.091 | **32.2 ± 1.8%** |

![Continual RL Metrics Comparison (3-Seed Mean ± Std)](docs/figures/cl_metrics_comparison.png)

<details>
<summary><b>View 4×4 Campaign Matrices, Plasticity Curves, &amp; 10-Site Spatial Generalization</b></summary>

![4x4 Campaign Win-Rate Matrices](docs/figures/win_rate_matrices.png)
![Sequential Learning and Neural Plasticity](docs/figures/plasticity_and_learning.png)
![Spatial Generalization Across 10 Historical Battle Sites](docs/figures/spatial_generalization_10sites.png)

</details>

---

### 3. Open-Weight MLX LoRA-GRPO (`Qwen3-1.7B` & `Qwen3-4B`)

- **Setup:** Sequential 4-campaign LoRA-GRPO across randomized 10 battle sites with verifiable wargame rollout rewards and strict format gating.
- **Result:** `Qwen3-1.7B` jumped **+20.8%** (`0.250 → 0.458`). On stronger zero-shot `Qwen3-4B` (`0.500`), naive GRPO eroded prior-campaign skill (`0.333`), while zero-memory **Base+Prior KL anchoring (`base_kl_grpo`)** cut forgetting 3–5× (`0.056`) and recovered to **`0.417`** with `100%` valid JSON orders.

| Open-Weight Model & Method | Zero-Shot WR | Final Avg WR | Immediate WR | BWT | Forgetting | FWT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-1.7B-4bit` (`naive_grpo`) | 0.250 | **0.458** | 0.417 | +0.056 | 0.167 | **+0.167** |
| `Qwen3-1.7B-4bit` (`kl_anchored_grpo`) | 0.250 | 0.375 | **0.458** | -0.111 | 0.111 | **+0.167** |
| `Qwen3-4B-4bit` (`zero-shot base`) | **0.500** | **0.500** | — | — | — | — |
| `Qwen3-4B-4bit` (`naive_grpo`, gated) | 0.500 | 0.333 | 0.292 | +0.056 | 0.167 | -0.278 |
| **`Qwen3-4B-4bit` (`base_kl_grpo`, gated)** | 0.500 | **0.417** | 0.333 | **+0.111** | **0.056** | -0.222 |
| `Qwen3-4B-4bit` (`outcome_base_kl_grpo`, full-ep) | 0.500 | 0.375 | 0.333 | +0.056 | 0.333 | **0.000** |

<details>
<summary><b>View Qwen3-4B &amp; Qwen3-1.7B MLX LoRA-GRPO Comparison Plots</b></summary>

![Qwen3-4B MLX LoRA-GRPO Continual RL](docs/figures/qwen3_4b_grpo_comparison.png)
![Qwen3-1.7B MLX LoRA-GRPO Continual RL](docs/figures/llm_grpo_comparison.png)

</details>

---

### 4. Vision-Language Strategy & Continual VLM-GRPO (`Qwen3.5-4B`)

- **Setup:** Controlled comparison of **Rendered Fog-of-War Hex Map PNG + Text** vs. **Text-Only** on identical `Qwen3.5-4B-MLX-4bit` weights—both zero-shot (120 games across 6 topologies) and under 4-campaign Continual LoRA-GRPO (frozen `vision_tower` + per-completion gradient accumulation).
- The six-site comparison recorded 19 text wins and 22 vision wins out of 60 per mode. The continual runs below used four games per campaign and different evaluation seeds across stages. The small samples and sampling issues prevent causal conclusions.

| `Qwen3.5-4B-MLX-4bit` Experiment | Text-Only | Vision + Text (Baseline) | Vision + Text (Grounded Top-4 + Replay) |
| :--- | :---: | :---: | :---: |
| **All six sites (120 games, zero-shot)** | 31.7% | **36.7%** | — |
| **Five sites excluding Wagram (100 games)** | 26.0% | 40.0% | — |
| **Four campaigns, random sites, initial score** | 31.2% | 56.2% | 56.2% |
| **4-Campaign Continual GRPO — Immediate Avg WR** | 25.0% | 25.0% | **37.5%** *(+12.5%)* |
| **4-Campaign Continual GRPO — Final Post-C4 WR** | **37.5%** | 25.0% | 25.0% |

![Qwen3.5-4B Continual Vision-Language GRPO vs Text-Only Control](docs/figures/vlm_continual_grpo_comparison.png)

<details>
<summary><b>View 120-Game Zero-Shot Vision vs. Text-Only Choke-Point Ablation Plot</b></summary>

![Qwen3.5-4B Vision vs Text-Only Ablation](docs/figures/vision_ablation.png)

</details>

---

## Reproducing Experiments & Repository Map

<details>
<summary><b>CLI Commands for Tests, Benchmarks, League PPO, MLX GRPO, VLM-GRPO &amp; Elo</b></summary>

```bash
# Run unit test suite
.venv/bin/pytest -v

# 3-seed x 5-method Neural Continual RL benchmark (MPS / CUDA / CPU)
.venv/bin/clausewitz-benchmark --seeds 42 43 44 --updates-per-theater 60 --num-envs 32 --eval-games 20

# Self-Play League PPO across all 10 randomized historical battle sites
.venv/bin/clausewitz-train --method doctrine_conditioned_ppo --opponent league --board-shape random --save-suffix league

# Open-weight Qwen3-4B MLX LoRA-GRPO with Base+Prior KL anchoring
.venv/bin/python -m clausewitz.llm.grpo_cl \
  --model mlx-community/Qwen3-4B-4bit --method base_kl_grpo --board-shape random --lr 5e-6

# Continual Vision-Language GRPO on Qwen3.5-4B (add --no-vision for Text-Only control)
.venv/bin/python -m clausewitz.llm.vlm_grpo_cl \
  --model mlx-community/Qwen3.5-4B-MLX-4bit --method outcome_base_kl_grpo --board-shape random

# Cross-paradigm Round-Robin Bradley-Terry Elo Tournament
.venv/bin/clausewitz-elo --games-per-pair 8 --llm-games-per-pair 8 --board-shape random --include-llm --include-vlm
```

</details>

<details>
<summary><b>Repository Structure &amp; BibTeX Citation</b></summary>

```text
clausewitz-rl/
├── clausewitz/
│   ├── game.py, doctrine.py, maps.py, hexgrid.py, obs.py, opponents.py
│   ├── rl/          # HexPolicyNet (Hex-CNN + Transformer + FiLM) & vectorized PPO / League
│   ├── cl/          # Naive, Replay, EWC+KL, CBP/ReDo, Doctrine-FiLM & BWT/FWT/Forgetting
│   ├── llm/         # Prompting, Auftragstaktik Commander, MLX LoRA-GRPO & VLM Continual GRPO
│   ├── train.py, benchmark.py, elo.py, replay.py, server.py
├── docs/
│   ├── arena.html       # Interactive Digital Kriegsspiel Live Arena & Research Lab
│   ├── index.html       # Static Replay Archive viewer (GitHub Pages ready)
│   ├── benchmarks.html  # Static Benchmarks & Scientific Findings showcase
│   └── figures/         # Publication-ready figures & Arena screenshots
└── tests/               # 22 unit tests
```

```bibtex
@software{malka2026clausewitz_rl,
  author  = {Malka, Tyler},
  title   = {clausewitz-rl: Continual Reinforcement Learning, Open-Weight MLX LoRA-GRPO, and Vision-Language Strategy in a Digital Kriegsspiel},
  year    = {2026},
  url     = {https://github.com/EviLore/clausewitz-rl}
}
```

</details>

---

<sub>© 2026 Tyler Malka. All rights reserved.</sub>
