(() => {
  "use strict";
  const $ = (id) => document.getElementById(id),
    { Campaign, types, modes, active } = GrandGame;
  const paths = {
    help: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M9 9a3 3 0 1 1 4 3q-1 1-1 2M12 17h.1",
    menu: "M3 5h18M3 12h18M3 19h18",
    close: "M5 5l14 14M19 5L5 19",
    up: "M6 15l6-6 6 6",
    down: "M6 9l6 6 6-6",
    army: "M3 20v-3q0-4 5-4t5 4v3zM11 7a3 3 0 1 1-6 0 3 3 0 1 1 6 0M15 5a3 3 0 1 1 0 6M16 13q5 0 5 4v3h-5",
    log: "M4 3h16v18H4zM8 3v18M11 8h5M11 12h5",
    layers: "M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5",
    mute: "M3 9h4l5-5v16l-5-5H3zM16 10l5 5m0-5-5 5",
    sound: "M3 9h4l5-5v16l-5-5H3zM16 8q4 4 0 8M19 5q7 7 0 14",
    plus: "M4 12h16M12 4v16",
    minus: "M4 12h16",
    fit: "M3 9V3h6M15 3h6v6M21 15v6h-6M9 21H3v-6",
    focus: "M20 12a8 8 0 1 1-16 0 8 8 0 1 1 16 0M12 1v6M12 17v6M1 12h6M17 12h6",
    undo: "M4 4v7h7M4 11c3-9 17-6 16 2q0 6-8 6",
    march: "M3 12h17m-7-7 7 7-7 7M4 7l5 5-5 5",
    press: "M3 19l9-8 9 8M3 12l9-8 9 8",
    screen: "M2 12Q12-2 22 12Q12 26 2 12M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0",
    reserve: "M4 4h16v16H4ZM9 8v8M15 8v8",
    withdraw: "M21 12H4M10 5l-7 7 7 7",
    rally: "M5 22V3q4-2 8 0t8 0v11q-4 2-8 0t-8 0",
    hold: "M12 2l8 3v7q0 6-8 10-8-4-8-10V5z",
    arrow: "M9 5l7 7-7 7",
    crown: "M3 6l5 5 4-8 4 8 5-5-2 11H5zM6 21h12",
    Damp: "M12 2C11 5 5 11 5 15a7 7 0 0 0 14 0C19 11 13 5 12 2Z",
    Cloud: "M6 18a4 4 0 0 1-1-8A7 7 0 0 1 18 9a4.5 4.5 0 0 1 0 9z",
    Rain: "M6 14a4 4 0 0 1-1-8A7 7 0 0 1 18 6a4 4 0 0 1 0 8zM8 17l-1 3M13 17l-1 3M18 17l-1 3",
    Mist: "M3 6h14M8 10h14M2 14h14M6 18h14",
    Fair: "M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 1v3M12 20v3M20 12h3M1 12h3M4 4l2 2M18 18l2 2M4 20l2-2M18 6l2-2",
  };
  const ico = (k) =>
    `<svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${paths[k]}"/></svg>`;
  for (const b of document.querySelectorAll("[data-icon]")) {
    b.innerHTML = ico(b.dataset.icon);
    b.setAttribute("aria-label", b.title);
  }
  const cap = (t) => t[0].toUpperCase() + t.slice(1);
  const tips = {
    march: "Advance at normal pace",
    press: "Push faster with more effort in contact",
    screen: "Extend sight by two hexes",
    rally: "Stop to recover morale and reduce fatigue",
    hold: "Hold ground and recover. Supplied defenders take less damage.",
    reserve: "Stay ready and exempt this command from delegation",
    withdraw: "Choose a destination to disengage with reduced contest strength",
  };
  const ui = { click },
    v = new BattleView(ui),
    dlg = $("dialog"),
    key = "clausewitz-grand-v7";
  let g,
    side,
    spec,
    undo,
    folded = innerWidth < 741 || innerHeight < 570,
    sound = false,
    audio,
    timer;
  function tone(freq = 280) {
    if (!sound || !window.AudioContext) return;
    audio ??= new AudioContext();
    const osc = audio.createOscillator(),
      a = audio.createGain();
    osc.frequency.value = freq;
    osc.connect(a);
    a.connect(audio.destination);
    a.gain.value = 0.058;
    a.gain.exponentialRampToValueAtTime(0.0001, audio.currentTime + 0.19);
    osc.start();
    osc.stop(audio.currentTime + 0.2);
  }
  function notice(t) {
    $("notice").textContent = t;
    $("notice").hidden = false;
    clearTimeout(timer);
    timer = setTimeout(() => ($("notice").hidden = true), 3400);
  }
  const phases = GrandAtlas.Waterloo.phases;
  const archive = new Map();
  const switchesByTurn = new Map();
  const staffPlans = [
    ["staff", "staff"],
    ["restricted", "staff"],
    ["timed", "staff"],
    ["protect", "staff"],
    ["protect", "protect"],
    ["recover", "staff"],
    ["recover", "protect"],
    ["timed", "protect"],
    ["recover", "recover"],
    ["protect", "recover"],
    ["recover", "historical"],
    ["protect", "historical"],
    ["recover", "protect", 103],
    ["recover", "protect", 105],
  ];
  const comparisons = [
    "Historical orders",
    "Reille redirected",
    "Wellington responds",
    "Eastern split",
    "Papelotte response",
    "Split vs staff",
    "Both delegate",
    "Skip enemy HQ",
    "Hold at turn 40",
    "Hold when wavering",
    "Both protect cohesion",
    "Regroup and capture",
    "Regroup vs cautious staff",
    "Timed vs cautious staff",
    "Both regroup and capture",
    "Hold vs regroup",
    "Regroup vs history",
    "Hold vs history",
    "Resume at 20:00 vs cautious staff",
    "Resume at 20:10 vs cautious staff",
  ];
  const query = new URLSearchParams(location.search);
  const firstStudy = comparisons.length;
  const study = [];
  const budgetAudit = new Map();
  const villagePlans = new Map();
  const cyclePlans = new Map();
  if (query.get("edition") !== "sustained") {
    for (const army of ["France", "Anglo-Allied"]) {
      for (const [plan, name] of Object.entries(Recovery.plans)) {
        study.push({ army, plan });
        comparisons.push(army + " · " + name);
      }
    }
    for (const [plan, name] of Object.entries(Recovery.assignments)) {
      study.push({ army: "France", plan });
      comparisons.push(name);
    }
    budgetAudit.set(comparisons.length, "protect");
    comparisons.push("Both protect cohesion · corrected");
    budgetAudit.set(comparisons.length, "recover");
    comparisons.push("Regroup vs cautious staff · corrected");
    for (const [key, spec] of Object.entries(Plancenoit.plans)) {
      villagePlans.set(comparisons.length, key);
      comparisons.push("Plancenoit · " + spec.label);
    }
    const candidates = CyclePresets.alternatives(CycleFinalist);
    const labels = {
      discovery: "First winning plan",
      selected: "Search finalist",
      block: "One long block",
      continuous: "Continuous Press",
      hold: "Keep holding",
    };
    for (const [id, label] of Object.entries(labels)) {
      cyclePlans.set(comparisons.length, { label, plan: candidates[id] });
      comparisons.push("Policy search · " + label);
    }
    for (const item of [
      { label: "Finalist · late Coalition", plan: CycleFinalist, late: true },
      { label: "Challenger", plan: CycleFollowup.challenger },
      { label: "Challenger · late Coalition", plan: CycleFollowup.challenger, late: true },
      { label: "Cohesion feedback", plan: CycleFollowup.feedback },
    ]) {
      cyclePlans.set(comparisons.length, item);
      comparisons.push("Policy search · " + item.label);
    }
  }
  const selectedStudy = () => study[comparison - firstStudy];
  let comparison =
    Object.hasOwn(comparisons, query.get("plan")) && Number.isInteger(+query.get("plan"))
      ? +query.get("plan")
      : 0;
  let guideSeed =
    /^\d{1,10}$/.test(query.get("seed")) && +query.get("seed") <= 4294967295 ? +query.get("seed") : 1815;
  function choosePlan() {
    return `<h3>Compare orders</h3>
    <details><summary>How the plans differ</summary><p>Keep the clock and switch plans. Reille can redirect his Hougoumont orders to Mont-Saint-Jean, the Anglo-Allied supply base. In the third plan Wellington also sends the reserve to recover it when the flag changes hands.</p>
    <p>In the eastern split, I, II, III and IV go to Papelotte. VI, Guard, Guard horse and Light horse go to Plancenoit. France issues eight orders over two turns. Compare that opening against the timetable, a reserve response to losing Papelotte, or adaptive Coalition staff.</p>
    <p>Both delegate uses ordinary staff. The older Hold and Regroup plans skip orders targeting the enemy headquarters. Test switching to Hold at 14:45 or when the army first wavers. With cautious staff, each Coalition army also switches independently when wavering. Regroup and capture waits 30 minutes after the army switches, then allows one ready formation per corps to try to claim a nearby objective.</p>
    ${g.recovery ? "<p>The older cautious opponent can leave Prussian orders unused when another army holds. In the recovery study, change one army at its first warning. Resume releases wavering formations to ordinary staff review. Critical rest and individual checks still apply. The delay plan holds for six turns first. Guard plans change one French assignment from the opening or the warning.</p><p>The Plancenoit study compares starting orders, a 14:00 switch and different start times for La Haye Sainte. The Coalition always uses ordinary staff. Revisit a marked moment from the final report to take command.</p><p>Use historical orders on seed 1005 to see a local Guard fallback. Seed 1815 shows a blocked fallback. Open the collapse details to compare readiness.</p>" : ""}
    <p>Try Both protect cohesion. Then allow France to resume at 20:00 or 20:10 after regrouping. Compare the final six columns in the report. A newly secured objective needs four checks by 20:30.</p></details>
    <div class="options planPicker"><label>Plan<select id="comparison">${comparisons.map((s, i) => `<option value="${i}" ${i === comparison ? "selected" : ""}>${s}</option>`).join("")}</select></label>
    <label>Seed<input type="number" id="guideSeed" min="0" max="4294967295" required value="${guideSeed}"></label></div>
    ${btn("comparePlan", "Replay to " + g.clock(g.turn + Number(g.done)))}`;
  }
  let guiding = new URLSearchParams(location.search).has("history"),
    branch = false;
  function guideTurn(turn, seat = side) {
    turn = Math.max(1, Math.min(109, turn));
    const first = archive.size === 0;
    if (first) {
      archive.set(
        1,
        new Campaign({
          seed: guideSeed,
          edition: query.get("edition") === "sustained" ? "sustained" : "campaign",
        }).save(),
      );
      switchesByTurn.clear();
    }
    const startTurn = Math.max(...[...archive.keys()].filter((t) => t <= turn));
    g = Campaign.restore(archive.get(startTurn));
    const switches = { ...switchesByTurn.get(startTurn) };
    while (!g.done && g.turn < turn) {
      const w = GrandAtlas.Waterloo;
      if (comparison < 3) w.comparisonOrders(g, comparison > 0, comparison === 2);
      else if (comparison < 6)
        w.trialOrders(g, w.easternPlan, ["historical", "response", "staff"][comparison - 3]);
      else if (selectedStudy()) {
        const { army, plan } = selectedStudy();
        if (Recovery.warned(g.armies[army])) switches.start ??= g.turn;
        Recovery.play(g, army, plan, switches.start);
      } else if (cyclePlans.has(comparison)) {
        const policy = cyclePlans.get(comparison);
        Cycles.orders(g, policy.plan);
        if (!policy.late || g.turn > 1) g.delegate(1);
      } else if (villagePlans.has(comparison)) {
        Plancenoit.orders(g, villagePlans.get(comparison));
        g.delegate(1);
      } else if (budgetAudit.has(comparison)) {
        w.staffTrial(g, budgetAudit.get(comparison), "protect", switches, true);
      } else {
        const [policy, opponent, resume] = staffPlans[comparison - 6];
        w.staffTrial(g, resume && g.turn < resume ? "protect" : policy, opponent, switches);
      }
      g.step();
      switchesByTurn.set(g.turn + Number(g.done), { ...switches });
      archive.set(g.turn + Number(g.done), g.save());
    }
    side = seat;
    spec = g.map.spec;
    undo = [];
    Object.assign(ui, { g, side, mode: "hold", single: false, id: undefined, at: null });
    if (first) {
      v.init();
      act("fit");
    } else {
      v.m = g.map;
      v.hide();
    }
    render();
  }
  function guidePanel() {
    const t = g.turn + Number(g.done);
    const index = phases.findLastIndex((p) => p.turn <= t),
      p = phases[index];
    $("selection").innerHTML =
      `<div class="spaced"><span class="eyebrow">Historical account · ${g.clock(p.turn)}</span>
 <button class="text" data-do="timeline">Timeline ${ico("log")}</button></div>
 <h2>${p.title}</h2><p>${p.account}</p>
 <div class="spaced"><span class="note">${comparison ? comparisons[comparison] : "Simulation"} · ${spec.sides[side]}’s view</span>
 <button class="text" data-do="report">Report</button>
 <button class="text" data-do="tick" ${g.done ? "disabled" : ""}>+5 min</button>
 <button class="text" data-do="takeover" ${g.done ? "disabled" : ""}>Take command</button>
 <a href="./grand.html">Exit</a></div>`;
    $("staff").disabled = false;
    $("staff").textContent = "Switch side";
    $("staff").title = "View the other side";
    $("undo").disabled = t === 1;
    $("undo").title = "Previous phase";
    $("end").innerHTML =
      `<span>${g.done ? "Restart" : "Next phase"}<small>${g.clock(phases[index + 1]?.turn || 1)}</small></span>${ico("march")}`;
    $("map").classList.remove("aim");
    v.draw();
  }
  // The narrative never writes the game state. Derive this report exclusively
  // from completed steps so it can also expose disagreements with the narrative.
  let control, controlLate;
  function compareFinish() {
    if (!g.done || selectedStudy()?.plan === "staff") return "";
    const late = Boolean(cyclePlans.get(comparison)?.late);
    if (control?.config.seed !== g.config.seed || controlLate !== late) {
      controlLate = late;
      control = new Campaign({ seed: g.config.seed });
      while (!control.done) {
        control.delegate(0);
        if (!late || control.turn > 1) control.delegate(1);
        control.step();
      }
    }
    const games = [control, g];
    const details = games.map((game) => GrandDebrief.debrief(game));
    const row = (name, read) =>
      `<tr><th>${name}</th>${games.map((game, i) => `<td>${read(game, details[i])}</td>`).join("")}</tr>`;
    const changed = g.goals.filter(
      (o) =>
        games[0].result.sides.findIndex((s) => s.qualified.includes(o.name)) !==
        games[1].result.sides.findIndex((s) => s.qualified.includes(o.name)),
    );
    const scored = (game, o) =>
      spec.sides[game.result.sides.findIndex((s) => s.qualified.includes(o.name))] ?? "Unscored";
    return `<h3>Same seed · final positions</h3>
    <table class="paired"><thead><tr><th>Measure</th><th>Staff</th><th>Selected</th></tr></thead><tbody>
    ${row("France", (game) => (game.armies.France.brokenAt ? "Broke " + game.clock(game.armies.France.brokenAt + 1) : "Standing"))}
    ${row("Points · F / C", (game, d) => (d.margin === null ? "Collapse" : game.result.sides.map((s) => s.score).join(" / ")))}
    ${[0, 1].map((side) => row(spec.sides[side] + " ready", (_, d) => d.forces[side].readyPct + "%")).join("")}
    ${changed.map((o) => row(o.name, (game) => scored(game, o))).join("")}
    </tbody></table><p>Ready strength is relative to deployment. Only objectives with a different scoring side appear.${details.some((d) => d.margin === null) ? " Collapse takes priority over points." : ""}</p>`;
  }
  function cycleReport(records) {
    const selected = cyclePlans.get(comparison);
    const { plan } = selected;
    const [farm, baseStop, baseRestart, period, duty] = plan;
    const wait = plan[7]?.wait ?? 0,
      stop = baseStop + wait,
      restart = baseRestart + wait;
    const names = g.corps.filter((c) => !c.side && farm.includes(String(c.number))).map((c) => c.name);
    const label =
      duty === 0
        ? "Hold continues to the close."
        : period === 109
          ? duty === 109
            ? "Press continues from " + g.clock(restart) + " to the close."
            : "Press resumes at " + g.clock(restart) + " for " + duty + " turns in a single block."
          : `From ${g.clock(restart)}, repeat ${duty} turns on Press and ${period - duty} on Hold.`;
    const picker = `<details class="villagePicker"><summary>Compare schedules on seed ${guideSeed}</summary><div class="options">${[...cyclePlans].map(([i, s]) => `<button class="thin" data-do="villagePlan" data-n="${i}" ${comparison === i ? 'disabled aria-pressed="true"' : ""}>${s.label}</button>`).join("")}</div></details>`;
    const intro = `<p>At ${g.clock(1 + wait)}, ${names.join(" and ")} start on Press at La Haye Sainte. They switch to Hold at ${g.clock(stop)}. ${label} The other French commands go to Plancenoit. ${plan[5] ? "Hold replaces Press when cohesion falls to " + plan[5] + "% or less." : ""} ${selected.late ? "Coalition staff skip their first turn in both columns." : "Coalition staff review orders every turn."}</p>`;
    if (!g.done) return intro + picker;
    const x = (t) => 34 + (369 * (t - 1)) / 108;
    const line = (army) =>
      records
        .map(([turn, state]) => x(turn).toFixed(1) + "," + (110 - state.armies[army].cohesion))
        .join(" ");
    const evidence = `<details class="policyEvidence"><summary>What changed across 128 seeds?</summary>
    <p>Both searches tried fixed schedules. The second search ranked plans by their weaker result against two Coalition starts. The Challenger waits five minutes before issuing its first orders.</p>
    <table><thead><tr><th>French wins</th><th>Ordinary start</th><th>Late start</th></tr></thead>
    <tbody><tr><td>Finalist</td><td>68</td><td>61</td></tr><tr><td>Challenger</td><td>94</td><td>93</td></tr></tbody></table>
    <p>The same 128 seeds were used in both columns. France scored four points in each example below. Compare Anglo-Allied cohesion and the final scoring ledger to see why only one is a win.</p>
    <a href="./grand.html?history=1&plan=47&seed=2503241318&report=1">4–1 win</a><a href="./grand.html?history=1&plan=47&seed=1218498043&report=1">4–5 loss</a></details>`;
    const res = g.winner === 0 ? "French win" : g.winner === 1 ? "Coalition win" : "Draw";
    const outcome = g.result.sides.some((s) => !s.standing)
      ? "collapse"
      : g.result.sides.map((s) => s.score).join("–");
    const broke = g.armies["Anglo-Allied"].brokenAt;
    const jump = (t, label) =>
      `<button class="text" data-do="cycleJump" data-n="${t}">${label} · ${g.clock(t)}</button>`;
    return `<section class="recovery">
    <h3>${res} · ${outcome}</h3>
    <div class="plotKey"><span>● French cohesion</span><span>◇ Anglo-Allied</span></div>
    <svg viewBox="0 0 410 155" role="img" aria-label="Cohesion and planned Press turns. The dotted line marks critical cohesion.">
    ${[100, Cohesion.rules.breakAt, 0].map((n) => `<text x="28" y="${114 - n}" text-anchor="end">${n}</text><path d="M34 ${110 - n}H403" stroke="currentColor" opacity="${n ? 0.55 : 0.25}" stroke-dasharray="4 3"/>`).join("")}
    <polyline stroke="#9cd7d3" stroke-dasharray="6 3" points="${line("Anglo-Allied")}"/>
    <polyline stroke="#e5c181" points="${line("France")}"/>
    <rect x="34" y="118" width="369" height="9" fill="#435257"/>
    ${records
      .slice(0, -1)
      .map(([t, state]) =>
        Cycles.mode(plan, +farm[0], t, state.armies.France.cohesion, state.goals[1].owner === 0) ===
        "press"
          ? `<rect x="${x(t)}" y="118" width="3.45" height="9" fill="#e5c181"/>`
          : "",
      )
      .join("")}
    ${[1, 37, 73, 109].map((t, i) => `<text x="${x(t)}" y="147" text-anchor="${i === 0 ? "start" : i === 3 ? "end" : "middle"}">${g.clock(t)}</text>`).join("")}
    </svg>
    <p>Gold marks planned Press turns. The dotted line at 40% marks critical cohesion. ${broke ? "The Anglo-Allied army broke at " + g.clock(broke + 1) + "." : "The Anglo-Allied army stayed organized."} ${g.armies.Prussia.brokenAt ? "Prussia also broke." : "Prussia stayed in play."}</p>
    <div class="villageLinks">${jump(stop, "First rest")}${duty ? jump(restart, "Resume") : ""}${broke ? jump(broke, "Before collapse") : ""}</div>
    ${picker}<details><summary>How the plan works</summary>${intro}</details>${evidence}</section>${compareFinish()}`;
  }
  function villageReport(records) {
    const key = villagePlans.get(comparison);
    const buttons = [...villagePlans]
      .map(
        ([i, plan]) =>
          `<button class="thin" data-do="villagePlan" data-n="${i}" ${i === comparison ? 'disabled aria-pressed="true"' : ""}>${Plancenoit.plans[plan].label}</button>`,
      )
      .join("");
    const picker = `<details class="villagePicker"><summary>Compare on seed ${guideSeed}</summary><div class="options">${buttons}</div></details>`;
    if (!g.done)
      return `<p>Finish the replay to compare both sides’ strength at Plancenoit.</p>${picker}`;
    const samples = records.slice(1).map(([, state]) => Plancenoit.sample(g, state));
    const events = Plancenoit.events(samples),
      loss = events.loss;
    const top = Math.max(10000, Math.ceil(Math.max(...samples.flatMap((s) => s.local)) / 10000) * 10000);
    const x = (turn) => 42 + (362 * (turn - 1)) / g.map.spec.limit;
    const line = (i) =>
      samples
        .map((r) => x(r.turn).toFixed(1) + "," + (106 - (92 * r.local[i]) / top).toFixed(1))
        .join(" ");
    const at = (turn, label) =>
      turn
        ? `<button class="text" data-do="villageJump" data-n="${Math.min(turn, g.turn)}">${label} · ${g.clock(turn)}</button>`
        : "";
    const reason = {
      flag: "The Coalition took the village flag.",
      pressure: "Coalition ready strength exceeded twice the French total nearby.",
      supply: "The French formations nearby were out of supply.",
      absent: "No French formations remained nearby.",
      readiness: "No supplied French formation nearby was ready.",
    };
    const held = g.result.sides[0].qualified.includes(g.goals[4].name);
    return `<section class="recovery village">
    <h3>Plancenoit · ${held ? "France scored 3 points" : "No French points"}</h3>
    <div class="plotKey"><span>● France</span><span>◇ Coalition</span></div>
    <svg viewBox="0 0 410 154" role="img" aria-label="Supplied ready strength near Plancenoit and the owner of the flag over time">
    ${[0, 0.5, 1].map((n) => `<text x="35" y="${110 - 92 * n}" text-anchor="end">${(n * top) / 1000}k</text><path d="M42 ${106 - 92 * n}H404" stroke="currentColor" opacity=".25"/>`).join("")}
    <polyline stroke="#9cd7d3" stroke-dasharray="5 3" points="${line(1)}"/>
    <polyline stroke="#e5c181" points="${line(0)}"/>
    <text x="35" y="125" text-anchor="end">Flag</text>
    ${samples.map((s) => `<rect x="${x(s.turn - 1)}" y="116" height="9" width="${362 / g.map.spec.limit + 0.2}" fill="${s.owner ? "#9cd7d3" : "#e5c181"}"/>`).join("")}
    ${loss ? `<path stroke="#ed9674" stroke-width="2" d="M${x(loss.turn)} 10v119"/>` : ""}
    ${[1, 37, 73, 109].map((t, i) => `<text x="${x(t)}" y="147" text-anchor="${i === 0 ? "start" : i === 3 ? "end" : "middle"}">${g.clock(t)}</text>`).join("")}
    </svg>
    <p>Lines show supplied ready strength within ${Cohesion.radius(g)} hexes. The strip shows flag ownership within ${g.goals[4].radius} hexes.</p>
    <p>${loss ? `First loss of secure control at ${g.clock(loss.turn)}. ${reason[loss.cause]} ${loss.supplied} of ${loss.present} nearby French formations had supplies.` : events.secured ? `France stayed secure from ${g.clock(events.secured)} through the close.` : "France never secured the village."}</p>
    <div class="villageLinks">${at(events.pressure, "First opposition")}${at(events.challenged, "First challenge")}${at(events.flag, "Flag lost")}</div>
    ${picker}</section>${key === "staff" ? "" : compareFinish()}`;
  }
  function recoveryPlot(records) {
    const { army } = selectedStudy(),
      threshold = Cohesion.rules.recover;
    const samples = records.map(([turn, state]) => ({ turn, a: state.armies[army], done: state.done }));
    const warning = samples.find((r) => !r.done && Recovery.warned(r.a));
    const blocked = samples.filter(
      (r) => !r.done && r.a.status === "wavering" && Recovery.ceiling(r.a) < threshold,
    );
    const x = (t) => 32 + (372 * (t - 1)) / g.map.spec.limit,
      y = (n) => 110 - n;
    const path = (read) => samples.map(({ turn, a }) => x(turn).toFixed(1) + "," + y(read(a))).join(" ");
    const last = samples.at(-1);
    return `<section class="recovery">
    <h3>${army} · recovery</h3>
    <div class="plotKey"><span>● Cohesion</span><span>◇ Strength ceiling</span></div>
    <svg viewBox="0 0 410 134" role="img" aria-label="${army} cohesion through ${g.clock(last.turn)}. The recovery threshold is ${threshold} percent.">
    ${[100, threshold, 0].map((n) => `<text x="25" y="${y(n) + 4}" text-anchor="end">${n}</text><path d="M32 ${y(n)}H404" stroke="currentColor" opacity="${n === threshold ? 0.8 : 0.23}" stroke-dasharray="${n === threshold ? "4 3" : "none"}"/>`).join("")}
    ${warning ? `<path stroke="#ed9674" stroke-width="1.5" d="M${x(warning.turn)} 10v100"/>` : ""}
    <polyline stroke="#9cd7d3" stroke-dasharray="5 3" points="${path(Recovery.ceiling)}"/>
    <polyline stroke="#e5c181" points="${path((a) => a.cohesion)}"/>
    <text x="32" y="128">${g.clock(1)}</text><text x="404" y="128" text-anchor="end">${g.clock(g.map.spec.limit + 1)}</text>
    </svg>
    <p>${warning ? `First warning at ${g.clock(warning.turn)} with ${warning.a.cohesion}% cohesion. ${blocked.length} wavering turns below the strength needed to recover to ${threshold}%.` : "No warning yet."}</p>
    ${warning ? `<button class="thin" data-do="warning" data-n="${warning.turn}">Revisit warning · ${g.clock(warning.turn)}</button>` : ""}
    </section>${compareFinish()}`;
  }
  function fieldReport() {
    const t = g.turn + Number(g.done),
      records = [...archive.entries()].filter(([j]) => j <= t).sort((a, b) => a[0] - b[0]);
    const trace = (j) =>
      records
        .filter(([n, state], k) => k > 0 && records[k - 1][1].goals[j].owner !== state.goals[j].owner)
        .map(([n, state]) => g.clock(n) + " " + spec.sides[state.goals[j].owner]);
    const recorded = trace(4);
    const current = records.at(-1)[1];
    const { observe, trace: guard } = GrandAtlas.Waterloo.guardTrace(g.map, current.corps);
    for (const [turn, state] of records) observe(turn - 1, state.units, state.armies.France.brokenAt);
    const guardReport =
      (guard.arrived
        ? "Reached the ridge area at " + g.clock(guard.arrived + 1) + ". "
        : "No ridge arrival recorded yet. ") +
      (!g.recovery
        ? "Local setbacks were not recorded in v6."
        : guard.repulsed
          ? "Counter " +
            guard.repulsed.id +
            " fell back at " +
            g.clock(guard.repulsed.turn + 1) +
            " after reaching the ridge area."
          : "No confirmed local fallback. ") +
      (guard.blocked ? " Blocked fallbacks at the ridge or afterward · " + guard.blocked + "." : "");
    const changes = selectedStudy()
      ? []
      : Object.entries(switchesByTurn.get(t) ?? {}).map(
          ([name, n]) => name + " began issuing Hold orders at " + g.clock(n) + ".",
        );
    const resume = staffPlans[comparison - 6]?.[2];
    if (resume && t > resume)
      changes.push("French staff could resume after regrouping from " + g.clock(resume) + ".");
    const hqLog = g.commands
      ? records.flatMap(([j, state], k) =>
          k === 0
            ? []
            : state.commands
                .filter((h) => h.status !== records[k - 1][1].commands[h.side].status)
                .map((h) => g.clock(j) + " " + spec.sides[h.side] + " HQ " + h.status),
        )
      : [];
    const atEight = archive.get(97);
    const late =
      t > 97 ? current.units.filter((u) => u.side === 0 && u.i >= 0 && atEight.units[u.id].i >= 0) : [];
    const south = late.filter((u) => g.map.row(u.i) - g.map.row(atEight.units[u.id].i) >= 3).length;
    const entry = (title, record, observed) =>
      `<h3>${title}</h3><p>${record}</p><p><em>Simulation</em> · ${observed}</p>`;
    modal(
      "Field report · " + g.clock(t),
      `<p>${comparisons[comparison]} · Seed ${g.config.seed}. ${g.recovery ? "" : "Archived v6 replay. "}This report compares the historical day with play through the selected time. The simulation follows the selected orders and staff rules. Results can differ from the account.</p>
 ${g.recovery && staffPlans[comparison - 6]?.[1] === "protect" ? "<p><b>Archived opponent.</b> Orders for armies on Hold can crowd out Prussian orders. Select a corrected comparison below to remove this effect.</p>" : ""}
 ${cyclePlans.has(comparison) ? cycleReport(records) : ""}
 ${villagePlans.has(comparison) ? villageReport(records) : ""}
 ${selectedStudy() ? recoveryPlot(records) : ""}
 ${outcome() || (g.window.length ? ledger() : "")}
 ${changes.length ? `<h3>Change of orders</h3><p>${changes.join("<br>")}</p>` : ""}
 ${g.commands ? `<h3>Command history</h3><p>${hqLog.join("<br>") || "Both headquarters remained operational."}</p>` : ""}
 ${choosePlan()}
 ${entry("Mont-Saint-Jean", "The Anglo-Allied rear remained in Coalition hands.", trace(3).join(" → ") || "No change of control.")}
 ${entry("Hougoumont", "Remained in Allied hands.", trace(0).join(" → ") || "No change of control.")}
 ${entry("La Haye Sainte", "France took the farm around 18:00.", trace(1).join(" → ") || "No change of control.")}
 ${entry("Plancenoit", "Prussian occupation, French recovery, then Prussian recapture.", recorded.join(" → ") || "No change of control.")}
 ${entry("Last Guard advance", "The Guard was repulsed at the ridge.", comparison >= 3 ? "This plan replaces the historical Guard orders." : t <= 91 ? "Order still to come." : guardReport)}
 ${entry("Retreat", "French forces fell back in disorder.", late.length ? south + " of " + late.length + " surviving French counters moved at least three rows south since 19:30." : t <= 97 ? "Measurement begins after 19:30." : "No surviving French counters were present at both times.")}
 <p>A local fallback requires the same Guard counter to reach the ridge area and then be forced back before the army breaks. This check does not establish that the entire Guard was repulsed.</p>
 ${btn("timeline", "View timeline")}`,
    );
  }

  function historyAction(k, n) {
    const t = g.turn + Number(g.done);
    switch (k) {
      case "end":
        guideTurn(phases.find((p) => p.turn > t)?.turn || 1);
        break;
      case "report":
        fieldReport();
        break;
      case "tick":
        guideTurn(t + 1);
        break;
      case "undo":
        guideTurn(phases.findLast((p) => p.turn < t)?.turn || 1);
        break;
      case "staff":
        guideTurn(t, 1 - side);
        break;
      case "warning":
        dlg.close();
        guideTurn(n, g.armies[selectedStudy().army].side);
        break;
      case "cycleJump":
        dlg.close();
        guideTurn(n, 0);
        v.center(g.goals[1].i);
        break;
      case "villageJump":
        dlg.close();
        guideTurn(n, 0);
        v.center(g.goals[4].i);
        break;
      case "goto":
        dlg.close();
        guideTurn(n);
        break;
      case "menu":
      case "timeline":
        modal(
          "Waterloo · 18 June",
          `<p>Each phase shows the historical account alongside a simulated field. Report checks the actual simulated events through the selected time, including the final retreat. The historical plan follows an approximate timetable. Control, losses and movement emerge from the game. Jump to a time or take command of either side. Your campaign save stays separate.</p>
  ${choosePlan()}<h3>Jump to a phase</h3>
  ${phases.map((p) => `<button class="entry" data-do="goto" data-n="${p.turn}"><b>${p.title}</b><strong>${g.clock(p.turn)}</strong></button>`).join("")}
  <p><a href="https://library.brown.edu/cds/askb/waterloo/battle.html" target="_blank" rel="noopener">Brown University</a><a href="https://www.nam.ac.uk/explore/battle-waterloo" target="_blank" rel="noopener">National Army Museum</a></p><a href="./grand.html">Return to campaign</a>`,
        );
        break;
      case "villagePlan":
      case "comparePlan": {
        if (k === "villagePlan") comparison = n;
        else {
          if (!$("guideSeed").reportValidity()) return;
          guideSeed = +$("guideSeed").value;
          comparison = +$("comparison").value;
        }
        const url = new URL(location.href);
        url.searchParams.set("plan", comparison);
        url.searchParams.set("seed", guideSeed);
        try {
          history.replaceState(null, "", url);
        } catch {}
        dlg.close();
        archive.clear();
        guideTurn(t);
        fieldReport();
        break;
      }
      case "takeover":
        if (!g.done) {
          branch = true;
          guiding = false;
          document.body.classList.remove("guide");
          $("staff").textContent = "Delegate";
          $("staff").title = "Delegate remaining orders";
          $("undo").title = "Undo planned orders";
          start(g, side);
          act("fit");
          notice("Practice branch · Your campaign save stays untouched");
        }
        break;
      case "army":
        army();
        break;
      case "find":
        dlg.close();
        v.center(g.units[n].i);
        break;
      default:
        return false;
    }
    return true;
  }

  function save() {
    if (branch || guiding) return;
    try {
      localStorage.setItem(key, JSON.stringify({ game: g.save(), side, id: ui.id, single: ui.single }));
    } catch {
      notice("Local save unavailable. Keep this tab open.");
    }
  }
  function start(game, s = 0, id, single = false) {
    g = game;
    side = s;
    spec = g.map.spec;
    undo = [];
    Object.assign(ui, { g, side, at: null, id: id ?? g.team(s)[0]?.id, mode: "march", single });
    $("layers").hidden = true;
    $("notice").hidden = true;
    v.init();
    render();
    if (g.done) results();
  }
  const flag = (s) => `<i class="flag ${s ? spec.banner : "france"}"></i>`;
  const count = (n) => n.toLocaleString("en");
  function logisticsSummary() {
    if (!g.commands) return "";
    const h = g.commands[side],
      units = g.team(side).filter((u) => !u.routed);
    const connected = units.filter((u) => u.connected).length;
    return `<span class="readiness ${h.status === "normal" && connected === units.length ? "" : "wavering"}"><span class="spaced"><b>HQ · ${cap(h.status)}</b><span>${connected}/${units.length} linked</span></span></span>`;
  }
  function logisticsRules() {
    if (!g.commands) return "";
    const r = Logistics.rules;
    return `<h3>Command and supply</h3><p>Each formation carries ${r.capacity * 5} minutes of supplies. Each five-minute turn off the network spends five minutes of stock and gradually lowers readiness. At zero the formation loses its supply benefits and stops scoring. Reconnecting restores supply and refills ${r.refill * 5} minutes per turn.</p>
    <p>Enemy occupation disrupts headquarters. Standing orders continue. New movement orders take one extra turn while command is down. Local Hold, Rally and Reserve remain immediate. After ${r.relocateTurns * 5} minutes a rear base takes over if open. Clear the original headquarters for ${r.restoreTurns * 5} minutes to restore it. ${g.map.geo ? "Prussian groups use their own entry points for orders. Both allies can draw supply from open entries." : ""}</p>`;
  }
  function logisticsReport() {
    if (!g.commands) return "";
    const h = g.commands[side],
      r = Logistics.rules;
    let status =
      h.status === "normal"
        ? "Primary base active"
        : h.status === "relocated"
          ? "Operating from the rear"
          : h.status === "isolated"
            ? "Both bases blocked"
            : "Reopening at rear in " + (r.relocateTurns + 1 - h.elapsed) * 5 + " min";
    if (h.clear) status += " · Primary reopens in " + (r.restoreTurns - h.clear) * 5 + " min if clear";
    const lines = g.corps
      .filter((c) => c.side === side && !g.broken(c) && g.members(c.id).length)
      .map((c) => {
        const us = g.members(c.id),
          linked = us.filter((u) => u.connected).length;
        const minutes = Math.min(...us.map((u) => u.stock)) * 5;
        return `<tr><td>${c.name}</td><td>${linked} / ${us.length}</td><td>${minutes} min</td></tr>`;
      })
      .join("");
    return `<h3>Headquarters · ${cap(h.status)}</h3><p>${status}. Primary ${v.coord(h.hq)} · Rear ${v.coord(h.backup)}.</p>${lines ? `<table><thead><tr><th>Command</th><th>Linked</th><th>Lowest stock</th></tr></thead><tbody>${lines}</tbody></table>` : ""}`;
  }
  function cohesionPanel() {
    if (!g.armies) return "";
    const armies = Object.values(g.armies).filter((a) => a.side === side);
    return `<hr><button class="cohesion" data-do="cohesion"><span class="spaced eyebrow">Army cohesion ${ico("arrow")}</span>
    ${armies
      .map(
        (
          a,
        ) => `<span class="readiness ${a.status}"><span class="spaced"><b>${a.name}</b><span>${cap(a.status)} ${a.committed ? a.cohesion + "%" : ""}</span></span>
    ${a.committed ? `<span class="track"><i style="width:${a.cohesion}%"></i></span>` : ""}</span>`,
      )
      .join("")}${logisticsSummary()}</button>`;
  }
  function scorePanel() {
    const v = Cohesion.progress(g, side);
    const label = g.done
      ? "Final tally"
      : g.turn < v.start
        ? "Starts " + g.clock(v.start)
        : "Turn " + (g.turn - v.start + 1) + " of " + v.window;
    return `<button class="window-link" data-do="cohesion"><span>Sustain ${v.required} of ${v.window}</span><small>${label}</small></button>`;
  }
  function ledger() {
    const v = Cohesion.progress(g, side),
      finished = g.done;
    const slots = Array.from({ length: v.window }, (_, i) => i);
    const heading = finished ? "Secured" : "Support";
    const table = `<table class="ledger"><thead><tr><th>${heading}</th>${slots.map((i) => `<th>${g.clock(v.start + i + 1)}</th>`).join("")}<th>${finished ? "Pts" : "Max"}</th></tr></thead><tbody>${g.goals
      .map((o, j) => {
        const winner = finished ? g.result.sides.findIndex((s) => s.qualified.includes(o.name)) : -1;
        const ticks = slots
          .map((i) => {
            if (!v.observations[i]) return '<td class="future">·</td>';
            if (!finished)
              return v.observations[i].supported[j] ? '<td class="mine">✓</td>' : "<td>–</td>";
            const owner = g.result.observations[i].secured[j];
            return owner < 0 ? "<td>–</td>" : `<td class="side${owner}">${spec.sides[owner][0]}</td>`;
          })
          .join("");
        const possible = v.window - v.observations.filter((row) => !row.supported[j]).length;
        return `<tr><th>${o.name}</th>${ticks}<td class="side${winner}">${finished ? (winner < 0 ? "–" : "+" + o.value) : possible + "/" + v.window}</td></tr>`;
      })
      .join("")}</tbody></table>`;
    return `<h3>Sustained control · ${v.required} of ${v.window}</h3>${table}<p>${finished ? "F = France · " + spec.sides[1][0] + " = " + spec.sides[1] + ". Each objective needs four checks, including the last." : "A check marks your flag with nearby supplied support. Max includes all remaining turns. Hidden opposition can deny control. The final report reveals both sides."}</p>`;
  }
  function victoryRules() {
    const r = Cohesion.rules,
      v = Cohesion.progress(g, side);
    return `<h3>How to win</h3><p>At the close, the last organized side wins. If both collapse, the game ends in a draw. If both stand, the higher sustained total wins. Equal points draw.</p>
    <p>From ${g.clock(v.start)} to ${g.clock(spec.limit + 1)}, secure an objective on at least ${v.required} of the final ${v.window} turns, including the last. They need not be consecutive. Each qualifying objective scores its printed value once.</p>
    <p>Own the flag and maintain positive supplied ready strength within ${v.radius} hexes, at least half the opposing local amount. Strength determines eligibility only. The top bar shows flag values during play and sustained points afterward.</p>
    <h3>Army cohesion</h3><p>Losses, fatigue, poor morale and supply interruptions reduce readiness. Local setbacks shake nearby friends. Rally disordered formations to restore their contribution.</p>
    ${g.recovery ? "<p>Hold, Reserve and Rally do not initiate contests against each other. An exhausted formation pressing against stronger local opposition can be forced to rally after taking losses. It falls back if a path opens toward its base. Delegate monitors reserves, rests fatigued corps and pauses wavering armies. A main effort overrides automatic rest.</p>" : ""}
    <p>An army wavers at ${r.warning}%, recovers at ${r.recover}% and breaks after ${r.criticalTurns} consecutive turns at or below ${r.breakAt}%. A broken army retreats and cannot claim ground. Its allies can still fight.</p>${logisticsRules()}`;
  }
  function readinessDetail(a) {
    const r = a.readiness;
    if (!r) return "";
    return `<details><summary>${a.brokenAt ? "At collapse" : "Readiness"} · ${r.cohesion}% cohesion</summary>
    <p>${count(r.remaining)} of ${count(r.committed)} strength remaining. Morale, fatigue, disorder and supply leave ${count(r.ready)} ready. Shock subtracts ${r.shock.toFixed(1)} points.</p>
    <p>Of ${r.present} formations, ${r.tired} had high fatigue, ${r.shaken} had low morale, ${r.disorder} were disordered and ${r.empty} were out of supply. Groups can overlap.</p></details>`;
  }
  function armyRows(armies) {
    return armies
      .map(
        (a) =>
          `<div class="entry"><span><b>${a.name}</b><small>${a.brokenAt ? "Broke at " + g.clock(a.brokenAt + 1) + " · " + count(a.escaped) + " escaped" : a.committed ? count(a.ready) + " ready of " + count(a.committed) + " deployed · " + a.shock.toFixed(1) + " shock" : "Awaiting arrival"}</small></span><strong>${cap(a.status)} ${a.committed ? a.cohesion + "%" : ""}</strong></div>${readinessDetail(a)}`,
      )
      .join("");
  }
  function finalBalance() {
    const { margin, changes, forces, checks } = GrandDebrief.debrief(g);
    const label =
      margin === null
        ? "Collapse decided the result"
        : margin === 0
          ? "Level on points"
          : Math.abs(margin) + "-point margin";
    const text =
      margin === null
        ? `${checks} of ${Cohesion.victory.window} closing checks were recorded. The score cannot measure how close this was.`
        : changes
          ? `At least ${changes} sustained objective${changes === 1 ? "" : "s"} would have to change in favor of ${spec.sides[1 - g.winner]} to reverse the result. This assumes both sides stay organized and ignores feasibility.`
          : "Both sides remained organized.";
    return `<h3>${label}</h3><p>${text}</p><table><thead><tr><th>Side</th><th>Ready</th><th>Near flags</th><th>Escaped</th></tr></thead><tbody>${forces.map((f, i) => `<tr><td>${spec.sides[i]}</td><td>${f.readyPct == null ? "–" : f.readyPct + "%"}</td><td>${count(f.field)}</td><td>${count(f.escaped)}</td></tr>`).join("")}</tbody></table>
    <p>Ready strength as a share of deployed strength. Near flags counts supplied ready strength once, even inside overlapping areas.</p>`;
  }
  function outcome() {
    if (!g.result) return "";
    const collapse = g.result.sides.some((s) => !s.standing);
    return `<h3>${g.winner === -1 ? "Draw" : g.winner === 0 ? "French victory" : spec.sides[1] + " victory"}</h3><p>${g.result.reason}.${collapse ? " Collapse takes precedence over points." : ""}</p>
    <table><thead><tr><th>Side</th><th>Flag value</th><th>Secured</th><th>Sustained</th></tr></thead><tbody>${g.result.sides.map((s, i) => `<tr><td>${spec.sides[i]}</td><td>${g.score[i]}</td><td>${s.control}</td><td><b>${s.score}</b></td></tr>`).join("")}</tbody></table>
    ${g.window ? finalBalance() : ""}
    ${g.window.length ? ledger() : "<p>Play ended before the scoring window.</p>"}
    ${armyRows(Object.values(g.armies))}`;
  }
  function readiness() {
    const state = g.strategy(side);
    modal(
      "Army report",
      (outcome() ||
        ledger() +
          armyRows(state.armies) +
          `<p>${count(state.field)} supplied ready strength near objectives. Opposing strength can prevent a flag from scoring.</p>`) +
        logisticsReport() +
        victoryRules(),
    );
  }
  function header() {
    const totals = g.result ? g.result.sides.map((x) => x.score) : g.score;
    const score = (s) =>
      `<div class="score ${s ? "red" : ""}">${flag(s)}<div><small>${spec.sides[s]}</small><span class="track"><i style="width:${(100 * totals[s]) / spec.target}%"></i></span></div><strong>${totals[s]}</strong></div>`;
    $("scores").title = g.done
      ? "Sustained points"
      : g.armies
        ? "Flag points · Open Army cohesion for victory rules"
        : "Victory points";
    $("scores").innerHTML =
      score(0) +
      `<span class="target" title="Total objective value">${ico("crown")}${spec.target}</span>` +
      score(1);
    const time = g.clock(g.turn + Number(g.done));
    $("date").innerHTML =
      `${ico(g.weather)}<span><b>Turn ${g.turn} / ${spec.limit}</b><small>${time} · ${g.weather}</small></span>`;
    $("objective").innerHTML =
      `<button data-do="fold" class="head" aria-expanded="${!folded}"><span><span class="kicker">${spec.date}</span><h1>${spec.name}</h1></span>${ico(folded ? "down" : "up")}</button>` +
      (folded
        ? ""
        : `${cohesionPanel()}${scorePanel()}<hr><div class="eyebrow">${g.armies ? "Flag points" : spec.finalControl ? "Control at 20:30" : "Victory points"}</div>${g.goals.map((o) => `<button class="goal" data-do="jump" data-n="${o.i}" title="${spec.sides[o.owner] || "Neutral"}"><i class="diamond s${o.owner}"></i>${o.name}<b>+${o.value}</b></button>`).join("")}<hr><button class="brief" data-do="brief">Campaign briefing ${ico("arrow")}</button>${g.map.geo && !guiding ? '<a class="brief walk" href="./grand.html?history=1">Historical walkthrough ↗</a>' : ""}`);
  }
  function render() {
    header();
    if (guiding) return guidePanel();
    const u = g.units[ui.id],
      list = g.plans[side],
      left = g.capacity - list.length;
    $("end").innerHTML =
      `<span>${g.done ? "Results" : "End turn"}<small>${g.done ? spec.name : left + " / " + g.capacity + " orders left"}</small></span>${ico("march")}`;
    $("staff").disabled = !left || g.done || !g.team(side).some((v) => !v.routed);
    $("undo").disabled = !undo.length || g.done;
    $("map").classList.toggle("aim", !!u && !u.routed && !g.done);
    if (!u) {
      $("selection").textContent = g.done ? "Battle complete" : "Awaiting reinforcements";
      v.draw();
      return;
    }
    const c = g.corps[u.c],
      units = ui.single ? [u] : g.members(u.c),
      order = (ui.single && (u.pending || u.order)) || c.pending || c.order;
    if (u.routed) {
      $("selection").innerHTML =
        `<h2>${c.army} · Retreat</h2><p>Army cohesion broke at ${g.clock(g.armies[c.army].brokenAt + 1)}. Surviving formations fall back automatically.</p><div class="spaced"><button class="text" data-do="cohesion">Army report</button><button class="text" data-do="next">Next ${ico("arrow")}</button></div>`;
      v.draw();
      return;
    }
    const planned =
      list.find((o) => o.c === u.c && o.unit === (ui.single ? u.id : null)) ||
      list.find((o) => o.c === u.c && o.unit === null);
    const stat = (title, k) => {
      const value = Math.round(units.reduce((sum, x) => sum + x[k], 0) / units.length);
      return `<div class="stat">${title}<b>${value}%</b><span class="track"><i style="width:${value}%;background:${k === "fatigue" ? "#e7ae66" : k === "hp" ? "#9ebee0" : "#89c595"}"></i></span></div>`;
    };
    const instruction = g.done
      ? "Battle complete"
      : u.disorder
        ? "In disorder · Regrouping until morale reaches 35%"
        : !["hold", "rally", "reserve"].includes(ui.mode)
          ? cap(ui.mode) + " · Choose a destination on the map"
          : tips[ui.mode];
    $("selection").innerHTML = `<div class="titleline">
 <div class="unitname">${flag(side)}<div><button data-do="focus"><h2>${c.name} · ${ui.single ? types[u.type].name : c.role}</h2></button>
 <small>${ui.single ? "Unit " + (c.ids.indexOf(u.id) + 1) : units.length + " formations"} · ${cap((planned || order).mode)}${(planned || order).at ? " · " + g.clock((planned || order).at) : planned ? " queued" : c.pending || (ui.single && u.pending) ? " en route" : ""}</small></div></div>
 <div class="stats">${stat("Strength", "hp")}${stat("Morale", "morale")}${stat("Fatigue", "fatigue")}<div class="stat">${g.commands ? "Linked" : "Supplied"}<b>${units.filter((x) => (g.commands ? x.connected : x.supplied)).length} / ${units.length}</b></div></div></div>
 <div id="modebar">${modes
   .slice(0, 5)
   .map(
     (m, i) =>
       `<button data-do="${m}" title="${i + 1} · ${tips[m]}" aria-pressed="${ui.mode === m}" ${g.done ? "disabled" : ""}>${ico(m)}${cap(m)}</button>`,
   )
   .join("")}</div>
 <div class="statsrow"><span>${instruction}</span>${g.done ? "" : `<button class="text" data-do="orders">${ico("log")}${ui.at ? g.clock(ui.at) : "Orders"}</button>`}<button class="text" data-do="scope">${ico(ui.single ? "army" : "focus")}${ui.single ? "Whole corps" : "Single unit"}</button><button class="text" data-do="next">Next ${ico("arrow")}</button></div>`;
    v.draw();
  }
  function select(id, focus = false) {
    ui.id = id;
    ui.mode = "march";
    if (focus) v.center(g.units[id].i);
    render();
    tone();
  }
  function click(i) {
    if (guiding) return;
    if (i < 0) return;
    $("layers").hidden = true;
    const u = g.units[g.occ[i]];
    if (u?.side === side) {
      select(u.id);
      return;
    }
    if (g.done || ui.id == null || g.units[ui.id].routed) return;
    if (["rally", "hold", "reserve"].includes(ui.mode)) {
      notice("Choose a movement order first.");
      return;
    }
    issue(i);
  }
  function issue(target) {
    const u = g.units[ui.id],
      o = { c: u.c, unit: ui.single ? u.id : null, mode: ui.mode, at: ui.at ?? undefined, target };
    const prev = g.plans[side];
    try {
      g.plan(side, o);
    } catch (e) {
      ui.mode = "march";
      notice(e.message);
      render();
      return;
    }
    undo.push(prev);
    tone(414);
    render();
    save();
    notice(
      g.corps[u.c].name +
        " · " +
        cap(o.mode) +
        (ui.at
          ? " · " + g.clock(ui.at)
          : g.delay(o)
            ? " · One turn late due to " + g.friction(o)
            : " queued"),
    );
  }
  function end() {
    if (g.done) return results();
    v.snapshot();
    g.delegate(1 - side);
    g.step();
    ui.at = null;
    undo = [];
    tone(165);
    if (!g.units[ui.id] || !active(g.units[ui.id]) || g.units[ui.id].routed) {
      ui.id = (g.team(side).find((v) => !v.routed) ?? g.team(side)[0])?.id;
      ui.single = false;
    }
    ui.mode = "march";
    render();
    save();
    if (g.done) return results();
    const news = g.log.find(
      (e) =>
        e.turn >= g.turn - 1 && (e.side === side || e.side === -1) && !e.text.startsWith("The field"),
    );
    notice(
      "Turn " + g.turn + " · " + (news?.text || g.weather + " · " + g.team(side).length + " formations"),
    );
  }
  function modal(title, content) {
    v.hide();
    dlg.innerHTML = `<div class="spaced"><h2>${title}</h2><button class="close" data-do="close" aria-label="Close">${ico("close")}</button></div>${content}`;
    if (!dlg.open) dlg.showModal();
    dlg.scrollTop = 0;
  }
  const btn = (k, t) => `<button class="thin" data-do="${k}">${t}</button>`;
  function lesson() {
    modal(
      "Can a good order turn bad?",
      `<p>This lesson reproduces the original pilot rules and layouts. Take command at turn 18 in a separate 64 × 64 game. Predict which order wins. Both versions of your staff review orders on turn 19. One keeps reviewing every turn, the other waits six turns between reviews. The opponent reviews every turn. A place name means Press toward that objective.</p>
 <div class="options"><label>Field<select id="field">${Object.entries(GrandAtlas.sites)
   .map(([k, s]) => `<option value="${k}">${s.name}</option>`)
   .join("")}</select></label><label>Command<select id="team"></select></label></div>
 <label>Trial seed<select id="trial">${Array.from({ length: 12 }, (_, i) => `<option>${i + 1}</option>`).join("")}</select></label>
 <div id="trialSetup"></div><button class="gold" data-do="simulate" id="simulate">Play out 12 futures</button>
 <div id="trialRows" aria-live="polite"></div>`,
    );
    $("trial").value = 9;
    const setup = () => {
      const spec = GrandAtlas.pilotSites[$("field").value];
      const s = $("team").value || 0;
      $("team").innerHTML = spec.sides
        .map((name, j) => `<option value="${j}">${name}</option>`)
        .join("");
      $("team").value = s;
      $("trialRows").innerHTML = "";
      $("trialSetup").innerHTML =
        `<label>Your prediction for the regular staff<select id="prediction"><option>Rally</option>${spec.goals.map(([name]) => `<option>Press · ${name}</option>`).join("")}</select></label>`;
    };
    for (const id of ["field", "team", "trial"]) $(id).onchange = setup;
    setup();
  }
  async function simulate() {
    const run = $("simulate"),
      dest = $("trialRows");
    const inputs = ["field", "team", "trial", "prediction"].map($);
    const pick = $("prediction").selectedIndex;
    const probe = makeProbe($("field").value, +$("trial").value, +$("team").value);
    for (const el of [...inputs, run]) el.disabled = true;
    const results = [];
    const signed = (n) => (n > 0 ? "+" + n : n);
    const verdict = (r) => ["Loss", "Draw", "Win"][r.reward + 1];
    try {
      for (const [j, o] of probe.options.entries()) {
        run.textContent = `Resolving ${2 * j + 1} and ${2 * j + 2} of 12…`;
        await new Promise((resolve) => setTimeout(resolve, 22));
        if (!dlg.open || !run.isConnected) return;
        results.push(probe.run(o));
      }
      const rows = results.map(
        ([a, b], j) =>
          `<tr class="${j === pick ? "chosen" : ""}"><td>${j ? probe.g.goals[j - 1].name : "Rally"}</td><td>${signed(a.early)}</td>${[a, b].map((t) => `<td class="out${t.reward}">${verdict(t)}<br>${signed(t.margin)}</td>`).join("")}</tr>`,
      );
      const flipped = results.some(([a, b]) =>
        results.some(([x, y]) => (a.reward - x.reward) * (b.reward - y.reward) < 0),
      );
      dest.innerHTML = `<h3>${probe.c.name} · Turn 18</h3><p>Your order produced a ${verdict(results[pick][0]).toLowerCase()} under regular review. Each row starts from the same save. Numbers show your lead in points. The first column of numbers shows the regular staff’s lead after five turns.</p>
 <table><thead><tr><th>Order</th><th>Early</th><th>Every turn</th><th>Every sixth</th></tr></thead><tbody>${rows.join("")}</tbody></table>
 <p>${flipped ? "At least one pair swaps places. Each order beats the other under a different review schedule." : "No pair reverses its ranking here. Try Waterloo, France, seed 9."}</p>
 <p>In reinforcement learning, an action value estimates the return from taking an action and following a particular policy afterward. Here each cell is one outcome. Estimating the expected return takes many independent trials.</p>`;
      dest.scrollIntoView({ block: "start" });
    } finally {
      for (const el of [...inputs, run]) el.disabled = false;
      run.textContent = "Play out 12 futures";
    }
  }

  function menu() {
    modal(
      "Campaign desk",
      `<p>${spec.name} · ${g.map.w} × ${g.map.h} · ${spec.sides[side]} · Turn ${g.turn}</p>
 <div class="options">${btn("close", "Resume") + btn("new", "New campaign") + btn("army", "Order of battle") + (g.armies ? btn("cohesion", "Army report") : "") + btn("log", "Dispatches") + btn("brief", "Briefing") + btn("help", "Field manual")}</div>
 <p>${branch ? "Practice branch · Leaving this page discards this branch. Your campaign stays saved." : "Orders and turns save automatically in this browser."}</p><p><a class="thin" href="./grand.html?history=1">Waterloo walkthrough</a><a href="./grand.html?history=1&plan=21&seed=10001&report=1">Recovery study</a><a href="./grand.html?history=1&plan=34&seed=30016&report=1">Plancenoit study</a><a href="./grand.html?history=1&plan=41&seed=1815&report=1">First French win</a><a href="./grand.html?history=1&plan=47&seed=49006&report=1">Policy search</a>${branch ? '<a href="./grand.html">Return to campaign</a>' : ""}</p><button class="thin" data-do="lesson">Decision lab</button><a href="./arena.html">Research arena</a><a href="./learn.html">Learn RL</a>`,
    );
  }
  function newGame() {
    modal(
      "New campaign",
      `<label>Battlefield<select id="site">${Object.entries(GrandAtlas.sites)
        .map(([k, s]) => `<option value="${k}">${s.name} · ${s.date}</option>`)
        .join("")}</select></label>
 <p id="aim"></p><div class="options"><label>Command<select id="seat"></select></label>
 <label>Map size<select id="size">${[24, 32, 48, 64, 80, 96, 128].map((n) => `<option value="${n}">${n} × ${n}</option>`).join("")}</select></label></div>
 <label>Simulation seed<input class="field" type="number" id="seed" min="0" max="4294967295" required></label>
 <p>${branch ? "New practice games are temporary." : "Starting a campaign replaces your current local save."}</p><button class="gold" data-do="begin">Begin campaign ${ico("march")}</button>`,
    );
    $("site").onchange = () => {
      const s = GrandAtlas.sites[$("site").value];
      $("aim").textContent = s.aim;
      $("seat").innerHTML = s.sides.map((t, j) => `<option value="${j}">${t}</option>`).join("");
    };
    $("site").value = g.map.site;
    $("site").onchange();
    $("seat").value = side;
    $("size").value = g.map.w;
    $("seed").value = g.map.seed;
  }
  function help() {
    modal(
      "Field manual",
      `<h3>First orders</h3><p>Select a friendly counter. Choose March and click a destination. The gold outline shows who will receive the order. Single unit detaches the clicked counter. A new whole-corps order reunites the corps. Gold routes show intended paths, subject to congestion.</p>
 <p>Delegate fills unused slots with staff proposals. Undo reverses the last edit. End turn resolves both sides. Orders persist until changed. Five dispatches are available each turn. Open Orders to time a movement, keep a reserve, withdraw or assign a main effort.</p>
 <h3>Formations</h3><p>Line has steady resolve. Light sees farthest. Horse moves fastest. Guard has the highest resolve. In the other scenarios Staff keeps the corps responsive. Waterloo groups include command personnel in their strength. The crossed box is Line, double chevron is Light, horse head is Horse, star is Guard and flag is Staff. The strip below a symbol shows strength. Orange dots indicate exhausted supply.${g.commands ? " A gold dot means the formation is using its reserves. Open Army cohesion for remaining stock." : ""}</p>
 ${victoryRules()}<h3>Standing orders</h3>${modes.map((m, i) => `<p>${ico(m)} <em>${i + 1} · ${cap(m)}</em> ${tips[m]}.</p>`).join("")}
 <h3>Friction</h3><p>Mist, missing staff, long courier routes or an entirely unsupplied group delay movement by one turn. Roads are fastest. Rain slows travel off roads. Heights extend sight. High intervening ground and woods can hide the reverse slope. Opening reports extend initial sight outside Waterloo and mist. Shaded land is out of sight. A faded question mark is a last report, kept for up to four turns.</p>
 <p>Supply travels up to ${g.supplyRange} connected hexes from a supply base (HQ or an active Prussian entry), blocked by enemy presence and impassable water. The supply overlay colors visible hexes green or red. Exhausted formations slow down. Low morale triggers a retreat and an individual rally order.</p>
 <h3>Controls</h3><p>Drag or use arrow keys to pan. Pinch, scroll or use + and − to zoom. F fits the field. Space finds the selection. B opens the roster, M the map layers and L the log. Z undoes. Enter ends the turn. Esc opens the campaign desk.</p>`,
    );
  }
  function brief() {
    modal(
      spec.name,
      `<p class="eyebrow">${spec.subtitle} · ${spec.date}</p><p>You command ${spec.sides[side]} on a ${g.map.w} × ${g.map.h} field. ${spec.aim}</p>
 ${
   g.map.geo
     ? `<a class="thin" href="./grand.html?history=1">Walk through the historical day</a><h3>18 June · 11:30 to 20:30</h3>
 <p>Each turn covers five minutes. Occupy a single objective to claim it. In the shaded Plancenoit district a side needs more than a 15% lead in local effective strength for two turns. The center counts double. Each location stays yours until recaptured. Play ends after turn 108 or elimination.</p>${g.armies ? victoryRules() : "<p>Higher final control wins.</p>"}
 <p>The ground starts damp and dries at 14:00. The Ohain ridge blocks sight. Walled farms offer extra protection. A fresh supplied formation ordered to the same farm can relieve a weakened garrison from an adjacent hex. Holding the garden contributes to Hougoumont’s protection. Headquarters symbols mark supply bases.</p>
 <p>North is up · ${g.map.geo.pitch.toFixed(1)} m between neighboring hex centers. The farms and villages follow geographic reference points. Relief and individual positions are estimates.</p>
 <h3>Approximate forces</h3><p>France 72,000 · Anglo-Allied 68,000 · Prussia 48,000 arriving from the east. The counters group formations at different scales.</p>`
     : `<p>Occupy an objective to claim it. ${g.map.site === "leipzig" ? "In the shaded Leipzig district, maintain more than a 15% local strength advantage for two turns. The center counts double. " : ""}Play ends after turn ${spec.limit} or elimination. Formations use equal strength weights for this map.</p>${victoryRules()}`
 }
 <h3>Reinforcements</h3><p>${
   g.corps
     .filter((c) => (g.map.geo || c.side === side) && c.due > 1)
     .map((c) => c.name + " · " + c.role + " · " + g.clock(c.due) + " · Turn " + c.due)
     .join("<br>") || "All corps begin on the field."
 }</p>
 <p>Inspired by the historical battle. Terrain, timings and deployments are game abstractions.</p>${btn("help", "Field manual")}`,
    );
  }
  function army() {
    modal(
      "Order of battle",
      g.corps
        .filter((c) => c.side === side)
        .map((c) => {
          const us = g.members(c.id);
          const o = g.plans[side].find((o) => o.c === c.id && o.unit === null) || c.pending || c.order;
          return (
            '<button class="entry" data-do="find" data-n="' +
            us[0]?.id +
            '" ' +
            (!us.length ? "disabled" : "") +
            "><span><b>" +
            c.name +
            " · " +
            c.role +
            "</b><small>" +
            (g.map.geo ? c.army + " · " + c.men.toLocaleString("en") + " initial · " : "") +
            us.length +
            " formations · " +
            us.filter((u) => u.supplied).length +
            " supplied" +
            (g.commands && us.length
              ? " · " + Math.min(...us.map((u) => u.stock)) * 5 + " min minimum stock"
              : "") +
            "</small></span><strong>" +
            (g.broken(c)
              ? "Retreat"
              : us.length
                ? cap(o.mode)
                : c.due > g.turn
                  ? "Turn " + c.due
                  : "Dispersed") +
            "</strong></button>"
          );
        })
        .join(""),
    );
  }
  function log() {
    modal(
      "Dispatches",
      g.log
        .filter((e) => e.side < 0 || e.side === side)
        .map((e) => '<div class="entry"><strong>Turn ' + e.turn + "</strong>" + e.text + "</div>")
        .join(""),
    );
  }
  function results() {
    modal(
      g.winner === -1 ? "Draw" : g.winner === side ? "Victory" : "Defeat",
      "<p>" +
        spec.name +
        " · Turn " +
        g.turn +
        "</p>" +
        (outcome() ||
          "<h3>" +
            spec.sides[0] +
            " " +
            g.score[0] +
            " — " +
            g.score[1] +
            " " +
            spec.sides[1] +
            "</h3>") +
        '<div class="options">' +
        btn("new", "New campaign") +
        btn("close", "Review field") +
        "</div>",
    );
  }
  function orders() {
    const u = g.units[ui.id],
      c = g.corps[u.c];
    const due = ui.at || g.turn;
    const lines = g.corps
      .filter((x) => x.side === side)
      .flatMap((x) =>
        [x, ...g.members(x.id)].map((a) => {
          const draft = g.plans[side].find((o) => o.c === x.id && o.unit === (a === x ? null : a.id));
          const order = draft || a.pending || a.order;
          if (!order || (a === x && !g.members(x.id).length)) return "";
          const goal = g.goals.find((p) => p.i === order.target);
          const when = order.at ?? (draft ? g.turn + g.delay(draft) : null);
          return `<div class="entry"><span>${x.name} · ${a === x ? x.role : types[a.type].name}<small>${cap(order.mode)} ${goal?.name ?? (order.target >= 0 ? v.coord(order.target) : "")}</small></span><strong>${when ? g.clock(when) : "Active"}</strong></div>`;
        }),
      )
      .join("");
    modal(
      "Orders & timing",
      `<p class="eyebrow">${c.name} · ${c.role} · ${ui.single ? types[u.type].name : "All formations"}</p>
 <label>Earliest execution for new orders<select id="execute">${Array.from({ length: spec.limit - g.turn + 1 }, (_, i) => `<option value="${g.turn + i}" ${g.turn + i === due ? "selected" : ""}>${i ? g.clock(g.turn + i) + " · Turn " + (g.turn + i) : "As soon as delivered"}</option>`).join("")}</select></label>
 <p>The time applies to orders written this turn. Existing orders continue until delivery. Use the same time to coordinate several groups.</p>
 <div class="options">${btn("schedule", "Use this time") + btn("reserve", "Keep in reserve") + btn("withdraw", "Withdraw to hex") + btn("close", "Cancel")}</div>
 <p>Reserve and Withdraw keep staff from redirecting the group. Give a new order to release it. Withdraw favors a less crowded route away from contact.</p>
 <h3>Main effort</h3>
 <p>Choose one objective for staff to prioritize with the remaining dispatches. You can undo the proposals before ending the turn.</p>
 <div class="options">${g.goals.map((o) => `<button class="thin" data-do="concentrate" data-n="${o.i}">${o.name}</button>`).join("")}</div>
 <h3>Dispatch ledger</h3>${lines}`,
    );
  }
  function delegate(focus = null) {
    if (g.done) return;
    const prev = g.plans[side];
    g.delegate(side, focus, ui.at);
    const count = g.plans[side].length - prev.length;
    if (count) undo.push(prev);
    notice(count ? count + " staff orders added" : "No further staff orders available");
    render();
    save();
  }

  function act(k, n) {
    if (guiding && historyAction(k, n)) return;
    const u = g.units[ui.id];
    if (modes.includes(k)) {
      if (!u || g.done || u.routed) return;
      if (dlg.open && $("execute")) {
        ui.at = Number($("execute").value) > g.turn ? +$("execute").value : null;
        dlg.close();
      }
      ui.mode = k;
      if (k === "hold" || k === "rally" || k === "reserve") issue(-1);
      render();
      return;
    }
    switch (k) {
      case "new":
        newGame();
        break;
      case "begin": {
        if (!$("seed").reportValidity()) return;
        const game = new Campaign({
          site: $("site").value,
          width: +$("size").value,
          seed: +$("seed").value,
        });
        dlg.close();
        start(game, +$("seat").value);
        save();
        break;
      }
      case "menu":
        menu();
        break;
      case "lesson":
        lesson();
        break;
      case "simulate":
        simulate();
        break;
      case "close":
        dlg.close();
        break;
      case "army":
        army();
        break;
      case "cohesion":
        if (g.armies) readiness();
        break;
      case "brief":
        brief();
        break;
      case "help":
        help();
        break;
      case "log":
        log();
        break;
      case "fold":
        folded = !folded;
        header();
        break;
      case "jump":
        v.center(n);
        if (innerWidth < 741) {
          folded = true;
          header();
        }
        break;
      case "find":
        dlg.close();
        ui.single = false;
        select(n, true);
        break;
      case "next": {
        if (!u) break;
        const us = ui.single
          ? g.members(u.c)
          : g.corps
              .filter((c) => c.side === side)
              .map((c) => g.members(c.id)[0])
              .filter(Boolean);
        select(us[(us.findIndex((x) => (ui.single ? x === u : x.c === u.c)) + 1) % us.length].id, true);
        break;
      }
      case "scope":
        ui.single = !ui.single;
        render();
        break;
      case "orders":
        if (u && !u.routed && !g.done) orders();
        break;
      case "schedule":
      case "concentrate":
        ui.at = Number($("execute").value) > g.turn ? +$("execute").value : null;
        dlg.close();
        if (k === "concentrate") delegate(n);
        else render();
        break;
      case "staff":
        delegate();
        break;
      case "undo":
        if (undo.length) {
          g.plans[side] = undo.pop();
          render();
          save();
          notice("Last edit undone");
        }
        break;
      case "end":
        end();
        break;
      case "layers":
        $("layers").hidden = !$("layers").hidden;
        break;
      case "sound":
        sound = !sound;
        document.querySelector("[data-do=sound]").innerHTML = ico(sound ? "sound" : "mute");
        tone(512);
        break;
      case "zoomIn":
        v.zoom(1.25);
        break;
      case "zoomOut":
        v.zoom(0.8);
        break;
      case "fit":
        v.z = v.fit;
        v.x = v.mw / 2;
        v.y = v.mh / 2;
        v.move();
        break;
      case "focus":
        if (u) {
          v.z = Math.max(v.z, 22);
          v.center(u.i);
        }
        break;
    }
  }
  document.addEventListener("click", (e) => {
    const b = e.target.closest("[data-do]");
    if (b && !b.disabled) act(b.dataset.do, +b.dataset.n);
  });
  document.addEventListener("keydown", (e) => {
    if (dlg.open || e.ctrlKey || e.metaKey || e.altKey || e.target.matches("input,select")) return;
    const k = e.key.toLowerCase(),
      dir = { arrowleft: [-55, 0], arrowright: [55, 0], arrowup: [0, -55], arrowdown: [0, 55] }[k];
    if (dir) {
      e.preventDefault();
      v.move(...dir);
      return;
    }
    if (e.repeat) return;
    if ((k === " " || k === "enter") && e.target.matches("button:focus-visible")) return;
    const action =
      modes[Number(k) - 1] ||
      {
        escape: "menu",
        "?": "help",
        b: "army",
        l: "log",
        m: "layers",
        z: "undo",
        "+": "zoomIn",
        "=": "zoomIn",
        "-": "zoomOut",
        f: "fit",
        " ": "focus",
        enter: "end",
      }[k];
    if (action) {
      e.preventDefault();
      act(action);
    }
  });
  let saved;
  try {
    const data = JSON.parse(localStorage.getItem(key));
    if (data && [0, 1].includes(data.side))
      saved = [Campaign.restore(data.game), data.side, data.id, data.single];
  } catch {}
  if (guiding) {
    document.body.classList.add("guide");
    const report = query.get("report") === "1";
    guideTurn(report ? 109 : 1, 0);
    if (report) fieldReport();
  } else start(...(saved || [new Campaign()]));
  if (!guiding && location.hash === "#lesson") lesson();
})();
