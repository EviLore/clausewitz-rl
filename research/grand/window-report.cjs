// Score the predeclared timing test on archived continuations. Fit labels
// never contain an opponent name, a hidden state, or a realized maximum.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { isDeepStrictEqual } = require("node:util");
const { FEATURES } = require("./review-game.cjs");
const { PLANS, outcome } = require("./window-game.cjs");
const { SCREEN, jobs, fingerprints } = require("./window-run.cjs");
const { fit, choose } = require("./window-policy.cjs");
const { paired } = require("./adaptive-report.cjs");
const PANELS = require("./window-panels.json");
const TURNS = PANELS[0].turns;
const LATE = TURNS.indexOf(56);
const values = [1, 1, 1, 3, 3];
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
const score = (y) => (y.winner === 0 ? 1 : y.winner === 1 ? 0 : 0.5);
const signature = (view) => FEATURES.map((key) => view[key]);
const group = (rows, key) => {
  const groups = new Map();
  for (const r of rows) {
    const k = key(r);
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(r);
  }
  return [...groups.values()];
};

function validate(archive) {
  assert.deepEqual(archive.panels, PANELS, "Unexpected panel design");
  // Also check for stream collisions with the separate development search.
  const list = jobs([SCREEN, ...PANELS]).filter((j) => j.split !== "screen");
  const { rows } = archive;
  assert.equal(rows.length, list.length, "Missing or extra records");
  const first = new Map();
  const fields = [...FEATURES].sort();
  for (const [index, row] of rows.entries()) {
    const { views, stay, alternatives, ...job } = row;
    assert.deepEqual(job, list[index], "Unexpected scenario");
    assert.equal(views.length, TURNS.length);
    for (const x of views) {
      assert.deepEqual(Object.keys(x).sort(), fields, "Invalid public view");
      assert(Object.values(x).every(Number.isFinite));
    }
    const key = [job.seed, job.opponent, job.switchTurn].join("/");
    if (!first.has(key)) first.set(key, views[0]);
    assert.deepEqual(views[0], first.get(key), "Future stream affected first view");
    // Every draw contains the already visible opponent followed by the two
    // late switches. At the start of the switch turn no new orders have run.
    if (index % 3 === 2) {
      const sibling = rows[index - 1];
      assert.equal(sibling.futureSeed, row.futureSeed);
      for (const [i, t] of TURNS.entries())
        if (t <= job.switchTurn)
          assert.deepEqual(views[i], sibling.views[i], "Hidden switch leaked into public reports");
    }
    assert.equal(alternatives.length, TURNS.length);
    assert(alternatives.every((pair) => pair.length === PLANS.length - 1));
    for (const y of [stay, ...alternatives.flat()]) {
      assert([-1, 0, 1].includes(y.winner) && typeof y.lostOrg === "boolean");
      assert.equal(y.goals.length, values.length);
      assert(y.goals.every((v) => [-1, 0, 1].includes(v)));
      const margin = y.goals.reduce(
        (s, v, k) => s + (v === -1 ? 0 : v === 0 ? values[k] : -values[k]),
        0,
      );
      assert.equal(y.margin, margin, "Mismatch with qualified objectives");
      assert(Number.isInteger(y.turns) && y.turns >= TURNS[0] && y.turns <= 108);
      assert(Number.isInteger(y.empty) && y.empty >= 0 && y.empty <= y.turns);
      const active = y.turns - y.empty;
      assert(Number.isInteger(y.orders) && y.orders >= active && y.orders <= active * 4);
    }
  }
}

function train(rows, split) {
  if (!["fit", "replicate"].includes(split)) throw Error("Only training panels may be fitted");
  const examples = rows
    .filter((r) => r.split === split)
    .map((r) => ({
      split: "fit",
      seed: r.seed,
      views: r.views,
      scores: TURNS.map((_, i) => PLANS.map((p) => score(outcome(r, i, p)))),
    }));
  const model = fit(examples, LATE);
  const actions = TURNS.flatMap((t, i) =>
    PLANS.map((plan, j) => ({ i, plan, value: mean(examples.map((r) => r.scores[i][j])) })),
  );
  const unconditional = actions.sort((a, b) => b.value - a.value)[0];
  return { ...model, unconditional };
}

// This is the entire deployed policy. At intermediate turns the decision
// to wait has already been made. It receives no reports from the future.
function decide(model, turn, view) {
  if (turn === TURNS[0] && choose(model.gate, view) === "act") return choose(model.scheduled[0], view);
  if (turn < TURNS[LATE]) return "wait";
  if (turn !== TURNS[LATE]) throw Error("Past decision window");
  return choose(model.scheduled[LATE], view);
}

function evaluate(row, model) {
  const { seed, draw, opponent, switchTurn, views } = row;
  const first = decide(model, TURNS[0], views[0]);
  const waits = first === "wait";
  const plan = waits ? decide(model, TURNS[LATE], views[LATE]) : first;
  const scheduled = TURNS.map((_, i) => choose(model.scheduled[i], views[i]));
  const y = Object.fromEntries(TURNS.map((t, i) => [t, outcome(row, i, scheduled[i])]));
  y.E = y[TURNS[0]];
  y.L = y[TURNS[LATE]];
  y.S = outcome(row, LATE, scheduled[0]);
  y.B = outcome(row, LATE, choose(model.blind, views[0]));
  y.conditional = outcome(row, waits ? LATE : 0, plan);
  y.withoutFresh = waits ? y.B : y.E;
  y.fixed = y[TURNS[model.bestIndex]];
  y.unconditional = outcome(row, model.unconditional.i, model.unconditional.plan);
  const scores = Object.fromEntries(Object.entries(y).map(([k, v]) => [k, score(v)]));
  return {
    seed,
    draw,
    variant: opponent + "@" + switchTurn,
    visible: switchTurn < TURNS[0],
    row,
    waits,
    plan,
    y,
    scores,
  };
}

function controls(plays, model) {
  for (const trio of group(plays, (p) => p.row.futureSeed)) {
    assert.equal(trio.length, 3);
    const hidden = trio.filter((p) => !p.visible);
    assert.equal(hidden.length, 2);
    assert.equal(hidden[0].waits, hidden[1].waits);
    for (const p of trio) {
      // Exact expected return under permutations of the three stopping times.
      p.scores.shuffle = mean(trio.map((q) => (q.waits ? p.scores.L : p.scores.E)));
      if (!p.visible) {
        const twin = hidden.find((q) => q !== p);
        const dest = choose(model.scheduled[LATE], twin.row.views[LATE]);
        p.scores.swapped = score(outcome(p.row, LATE, dest));
      }
    }
    // Relaxed upper bound on any fixed-time choice. Hindsight can identify
    // even the future seed, but cannot separate identical observed histories.
    for (const [i, t] of TURNS.entries()) {
      const groups = group(trio, (p) => JSON.stringify(p.row.views.slice(0, i + 1).map(signature)));
      for (const matches of groups) {
        const top = Math.max(
          ...PLANS.map((plan) => mean(matches.map((p) => score(outcome(p.row, i, plan))))),
        );
        for (const p of matches) p.scores["bound" + t] = top;
      }
    }
  }
}

// Post-hoc ceiling on this finite sample. Every node has the same complete
// observed history. It can commit to one destination for *all* its rows or
// wait and branch on the next report. Pool identical histories even across
// different opening and future seeds. Neither fit nor evaluation uses these
// hindsight choices. Randomizing cannot improve a linear mean score here.
function historyCeiling(rows, dates) {
  if (
    !rows.length ||
    !dates.length ||
    !dates.every((i, j) => Number.isInteger(i) && i >= 0 && i < TURNS.length && (!j || dates[j - 1] < i))
  )
    throw Error("Expected games and increasing review indices");
  function solve(pool, depth) {
    const i = dates[depth];
    const classes = group(pool, (r) => JSON.stringify(signature(r.views[i])));
    let total = 0;
    for (const peers of classes) {
      const act = PLANS.map((plan) => peers.reduce((s, r) => s + score(outcome(r, i, plan)), 0));
      const wait = depth + 1 < dates.length ? solve(peers, depth + 1) : 0;
      total += Math.max(wait, ...act);
    }
    return total;
  }
  return solve(rows, 0) / rows.length;
}

// Resample the complete set of opponent and future siblings together.
// The per-draw contrasts check direction without pooling fits or seeds.
function contrast(plays, delta) {
  const clusters = group(plays, (p) => p.seed);
  const draws = group(plays, (p) => p.draw);
  return {
    ...paired(clusters.map((cluster) => mean(cluster.map(delta)))),
    byDraw: draws.map((rows) => mean(rows.map(delta))),
  };
}
const diff = (ps, a, b) => contrast(ps, (p) => p.scores[a] - p.scores[b]);
function breakdown(plays) {
  return {
    games: plays.length,
    waits: plays.filter((p) => p.waits).length,
    destinations: Object.fromEntries(
      PLANS.map((dest) => [dest, plays.filter((p) => p.plan === dest).length]),
    ),
    scores: Object.fromEntries(
      ["E", "S", "B", "L", "conditional", "fixed"].map((k) => [k, mean(plays.map((p) => p.scores[k]))]),
    ),
    delayCost: diff(plays, "E", "S"),
    retuning: diff(plays, "B", "S"),
    information: diff(plays, "L", "B"),
  };
}
function summary(rows, model) {
  const plays = rows.map((r) => evaluate(r, model));
  controls(plays, model);
  const visible = plays.filter((p) => p.visible),
    hidden = plays.filter((p) => !p.visible);
  const scores = Object.fromEntries(
    Object.keys(plays[0].scores)
      .filter((k) => k !== "swapped")
      .map((k) => [k, mean(plays.map((p) => p.scores[k]))]),
  );
  const outcomes = {};
  for (const key of ["conditional", "fixed", "E", "L", "unconditional"]) {
    const ys = plays.map((p) => p.y[key]);
    outcomes[key] = {
      wdl: [0, -1, 1].map((w) => ys.filter((y) => y.winner === w).length),
      meanMargin: mean(ys.map((y) => y.margin)),
      lostOrg: ys.filter((y) => y.lostOrg).length,
    };
  }
  const mechanisms = {};
  for (const [name, measure] of [
    ["lostOrg", (y) => Number(y.lostOrg)],
    ...[0, 1].flatMap((side) =>
      values.map((_, i) => ["side" + side + "goal" + i, (y) => Number(y.goals[i] === side)]),
    ),
  ]) {
    mechanisms[name] = {
      early: mean(visible.map((p) => measure(p.y.E))),
      delayed: mean(visible.map((p) => measure(p.y.S))),
      delta: contrast(visible, (p) => measure(p.y.E) - measure(p.y.S)),
    };
  }
  const byVariant = Object.fromEntries(
    group(plays, (p) => p.variant).map((ps) => [ps[0].variant, breakdown(ps)]),
  );
  const comparisons = {
    vsFixed: diff(plays, "conditional", "fixed"),
    vsEarly: diff(plays, "conditional", "E"),
    vsLate: diff(plays, "conditional", "L"),
    vsUnconditional: diff(plays, "conditional", "unconditional"),
    vsShuffle: diff(plays, "conditional", "shuffle"),
    vsWithoutFresh: diff(plays, "conditional", "withoutFresh"),
    earlyAdvantage: diff(visible, "E", "L"),
    lateAdvantage: diff(hidden, "L", "E"),
    newEvidence: diff(hidden, "L", "B"),
    swapLoss: diff(hidden, "L", "swapped"),
  };
  const beatsBound = Object.fromEntries(TURNS.map((t) => [t, diff(plays, "conditional", "bound" + t)]));
  // Descriptive only. A live player cannot see which of the two frozen
  // rules would have scored better on a particular draw.
  const opportunities = {};
  for (const [who, sign] of [
    ["early", 1],
    ["late", -1],
    ["tie", 0],
  ]) {
    const part = plays.filter((p) => Math.sign(p.scores.E - p.scores.L) === sign);
    opportunities[who] = {
      games: part.length,
      waited: part.filter((p) => p.waits).length,
      score: part.length ? mean(part.map((p) => p.scores.conditional)) : null,
    };
  }
  return {
    games: plays.length,
    seeds: group(plays, (p) => p.seed).length,
    scores,
    outcomes,
    byVariant,
    visible: breakdown(visible),
    hidden: breakdown(hidden),
    hiddenSwapped: mean(hidden.map((p) => p.scores.swapped)),
    mechanisms,
    opportunities,
    comparisons,
    beatsBound,
  };
}
function passes(comparisons, keys) {
  return keys.every((k) => comparisons[k].ci95[0] > 0 && comparisons[k].byDraw.every((v) => v > 0));
}
function report(archive) {
  validate(archive);
  const output = {
    positions: archive.rows.length,
    continuations: archive.rows.length * (1 + 2 * TURNS.length),
  };
  const check = archive.rows.filter((r) => r.split === "check");
  output.hindsight = {
    endpoints: historyCeiling(check, [0, LATE]),
    allDates: historyCeiling(
      check,
      TURNS.map((_, i) => i),
    ),
  };
  for (const split of ["fit", "replicate"]) {
    const model = train(archive.rows, split),
      run = (output[split] = { model });
    for (const panel of ["check", "shifted"]) {
      const result = (run[panel] = summary(
        archive.rows.filter((r) => r.split === panel),
        model,
      ));
      result.timing = passes(result.comparisons, ["vsFixed", "vsEarly", "vsLate"]);
      result.reversal = passes(result.comparisons, ["earlyAdvantage", "lateAdvantage"]);
      result.information = passes(result.comparisons, ["newEvidence", "swapLoss"]);
    }
  }
  output.replicated = Object.fromEntries(
    ["timing", "reversal", "information"].map((k) => [
      k,
      output.fit.check[k] && output.replicate.check[k],
    ]),
  );
  return output;
}
if (require.main === module) {
  const archive = JSON.parse(fs.readFileSync(process.argv[2] || __dirname + "/window-v1.json", "utf8"));
  if (!isDeepStrictEqual(archive.sources, fingerprints()))
    console.warn("Simulation sources differ. Scoring only archived games.");
  console.log(JSON.stringify(report(archive), (k, v) => (typeof v === "number" ? +v.toFixed(6) : v), 2));
}
module.exports = {
  validate,
  train,
  decide,
  evaluate,
  controls,
  summary,
  contrast,
  historyCeiling,
  report,
  TURNS,
  LATE,
};
