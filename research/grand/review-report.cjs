// Evaluate a stopping decision using complete counterfactual outcomes. A player
// receives a single current view and never receives the scenario or outcome.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { isDeepStrictEqual } = require("node:util");
const { ACTIONS, FEATURES, PLANS, REVIEW_TURNS } = require("./review-game.cjs");
const { design, sources } = require("./review-run.cjs");
const { scatteredJobs, fingerprints } = require("./review-scatter.cjs");
const { fit, choose } = require("./review-policy.cjs");
const previous = require("./adaptive-report.cjs");

const mean = (xs) => xs.reduce((s, v) => s + v, 0) / xs.length;
const action = (plan, turn) => (plan === "farm" ? "farm" : plan + turn);
const byTurn = (fn) => Object.fromEntries(REVIEW_TURNS.map((t, i) => [t, fn(t, i)]));

function validate(rows, jobs = design()) {
  assert.equal(rows.length, jobs.length, "Missing or extra jobs");
  const names = [...FEATURES].sort();
  let staff;
  for (const [i, r] of rows.entries()) {
    const { split, seed, opponent, switchTurn, futureSeed, views, outcomes } = r;
    assert.deepEqual(
      { split, seed, opponent, switchTurn, futureSeed },
      jobs[i],
      "Wrong scenario or split",
    );
    assert.equal(views.length, REVIEW_TURNS.length);
    if (opponent === "staff") staff = r;
    for (const [j, x] of views.entries()) {
      assert.deepEqual(Object.keys(x).sort(), names, "Non-public or missing feature");
      assert(Object.values(x).every(Number.isFinite));
      // At the start of a switch turn the opponent has not acted yet.
      if (switchTurn >= REVIEW_TURNS[j]) {
        assert.equal(staff.seed, seed);
        assert.deepEqual(x, staff.views[j], "A future change affected the current observation");
      }
    }
    assert.equal(outcomes.length, ACTIONS.length);
    for (const y of outcomes) {
      assert([0, 1, -1].includes(y.winner));
      assert.equal(y.score, y.winner === 0 ? 1 : y.winner === 1 ? 0 : 0.5);
      assert.equal(typeof y.lostOrg, "boolean");
      assert(Number.isInteger(y.margin));
      assert(Number.isInteger(y.turns) && y.turns >= 29 && y.turns <= 108);
      assert(Number.isInteger(y.empty) && y.empty >= 0 && y.empty <= y.turns);
      const issued = y.turns - y.empty;
      assert(Number.isInteger(y.orders) && y.orders >= issued && y.orders <= 4 * issued);
    }
  }
}

function train(rows, split) {
  if (!["fit", "replicate"].includes(split)) throw Error("Only the two designated fit panels may train");
  const sample = rows.filter((r) => r.split === split);
  const examples = sample.map((r) => ({
    split: "fit",
    seed: r.seed,
    features: byTurn((_, i) => r.views[i]),
    scores: byTurn((t) => PLANS.map((p) => r.outcomes[ACTIONS.indexOf(action(p, t))].score)),
  }));
  const values = ACTIONS.map((_, i) => mean(sample.map((r) => r.outcomes[i].score)));
  return { ...fit(examples), unconditional: ACTIONS[values.indexOf(Math.max(...values))] };
}

function frozenTree() {
  // Refit exactly the v1 current-view rule on its original fit data only.
  const old = previous.unpack(require("./adaptive-v1.json")).filter((r) => r.split === "fit");
  return previous.fitSelector(old, true);
}

function sequential(model, views) {
  for (const [i, t] of REVIEW_TURNS.entries()) {
    const p = choose(model.sequential[t], views[i]);
    if (p !== "wait") return { turn: t, action: action(p, t) };
  }
  throw Error("No decision at final review");
}

function decisions(row, model, frozen) {
  const picked = sequential(model, row.views);
  const fixed = byTurn((t, i) => action(choose(model.fixed[t], row.views[i]), t));
  const oldView = Object.fromEntries(Object.entries(row.views[0]).map(([k, v]) => ["t29_" + k, v]));
  const frozenPlan = PLANS[previous.choose(frozen, oldView)];
  return {
    turn: picked.turn,
    choices: {
      sequential: picked.action,
      fixed: fixed[model.fixedTurn],
      frozen: action(frozenPlan, 29),
      unconditional: model.unconditional,
      sameTime: fixed[picked.turn],
      ...fixed,
    },
  };
}

function summarize(rows, model, frozen) {
  const clusters = new Map();
  const plays = rows.map((r) => {
    const { turn, choices } = decisions(r, model, frozen);
    const outcome = (id) => r.outcomes[ACTIONS.indexOf(id)];
    const score = (id) => outcome(id).score;
    const returns = Object.fromEntries(Object.entries(choices).map(([key, id]) => [key, score(id)]));
    const p = { turn, choices, returns, outcome, score, variant: r.opponent + "@" + r.switchTurn };
    if (!clusters.has(r.seed)) clusters.set(r.seed, []);
    clusters.get(r.seed).push(p);
    return p;
  });
  // Average over every permutation within a seed. Permuting entire decisions
  // preserves revision and destination counts. Permuting only the time uses
  // the recipient's own fixed-time selector at the donor's chosen review.
  for (const group of clusters.values())
    for (const p of group) {
      p.returns.shuffleAction = mean(group.map((q) => p.score(q.choices.sequential)));
      p.returns.shuffleTime = mean(group.map((q) => p.returns[q.turn]));
    }
  const contrast = (a, b) =>
    previous.paired(
      Array.from(clusters.values(), (group) => mean(group.map((p) => p.returns[a] - p.returns[b]))),
    );
  const average = (key, group = plays) => mean(group.map((p) => p.returns[key]));
  const scores = Object.fromEntries(Object.keys(plays[0].returns).map((k) => [k, average(k)]));
  const turnCounts = (group) => byTurn((t) => group.filter((p) => p.turn === t).length);
  const actionCounts = (group) =>
    Object.fromEntries(ACTIONS.map((a) => [a, group.filter((p) => p.choices.sequential === a).length]));
  // Unattainable hindsight bounds. These use the full payoff matrix *after*
  // all decisions are made. No realized maximum feeds a tree or wait label.
  const best = (ids) => mean(plays.map((p) => Math.max(...ids.map(p.score))));
  const hindsight = {
    all: best(ACTIONS),
    atFixedTurn: best(PLANS.map((plan) => action(plan, model.fixedTurn))),
    selectAmongFixedRules: mean(plays.map((p) => Math.max(...REVIEW_TURNS.map((t) => p.returns[t])))),
  };
  const byPolicy = {};
  for (const key of ["sequential", "fixed", "frozen", "unconditional"]) {
    const outcomes = plays.map((p) => p.outcome(p.choices[key]));
    byPolicy[key] = {
      wdl: [0, -1, 1].map((w) => outcomes.filter((y) => y.winner === w).length),
      meanMargin: mean(outcomes.map((y) => y.margin)),
      lostOrg: outcomes.filter((y) => y.lostOrg).length,
    };
  }
  const byOpponent = {};
  for (const variant of new Set(plays.map((p) => p.variant))) {
    const group = plays.filter((p) => p.variant === variant);
    byOpponent[variant] = {
      sequential: average("sequential", group),
      fixed: average("fixed", group),
      frozen: average("frozen", group),
      waited: group.filter((p) => p.turn > 29).length,
      turns: turnCounts(group),
      actions: actionCounts(group),
    };
  }
  return {
    seeds: clusters.size,
    games: plays.length,
    scores,
    byPolicy,
    byOpponent,
    hindsight,
    turns: turnCounts(plays),
    meanWaitTurns: mean(plays.map((p) => p.turn - 29)),
    actions: actionCounts(plays),
    vsFixed: contrast("sequential", "fixed"),
    vsFrozen: contrast("sequential", "frozen"),
    vsUnconditional: contrast("sequential", "unconditional"),
    vsShuffled: contrast("sequential", "shuffleAction"),
    timingOnly: contrast("sameTime", "shuffleTime"),
  };
}

function report(archive, scattered) {
  validate(archive.rows);
  if (scattered) validate(scattered.rows, scatteredJobs());
  const frozen = frozenTree();
  const output = {
    positions: archive.rows.length,
    continuations: archive.rows.length * ACTIONS.length,
    frozen,
  };
  if (scattered) {
    output.supplementaryPositions = scattered.rows.length;
    output.supplementaryContinuations = scattered.rows.length * ACTIONS.length;
  }
  for (const split of ["fit", "replicate"]) {
    const model = train(archive.rows, split);
    const run = (output[split] = { model });
    for (const panel of ["check", "shifted", "reactive"])
      run[panel] = summarize(
        archive.rows.filter((r) => r.split === panel),
        model,
        frozen,
      );
    if (scattered) run.scattered = summarize(scattered.rows, model, frozen);
  }
  output.replicated = ["fit", "replicate"].every((s) => output[s].check.vsFixed.ci95[0] > 0);
  return output;
}
if (require.main === module) {
  const archive = JSON.parse(fs.readFileSync(process.argv[2] || __dirname + "/review-v1.json", "utf8"));
  const extra = process.argv[3] || (!process.argv[2] && __dirname + "/review-scatter-v1.json");
  const scattered = extra && JSON.parse(fs.readFileSync(extra, "utf8"));
  if (!isDeepStrictEqual(archive.sources, sources()))
    console.warn("Simulation sources differ from archive. Scoring only the saved rows.");
  if (scattered && !isDeepStrictEqual(scattered.sources, fingerprints()))
    console.warn("Supplementary sources differ from archive. Scoring only the saved rows.");
  console.log(
    JSON.stringify(report(archive, scattered), (k, v) => (typeof v === "number" ? +v.toFixed(6) : v), 2),
  );
}
module.exports = { validate, train, frozenTree, sequential, decisions, summarize, report };
