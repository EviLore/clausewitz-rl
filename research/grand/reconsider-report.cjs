// Fit on independent opening panels. Both schedules and the timing gate
// see exactly the same public fields, with late fields only after waiting.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { isDeepStrictEqual } = require("node:util");
const { FEATURES } = require("./review-game.cjs");
const { fit, fitDensity, chooseGate, choosePlan } = require("./pressure-policy.cjs");
const { mean, keyed, validate, flatten, stats, frozen } = require("./pressure-report.cjs");
const { panels, groups, jobs, sources } = require("./reconsider-run.cjs");
const { score } = require("./assignment-screen.cjs");
const { contrast } = require("./assignment-report.cjs");
const { passed } = require("./position-report.cjs");

const zero = Object.freeze(keyed(FEATURES, () => 0));
const names = ["fit", "replicate"];
const farmAt = (t, decision) => (decision === "farm" ? "farm" + t : "ridge");
function train(rows, split) {
  assert(names.includes(split));
  const sample = flatten(rows.filter((r) => r.split === split));
  // For the two fixed-56 memory controls, change only the reference for
  // local counts. Zero makes the three change columns duplicates of the
  // current counts, which win ties. No other outputs of these fits are used.
  function local(reference) {
    return fitDensity(sample.map((r) => ({ ...r, views: { ...r.views, 43: reference(r.views) } })))
      .scheduled[56];
  }
  return {
    current: fit(sample),
    density: fitDensity(sample),
    local: local(() => zero),
    recent: local((x) => x[47]),
  };
}

// A live caller can supply a lazy read. It is never invoked on early commits.
function decide(model, view, first, read) {
  const t = chooseGate(model.gate, view, first) === "wait" ? 56 : 47;
  return { turn: t, action: farmAt(t, choosePlan(model.scheduled[t], t === 47 ? view : read(), first)) };
}

function play(row, model) {
  const { seed, draw, futureSeed, opponent, views: v, outcomes } = row;
  const first = v[43];
  const early = choosePlan(model.scheduled[47], v[47], first);
  const late = choosePlan(model.scheduled[56], v[56], first);
  const gate = decide(model, v[47], first, () => v[56]);
  const actions = {
    early: farmAt(47, early),
    late: farmAt(56, late),
    delayed: farmAt(56, early),
    blind: farmAt(56, choosePlan(model.blind, v[47], first)),
    gate: gate.action,
    frozen: farmAt(47, frozen(v[47])),
  };
  actions.fixed = actions[model.fixedTurn === 47 ? "early" : "late"];
  assert.equal(actions.gate, actions[gate.turn === 47 ? "early" : "late"]);
  const y = keyed(Object.keys(actions), (k) => outcomes[actions[k]]);
  const returns = keyed(Object.keys(actions), (k) => score(y[k]));
  return { seed, draw, futureSeed, opponent, actions, turn: gate.turn, y, returns, outcomes };
}
const diff = (rows, a, b) => contrast(rows, (r) => r.returns[a] - r.returns[b]);

function hidden(plays, opponents) {
  const rows = plays.filter((r) => opponents.includes(r.opponent));
  const pairs = Object.values(Object.groupBy(rows, (r) => r.futureSeed));
  let different = 0;
  for (const pair of pairs) {
    assert.equal(pair.length, 2);
    const [a, b] = pair;
    assert.equal(a.turn, b.turn);
    assert.equal(a.actions.early, b.actions.early);
    assert.equal(a.actions.blind, b.actions.blind);
    different += Number(a.actions.late !== b.actions.late);
    const bound = Math.max(
      ...["farm47", "farm56", "ridge"].map((k) => mean(pair.map((r) => score(r.outcomes[k])))),
    );
    for (const r of pair) {
      r.returns.bound = bound;
      // Only the final observation is exchanged. These two histories
      // are identical at the first decision and share the same future.
      r.returns.shuffled = mean(pair.map((q) => score(r.outcomes[q.actions.late])));
    }
  }
  const result = {
    pairs: pairs.length,
    different,
    scores: keyed(["bound", "early", "late", "blind", "gate", "shuffled"], (k) =>
      mean(rows.map((r) => r.returns[k])),
    ),
    vsBound: diff(rows, "late", "bound"),
    vsBlind: diff(rows, "late", "blind"),
    vsShuffle: diff(rows, "late", "shuffled"),
  };
  result.resolved = [result.vsBound, result.vsBlind, result.vsShuffle].every(passed);
  return result;
}
function evaluate(sample, model, opponents) {
  const plays = sample.map((r) => play(r, model));
  const pairedHidden = hidden(plays, opponents.slice(1, 3));
  const byOpponent = keyed(opponents, (o) => {
    const group = plays.filter((p) => p.opponent === o);
    return {
      wait: group.filter((r) => r.turn === 56).length,
      ...keyed(["early", "late", "gate", "blind", "frozen"], (k) =>
        mean(group.map((p) => p.returns[k])),
      ),
    };
  });
  const scores = keyed(Object.keys(plays[0].actions), (k) => stats(plays.map((p) => p.y[k])));
  const timing = {
    vsEarly: diff(plays, "gate", "early"),
    vsLate: diff(plays, "gate", "late"),
    vsFixed: diff(plays, "gate", "fixed"),
  };
  timing.passed = [timing.vsEarly, timing.vsLate, timing.vsFixed].every(passed);
  return {
    fixedTurn: model.fixedTurn,
    games: plays.length,
    wait: plays.filter((r) => r.turn === 56).length,
    scores,
    byOpponent,
    timing,
    hidden: pairedHidden,
    lateVsEarly: diff(plays, "late", "early"),
    delayEffect: diff(plays, "delayed", "early"),
    refreshEffect: diff(plays, "late", "delayed"),
    lateVsBlind: diff(plays, "late", "blind"),
    lateVsFrozen: diff(plays, "late", "frozen"),
    // Even a per-game clairvoyant gate is restricted to the learned choices.
    bestOfBoth: mean(plays.map((p) => Math.max(p.returns.early, p.returns.late))),
  };
}
function memory(sample, models) {
  const ps = sample.map(({ seed, draw, views: v, outcomes }) => {
    const local = farmAt(56, choosePlan(models.local, v[56], zero));
    const recent = farmAt(56, choosePlan(models.recent, v[56], v[47]));
    return { seed, draw, local: outcomes[local], recent: outcomes[recent], changed: local !== recent };
  });
  return {
    local: stats(ps.map((p) => p.local)),
    recent: stats(ps.map((p) => p.recent)),
    changes: ps.filter((p) => p.changed).length,
    vsLocal: contrast(ps, (p) => score(p.recent) - score(p.local)),
  };
}
function report(archive) {
  const cost = validate(archive, panels, jobs());
  const models = keyed(names, (k) => train(archive.rows, k));
  const check = archive.rows.filter((r) => r.split === "check");
  const results = keyed(Object.keys(groups), (name) => {
    const opponents = groups[name],
      sample = flatten(check, opponents);
    const fits = keyed(names, (k) => {
      const model = models[k];
      return {
        current: evaluate(sample, model.current, opponents),
        density: evaluate(sample, model.density, opponents),
        memory: memory(sample, model),
      };
    });
    const both = (f) => names.every((k) => f(fits[k]));
    const criteria = keyed(["current", "density"], (k) => ({
      timing: both((m) => m[k].timing.passed),
      lateInformation: both((m) => passed(m[k].lateVsBlind)),
      hidden: both((m) => m[k].hidden.resolved),
    }));
    criteria.recentMemory = both((m) => passed(m.memory.vsLocal));
    if (name === "simultaneous")
      for (const family of ["current", "density"])
        for (const k of names) {
          const test = fits[k][family].hidden;
          assert.equal(test.different, 0);
          assert.deepEqual(test.vsShuffle.ci95, [0, 0]);
          assert(test.vsBound.gain <= 0);
        }
    return { criteria, ...fits };
  });
  return { cost, models, results };
}
if (require.main === module) {
  const archive = JSON.parse(
    fs.readFileSync(process.argv[2] || __dirname + "/reconsider-v1.json", "utf8"),
  );
  if (!isDeepStrictEqual(archive.sources, sources()))
    console.warn("Source mismatch. Scoring saved games only.");
  console.log(JSON.stringify(report(archive), (k, v) => (typeof v === "number" ? +v.toFixed(6) : v), 2));
}
module.exports = { train, decide, play, hidden, evaluate, memory, report };
