// Test a decision based on turn-47 reports against a common schedule chosen
// with full knowledge of both opponents' payoffs for each opening and draw.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { isDeepStrictEqual } = require("node:util");
const { jobs, sources, DATES, SPATIAL_DATES } = require("./reversal-run.cjs");
const { FEATURES } = require("./review-game.cjs");
const { fit, choose } = require("./pair-report.cjs");
const { MODELS, passed } = require("./position-report.cjs");
const { contrast } = require("./assignment-report.cjs");
const { score } = require("./assignment-screen.cjs");
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;

function validate({ rows }, spatial = false) {
  const list = jobs(spatial);
  assert.equal(rows.length, list.length);
  let steps = 0,
    continuations = 0;
  function view(x) {
    assert(Number.isInteger(x.contacts) && x.contacts >= 0);
    assert(FEATURES.every((k) => Number.isFinite(x[k])));
    for (const k of ["farm_near", "ridge_near", "east_near"])
      assert(Number.isInteger(x[k]) && x[k] >= 0 && x[k] <= x.contacts);
    assert.match(x.hash, /^[0-9a-f]{64}$/);
  }
  function ending(y, shared) {
    assert(
      [-1, 0, 1].includes(y.winner) && Number.isInteger(y.margin) && typeof y.lostOrg === "boolean",
    );
    assert.equal(y.turns, 108);
    assert(Number.isInteger(y.empty) && y.empty >= 0 && y.empty <= 108);
    assert(Number.isInteger(y.orders) && y.orders >= 108 - y.empty && y.orders <= 4 * (108 - y.empty));
    steps += y.turns - shared;
    continuations++;
  }
  for (const [i, { branches, early, ...job }] of rows.entries()) {
    assert.deepEqual(job, list[i]);
    const check = spatial || job.split === "check";
    view(early);
    steps += 37;
    const dates = spatial ? SPATIAL_DATES : check ? DATES : [39];
    assert.deepEqual(Object.keys(branches), [...dates.map(String), "rear"]);
    if (check) assert.deepEqual(branches[47].late, branches.rear.late, "Simultaneous switch leaked");
    for (const branch of Object.values(branches)) {
      steps += 9;
      view(branch.late);
      assert.deepEqual(Object.keys(branch.outcomes), ["0", "4"]);
      for (const y of Object.values(branch.outcomes)) ending(y, 46);
      if (check) ending(branch.farm, 37);
      else assert(!("farm" in branch));
    }
  }
  return { steps, continuations };
}

const FIELDS = Object.freeze(["contacts", "farm_near", "ridge_near", "east_near", "farmMinusRidge"]);
function value(view, field = "contacts") {
  if (!FIELDS.includes(field)) throw Error("Unexpected feature");
  return field === "farmMinusRidge" ? view.farm_near - view.ridge_near : view[field];
}
function train(rows, split, field = "contacts") {
  assert(["fit", "replicate"].includes(split));
  const training = rows
    .filter((r) => r.split === split)
    .flatMap(({ branches }) =>
      [branches.rear, branches[39]].map((b) => ({
        split,
        branches: { 1: { late: { contacts: value(b.late, field) }, outcomes: b.outcomes } },
      })),
    );
  assert.equal(training.length, 32);
  // Reuse the original threshold learner on the later decision.
  const { rule, fixed, fitScore } = fit(training, 1);
  return { rule: field === "contacts" ? rule : { ...rule, field }, fixed, fitScore };
}
function spatialFit(rows, split) {
  const candidates = FIELDS.map((field) => train(rows, split, field));
  return candidates.reduce((best, x) => (x.fitScore > best.fitScore ? x : best));
}

function play({ seed, draw, branches }, date, rule) {
  const pair = [branches.rear, branches[date]];
  const actions = pair.map((b) => choose(rule, value(b.late, rule.field)));
  const finals = pair.map((b, j) => b.outcomes[actions[j]]);
  const payoffs = finals.map(score);
  const fixed = (id) => mean(pair.map((b) => score(b.outcomes[id])));
  const farm = mean(pair.map((b) => score(b.farm))),
    ridge = fixed(4),
    returnFarm = fixed(0);
  const earlyBound = Math.max(farm, ridge);
  const sharedBound = Math.max(earlyBound, returnFarm);
  const lateOracle = mean(pair.map((b) => Math.max(...Object.values(b.outcomes).map(score))));
  return {
    seed,
    draw,
    actions,
    finals,
    payoffs,
    farm,
    ridge,
    returnFarm,
    earlyBound,
    sharedBound,
    lateOracle,
    matched: mean(payoffs),
    shuffled: mean(actions.map(fixed)),
  };
}

function evaluate(positions, date, rule) {
  const plays = positions.map((r) => play(r, date, rule));
  const average = (key) => mean(plays.map((p) => p[key]));
  const diff = (key) => contrast(plays, (p) => p.matched - p[key]);
  const ys = plays.flatMap((p) => p.finals);
  return {
    score: average("matched"),
    wdl: [0, -1, 1].map((w) => ys.filter((y) => y.winner === w).length),
    meanMargin: mean(ys.map((y) => y.margin)),
    lostOrg: ys.filter((y) => y.lostOrg).length,
    byOpponent: [0, 1].map((i) => ({
      score: mean(plays.map((p) => p.payoffs[i])),
      returnFarm: plays.filter((p) => p.actions[i] === 0).length,
    })),
    distinctActions: plays.filter((p) => p.actions[0] !== p.actions[1]).length,
    shuffled: average("shuffled"),
    vsShuffle: diff("shuffled"),
    vsShared: diff("sharedBound"),
    vsEarly: diff("earlyBound"),
    schedules: { farm: average("farm"), ridge: average("ridge"), returnFarm: average("returnFarm") },
    earlyBound: average("earlyBound"),
    sharedBound: average("sharedBound"),
    lateOracle: average("lateOracle"),
  };
}
function report(archive, spatial) {
  const earlier = validate(archive);
  const { rows } = archive;
  const models = {
    A: train(rows, "fit"),
    B: train(rows, "replicate"),
    originalA: MODELS.A.split,
    originalB: MODELS.B.split,
  };
  if (spatial) {
    models.locationA = spatialFit(rows, "fit");
    models.locationB = spatialFit(rows, "replicate");
    assert.deepEqual(spatial.sources, archive.sources);
  }
  const cost = spatial ? validate(spatial, true) : earlier;
  const positions = spatial ? spatial.rows : rows.filter((r) => r.split === "check");
  const dates = {};
  for (const date of spatial ? SPATIAL_DATES : DATES) {
    const players = Object.fromEntries(
      Object.entries(models).map(([k, m]) => [k, evaluate(positions, date, m.rule)]),
    );
    const beats = (k) => passed(players[k].vsShared) && passed(players[k].vsShuffle);
    dates[date] = {
      ...players,
      distinctViews: positions.filter((r) => r.branches.rear.late.hash !== r.branches[date].late.hash)
        .length,
      distinctCounts: positions.filter(
        (r) => r.branches.rear.late.contacts !== r.branches[date].late.contacts,
      ).length,
      bothNew: ["A", "B"].every(beats),
      bothOriginal: ["originalA", "originalB"].every(beats),
    };
    if (spatial) {
      for (const k of ["A", "B"]) {
        const key = "location" + k;
        players[key].vsCount = contrast(
          positions,
          (r) => play(r, date, models[key].rule).matched - play(r, date, models[k].rule).matched,
        );
      }
      dates[date].bothLocation = ["locationA", "locationB"].every(
        (k) => beats(k) && passed(players[k].vsCount),
      );
      // Post hoc diagnostic. Hold the original B cutoff and direction fixed
      // and change only the region in which sightings are counted.
      const total = models.originalB.rule;
      const local = { ...total, field: "farm_near" };
      const pairs = positions.map((r) => ({
        seed: r.seed,
        draw: r.draw,
        all: play(r, date, total),
        near: play(r, date, local),
      }));
      dates[date].sameCutoff = {
        changedByOpponent: [0, 1].map(
          (i) => pairs.filter((p) => p.all.actions[i] !== p.near.actions[i]).length,
        ),
        gain: contrast(pairs, (p) => p.near.matched - p.all.matched),
      };
    }
    if (date === 47)
      for (const p of Object.values(players)) {
        assert.equal(p.distinctActions, 0);
        assert.equal(p.vsShuffle.gain, 0);
        assert(p.vsShared.gain <= 0);
      }
  }
  return { cost, models, matchedPairs: positions.length, dates };
}
if (require.main === module) {
  const archive = JSON.parse(
    fs.readFileSync(process.argv[2] || __dirname + "/reversal-v1.json", "utf8"),
  );
  if (!isDeepStrictEqual(archive.sources, sources()))
    console.warn("Simulation source mismatch. Scoring archived games only.");
  const spatial = process.argv[3] ? JSON.parse(fs.readFileSync(process.argv[3], "utf8")) : undefined;
  console.log(
    JSON.stringify(report(archive, spatial), (k, v) => (typeof v === "number" ? +v.toFixed(6) : v), 2),
  );
}
module.exports = { validate, train, spatialFit, value, play, evaluate, report };
