const test = require("node:test");
const assert = require("node:assert/strict");
const { FEATURES } = require("./review-game.cjs");
const { jobs, panels, sources } = require("./recall-run.cjs");
const { freeze, play, estimator, matched, report } = require("./recall-report.cjs");
const near = (a, b) => assert(Math.abs(a - b) < 1e-10, a + " != " + b);

test("the two thresholds are reconstructed only from the earlier training panels", () => {
  const archive = require("./reconsider-v1.json"),
    models = freeze(archive);
  for (const [key, drop] of [
    ["fit", 21],
    ["replicate", 18],
  ]) {
    assert.deepEqual(models[key].change.rule, { threshold: -drop, low: 0, high: 4 });
  }
  const base = Object.fromEntries(FEATURES.map((k) => [k, 0]));
  const row = {
    views: { 47: { ...base, farm_near: 26 }, 56: { ...base, farm_near: 8 } },
    outcomes: { farm56: { winner: 0 }, ridge: { winner: 1 } },
  };
  const a = play(row, models);
  assert(a.selected);
  assert.equal(a.arms.replicate.recent, 1);
  row.views[47].farm_near = 25;
  const b = play(row, models);
  assert(!b.selected);
  assert.equal(b.arms.replicate.recent, 0);
  assert.equal(a.arms.replicate.local, b.arms.replicate.local);
  assert.throws(() => freeze({ panels, rows: [] }));
});

const sample = [
  { seed: 1, now: 4, ridgeCount: 7, selected: true, farm: 1, ridge: 0 },
  { seed: 2, now: 4, ridgeCount: 9, selected: false, farm: 0, ridge: 1 },
  { seed: 3, now: 4, ridgeCount: 7, selected: true, farm: 0.5, ridge: 0 },
  { seed: 4, now: 9, ridgeCount: 3, selected: false, farm: 0, ridge: 1 },
];
test("current-count ceilings respect collisions and conditional shuffle matches exact enumeration", () => {
  const { evaluate } = estimator(sample);
  const r = evaluate();
  near(r.score, 3.5 / 4);
  near(r.ceiling, 2.5 / 4);
  near(r.twoCounts, 3.5 / 4);
  assert.equal(r.mixed, 3);
  const permutations = [
    [0, 1, 2],
    [1, 2, 0],
    [2, 0, 1],
    [0, 2, 1],
    [2, 1, 0],
    [1, 0, 2],
  ];
  let sum = 0;
  for (const p of permutations)
    for (const [j, i] of [...p, 3].entries())
      sum += sample[i].selected ? sample[j].farm : sample[j].ridge;
  near(r.shuffled, sum / (6 * 4));
  // After resampling the same bin can favor a different action.
  const swapped = evaluate([1, 1, 0, 3]);
  near(swapped.ceiling, 3 / 4);
  near(swapped.shuffled, (1 + 1 / 3 + 4 / 3) / 4);
  assert.deepEqual(evaluate(), r);
});

test("draws and openings remain intact when refitting the current-only ceiling", () => {
  const plays = sample.slice(0, 2).map((r, draw) => ({ ...r, seed: 1, draw }));
  const r = matched(plays);
  assert.deepEqual(r.vsCeiling.byDraw, [0, 0]);
  assert.deepEqual(r.vsCeiling.ci95, [0.5, 0.5]);
  assert.deepEqual(r.vsShuffle.ci95, [0.5, 0.5]);
  assert.equal(r.passed, false);
});
test("the matched 2 by 2 schedule shares physical paths and isolates the change in gains", () => {
  const archive = require("./recall-v1.json");
  assert.deepEqual(archive.sources, sources());
  const list = jobs();
  assert.equal(list.length, 256);
  assert.equal(new Set(list.flatMap((j) => [j.seed, j.futureSeed])).size, 384);
  assert.equal(Object.keys(panels.recall.plans).length, 9);
  const r = report(require("./reconsider-v1.json"), archive);
  assert.deepEqual(r.cost, { steps: 256 * (37 + 9 * 186), continuations: 256 * 9 * 3 });
  const c = r.comparisons;
  for (const p of Object.values(c)) {
    assert.equal(p.candidate.games, 1024);
    near(p.candidate.score, p.replicate.recent);
    near(p.candidate.score, p.conditional.score);
    assert(p.conditional.ceiling <= p.conditional.twoCounts);
    assert(p.conditional.shuffled <= p.conditional.ceiling + 1e-10);
  }
  for (const k of ["fit", "replicate"]) {
    const gain = (name) => c[name][k].vsLocal.gain;
    near(r.withdrawLater[41][k].gain, gain("41-52") - gain("41-48"));
    near(r.startEarlier[52][k].gain, gain("41-52") - gain("43-52"));
  }
});
