const test = require("node:test");
const assert = require("node:assert/strict");
const { FEATURES } = require("./review-game.cjs");
const { flatten } = require("./pressure-report.cjs");
const { previousStreams } = require("./pressure-run.cjs");
const { jobs, groups, panels, novel, familiar, sources } = require("./roster-run.cjs");
const { fit, predict, report } = require("./roster-report.cjs");
const near = (a, b) => assert(Math.abs(a - b) < 1e-10, a + " != " + b);

function view(count) {
  return { ...Object.fromEntries(FEATURES.map((k) => [k, 0])), contacts: 32, farm_near: count };
}
function example(now, prior, farm, ridge) {
  return {
    split: "recall",
    views: { 47: view(prior), 56: view(now) },
    outcomes: { farm56: { winner: farm }, ridge: { winner: ridge } },
  };
}

test("the raw-unit weights reproduce standardized ridge on orthogonal inputs", () => {
  // Both standardized columns have values ±1. Target = (zNow + zPrior)/2.
  const rows = [
    example(10, 12, 1, 0),
    example(10, 20, 1, 1),
    example(14, 12, 0, 0),
    example(14, 20, 0, 1),
  ];
  const m = fit(rows, true);
  const beta = 0.5 / 1.01;
  near(m.slopes.farm_near, beta / 2);
  near(m.slopes.previousFarm, beta / 4);
  near(m.intercept, (-12 * beta) / 2 - (16 * beta) / 4);
  for (const key of FEATURES) if (key !== "farm_near") near(m.slopes[key], 0);
  near(predict(m, rows[0].views), -2 * beta);
  near(predict(m, rows[1].views), 0);
  near(predict(m, rows[3].views), 2 * beta);
  // Duplicating every row leaves a mean-squared-error penalty unchanged.
  near(predict(fit([...rows, ...rows], true), rows[3].views), 2 * beta);
  assert.throws(() => fit([...rows, { ...rows[0], split: "roster" }], true));
});

test("the intercept is unpenalized and duplicate columns share credit", () => {
  const constant = fit([example(5, 5, -1, 1), example(5, 5, 0, -1)], true);
  near(constant.intercept, 0.5);
  for (const slope of Object.values(constant.slopes)) near(slope, 0);
  const rows = [example(4, 4, 0, 1), example(6, 6, 1, 0)];
  const m = fit(rows, true);
  near(m.slopes.farm_near, -1 / 2.01);
  near(m.slopes.previousFarm, -1 / 2.01);
  near(predict(m, rows[1].views), -2 / 2.01);
});

test("current-only training and inference have no access to turn 47", () => {
  const rows = [example(10, 12, 1, 0), example(14, 20, 0, 1)];
  for (const r of rows)
    Object.defineProperty(r.views, 47, {
      get() {
        throw Error("Read prior report");
      },
    });
  const m = fit(rows, false);
  assert.deepEqual(Object.keys(m.slopes).sort(), [...FEATURES].sort());
  near(predict(m, rows[1].views), 1 / 1.01);
  near(predict(m, rows[0].views), -1 / 1.01);
});

test("both decisions for a roster share a new opening and future with every control", () => {
  const old = previousStreams();
  for (const name of ["pressure", "reconsider", "recall"]) {
    for (const j of require("./" + name + "-run.cjs").jobs()) old.add(j.seed).add(j.futureSeed);
  }
  const list = jobs();
  assert.equal(list.length, 128);
  const streams = new Set(list.flatMap((j) => [j.seed, j.futureSeed]));
  assert.equal(streams.size, 192);
  for (const seed of streams) assert(seed >= 1000000 && !old.has(seed));
  for (const pair of Object.values(Object.groupBy(list, (j) => j.seed)))
    assert.deepEqual(
      pair.map((j) => j.draw),
      [0, 1],
    );
  assert.equal(familiar.length, 4);
  assert.equal(novel.length, 6);
  assert.deepEqual(groups, { two: [6, 7], three: [3, 5, 7], four: [3, 4, 5, 6] });
  const { plans } = panels.roster;
  for (const [name, corps] of Object.entries(groups)) {
    assert.deepEqual(plans[name], { from: 41, until: null, corps });
    assert.deepEqual(plans[name + "Temporary"], { from: 41, until: 52, corps });
  }
});

test("the two training halves recover the reported scores on the frozen familiar and novel mixtures", () => {
  const training = require("./recall-v1.json"),
    archive = require("./roster-v1.json");
  assert.deepEqual(archive.sources, sources());
  const r = report(training, archive);
  assert.deepEqual(r.cost, { steps: 128 * (37 + 10 * 186), continuations: 128 * 10 * 3 });
  const score = ({ winner }) => (winner === 0 ? 1 : winner === 1 ? 0 : 0.5);
  for (const [name, opponents] of [
    ["novel", novel],
    ["familiar", familiar],
  ]) {
    const result = r[name],
      games = flatten(archive.rows, opponents);
    assert.equal(result.games, 128 * opponents.length);
    const average = (fn) => games.reduce((s, g) => s + fn(g), 0) / games.length;
    near(
      result.ridge,
      average((g) => score(g.outcomes.ridge)),
    );
    near(
      result.farm,
      average((g) => score(g.outcomes.farm56)),
    );
    near(
      result.frozen,
      average((g) =>
        score(
          g.views[47].farm_near - g.views[56].farm_near >= 18 ? g.outcomes.farm56 : g.outcomes.ridge,
        ),
      ),
    );
    near(
      result.oracle,
      average((g) => Math.max(score(g.outcomes.ridge), score(g.outcomes.farm56))),
    );
    const fits = ["fit", "replicate"];
    for (const [i, k] of fits.entries()) {
      const sample = flatten(training.rows.slice(i * 128, (i + 1) * 128));
      assert.equal(sample.length, 1152);
      for (const arm of ["current", "memory"]) {
        const model = fit(sample, arm === "memory");
        const value = average((g) =>
          score(predict(model, g.views) > 0 ? g.outcomes.farm56 : g.outcomes.ridge),
        );
        near(result[k][arm], value);
        assert(value <= result.oracle);
      }
      const effect = result[k].vsCurrent;
      near(effect.gain, result[k].memory - result[k].current);
      near(effect.gain, (effect.byDraw[0] + effect.byDraw[1]) / 2);
    }
    assert.equal(
      result.passed,
      fits.every((k) => {
        const e = result[k].vsCurrent;
        return e.ci95[0] > 0 && e.byDraw.every((x) => x > 0);
      }),
    );
  }
});

test("quadratic fits use unique raw products, fold-local scales and no hidden history", () => {
  const { fitPath } = require("./roster-report.cjs");
  const { tune } = require("./roster-controls.cjs");
  const rows = Array.from({ length: 8 }, (_, seed) => {
    const r = example(
      seed % 4,
      11,
      seed % 4 === 0 || seed % 4 === 3 ? 0 : 1,
      seed % 4 === 0 || seed % 4 === 3 ? 1 : 0,
    );
    r.seed = seed;
    Object.defineProperty(r.views, 47, {
      get() {
        throw Error("Read prior report");
      },
    });
    return r;
  });
  const [reduced] = fitPath(rows, false, "local", [0.01]);
  assert.equal(Object.keys(reduced.slopes).length, 12);
  assert(reduced.slopes["farm_near*farm_near"] > 0);
  const { model } = tune(rows, false);
  assert.equal(Object.keys(model.slopes).length, 65);
  for (const row of rows) assert.equal(predict(model, row.views) > 0, row.outcomes.farm56.winner === 0);
  const [augmented] = fitPath([example(2, 4, 0, 1), example(3, 6, 1, 0)], true, "quadratic", [0.01]);
  assert.equal(Object.keys(augmented.slopes).length, 77);
  assert(Object.hasOwn(augmented.slopes, "farm_near*previousFarm"));
  assert.throws(() => fitPath(rows, false, "quadratic", [0]));
  assert.throws(() => fitPath([{ ...rows[0], split: "roster" }], false, "local", [0.01]), /recall/);
});

test("the nonlinear controls share training halves and distinguish attacking from mixed panels", () => {
  const { controls, equalRoles } = require("./roster-controls.cjs");
  const training = require("./recall-v1.json");
  const oneDraw = flatten(training.rows.slice(0, 1));
  const roles = Object.groupBy(equalRoles(oneDraw), (r) => r.opponent.match(/^[a-z]+/)[0]);
  assert.deepEqual(
    Object.values(roles).map((g) => g.length),
    [4, 4, 4, 4],
  );
  const r = controls(training, require("./roster-v1.json"));
  for (const [rep, local] of [
    [r.fit, 0.923828125],
    [r.replicate, 0.90625],
  ]) {
    near(rep.novel.local, local);
    assert.equal(rep.novel.games, 768);
    assert.equal(rep.familiar.games, 512);
    assert.equal(rep.withRidge.games, 896);
    for (const mode of ["current", "memory"]) {
      const { cv, lambda } = rep[mode];
      assert.equal(r.penalties[cv.indexOf(Math.max(...cv))], lambda);
    }
    for (const panel of [rep.novel, rep.familiar, rep.withRidge])
      near(panel.memoryVsCurrent.gain, panel.memory - panel.current);
    const [lo, hi] = rep.novel.memoryVsCurrent.ci95;
    assert(lo < 0 && hi > 0);
    assert(rep.familiar.memoryVsCurrent.ci95[0] > 0);
    assert(rep.persistentThree.balancedMemory <= rep.persistentThree.linearMemory);
  }
});

test("the visibility audit reconstructs both reports before reading the two terminal scores", () => {
  const { replay } = require("./roster-sight.cjs");
  const row = require("./roster-v1.json").rows[9];
  const replayed = replay(row, panels.roster.plans, ["three", "threeTemporary"]);
  for (const r of replayed) {
    assert.deepEqual(r.early, { seen: 26, present: 26, hidden: 0 });
    assert.deepEqual(r.late, { seen: 1, present: 1, hidden: 0 });
    assert(r.drop && r.farmWin && !r.ridgeWin);
  }
  const mismatch = structuredClone(row);
  mismatch.branches.three.views[56].farm_near++;
  assert.throws(() => replay(mismatch, panels.roster.plans, ["three"]), assert.AssertionError);
});
