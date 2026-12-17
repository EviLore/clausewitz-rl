const test = require("node:test");
const assert = require("node:assert/strict");
const { crossed, assess, report } = require("./credit-live-report.cjs");
test("a paired bootstrap preserves the two sources of uncertainty", () => {
  assert.deepEqual(
    crossed([
      [0, 0],
      [0, 0],
    ]),
    [0, 0],
  );
  for (const matrix of [
    [
      [1, 1],
      [-1, -1],
    ],
    [
      [1, -1],
      [1, -1],
    ],
  ])
    assert.deepEqual(crossed(matrix), [-1, 1]);
  assert.throws(() => crossed([[0], [1, 2]]));
});

test("the evaluation-only interval can miss disagreement between training pairs", () => {
  const a = { weights: [-1, 0], center: 0, scale: 1 },
    b = { ...a, weights: [1, 0] };
  const y = { winner: 0, margin: 1, lostOrg: false };
  const check = [1, 2].flatMap((seed) =>
    [0, 1].map((draw) => ({
      seed,
      draw,
      branches: { 1: { late: { contacts: 24 }, outcomes: { 0: y, 4: { ...y, winner: 1 } } } },
    })),
  );
  const summary = assess(check, [
    { replicate: 0, paired: a, ppo: b },
    { replicate: 1, paired: b, ppo: a },
  ]);
  assert.deepEqual(summary.evaluationOnly95, [0, 0]);
  assert.deepEqual(summary.pairedMinusPPO.ci95, [-1, 1]);
  assert.deepEqual(summary.aheadTiedBehind, [1, 0, 1]);
  assert.equal(summary.passed, false);
});

test("the live training archive reproduces 16 disjoint fits per method at matched budgets", () => {
  const r = report(require("./credit-live-v1.json"), require("./position-v1.json"));
  assert.equal(r.pairs, 16);
  assert.equal(r.trainingSteps, 155088);
  assert.equal(r.trainingEndings, 1584);
  for (const group of [r.familiar, r.novel])
    for (const cell of Object.values(group)) {
      assert.equal(cell.gamesPerFit, 576);
      assert.equal(cell.fits.length, 16);
      assert.equal(
        cell.aheadTiedBehind.reduce((x, y) => x + y),
        16,
      );
      assert(Math.abs(cell.paired.score - cell.ppo.score - cell.pairedMinusPPO.gain) < 1e-10);
      assert.equal(cell.pairedMinusPPO.byDraw.length, 2);
    }
});
