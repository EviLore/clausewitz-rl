const assert = require("node:assert/strict");
const test = require("node:test");
const { jobs } = require("./pair-run.cjs");
const { choose, fit, report, validate } = require("./pair-report.cjs");

function fixture() {
  return Array.from({ length: 6 }, (_, n) => ({
    split: "fit",
    branches: {
      1: {
        late: { contacts: n },
        outcomes: { 0: { winner: n >= 3 ? 0 : 1 }, 4: { winner: n < 3 ? 0 : 1 } },
      },
    },
  }));
}

test("a single contact threshold uses only the specified path and two possible responses", () => {
  const rows = fixture();
  const model = fit(rows, 1);
  assert.deepEqual(model, { first: 1, rule: { threshold: 2, low: 4, high: 0 }, fixed: 0, fitScore: 1 });
  assert.equal(choose(model.rule, 2), 4);
  assert.equal(choose(model.rule, 3), 0);
  for (const r of rows) r.branches[1].late.contacts = 1;
  assert.deepEqual(fit(rows, 1).rule, { fixed: 0 });
  for (const r of rows) r.branches[1].outcomes[4].winner = 0;
  assert.deepEqual(fit(rows, 1).rule, { fixed: 4 });
  assert.throws(() => choose(model.rule, NaN), /contact/);
  assert.throws(() => fit(rows, 4), /fit/);
  rows[0].split = "replicate";
  assert.throws(() => fit(rows, 1), /fit/);
  assert.throws(() => fit([{ split: "check" }], 0), /fit/);
});

test("each new paired draw has a single shared staff game and two opponents per switch date", () => {
  const all = jobs();
  assert.equal(all.length, 672);
  const check = all.filter((r) => r.split === "check");
  assert.equal(new Set(check.map((r) => r.seed)).size, 32);
  const groups = Object.values(Object.groupBy(check, (r) => r.futureSeed));
  assert.equal(groups.length, 64);
  for (const g of groups) {
    assert.equal(g.length, 9);
    assert.equal(g.filter((r) => r.opponent === "staff").length, 1);
    for (const opponent of ["rear", "east"])
      assert.deepEqual(
        g.filter((r) => r.opponent === opponent).map((r) => r.switchTurn),
        [29, 33, 37, 38],
      );
  }
});

test("a simultaneous opponent switch cannot affect a late observation or reward a shuffle-sensitive rule", () => {
  const saved = require("./pair-v1.json");
  const r = report(saved);
  assert.equal(r.cost.continuations, 2688);
  assert.equal(r.cost.steps, 221760);
  for (const s of ["fit", "replicate"])
    for (const k of ["joint", "split"]) {
      assert.equal(r[s].dates[38][k].vsShuffle.gain, 0);
      assert.deepEqual(r[s].dates[38][k].vsShuffle.ci95, [0, 0]);
    }
  const i = saved.rows.findIndex((r) => r.switchTurn === 38);
  const rows = saved.rows.slice();
  rows[i] = structuredClone(rows[i]);
  rows[i].branches[1].late.contacts++;
  assert.throws(() => validate({ rows }), /leaked/);
});

test("the trial reproduces both correction gains and separates the opening from the final action", () => {
  const r = report(require("./pair-v1.json"));
  assert.deepEqual(r.replicated, { joint: true, split: true, splitAdvantage: false });
  for (const s of ["fit", "replicate"]) {
    assert.deepEqual(r[s].dates[29].split.wdl, [172, 1, 19]);
    assert(Math.abs(r[s].dates[33].diagnostic.changeStart.gain - 9.5 / 192) < 1e-12);
    for (const d of Object.values(r[s].dates)) {
      const { changeStart, changeCorrection } = d.diagnostic;
      assert(Math.abs(changeStart.gain + changeCorrection.gain - d.splitMinusJoint.gain) < 1e-12);
    }
  }
});
