const assert = require("node:assert/strict");
const test = require("node:test");
const { FEATURES } = require("./review-game.cjs");
const { panels, jobs, sources } = require("./reconsider-run.cjs");
const { validate, flatten } = require("./pressure-report.cjs");
const { train, decide, report, play, hidden } = require("./reconsider-report.cjs");
const approx = (x, y) => assert(Math.abs(x - y) < 1e-10);
const view = Object.fromEntries(FEATURES.map((k) => [k, 0]));
const model = {
  scheduled: { 47: { plan: "farm" }, 56: { plan: "ridge" } },
  blind: { plan: "ridge" },
  gate: { plan: "act" },
  fixedTurn: 47,
};
test("committing on turn 47 never requests a new view and waiting chooses on the actual late path", () => {
  assert.deepEqual(
    decide(model, view, view, () => assert.fail("future read")),
    { turn: 47, action: "farm47" },
  );
  let n = 0;
  const wait = {
    ...model,
    gate: { plan: "wait" },
    scheduled: {
      ...model.scheduled,
      56: {
        feature: "farm_near",
        threshold: 15,
        le: { plan: "ridge" },
        gt: { plan: "farm" },
      },
    },
  };
  assert.deepEqual(
    decide(wait, view, view, () => {
      n++;
      return { ...view, farm_near: 16 };
    }),
    { turn: 56, action: "farm56" },
  );
  assert.equal(n, 1);
});

test("a shared early choice cannot depend on which of two late continuations it faces", () => {
  const policy = {
    ...model,
    scheduled: {
      ...model.scheduled,
      56: {
        feature: "farm_near",
        threshold: 15,
        le: { plan: "ridge" },
        gt: { plan: "farm" },
      },
    },
  };
  const rows = ["full", "temporary"].map((opponent, i) => ({
    opponent,
    seed: 1,
    draw: 0,
    futureSeed: 2,
    views: { 43: view, 47: view, 56: { ...view, farm_near: i ? 10 : 20 } },
    outcomes: { farm47: { winner: i }, farm56: { winner: i }, ridge: { winner: 1 - i } },
  }));
  const result = hidden(
    rows.map((r) => play(r, policy)),
    ["full", "temporary"],
  );
  assert.equal(result.scores.late, 1);
  assert.equal(result.scores.gate, 0.5);
  assert.equal(result.scores.shuffled, 0.5);
  assert.equal(result.scores.bound, 0.5);
  assert.equal(result.vsBound.gain, 0.5);
  assert.equal(result.resolved, true);
});

test("training cannot use evaluation positions or the other training panel", () => {
  const a = require("./reconsider-v1.json");
  assert.deepEqual(a.sources, sources());
  const other = new Set(
    require("./pressure-run.cjs")
      .jobs()
      .flatMap((j) => [j.seed, j.futureSeed]),
  );
  const streams = new Set(jobs().flatMap((r) => [r.seed, r.futureSeed]));
  assert.equal(streams.size, 384);
  assert([...streams].every((s) => !other.has(s)));
  assert.throws(() => train(a.rows, "check"), /assert/i);
  for (const split of ["fit", "replicate"]) {
    const selected = a.rows.filter((r) => r.split === split);
    assert.equal(flatten(selected).length, 192);
    assert.deepEqual(train(a.rows, split), train(selected, split));
  }
  const copy = structuredClone(a.rows.at(-1));
  copy.branches.temporary45.views[56].farm_near++;
  const rows = [...a.rows.slice(0, -1), copy];
  assert.throws(() => validate({ ...a, rows }, panels, jobs()), /leaked/);
});

test("the timing archive reconciles both mechanisms and simultaneous withdrawals cannot reward shuffling", () => {
  const r = report(require("./reconsider-v1.json"));
  const positions = 96 * 4 + 128 * 11;
  assert.deepEqual(r.cost, { steps: 224 * 37 + positions * 186, continuations: positions * 3 });
  for (const [name, g] of Object.entries(r.results))
    for (const split of ["fit", "replicate"]) {
      const data = g[split];
      approx(data.memory.vsLocal.gain, data.memory.recent.score - data.memory.local.score);
      for (const m of [data.current, data.density]) {
        assert.equal(m.games, 512);
        assert.equal(m.hidden.pairs, 128);
        approx(m.lateVsEarly.gain, m.delayEffect.gain + m.refreshEffect.gain);
        approx(m.scores.gate.score - m.scores.fixed.score, m.timing.vsFixed.gain);
        assert(m.bestOfBoth >= m.scores.gate.score);
        if (name === "simultaneous") {
          assert.equal(m.hidden.different, 0);
          assert.deepEqual(m.hidden.vsShuffle.ci95, [0, 0]);
        }
      }
    }
});
