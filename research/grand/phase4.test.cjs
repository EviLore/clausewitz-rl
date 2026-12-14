const test = require("node:test");
const assert = require("node:assert/strict");
const { Campaign } = require("../../docs/grand/engine.js");
const P = require("../../docs/grand/plancenoit.js");
const { trial, ablation } = require("./phase4.cjs");
const { load, compare, summarize, trace } = require("./phase4-summary.cjs");
const { fresh, audit, delay } = load();

test("ordinary controls agree with all 88 earlier games and distinguish simultaneous failures", () => {
  const prior = trace(audit),
    current = trace(fresh);
  assert.deepEqual([prior.lossByFlag, current.lossByFlag], [88, 63]);
  assert.equal(current.pressure, 1);
  assert.equal(prior.enough + current.enough, 133);
  assert.equal(prior.allSupplied + current.allSupplied, 152);
  const b = fresh.find((x) => x.seed === 30037).branches.staff;
  assert.equal(b.loss.turn, b.flag - 1);
  assert.equal(b.loss.cause, "pressure");
  assert.equal(b.loss.owner, 0);
});

test("the schedule respects order slots and changes only the second group's start", () => {
  const g = new Campaign({ seed: 30016 });
  const actions = (plan) => {
    g.plans[0] = [];
    P.orders(g, plan);
    return g.plans[0].map((o) => o.c);
  };
  assert.deepEqual(actions("early"), [2, 3, 5, 6, 7]);
  assert.deepEqual(actions("stagger"), [2, 3, 5, 6, 7]);
  assert.deepEqual(actions("together"), [0, 1, 2, 3, 4]);
  g.turn = 2;
  assert.deepEqual(actions("together"), [5, 6, 7]);
  g.turn = 3;
  assert.deepEqual(actions("early"), [0, 1, 4]);
  assert.deepEqual(actions("stagger"), []);
  g.turn = 40;
  assert.deepEqual(actions("stagger"), [0, 1, 4]);
});

test("every recorded plan replays under ordinary campaign rules", () => {
  const row = fresh.find((r) => r.seed === 30016);
  assert.deepEqual(trial(row.seed), row);
  assert.deepEqual(row.branches.stagger.score, [4, 5]);
  assert.equal(row.branches.later.first, 31);
  assert.equal(row.branches.stagger.checks, 6);
});

test("the replay observer reads saved positions without changing them", () => {
  const g = new Campaign({ seed: 30016 }),
    samples = [];
  while (!g.done) {
    P.orders(g, "staff");
    g.delegate(1);
    g.step();
    const saved = g.save(),
      x = P.sample(g, saved);
    assert.deepEqual(x, P.sample(g));
    samples.push(x);
  }
  const saved = g.save();
  const report = P.events(samples);
  assert.equal(report.flag, 68);
  assert.equal(report.challenged, 67);
  assert.equal(report.loss.enough, true);
  assert.equal(report.loss.supplied, 4);
  assert.deepEqual(g.save(), saved);
});

test("outcomes distinguish preserving one objective from winning the game", () => {
  const results = summarize(fresh);
  assert.equal(results.split.village, 64);
  assert.equal(results.split.breaks, 0);
  assert.equal(results.split.wins, 0);
  assert.equal(results.later.village, 0);
  const pair = compare(fresh, "staff", "split");
  assert.deepEqual([pair.better, pair.saved, pair.newBreak], [42, 22, 0]);
  assert.deepEqual([results.early.both, results.stagger.both], [4, 2]);
});

test("the delay ablation repeats the 14:00 control and leaves the live simulator unchanged", () => {
  const method = Campaign.prototype.delay;
  assert.deepEqual(ablation(delay[0].seed), delay[0]);
  assert.equal(Campaign.prototype.delay, method);
  assert.equal(summarize(delay).instant.village, 0);
});
