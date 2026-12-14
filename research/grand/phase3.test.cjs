const test = require("node:test");
const assert = require("node:assert/strict");
const { Campaign } = require("../../docs/grand/engine.js");
const { debrief } = require("../../docs/grand/debrief.js");
const R = require("../../docs/grand/recovery.js");
const { fork, run, trial } = require("./phase3.cjs");
const { replay } = require("./phase3-budget.cjs");
const { paired, breakdown, budget } = require("./phase3-summary.cjs");
const data = paired();

test("France replays all five recorded continuations from the same warning", () => {
  const row = data.france.find((r) => r.seed === 18013);
  assert.deepEqual(trial(row.seed, row.army), row);
  const g = fork(row.seed, row.army),
    save = g.save();
  const b = run(save, row.army, "hold");
  assert.deepEqual(save, g.save());
  assert.equal(b.result.detail.margin, -7);
  assert.equal(b.result.detail.changes, 2);
  assert.equal(row.branches.staff.detail.changes, 1);
  assert.equal(row.branches.staff.detail.margin, -5);
  assert.equal(row.branches.staff.detail.forces[0].readyPct, 43.7);
});

test("the same seat and warning replay independently for the Anglo-Allied army", () => {
  const row = data.allies[0];
  assert.deepEqual(trial(row.seed, row.army), row);
  assert.deepEqual(require("./phase3-allocation.cjs").trial(row.seed), data.allocation[0]);
});

test("an early collapse never counts as a close points result", () => {
  const row = data.france.find((x) => x.seed === 10006);
  const b = row.branches.immediate;
  assert.deepEqual(b.score, [0, 0]);
  assert.equal(b.winner, 1);
  assert.equal(b.detail.checks, 0);
  assert.equal(b.detail.margin, null);
  assert.equal(b.detail.changes, null);
  assert.equal(b.detail.forces[0].ready, 0);
});

test("debrief is read-only and relative to the scoring side on other battlefields", () => {
  for (const site of ["austerlitz", "leipzig"]) {
    const g = new Campaign({ site, seed: 18001 });
    assert.throws(() => debrief(g));
    while (!g.done) {
      g.delegate(0);
      g.delegate(1);
      g.step();
    }
    const saved = g.save(),
      d = debrief(g);
    assert.deepEqual(g.save(), saved);
    assert.deepEqual(debrief(Campaign.restore(saved)), d);
    if (d.margin !== null)
      assert.equal(Math.sign(d.margin), g.winner === 0 ? 1 : g.winner === 1 ? -1 : 0);
  }
});

test("transfers must reverse the lead, tying does not count", () => {
  const goals = [
    { name: "A", value: 3 },
    { name: "B", value: 3 },
    { name: "C", value: 1 },
  ];
  const side = (score, qualified) => ({ standing: true, score, qualified, field: 0, counts: [] });
  const g = {
    done: true,
    window: [],
    goals,
    armies: {},
    winner: 0,
    result: { sides: [side(6, ["A", "B"]), side(0, [])] },
  };
  assert.equal(debrief(g).changes, 2);
  g.result.sides[1] = side(1, ["C"]);
  assert.equal(debrief(g).changes, 1);
  g.result.sides.reverse();
  g.winner = 1;
  assert.equal(debrief(g).changes, 1);
  g.result.sides = [side(3, ["A"]), side(3, ["B"])];
  g.winner = -1;
  assert.equal(debrief(g).changes, null);
  assert.equal(debrief(g).margin, 0);
});

test("release only lifts the specified army's wavering order", () => {
  const g = new Campaign(),
    a = g.armies.France,
    c = g.corps[0],
    us = g.members(c.id);
  assert.equal(R.ceiling({ committed: 1000, remaining: 545 }), 55);
  assert.equal(R.ceiling({ committed: 1000, remaining: 544 }), 54);
  a.status = "wavering";
  assert.equal(g.restOrder(c, us, "Anglo-Allied"), "hold");
  assert.notEqual(g.restOrder(c, us, "France"), "hold");
  a.status = "critical";
  assert.equal(g.restOrder(c, us, "France"), "hold");
});

test("the corrected budget reproduces the change on a prior French win", () => {
  const prior = require("./phase2-paired.json").find((x) => x.opponent === "protect" && x.winner === 0);
  assert.equal(replay(prior, false).winner, 0);
  assert.equal(replay(prior).winner, 1);
  assert.deepEqual(budget(), [
    [14, 18, 64],
    [0, 0, 96],
  ]);
});

test("all batches match and the point comparison conditions on both games standing", () => {
  const b = breakdown(data.france, data.france);
  assert.equal(b.hold.saved, 16);
  assert.equal(b.hold.lost, 0);
  assert.equal(b.hold.both, 62);
  assert.equal(b.hold.better, 0);
  assert.equal(b.hold.worse, 8);
  for (const rows of Object.values(data))
    for (const row of rows)
      for (const branch of Object.values(row.branches)) {
        assert.equal(branch.winner, 1);
        if (branch.detail.margin !== null)
          assert.equal(branch.detail.margin, branch.score[0] - branch.score[1]);
        assert.ok(branch.detail.forces.every((f) => f.ready >= 0 && f.ready <= f.deployed));
      }
});
