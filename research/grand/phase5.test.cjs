const test = require("node:test");
const assert = require("node:assert/strict");
const { mkdtempSync, rmSync, appendFileSync, readdirSync } = require("node:fs");
const { tmpdir } = require("node:os");
const { join } = require("node:path");
const { load, group, stats, paired } = require("./phase5-summary.cjs");
const { play, pool } = require("./phase5.cjs");
const { alternatives } = require("./phase5-testset.cjs");
const { timing } = require("./phase5-timing.cjs");
const { Campaign } = require("../../docs/grand/engine.js");
const C = require("../../docs/grand/cycles.js");
const best = require("../../docs/grand/cycle-finalist.js");
const data = load();
const main = group(data.test, alternatives(best));

test("the search path and all evaluation splits reproduce from the recorded rows", () => {
  assert.equal(Object.values(data).flat().length, 4928);
  const { wins, draws, losses, France } = stats(main.selected);
  assert.deepEqual([wins, draws, losses, France], [39, 1, 24, 14]);
  assert.equal(stats(main.staff).wins, 0);
  assert.equal(paired(main.staff, main.selected).better, 32);
  assert.equal(
    main.selected
      .filter((r) => r.winner === 0)
      .every((r) => r.broken[1] && !r.broken[2] && r.qualified[0].includes(4)),
    true,
  );
});
test("the winning replay, a collapse, a draw and the original discovery reproduce", () => {
  for (const row of [
    main.selected[0],
    main.selected[1],
    main.selected[47],
    data.pilot.find((r) => r.winner === 0),
  ]) {
    assert.deepEqual(play(row), row);
  }
});
test("order decisions cannot read seed, opponent units or enemy readiness", () => {
  const g = new Campaign({ seed: 41001 });
  const calls = [];
  const visible = {
    turn: 1,
    capacity: g.capacity,
    plans: [[]],
    corps: g.corps.map(({ id, side, pending, number, order }) => ({ id, side, pending, number, order })),
    goals: g.goals.map(({ i, owner }) => ({ i, owner })),
    armies: { France: { cohesion: 96 } },
    members: (id) => g.members(id),
    broken: (c) => g.broken(c),
    plan: (s, o) => {
      assert.equal(s, 0);
      calls.push(o);
      visible.plans[0].push(o);
    },
  };
  C.orders(visible, best);
  assert.equal(calls.length, 5);
  assert.equal(calls[0].mode, "press");
  assert.equal(C.mode(best, 0, 28), "press");
  assert.equal(C.mode([...best, 42, false], 0, 28, 42), "hold");
  assert.equal(C.mode([...best, 42, true], 0, 28, 42, false), "press");
  assert.equal(C.mode([...best, 42, true], 0, 28, 42, true), "hold");
});
test("equal-volume schedules have 45 planned Press turns after the first rest", () => {
  const plans = timing();
  for (const key of ["selected", "block", "blockRefresh", "shortFirst", "longFirst"]) {
    const turns = Array.from({ length: 81 }, (_, i) => C.mode(plans[key], 0, i + 28));
    assert.equal(turns.filter((m) => m === "press").length, 45);
  }
  assert.equal(C.mode(plans.selected, 0, 33), "hold");
  assert.equal(C.mode(plans.block, 0, 33), "press");
});
test("repeated block orders match switch opportunities and clear overrides through the normal API", () => {
  const g = new Campaign({ seed: 1815 });
  const { blockRefresh } = timing();
  while (g.turn < 33) {
    C.orders(g, blockRefresh);
    g.delegate(1);
    g.step();
  }
  assert.equal(g.corps[0].order.mode, "press");
  C.orders(g, blockRefresh);
  assert.equal(g.plans[0].find((o) => o.c === 0).mode, "press");
});
test("worker cache recovers after interruption and keys the opponent separately", async () => {
  const dir = mkdtempSync(join(tmpdir(), "clausewitz-phase5-"));
  let jobs;
  try {
    jobs = pool(2, dir);
    const baseline = await jobs.evaluate([best], [46001]);
    await jobs.close();
    jobs = null;
    appendFileSync(join(dir, readdirSync(dir)[0]), '{"seed":');
    jobs = pool(1, dir);
    assert.deepEqual(await jobs.evaluate([best], [46001]), baseline);
    const [other] = await jobs.evaluate([best], [46001], "late");
    assert.deepEqual(
      other,
      data.transfer.find((r) => r.opponent === "late"),
    );
  } finally {
    await jobs?.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("the second search never uses the opponent identity to choose a French schedule", () => {
  const { challenger } = require("../../docs/grand/cycle-followup.js");
  assert.equal(C.mode(challenger, 0, 1), "hold");
  assert.equal(C.mode(challenger, 0, 2), "press");
  assert.equal(C.mode(challenger, 0, 10), "hold");
  assert.equal(C.mode(challenger, 0, 28), "hold");
  assert.equal(C.mode(challenger, 0, 29), "press");
  for (const r of data.rematch.filter((r) => r.seed === 49006)) {
    assert.deepEqual(play(r), r);
  }
});
test("the final paired sample uses the frozen policies and disjoint seed ranges", () => {
  const { confirmationSeeds } = require("./phase5-confirm.cjs");
  const ids = new Set(confirmationSeeds());
  assert.equal(ids.size, 128);
  for (const [name, rows] of Object.entries(data))
    if (name !== "confirmation") assert.ok(rows.every((r) => !ids.has(r.seed)));
  assert.equal(data.confirmation.length, 640);
  for (const r of data.confirmation.filter((r) => r.seed === confirmationSeeds()[0]))
    assert.deepEqual(play(r), r);
});
