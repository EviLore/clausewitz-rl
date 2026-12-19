"use strict";
const assert = require("node:assert/strict");
const { test } = require("node:test");
const { readFileSync } = require("node:fs");
const { gunzipSync } = require("node:zlib");
const { FEATURES } = require("../grand/review-game.cjs");
const { STRESS } = require("../grand/pressure-game.cjs");
const { play } = require("./v5_adapt_game.cjs");

const archive = JSON.parse(gunzipSync(readFileSync(require.resolve("./results_v5_clock.json.gz"))));
const { fits, vocab } = archive.training.model;
const clock = fits.onehot_42.choices.map((i) => vocab[i]);

test("reject unsupported pressure plans, streams and clock orders before simulation", () => {
  const invoke = (plan) => play(1, 2, { invalid: plan }, clock);
  for (const plan of [
    { ...STRESS.full, from: 38 },
    { ...STRESS.full, from: 57 },
    { ...STRESS.full, until: 43 },
    { ...STRESS.full, corps: [3, 3] },
    { ...STRESS.full, corps: [8] },
    { ...STRESS.ridge, until: 50 },
  ])
    assert.throws(() => invoke(plan), /pressure/);
  assert.throws(() => play(1, -1, STRESS, clock), /stream/);
  assert.throws(() => play(1, 2, {}, clock), /plans/);
  assert.throws(() => play(1, 2, STRESS, clock.slice(1)), /108/);
  const hold = { c: 0, mode: "hold" };
  for (const bundle of [[hold, hold], Array(5).fill(hold), [{ ...hold, unit: 1 }]])
    assert.throws(() => play(1, 2, STRESS, [bundle, ...clock.slice(1)]), /clock/);
});

test("replay previously published pressure reports and matched terminal outcomes", () => {
  const row = require("../grand/pressure-v1.json").rows[0];
  const plans = { full: STRESS.full, temporary: STRESS.temporary };
  const { branches } = play(row.seed, row.futureSeed, plans, clock);
  const prefix = (branch) => branch.history.slice(0, STRESS.temporary.until);
  assert.deepEqual(prefix(branches.full), prefix(branches.temporary));
  for (const [name, branch] of Object.entries(branches)) {
    const previous = row.branches[name];
    assert.match(branch.handoff, /^[a-f0-9]{64}$/);
    assert.equal(branch.history.length, 56);
    for (const report of branch.history) {
      assert.equal(report.length, FEATURES.length);
      assert(report.every(Number.isFinite));
    }
    for (const turn of [43, 47, 56])
      assert.deepEqual(branch.history[turn - 1], FEATURES.map((field) => previous.views[turn][field]));
    assert.deepEqual(branch.engaged, previous.engaged);
    assert.deepEqual(branch.returned, previous.returned);
    for (const [id, prior] of [["farm", "farm56"], ["ridge", "ridge"]]) {
      const current = branch[id], ref = previous.outcomes[prior];
      assert.equal(current.own - current.opp, ref.margin);
      assert.equal(!current.standing, ref.lostOrg);
      for (const key of ["winner", "turns", "orders"]) assert.equal(current[key], ref[key]);
    }
    assert(branch.clock.orders <= clock.flat().length);
  }
});
