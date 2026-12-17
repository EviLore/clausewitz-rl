const test = require("node:test");
const assert = require("node:assert/strict");
const { simulate, jobs, sources } = require("./reversal-run.cjs");
const { validate, train, play, report } = require("./reversal-report.cjs");

test("the turn-38 branches reproduce both previous hidden opponents through the late fork", () => {
  const job = { split: "check", seed: 188180, draw: 0, futureSeed: 188181 };
  const row = simulate(job);
  for (const [name, opponent] of [
    ["rear", "rear"],
    [39, "feint"],
  ]) {
    const prior = require("./position-game.cjs").simulate({ ...job, opponent, switchTurn: 33 })
      .branches[1];
    assert.equal(row.early.contacts, prior.late.contacts);
    assert.deepEqual(row.branches[name].outcomes[4], prior.outcomes[4]);
    assert.deepEqual(row.branches[name].farm, prior.outcomes[0]);
  }
  assert.deepEqual(row.branches.rear.late, row.branches[47].late);
});

test("a late conditional action can beat the shared bound only by distinguishing the pair", () => {
  const branch = (contacts, farm, ridge) => ({
    late: { contacts },
    outcomes: { 0: { winner: farm }, 4: { winner: ridge } },
    farm: { winner: 1 },
  });
  const row = { seed: 1, draw: 0, branches: { rear: branch(15, 1, 0), 39: branch(25, 0, 1) } };
  const rule = { threshold: 20, low: 4, high: 0 };
  const p = play(row, 39, rule);
  assert.equal(p.matched, 1);
  assert.equal(p.shuffled, 0.5);
  assert.equal(p.sharedBound, 0.5);
  row.branches[39].late.contacts = 15;
  const same = play(row, 39, rule);
  assert.equal(same.matched, same.shuffled);
  assert.equal(same.matched, same.sharedBound);
  row.branches.rear.outcomes[0].winner = 0;
  const preplanned = play(row, 39, rule);
  assert.equal(preplanned.sharedBound, 1);
  assert.equal(preplanned.earlyBound, 0.5);
  assert.equal(preplanned.lateOracle, 1);
  assert.throws(() => train([], "check"));
});

test("the archived review never sees a simultaneous reversal and every held-out draw stays paired", () => {
  const archive = require("./reversal-v1.json");
  assert.deepEqual(archive.sources, sources());
  assert.equal(new Set(jobs().flatMap((j) => [j.seed, j.futureSeed])).size, 256);
  const r = report(archive);
  assert.deepEqual(r.cost, { steps: 118880, continuations: 1664 });
  assert.equal(r.matchedPairs, 128);
  const control = r.dates[47];
  assert.equal(control.distinctViews, 0);
  assert.equal(control.distinctCounts, 0);
  for (const k of ["A", "B", "originalA", "originalB"]) {
    assert.deepEqual(control[k].vsShuffle.ci95, [0, 0]);
    for (const d of Object.values(r.dates)) {
      const a = d[k];
      assert(a.earlyBound <= a.sharedBound);
      assert(a.score <= a.lateOracle);
      assert.equal(
        a.wdl.reduce((x, y) => x + y),
        256,
      );
      assert(Math.abs(a.score - a.sharedBound - a.vsShared.gain) < 1e-10);
      assert(Math.abs(a.score - a.shuffled - a.vsShuffle.gain) < 1e-10);
    }
  }
  const training = archive.rows.filter((r) => r.split !== "check");
  assert.deepEqual(train(training, "fit"), r.models.A);
  assert.deepEqual(train(training, "replicate"), r.models.B);
  const copy = structuredClone(archive);
  copy.rows.at(-1).branches[47].late.contacts++;
  assert.throws(() => validate(copy), /leaked/);
});

test("location features use only the current public report, with count first in ties", () => {
  const { value, spatialFit } = require("./reversal-report.cjs");
  const view = { contacts: 20, farm_near: 6, ridge_near: 2, east_near: 0, hash: 999 };
  assert.equal(value(view, "farmMinusRidge"), 4);
  for (const key of ["seed", "hash", "winner", "opponent"])
    assert.throws(() => value(view, key), /feature/);
  const branch = (atFarm) => ({
    late: { ...view, farm_near: atFarm ? 6 : 0 },
    outcomes: { 0: { winner: +!atFarm }, 4: { winner: +atFarm } },
  });
  const rows = Array.from({ length: 16 }, () => ({
    split: "fit",
    branches: { rear: branch(false), 39: branch(true) },
  }));
  const best = spatialFit(rows, "fit");
  assert.equal(best.fitScore, 1);
  assert.equal(best.rule.field, "farm_near");
  assert.deepEqual(spatialFit([...rows, { split: "spatial", branches: null }], "fit"), best);
  for (const row of rows) row.branches.rear.late.contacts = 10;
  assert.equal(spatialFit(rows, "fit").rule.field, undefined);
});

test("the follow-up uses new seeds and checks the count, location and original rules on each date", () => {
  const archive = require("./reversal-v1.json"),
    spatial = require("./spatial-v1.json");
  const streams = new Set([...jobs(), ...jobs(true)].flatMap((r) => [r.seed, r.futureSeed]));
  assert.equal(streams.size, 544);
  const r = report(archive, spatial);
  assert.equal(r.matchedPairs, 192);
  assert.deepEqual(r.cost, { steps: 202944, continuations: 2880 });
  assert.deepEqual(Object.keys(r.dates), ["39", "41", "43", "47"]);
  assert.deepEqual(r.models.locationA.rule, { field: "farm_near", threshold: 23, low: 4, high: 0 });
  assert.deepEqual(r.models.locationB.rule, r.models.locationA.rule);
  assert.deepEqual(r.dates[43].locationA.wdl, [361, 3, 20]);
  assert.deepEqual(r.dates[43].sameCutoff.changedByOpponent, [93, 0]);
  assert.deepEqual(
    Object.values(r.dates).map((d) => d.bothLocation),
    [true, true, true, false],
  );
  assert.deepEqual(
    Object.values(r.dates).map((d) => d.bothOriginal),
    [false, true, true, false],
  );
  for (const k of ["A", "B"]) {
    for (const d of Object.values(r.dates)) {
      const s = d["location" + k];
      assert(Math.abs(s.score - d[k].score - s.vsCount.gain) < 1e-10);
      assert(s.score <= s.lateOracle);
    }
    assert.deepEqual(r.dates[47]["location" + k].vsShuffle.ci95, [0, 0]);
  }
  const copy = structuredClone(spatial);
  copy.rows[0].branches.rear.late.farm_near = 500;
  assert.throws(() => validate(copy, true));
});
