// Verify the selection path without rerunning games. File order follows plan and seed,
// regardless of worker scheduling. Each phase has a distinct set of seeds.
const assert = require("node:assert/strict");
const { grid, next, rank } = require("./phase5-search.cjs");
const { alternatives } = require("./phase5-testset.cjs");
const { perturbations } = require("./phase5-sensitivity.cjs");
const { candidates } = require("./phase5-feedback.cjs");
const { types, localGrid, robust } = require("./phase5-robust.cjs");
const { policies, confirmationSeeds } = require("./phase5-confirm.cjs");
const best = require("../../docs/grand/cycle-finalist.js");
const { timing } = require("./phase5-timing.cjs");
const { opponents } = require("./phase5-opponents.cjs");
function read(stage, plans, first, n, opponent = "staff", startIndex = 0) {
  const raw = require("./phase5-" + stage + ".json");
  const rows =
    startIndex === 0
      ? raw
      : raw.slice((startIndex - 1) * plans.length * n, startIndex * plans.length * n);
  assert.equal(rows.length, plans.length * n);
  assert.equal(new Set(plans.map((p) => JSON.stringify(p))).size, plans.length);
  rows.forEach((r, i) => {
    assert.equal(r.opponent ?? "staff", opponent);
    assert.equal(r.seed, Array.isArray(first) ? first[i % n] : first + (i % n));
    assert.deepEqual(r.plan, plans[Math.floor(i / n)]);
    assert.deepEqual(
      r.score,
      r.qualified.map((goals) => goals.reduce((sum, j) => sum + [1, 1, 1, 3, 3][j], 0)),
    );
    if (r.margin !== null) {
      assert.equal(r.margin, r.score[0] - r.score[1]);
      assert.equal(r.winner, r.margin === 0 ? -1 : Number(r.margin < 0));
    }
  });
  return rows;
}
function load() {
  const pilot = read("pilot", grid(), 1815, 1);
  const start = rank(pilot)
    .filter((r) => r.points > 0)
    .map((r) => r.plan);
  const seen = new Set(start.map((p) => JSON.stringify(p)));
  const search = [];
  for (let i = 0; i < 4; i++) {
    const parents =
      i === 0
        ? start
        : rank(search)
            .slice(0, 6)
            .map((r) => r.plan);
    const batch =
      i === 0 ? [...start, ...next(parents, i, seen, 32 - start.length)] : next(parents, i, seen, 32);
    search.push(...read("round" + i, batch, 35001, 8));
  }
  const validation = read(
    "validation",
    rank(search)
      .slice(0, 8)
      .map((r) => r.plan),
    36001,
    24,
  );
  assert.deepEqual(rank(validation)[0].plan, best);
  const test = read("test", Object.values(alternatives(best)), 41001, 64);
  const sensitivity = read("sensitivity", Object.values(perturbations()), 42001, 32);
  const selection = read("feedback-selection", candidates(), 43001, 24);
  const feedback = rank(selection)[0].plan;
  const followup = read("feedback-test", [best, feedback, "staff"], 44001, 64);
  const timingTest = read("timing", Object.values(timing()), 45001, 48);
  const transfer = opponents.flatMap((o) => read("opponent-" + o, [best, "staff"], 46001, 32, o));
  function testBoth(name, plans, start, n) {
    const stage = "robust-" + name;
    const rows = types.flatMap((opponent, j) => read(stage, plans, start, n, opponent, j + 1));
    assert.equal(rows.length, require("./phase5-" + stage + ".json").length);
    return rows;
  }
  const robustness = testBoth("search", localGrid(), 47001, 8);
  const shortlist = testBoth(
    "validation",
    robust(robustness)
      .slice(0, 5)
      .map((r) => r.plan),
    48001,
    16,
  );
  const challenger = robust(shortlist).find((r) => JSON.stringify(r.plan) !== JSON.stringify(best)).plan;
  const rematch = testBoth("test", [best, challenger], 49001, 48);
  assert.deepEqual(require("../../docs/grand/cycle-followup.js"), { feedback, challenger });
  return {
    pilot,
    search,
    validation,
    test,
    sensitivity,
    selection,
    followup,
    timingTest,
    transfer,
    robustness,
    shortlist,
    rematch,
    confirmation: types.flatMap((o) => read("confirm-" + o, policies[o], confirmationSeeds(), 128, o)),
  };
}
function stats(rows) {
  const n = (f) => rows.filter(f).length;
  const points = rows.filter((r) => r.margin !== null);
  const histogram = {};
  for (const r of points) histogram[r.score] = (histogram[r.score] ?? 0) + 1;
  return {
    games: rows.length,
    wins: n((r) => r.winner === 0),
    draws: n((r) => r.winner === -1),
    losses: n((r) => r.winner === 1),
    France: n((r) => !!r.broken[0]),
    allied: n((r) => !!r.broken[1]),
    Prussia: n((r) => !!r.broken[2]),
    village: n((r) => r.qualified[0].includes(4)),
    farm: n((r) => r.qualified[0].includes(1)),
    ready: +(rows.reduce((s, r) => s + r.ready, 0) / rows.length).toFixed(1),
    margin: points.length
      ? +(points.reduce((s, r) => s + r.margin, 0) / points.length).toFixed(2)
      : null,
    scores: JSON.stringify(histogram),
  };
}
function group(rows, plans) {
  return Object.fromEntries(
    Object.entries(plans).map(([id, plan]) => [
      id,
      rows.filter((r) => JSON.stringify(r.plan) === JSON.stringify(plan)),
    ]),
  );
}
function table(groups) {
  console.table(Object.fromEntries(Object.entries(groups).map(([id, rows]) => [id, stats(rows)])));
}
function paired(left, right) {
  assert.deepEqual(
    left.map((r) => r.seed),
    right.map((r) => r.seed),
  );
  const n = (f) => left.filter((r, i) => f(r, right[i])).length;
  return {
    gainedWins: n((a, b) => a.winner !== 0 && b.winner === 0),
    lostWins: n((a, b) => a.winner === 0 && b.winner !== 0),
    saved: n((a, b) => a.broken[0] && !b.broken[0]),
    newBreak: n((a, b) => !a.broken[0] && b.broken[0]),
    bothStanding: n((a, b) => a.margin !== null && b.margin !== null),
    better: n((a, b) => a.margin !== null && b.margin !== null && b.margin > a.margin),
    worse: n((a, b) => a.margin !== null && b.margin !== null && b.margin < a.margin),
  };
}
if (require.main === module) {
  const d = load();
  console.log(
    "Recorded games",
    Object.values(d).reduce((v, a) => v + a.length, 0),
  );
  const test = group(d.test, alternatives(best));
  table(test);
  console.log("Staff to finalist", paired(test.staff, test.selected));
  table(group(d.sensitivity, perturbations()));
  const feedback = rank(d.selection)[0].plan;
  const followup = group(d.followup, { fixed: best, feedback, staff: "staff" });
  console.log("Feedback choice", feedback);
  table(followup);
  console.log("Fixed to feedback", paired(followup.fixed, followup.feedback));
  table(group(d.timingTest, timing()));
  for (const o of types) {
    console.log("Robustness test", o);
    const entries = group(
      d.rematch.filter((r) => (r.opponent ?? "staff") === o),
      { selected: best, challenger: require("../../docs/grand/cycle-followup.js").challenger },
    );
    table(entries);
    console.log(paired(entries.selected, entries.challenger));
  }
  for (const o of types) {
    console.log("Final check", o);
    const entries = group(
      d.confirmation.filter((r) => (r.opponent ?? "staff") === o),
      {
        selected: best,
        challenger: require("../../docs/grand/cycle-followup.js").challenger,
        ...(o === "staff" ? { staff: "staff" } : {}),
      },
    );
    table(entries);
    console.log(paired(entries.selected, entries.challenger));
  }
  for (const o of opponents) {
    console.log("Coalition", o);
    table(
      group(
        d.transfer.filter((r) => (r.opponent ?? "staff") === o),
        { selected: best, staff: "staff" },
      ),
    );
  }
}
module.exports = { load, stats, group, paired };
