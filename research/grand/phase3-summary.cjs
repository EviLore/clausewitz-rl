const assert = require("node:assert/strict");
const R = require("../../docs/grand/recovery.js");
const batches = [
  [10001, 24],
  [18001, 32],
  [23001, 32],
];
function load(kind) {
  return batches.flatMap(([start, n]) => {
    const rows = require("./phase3-" + kind + "-" + start + ".json");
    assert.deepEqual(
      rows.map((x) => x.seed),
      Array.from({ length: n }, (_, i) => start + i),
    );
    for (const x of rows) {
      assert.deepEqual(
        Object.keys(x.branches),
        Object.keys(kind === "allocation" ? R.assignments : R.plans),
      );
      if (kind !== "allocation") {
        assert.equal(x.army, kind === "france" ? "France" : "Anglo-Allied");
        assert.ok(x.start);
        for (const b of Object.values(x.branches)) assert.ok(b.first === null || b.first >= x.start);
      }
    }
    return rows;
  });
}
function paired() {
  const france = load("france"),
    allies = load("allies"),
    allocation = load("allocation");
  for (let i = 0; i < france.length; i++) {
    const b = france[i].branches.staff,
      c = allies[i].branches.staff,
      d = allocation[i].branches.warning;
    const outcome = (r) => [r.winner, r.score, r.turn, r.detail];
    assert.deepEqual(outcome(b), outcome(c));
    assert.equal(d.start, france[i].start);
    assert.ok(d.first === null || d.first >= d.start);
    if (!d.first)
      assert.deepEqual(d, {
        start: d.start,
        first: null,
        breakAt: b.breakAt,
        turn: b.turn,
        winner: b.winner,
        score: b.score,
        detail: b.detail,
        qualified: b.qualified,
      });
  }
  return { france, allies, allocation };
}
function summary(rows) {
  const count = (pred) => rows.filter(pred).length;
  return Object.fromEntries(
    Object.keys(rows[0].branches).map((plan) => {
      const n = (pred) => count((r) => pred(r.branches[plan]));
      return [
        plan,
        {
          France: n((b) => b.winner === 0),
          draw: n((b) => b.winner === -1),
          Coalition: n((b) => b.winner === 1),
          broke: n((b) => !!b.breakAt),
          changed: n((b) => !!b.first),
          Plancenoit: n((b) => b.qualified.includes(4)),
          ...(rows[0].army
            ? {
                unreachable: n((b) => b.unreachable > 0),
                active: n((b) => !!b.resumed),
                steady: n((b) => !!b.steady),
              }
            : {}),
        },
      ];
    }),
  );
}
function breakdown(rows, reference) {
  const table = {};
  for (const plan of Object.keys(rows[0].branches)) {
    const results = rows.map((r) => r.branches[plan]);
    const standing = results.filter((r) => r.detail.margin !== null);
    const margins = {};
    for (const r of standing) margins[r.detail.margin] = (margins[r.detail.margin] ?? 0) + 1;
    const mean = (list, fn) =>
      list.length ? +(list.reduce((n, b) => n + fn(b), 0) / list.length).toFixed(1) : null;
    const pairs = results.map((b, i) => [b, reference[i].branches.staff]);
    const both = pairs.filter(([b, c]) => b.detail.margin !== null && c.detail.margin !== null);
    const n = (pred) => pairs.filter(([a, b]) => pred(a, b)).length;
    table[plan] = {
      standing: standing.length,
      one: standing.filter((r) => r.detail.changes === 1).length,
      highValueChecks: results.filter((b) => b.detail.counts[0][3] || b.detail.counts[0][4]).length,
      early: results.filter((r) => !r.detail.checks).length,
      margin: mean(standing, (b) => b.detail.margin),
      ready: mean(results, (b) => b.detail.forces[0].readyPct),
      readyStanding: mean(standing, (b) => b.detail.forces[0].readyPct),
      enemy: mean(results, (b) => b.detail.forces[1].readyPct),
      saved: n((a, b) => a.detail.margin !== null && b.detail.margin === null),
      lost: n((a, b) => a.detail.margin === null && b.detail.margin !== null),
      both: both.length,
      better: both.filter(([a, b]) => a.detail.margin > b.detail.margin).length,
      worse: both.filter(([a, b]) => a.detail.margin < b.detail.margin).length,
      margins: JSON.stringify(margins),
    };
  }
  return table;
}
function budget() {
  const old = require("./phase2-paired.json").filter((x) => x.opponent === "protect");
  const corrected = require("./phase3-budget.json");
  const key = (r) => [r.seed, r.policy, r.opponent];
  assert.deepEqual(old.map(key), corrected.map(key));
  return [old, corrected].map((rows) =>
    [0, -1, 1].map((w) => rows.filter((r) => r.winner === w).length),
  );
}
if (require.main === module) {
  const data = paired();
  console.log("French W/D/L before and after filtering", budget());
  for (const [kind, rows] of Object.entries(data)) {
    console.log(kind, rows.length, rows.filter((r) => r.held?.includes(4)).length);
    if (kind === "france") {
      const atWarning = rows.filter((r) => r.held.includes(1));
      console.log(
        "La Haye Sainte at warning",
        atWarning.length,
        "and scored",
        Object.fromEntries(
          Object.keys(R.plans).map((p) => [
            p,
            atWarning.filter((r) => r.branches[p].qualified.includes(1)).length,
          ]),
        ),
      );
    }
    console.table(summary(rows));
    console.table(breakdown(rows, data.france));
  }
}
module.exports = { summary, paired, breakdown, budget };
