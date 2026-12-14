const assert = require("node:assert/strict");
const P = require("../../docs/grand/plancenoit.js");
function load() {
  const rows = (first, n, keys, prefix = "") => {
    const data = require("./phase4-" + prefix + first + ".json");
    assert.equal(data.length, n);
    data.forEach(({ seed, branches }, i) => {
      assert.equal(seed, first + i);
      assert.deepEqual(Object.keys(branches), keys);
    });
    return data;
  };
  const audit = [10001, 18001, 23001].flatMap((first) => {
    const data = rows(first, first === 10001 ? 24 : 32, ["staff"]);
    const old = require("./phase3-france-" + first + ".json");
    data.forEach(({ seed, branches: { staff: b } }, i) => {
      const ref = old[i].branches.staff;
      assert.deepEqual(
        [seed, b.breakAt, b.winner, b.score, b.ready, b.warning],
        [old[i].seed, ref.breakAt, ref.winner, ref.score, ref.detail.forces[0].readyPct, old[i].start],
      );
    });
    return data;
  });
  const fresh = [30001, 30017, 30033, 30049].flatMap((first) => rows(first, 16, Object.keys(P.plans)));
  const delay = [30001, 30017, 30033, 30049].flatMap((first) =>
    rows(first, 16, ["later", "instant"], "delay-"),
  );
  delay.forEach(({ seed, branches: { later, instant } }, i) => {
    assert.equal(seed, fresh[i].seed);
    assert.deepEqual({ ...later, first: 31 }, fresh[i].branches.later);
    assert.ok(later.delayed > 0);
    assert.equal(instant.delayed, 0);
  });
  return { audit, fresh, delay };
}
function summarize(rows) {
  return Object.fromEntries(
    Object.keys(rows[0].branches).map((plan) => {
      const a = rows.map((r) => r.branches[plan]),
        standing = a.filter((b) => b.margin !== null);
      const n = (pred) => a.filter(pred).length;
      const mean = (v, fn) =>
        v.length ? +(v.reduce((s, b) => s + fn(b), 0) / v.length).toFixed(1) : null;
      const score = {};
      for (const b of standing) score[b.score] = (score[b.score] ?? 0) + 1;
      return [
        plan,
        {
          wins: n((b) => b.winner === 0),
          draws: n((b) => b.winner === -1),
          losses: n((b) => b.winner === 1),
          breaks: n((b) => !!b.breakAt),
          village: n((b) => b.qualified.includes(4)),
          farm: n((b) => b.qualified.includes(1)),
          both: n((b) => b.qualified.includes(1) && b.qualified.includes(4)),
          ready: mean(a, (b) => b.ready),
          margin: mean(standing, (b) => b.margin),
          score: JSON.stringify(score),
        },
      ];
    }),
  );
}
function trace(rows) {
  const a = rows.map((r) => r.branches.staff);
  const n = (pred) => a.filter(pred).length;
  const range = (fn) => {
    const v = a
      .map(fn)
      .filter(Number.isInteger)
      .sort((a, b) => a - b);
    return [v[0], v[Math.floor(v.length / 2)], v.at(-1)];
  };
  return {
    games: a.length,
    lossByFlag: n((b) => b.loss?.cause === "flag"),
    pressure: n((b) => b.loss?.cause === "pressure"),
    supportAtLoss: n((b) => b.loss?.local[0] > 0),
    allSupplied: n((b) => b.loss?.supplied > 0 && b.loss.supplied === b.loss.present),
    enough: n((b) => b.loss?.enough),
    lag: n((b) => b.delayed > 0),
    lagBefore: n((b) => b.firstDelay && b.firstDelay < b.loss.turn),
    challenge: n((b) => b.challenged === b.flag - 1),
    firstEnemy: range((b) => b.pressure),
    firstLoss: range((b) => b.loss?.turn),
    flag: range((b) => b.flag),
    empty: range((b) => b.empty),
    emptyBefore: n((b) => b.empty && b.empty <= b.flag),
  };
}
function compare(rows, baseline, alternative) {
  const pairs = rows.map(({ branches: b }) => [b[baseline], b[alternative]]);
  const n = (fn) => pairs.filter(([a, b]) => fn(a, b)).length;
  const standing = pairs.filter(([a, b]) => a.margin !== null && b.margin !== null);
  return {
    baseline,
    alternative,
    saved: n((a, b) => !!a.breakAt && !b.breakAt),
    newBreak: n((a, b) => !a.breakAt && !!b.breakAt),
    both: standing.length,
    better: standing.filter(([a, b]) => b.margin > a.margin).length,
    worse: standing.filter(([a, b]) => b.margin < a.margin).length,
    gained: n((a, b) => !a.qualified.includes(4) && b.qualified.includes(4)),
    gaveUp: n((a, b) => a.qualified.includes(4) && !b.qualified.includes(4)),
  };
}
if (require.main === module) {
  const { audit, fresh, delay } = load();
  console.log("prior", trace(audit), "fresh", trace(fresh));
  console.table(summarize(fresh));
  console.table(summarize(delay));
  console.log(compare(delay, "later", "instant"));
  console.table([
    ...Object.keys(P.plans)
      .slice(1)
      .map((p) => compare(fresh, "staff", p)),
    compare(fresh, "early", "stagger"),
    compare(fresh, "later", "split"),
  ]);
}
module.exports = { load, summarize, trace, compare };
