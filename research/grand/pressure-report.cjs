// The frozen policy sees a single current count. Transplants, labels and
// hindsight bounds below are diagnostics computed only after play.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { isDeepStrictEqual } = require("node:util");
const { FEATURES } = require("./review-game.cjs");
const { score } = require("./assignment-screen.cjs");
const { contrast } = require("./assignment-report.cjs");
const { passed } = require("./position-report.cjs");
const { panels, jobs, sources } = require("./pressure-run.cjs");

const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
const keyed = (keys, f) => Object.fromEntries(keys.map((k) => [k, f(k)]));
const frozen = (view) => {
  assert(Number.isInteger(view.farm_near) && view.farm_near >= 0);
  return view.farm_near >= 24 ? "farm" : "ridge";
};
function stats(ys) {
  return {
    games: ys.length,
    score: mean(ys.map(score)),
    wdl: [0, -1, 1].map((w) => ys.filter((y) => y.winner === w).length),
    meanMargin: mean(ys.map((y) => y.margin)),
    lostOrg: ys.filter((y) => y.lostOrg).length,
    meanOrders: mean(ys.map((y) => y.orders)),
    meanEmpty: mean(ys.map((y) => y.empty)),
  };
}
function validate(archive, design = panels, list = jobs()) {
  assert.deepEqual(archive.panels, design);
  assert.equal(archive.rows.length, list.length);
  const keys = [...FEATURES].sort();
  let steps = 0,
    continuations = 0;
  for (const [i, { branches, ...job }] of archive.rows.entries()) {
    assert.deepEqual(job, list[i], "Unexpected opening or draw");
    const { plans, includeFarm38 } = design[job.split];
    assert.deepEqual(Object.keys(branches), Object.keys(plans));
    const matching = new Map();
    steps += 37;
    for (const [name, b] of Object.entries(branches)) {
      const { from, until, corps } = plans[name];
      assert.deepEqual(Object.keys(b.views), ["43", "47", "56"]);
      assert.deepEqual(Object.keys(b.hashes), Object.keys(b.views));
      for (const t of [43, 47, 56]) {
        const x = b.views[t];
        assert.deepEqual(Object.keys(x).sort(), keys);
        assert(FEATURES.every((k) => Number.isFinite(x[k])));
        assert(Number.isInteger(x.contacts) && x.contacts >= 0);
        for (const k of ["farm_near", "ridge_near", "east_near"])
          assert(Number.isInteger(x[k]) && x[k] >= 0 && x[k] <= x.contacts);
        assert.match(b.hashes[t], /^[a-f0-9]{64}$/);
        // Equal schedules before the view imply equal entire public histories.
        const past =
          from === null || t <= from
            ? [t]
            : [t, from, corps, until !== null && until < t ? until : null];
        const key = JSON.stringify(past),
          record = [b.hashes[t], x];
        if (matching.has(key)) assert.deepEqual(record, matching.get(key), "Hidden change leaked");
        else matching.set(key, record);
      }
      for (const [items, valid] of [
        [b.engaged, corps],
        [b.returned, b.engaged],
      ]) {
        assert.equal(new Set(items).size, items.length);
        assert(items.every((n) => valid.includes(n)));
      }
      if (until === null || until >= 56) assert.equal(b.returned.length, 0);
      const expected = ["farm47", "farm56", "ridge"];
      if (includeFarm38) expected.unshift("farm38");
      assert.deepEqual(Object.keys(b.outcomes), expected);
      steps += 18;
      for (const [action, y] of Object.entries(b.outcomes)) {
        assert(
          [-1, 0, 1].includes(y.winner) && Number.isInteger(y.margin) && typeof y.lostOrg === "boolean",
        );
        assert.equal(y.turns, 108);
        assert(Number.isInteger(y.empty) && y.empty >= 0 && y.empty <= y.turns);
        assert(
          Number.isInteger(y.orders) && y.orders >= 108 - y.empty && y.orders <= 4 * (108 - y.empty),
        );
        const start = action === "farm38" ? 38 : action === "farm47" ? 47 : 56;
        steps += y.turns - start + 1;
        continuations++;
      }
    }
  }
  return { steps, continuations };
}
function flatten(rows, names) {
  return rows.flatMap(({ branches, ...job }) =>
    (names || Object.keys(branches)).map((opponent) => ({
      ...job,
      opponent,
      ...branches[opponent],
    })),
  );
}

function decision(b, turn, observed = turn) {
  const farm = b.outcomes["farm" + turn],
    ridge = b.outcomes.ridge;
  const back = frozen(b.views[observed]) === "farm";
  const diff = score(farm) - score(ridge);
  const y = back ? farm : ridge;
  return {
    y,
    back,
    matched: score(y),
    falseReturn: back && diff < 0,
    missed: !back && diff > 0,
    tied: diff === 0,
    optimal: Math.max(score(farm), score(ridge)),
  };
}
function opponent(rows, turn) {
  const games = rows.map((r) => decision(r, turn));
  const count = (key) => games.filter((y) => y[key]).length;
  return {
    ...stats(games.map((g) => g.y)),
    returns: count("back"),
    falseReturns: count("falseReturn"),
    missed: count("missed"),
    ties: count("tied"),
    optimal: mean(games.map((g) => g.optimal)),
    farm: mean(rows.map((r) => score(r.outcomes["farm" + turn]))),
    ridge: mean(rows.map((r) => score(r.outcomes.ridge))),
  };
}
function block({ seed, draw, branches }, names, turn) {
  const group = names.map((name) => branches[name]);
  const plays = group.map((b) => decision(b, turn));
  const matched = mean(plays.map((p) => p.matched));
  const alternatives = ["farm38", "ridge", "farm47"];
  if (turn === 56) alternatives.push("farm56");
  const fixed = (k) => mean(group.map((b) => score(b.outcomes[k])));
  const farm = fixed("farm" + turn),
    ridge = fixed("ridge");
  const bound = Math.max(...alternatives.map(fixed));
  const shuffled = mean(plays.map((p) => (p.back ? farm : ridge)));
  return {
    seed,
    draw,
    matched,
    bound,
    shuffled,
    common: Math.max(farm, ridge),
    equal: group[0].hashes[turn] === group[1].hashes[turn],
    distinct: plays[0].back !== plays[1].back,
    optimal: mean(plays.map((p) => p.optimal)),
    delayed: mean(group.map((b) => decision(b, 56, 47).matched)),
    early: mean(group.map((b) => decision(b, 47).matched)),
  };
}
function compare(rows, names, turn) {
  const ps = rows.map((r) => block(r, names, turn));
  const avg = (k) => mean(ps.map((p) => p[k]));
  const diff = (a, b) => contrast(ps, (p) => p[a] - p[b]);
  const vsBound = diff("matched", "bound"),
    vsShuffle = diff("matched", "shuffled");
  return {
    pairs: ps.length,
    identical: ps.filter((p) => p.equal).length,
    differentChoices: ps.filter((p) => p.distinct).length,
    score: avg("matched"),
    bound: avg("bound"),
    shuffled: avg("shuffled"),
    vsBound,
    vsShuffle,
    passed: passed(vsBound) && passed(vsShuffle),
    common: avg("common"),
    optimal: avg("optimal"),
    conflicts: ps.filter((p) => p.optimal > p.common).length,
    separateMinusCommon: diff("optimal", "common"),
    ...(turn === 56
      ? {
          delayed: avg("delayed"),
          delayEffect: diff("delayed", "early"),
          refreshEffect: diff("matched", "delayed"),
          vs47: diff("matched", "early"),
        }
      : {}),
  };
}
const pairs = {
  control: ["ridge", "full"],
  challenge: ["temporary", "small"],
  hidden: ["full", "temporary"],
};
function report(archive) {
  const cost = validate(archive),
    { rows } = archive;
  const byOpponent = keyed(Object.keys(panels.stress.plans), (o) => {
    const group = flatten(rows, [o]);
    return {
      meanEngaged: mean(group.map((b) => b.engaged.length)),
      meanReturned: mean(group.map((b) => b.returned.length)),
      ...keyed([47, 56], (t) => opponent(group, t)),
    };
  });
  const comparisons = keyed(Object.keys(pairs), (k) =>
    keyed([47, 56], (t) => compare(rows, pairs[k], t)),
  );
  const hidden = comparisons.hidden[47];
  assert.equal(hidden.identical, rows.length);
  assert.equal(hidden.vsShuffle.gain, 0);
  assert.equal(hidden.differentChoices, 0);
  return { cost, byOpponent, comparisons };
}
if (require.main === module) {
  const archive = JSON.parse(
    fs.readFileSync(process.argv[2] || __dirname + "/pressure-v1.json", "utf8"),
  );
  if (!isDeepStrictEqual(archive.sources, sources()))
    console.warn("Source mismatch. Scoring saved games only.");
  console.log(JSON.stringify(report(archive), (k, v) => (typeof v === "number" ? +v.toFixed(6) : v), 2));
}
module.exports = { mean, keyed, frozen, stats, validate, flatten, decision, block, compare, report };
