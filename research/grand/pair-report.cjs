// Refit a one-question policy using exactly two endings per position.
const fs = require("node:fs");
const assert = require("node:assert/strict");
const { isDeepStrictEqual } = require("node:util");
const { DATES, MENUS, jobs, sources } = require("./pair-run.cjs");
const { FEATURES } = require("./review-game.cjs");
const { score } = require("./assignment-screen.cjs");
const { contrast, cost } = require("./assignment-report.cjs");

const mean = (xs) => xs.reduce((s, v) => s + v, 0) / xs.length;
const ids = Object.values(MENUS);
function validate(archive) {
  const list = jobs(),
    views = new Map(),
    early = new Map();
  assert.equal(archive.rows.length, list.length);
  const keys = [...FEATURES].sort();
  for (const [i, row] of archive.rows.entries()) {
    const { branches, early: x, ...job } = row;
    assert.deepEqual(job, list[i], "Unexpected job");
    assert.deepEqual(Object.keys(branches), ["0", "1"]);
    assert.deepEqual(Object.keys(x).sort(), keys);
    assert(Object.values(x).every(Number.isFinite));
    if (!early.has(job.seed)) early.set(job.seed, x);
    assert.deepEqual(x, early.get(job.seed), "Future affected turn 29");
    if (row.opponent === "staff") views.set(row.futureSeed, branches);
    for (const id of ids) {
      const { late, outcomes } = branches[id];
      assert.deepEqual(Object.keys(late).sort(), keys);
      assert(Object.values(late).every(Number.isFinite) && Number.isInteger(late.contacts));
      if (row.switchTurn === 38)
        assert.deepEqual(late, views.get(row.futureSeed)[id].late, "Turn 38 switch leaked");
      assert.deepEqual(Object.keys(outcomes), ["0", "4"]);
      for (const y of Object.values(outcomes)) {
        assert(
          [-1, 0, 1].includes(y.winner) && Number.isInteger(y.margin) && typeof y.lostOrg === "boolean",
        );
        assert(y.turns === 108 && Number.isInteger(y.empty) && y.empty >= 0 && y.empty <= 108);
        assert(
          Number.isInteger(y.orders) && y.orders >= 108 - y.empty && y.orders <= 4 * (108 - y.empty),
        );
      }
    }
  }
}

function choose(rule, contacts) {
  if (!Number.isInteger(contacts)) throw Error("Missing contact count");
  return rule.threshold == null ? rule.fixed : contacts <= rule.threshold ? rule.low : rule.high;
}

function fit(rows, first) {
  if (
    !ids.includes(first) ||
    !rows.length ||
    !["fit", "replicate"].includes(rows[0].split) ||
    rows.some((r) => r.split !== rows[0].split)
  )
    throw Error("Expected one fit panel");
  const examples = rows.map((r) => r.branches[first]);
  const counts = [...new Set(examples.map((x) => x.late.contacts))].sort((a, b) => a - b);
  const rules = [{ fixed: 0 }, { fixed: 4 }];
  for (let j = 1; j < counts.length; j++) {
    const threshold = Math.floor((counts[j - 1] + counts[j]) / 2);
    for (const low of [0, 4]) rules.push({ threshold, low, high: 4 - low });
  }
  const returns = rules.map((rule) =>
    mean(examples.map((b) => score(b.outcomes[choose(rule, b.late.contacts)]))),
  );
  const index = returns.indexOf(Math.max(...returns));
  return {
    first,
    rule: rules[index],
    fixed: returns[0] >= returns[1] ? 0 : 4,
    fitScore: returns[index],
  };
}

function evaluate(rows, models) {
  const results = rows.map((r) => {
    const arms = {};
    for (const [name, { first, rule, fixed }] of Object.entries(models)) {
      const { late, outcomes } = r.branches[first];
      const action = choose(rule, late.contacts),
        y = outcomes[action];
      arms[name] = { action, y, score: score(y), fixed: score(outcomes[fixed]), outcomes };
    }
    return { ...r, ...arms };
  });
  for (const group of Object.values(Object.groupBy(results, (r) => r.futureSeed))) {
    assert.equal(group.length, 3);
    for (const name of Object.keys(models))
      for (const r of group)
        r[name].shuffled = mean(group.map((q) => score(r[name].outcomes[q[name].action])));
  }
  const stats = {};
  for (const name of Object.keys(models)) {
    const plays = results.map((p) => p[name]);
    const byOpponent = Object.fromEntries(
      Object.entries(Object.groupBy(results, (r) => r.opponent)).map(([op, group]) => [
        op,
        {
          score: mean(group.map((p) => p[name].score)),
          ridge: group.filter((p) => p[name].action === 4).length,
        },
      ]),
    );
    stats[name] = {
      score: mean(plays.map((a) => a.score)),
      fixed: mean(plays.map((a) => a.fixed)),
      shuffled: mean(plays.map((a) => a.shuffled)),
      wdl: [0, -1, 1].map((w) => plays.filter((a) => a.y.winner === w).length),
      meanMargin: mean(plays.map((a) => a.y.margin)),
      lostOrg: plays.filter((a) => a.y.lostOrg).length,
      byOpponent,
      vsFixed: contrast(results, (p) => p[name].score - p[name].fixed),
      vsShuffle: contrast(results, (p) => p[name].score - p[name].shuffled),
    };
  }
  // Diagnostic after scoring only. Transplant the joint player's actual
  // decision onto the other physical prefix for the same opponent and draw.
  // A deployed player cannot observe both of these histories.
  const transplant = (p) => score(p.split.outcomes[p.joint.action]);
  return {
    ...stats,
    splitMinusJoint: contrast(results, (p) => p.split.score - p.joint.score),
    diagnostic: {
      differentChoices: results.filter((p) => p.split.action !== p.joint.action).length,
      changeStart: contrast(results, (p) => transplant(p) - p.joint.score),
      changeCorrection: contrast(results, (p) => p.split.score - transplant(p)),
    },
  };
}

function report(archive) {
  validate(archive);
  const { rows } = archive;
  const output = { cost: cost(archive) };
  for (const split of ["fit", "replicate"]) {
    const sample = rows.filter((r) => r.split === split);
    const models = Object.fromEntries(Object.entries(MENUS).map(([k, i]) => [k, fit(sample, i)]));
    const dates = {};
    for (const date of DATES) {
      const check = rows.filter(
        (r) => r.split === "check" && (r.opponent === "staff" || r.switchTurn === date),
      );
      dates[date] = evaluate(check, models);
    }
    output[split] = { models, dates };
  }
  const passed = (c) => c.ci95[0] > 0 && c.byDraw.every((x) => x > 0);
  const both = (fn) => ["fit", "replicate"].every((s) => fn(output[s].dates[29]));
  output.replicated = {};
  for (const k of Object.keys(MENUS))
    output.replicated[k] = both((r) => passed(r[k].vsFixed) && r[k].vsFixed.gain >= 0.1 - 1e-10);
  output.replicated.splitAdvantage = both((r) => passed(r.splitMinusJoint));
  return output;
}
if (require.main === module) {
  const data = JSON.parse(fs.readFileSync(process.argv[2] || __dirname + "/pair-v1.json", "utf8"));
  if (!isDeepStrictEqual(data.sources, sources()))
    console.warn("Simulation source mismatch. Scoring saved games only.");
  console.log(JSON.stringify(report(data), (k, v) => (typeof v === "number" ? +v.toFixed(6) : v), 2));
}
module.exports = { validate, fit, choose, evaluate, report };
