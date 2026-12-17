// All four rules come from the original pair training panels. This analysis
// performs no fitting or model selection on the new games.
const assert = require("node:assert/strict");
const { isDeepStrictEqual } = require("node:util");
const fs = require("node:fs");
const { jobs, sources } = require("./position-run.cjs");
const { FAMILIAR, NOVEL, DATES } = require("./position-game.cjs");
const { FEATURES } = require("./review-game.cjs");
const { contrast, cost } = require("./assignment-report.cjs");
const { score } = require("./assignment-screen.cjs");
const { choose, evaluate } = require("./pair-report.cjs");

const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
const keyed = (keys, fn) => Object.fromEntries(keys.map((k) => [k, fn(k)]));
function arm(first, threshold, fixed) {
  return Object.freeze({ first, rule: Object.freeze({ threshold, low: 4, high: 0 }), fixed });
}
const MODELS = Object.freeze({
  A: Object.freeze({ joint: arm(0, 23, 4), split: arm(1, 22, 0) }),
  B: Object.freeze({ joint: arm(0, 21, 4), split: arm(1, 23, 4) }),
});
const fits = Object.keys(MODELS);

function validate({ rows }) {
  const expected = jobs();
  assert.equal(rows.length, expected.length);
  const earlyViews = new Map(),
    rear = new Map();
  const featureKeys = [...FEATURES].sort();
  function features(x) {
    assert.deepEqual(Object.keys(x).sort(), featureKeys);
    assert(Object.values(x).every(Number.isFinite));
    assert(Number.isInteger(x.contacts) && x.contacts >= 0);
  }
  for (const [i, row] of rows.entries()) {
    const { early, branches, ...job } = row;
    assert.deepEqual(job, expected[i], "Unexpected position job");
    features(early);
    if (!earlyViews.has(job.seed)) earlyViews.set(job.seed, early);
    assert.deepEqual(early, earlyViews.get(job.seed), "Future affected opening");
    assert.deepEqual(Object.keys(branches), ["0", "1"]);
    if (job.opponent === "rear" && job.switchTurn === 33) rear.set(job.futureSeed, branches);
    for (const [id, b] of Object.entries(branches)) {
      const { late, issued, arrived, history, viewHash, outcomes } = b;
      features(late);
      assert.match(viewHash, /^[0-9a-f]{64}$/);
      assert(
        Number.isInteger(issued) &&
          Number.isInteger(arrived) &&
          0 <= arrived &&
          arrived <= issued &&
          issued <= 5 * (38 - job.switchTurn),
      );
      if (job.opponent === "staff") assert.equal(issued, 0);
      assert.equal(history.length, 10);
      for (const { contacts, pending, due } of history) {
        assert([contacts, pending, due].every((v) => Number.isInteger(v) && v >= 0));
        assert(due <= pending);
      }
      assert.equal(history[0].contacts, early.contacts);
      assert.equal(history.at(-1).contacts, late.contacts);
      if (job.opponent === "feint" && job.switchTurn === 33) {
        const { outcomes: omit, ...prior } = rear.get(job.futureSeed)[id];
        const { outcomes: skip, ...seen } = b;
        assert.deepEqual(seen, prior, "French history changed before the feint");
      }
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

function panel(rows, opponents, t) {
  return rows.filter(
    (r) => opponents.includes(r.opponent) && (r.opponent === "staff" || r.switchTurn === t),
  );
}

const result = (r, first, second) => score(r.branches[first].outcomes[second]);
const action = (r, first, arm) => choose(arm.rule, r.branches[first].late.contacts);
function difference(r, m) {
  return result(r, 1, action(r, 1, m.split)) - result(r, 0, action(r, 0, m.joint));
}
function decompose(rows, m) {
  const plays = rows.map((r) => {
    const j = action(r, 0, m.joint),
      s = action(r, 1, m.split),
      x = action(r, 1, m.joint);
    return {
      seed: r.seed,
      draw: r.draw,
      joint: result(r, 0, j),
      split: result(r, 1, s),
      jointOnSplit: result(r, 1, j),
      splitOnJoint: result(r, 0, s),
      newCount: result(r, 1, x),
      countChangesChoice: j !== x,
      cutoffChangesChoice: x !== s,
    };
  });
  // First transplant the joint action onto the split path. Holding the
  // cutoff fixed distinguishes a new observation from a newly fitted rule.
  return {
    countChangesChoice: plays.filter((p) => p.countChangesChoice).length,
    cutoffChangesChoice: plays.filter((p) => p.cutoffChangesChoice).length,
    countEffect: contrast(plays, (p) => p.newCount - p.jointOnSplit),
    cutoffEffect: contrast(plays, (p) => p.split - p.newCount),
    startAtSplitAction: contrast(plays, (p) => p.split - p.splitOnJoint),
    correctionAtJointStart: contrast(plays, (p) => p.splitOnJoint - p.joint),
  };
}
function summary(rows) {
  const common = { joint: arm(0, 22, 4), split: arm(1, 22, 4) };
  const opponents = [...new Set(rows.map((r) => r.opponent))];
  return {
    games: rows.length,
    common22: contrast(rows, (r) => difference(r, common)),
    changedCounts: rows.filter((r) => r.branches[0].late.contacts !== r.branches[1].late.contacts)
      .length,
    interventions: keyed(opponents, (o) => {
      const branches = rows.filter((r) => r.opponent === o).flatMap((r) => Object.values(r.branches));
      return {
        paths: branches.length,
        issued: branches.filter((b) => b.issued > 0).length,
        arrived: branches.filter((b) => b.arrived > 0).length,
        meanArrivals: mean(branches.map((b) => b.arrived)),
      };
    }),
    ...keyed(fits, (k) => {
      const m = MODELS[k],
        stats = evaluate(rows, m);
      return {
        ...stats,
        byOpponent: keyed(opponents, (o) =>
          contrast(
            rows.filter((r) => r.opponent === o),
            (r) => difference(r, m),
          ),
        ),
        diagnostic: { ...stats.diagnostic, ...decompose(rows, m) },
      };
    }),
  };
}

function timing(rows, opponents, model) {
  // Match dates within opponent and draw before resampling. Staff at the two
  // dates is the very same row, so its contribution is identically zero.
  const key = (r) => r.futureSeed + "/" + r.opponent;
  const nine = new Map(panel(rows, opponents, 29).map((r) => [key(r), r]));
  return contrast(
    panel(rows, opponents, 33),
    (r) => difference(r, model) - difference(nine.get(key(r)), model),
  );
}
function passed(c) {
  return c.ci95[0] > 0 && c.byDraw.every((x) => x > 0);
}
function testMixture(rows, opponents) {
  const dates = keyed(DATES, (t) => summary(panel(rows, opponents, t)));
  const interaction = keyed(fits, (k) => timing(rows, opponents, MODELS[k]));
  return {
    dates,
    interaction,
    fiveTurnAdvantage: fits.every((k) => passed(dates[33][k].splitMinusJoint)),
    fiveExceedsNine: fits.every((k) => passed(interaction[k])),
  };
}

// Each pair shares the complete public view up to and including the decision.
// Even an oracle that can identify the pair must choose a common action.
// Allowing a different decision for every pair relaxes all other constraints.
function hiddenReversal(rows, first) {
  const pairs = Object.values(Object.groupBy(panel(rows, ["rear", "feint"], 33), (r) => r.futureSeed));
  const cases = pairs.map((group) => {
    assert.deepEqual(
      group.map((r) => r.opponent),
      ["rear", "feint"],
    );
    const [a, b] = group;
    assert.equal(a.branches[first].viewHash, b.branches[first].viewHash);
    const payoffs = (r) => [0, 4].map((id) => result(r, first, id));
    const best = (r) => Math.max(...payoffs(r));
    const shared = Math.max(...[0, 4].map((id) => mean(group.map((r) => result(r, first, id)))));
    const separate = mean(group.map(best));
    return { seed: a.seed, draw: a.draw, shared, separate };
  });
  const perAction = keyed(["rear", "feint"], (name) =>
    [0, 4].map((id) =>
      mean(
        pairs.map((group) =>
          result(
            group.find((r) => r.opponent === name),
            first,
            id,
          ),
        ),
      ),
    ),
  );
  return {
    pairs: cases.length,
    conflicts: cases.filter((c) => c.separate > c.shared).length,
    perAction,
    shared: mean(cases.map((c) => c.shared)),
    separate: mean(cases.map((c) => c.separate)),
    gap: contrast(cases, (c) => c.separate - c.shared),
  };
}
function report(archive) {
  validate(archive);
  const { rows } = archive;
  const redirects = FAMILIAR.slice(1);
  return {
    cost: cost(archive),
    openings: new Set(rows.map((r) => r.seed)).size,
    models: MODELS,
    familiar: testMixture(rows, FAMILIAR),
    novel: testMixture(rows, NOVEL),
    redirectsOnly: keyed(fits, (k) => ({
      dates: keyed(DATES, (t) => contrast(panel(rows, redirects, t), (r) => difference(r, MODELS[k]))),
      interaction: timing(rows, redirects, MODELS[k]),
    })),
    hidden: { joint: hiddenReversal(rows, 0), split: hiddenReversal(rows, 1) },
  };
}
if (require.main === module) {
  const archive = JSON.parse(
    fs.readFileSync(process.argv[2] || __dirname + "/position-v1.json", "utf8"),
  );
  if (!isDeepStrictEqual(archive.sources, sources()))
    console.warn("Simulation source mismatch. Scoring archived games only.");
  console.log(JSON.stringify(report(archive), (k, v) => (typeof v === "number" ? +v.toFixed(6) : v), 2));
}
module.exports = {
  MODELS,
  validate,
  panel,
  difference,
  decompose,
  timing,
  passed,
  hiddenReversal,
  report,
};
