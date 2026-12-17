// Compare a remembered farm count with every deterministic action map
// on the current count, including the best map chosen after seeing payoffs.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { isDeepStrictEqual } = require("node:util");
const { random } = require("../../docs/grand/atlas.js");
const { FEATURES } = require("./review-game.cjs");
const { mean, keyed, stats, flatten, validate } = require("./pressure-report.cjs");
const { passed } = require("./position-report.cjs");
const { score } = require("./assignment-screen.cjs");
const { contrast } = require("./assignment-report.cjs");
const { choosePlan } = require("./pressure-policy.cjs");
const { fit, choose } = require("./pair-report.cjs");
const { train } = require("./reconsider-report.cjs");
const previous = require("./reconsider-run.cjs");
const { jobs, groups, panels, sources } = require("./recall-run.cjs");

const fits = ["fit", "replicate"];
const zero = keyed(FEATURES, () => 0);
function refit(rows, split, change) {
  const sample = flatten(rows.filter((r) => r.split === split)).map(({ views: v, outcomes: y }) => {
    const contacts = v[56].farm_near - (change ? v[47].farm_near : 0);
    return { split, branches: { 1: { late: { contacts }, outcomes: { 0: y.farm56, 4: y.ridge } } } };
  });
  assert.equal(sample.length, 192);
  const { rule, fitScore } = fit(sample, 1);
  return { rule, fitScore };
}
function freeze(archive) {
  validate(archive, previous.panels, previous.jobs());
  const models = keyed(fits, (k) => {
    const { local, recent } = train(archive.rows, k);
    return { local, recent, count: refit(archive.rows, k, false), change: refit(archive.rows, k, true) };
  });
  assert.deepEqual(
    models.replicate.recent,
    {
      feature: "farmChange",
      threshold: -17.5,
      le: { plan: "farm" },
      gt: { plan: "ridge" },
      density: true,
    },
    "Expected the original drop-of-18 rule",
  );
  return models;
}
function play(row, models) {
  const { views: v, outcomes, seed, draw, opponent } = row;
  const now = v[56].farm_near,
    prior = v[47].farm_near;
  const farm = score(outcomes.farm56),
    ridge = score(outcomes.ridge);
  const selected = prior - now >= 18;
  const y = selected ? outcomes.farm56 : outcomes.ridge;
  const arms = keyed(fits, (k) => {
    const m = models[k],
      recent = choosePlan(m.recent, v[56], v[47]),
      local = choosePlan(m.local, v[56], zero);
    if (k === "replicate") assert.equal(recent === "farm", selected);
    const a = recent === "farm" ? farm : ridge,
      b = local === "farm" ? farm : ridge;
    const count = choose(m.count.rule, now) === 0 ? farm : ridge;
    const change = choose(m.change.rule, now - prior) === 0 ? farm : ridge;
    return {
      recent: a,
      local: b,
      gain: a - b,
      changed: local !== recent,
      count,
      change,
      singleGain: change - count,
    };
  });
  return {
    seed,
    draw,
    opponent,
    now,
    prior,
    ridgeCount: v[56].ridge_near,
    farm,
    ridge,
    selected,
    y,
    arms,
  };
}

// The frozen candidate's action is determined by the earlier count inside
// each bin of equal current count. Reassigning earlier counts uniformly
// therefore has exactly the same expectation as averaging donor actions.
function estimator(plays) {
  const bins = new Map(),
    both = new Map();
  function index(map, key) {
    if (!map.has(key)) map.set(key, map.size);
    return map.get(key);
  }
  const blocks = Object.values(Object.groupBy(plays, (p) => p.seed)).map((group) =>
    group.map((p) => ({
      i: index(bins, p.now),
      j: index(both, p.now + "/" + p.ridgeCount),
      a: Number(p.selected),
      farm: p.farm,
      ridge: p.ridge,
    })),
  );
  const ids = blocks.map((_, i) => i);
  const counts = new Float64Array(bins.size * 4),
    two = new Float64Array(both.size * 2);
  function evaluate(sample = ids) {
    counts.fill(0);
    two.fill(0);
    let n = 0,
      earned = 0;
    for (const b of sample)
      for (const { i, j, a, farm, ridge } of blocks[b]) {
        n++;
        earned += a ? farm : ridge;
        counts[4 * i]++;
        counts[4 * i + 1] += a;
        counts[4 * i + 2] += farm;
        counts[4 * i + 3] += ridge;
        two[2 * j] += farm;
        two[2 * j + 1] += ridge;
      }
    let best = 0,
      shuffle = 0,
      rich = 0,
      mixed = 0;
    for (let i = 0; i < counts.length; i += 4) {
      const size = counts[i],
        back = counts[i + 1],
        farm = counts[i + 2],
        ridge = counts[i + 3];
      if (!size) continue;
      best += Math.max(farm, ridge);
      shuffle += (back * farm + (size - back) * ridge) / size;
      if (back && back < size) mixed += size;
    }
    for (let i = 0; i < two.length; i += 2) rich += Math.max(two[i], two[i + 1]);
    return {
      score: earned / n,
      ceiling: best / n,
      shuffled: shuffle / n,
      twoCounts: rich / n,
      mixed,
      vsCeiling: (earned - best) / n,
      vsShuffle: (earned - shuffle) / n,
      vsTwo: (earned - rich) / n,
    };
  }
  return { evaluate, ids, counts: bins.size, twoCounts: both.size };
}
function matched(plays) {
  const { evaluate, ids, counts, twoCounts } = estimator(plays);
  const observed = evaluate(),
    byDraw = Object.values(Object.groupBy(plays, (p) => p.draw)).map((g) => estimator(g).evaluate());
  const keys = ["vsCeiling", "vsShuffle", "vsTwo"],
    samples = keyed(keys, () => []);
  const rng = random(412847);
  for (let i = 0; i < 5000; i++) {
    const stats = evaluate(ids.map(() => Math.floor(rng() * ids.length)));
    for (const k of keys) samples[k].push(stats[k]);
  }
  const effects = keyed(keys, (k) => {
    const ordered = samples[k].sort((a, b) => a - b);
    return { gain: observed[k], ci95: [ordered[125], ordered[4874]], byDraw: byDraw.map((p) => p[k]) };
  });
  return {
    distinctCounts: counts,
    distinctPairs: twoCounts,
    ...observed,
    ...effects,
    passed: passed(effects.vsCeiling) && passed(effects.vsShuffle),
  };
}
function summary(plays) {
  const models = keyed(fits, (k) => {
    const avg = (name) => mean(plays.map((p) => p.arms[k][name]));
    return {
      local: avg("local"),
      recent: avg("recent"),
      changed: plays.filter((p) => p.arms[k].changed).length,
      vsLocal: contrast(plays, (p) => p.arms[k].gain),
      count: avg("count"),
      change: avg("change"),
      vsCount: contrast(plays, (p) => p.arms[k].singleGain),
    };
  });
  const byOpponent = Object.fromEntries(
    Object.entries(Object.groupBy(plays, (p) => p.opponent)).map(([op, rs]) => [
      op,
      {
        ...stats(rs.map((p) => p.y)),
        returns: rs.filter((p) => p.selected).length,
        alwaysRidge: mean(rs.map((p) => p.ridge)),
        alwaysFarm: mean(rs.map((p) => p.farm)),
      },
    ]),
  );
  return {
    ...models,
    byOpponent,
    candidate: stats(plays.map((p) => p.y)),
    conditional: matched(plays),
    replicated: fits.every((k) => passed(models[k].vsLocal)),
    robust: fits.every((k) => passed(models[k].vsCount)),
  };
}
function report(training, archive) {
  const models = freeze(training);
  const cost = validate(archive, panels, jobs());
  const plays = keyed(Object.keys(groups), (k) =>
    flatten(archive.rows, groups[k]).map((r) => play(r, models)),
  );
  const comparisons = keyed(Object.keys(plays), (k) => summary(plays[k]));
  // Same seed, future and opponent role in each cell of the 2x2 design.
  function interaction(a, b) {
    const joined = plays[a].map((row, i) => {
      const other = plays[b][i];
      assert.equal(row.seed, other.seed);
      assert.equal(row.draw, other.draw);
      return { ...row, other };
    });
    return keyed(fits, (k) => contrast(joined, (p) => p.arms[k].gain - p.other.arms[k].gain));
  }
  return {
    cost,
    models,
    comparisons,
    withdrawLater: { 41: interaction("41-52", "41-48"), 43: interaction("43-52", "43-48") },
    startEarlier: { 48: interaction("41-48", "43-48"), 52: interaction("41-52", "43-52") },
  };
}
if (require.main === module) {
  const training = require("./reconsider-v1.json");
  const data = JSON.parse(fs.readFileSync(process.argv[2] || __dirname + "/recall-v1.json", "utf8"));
  if (
    !isDeepStrictEqual(data.sources, sources()) ||
    !isDeepStrictEqual(training.sources, previous.sources())
  )
    console.warn("Source mismatch. Scoring saved games only.");
  console.log(
    JSON.stringify(report(training, data), (k, v) => (typeof v === "number" ? +v.toFixed(6) : v), 2),
  );
}
module.exports = { freeze, play, estimator, matched, report };
