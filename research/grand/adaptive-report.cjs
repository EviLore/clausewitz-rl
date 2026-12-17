// A selector gets only the observations available before the decision. The
// archived alternatives let us score any such rule without more simulation.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { random } = require("../../docs/grand/atlas.js");
const { DECISION_TURN } = require("./adaptive.cjs");
const {
  PLANS,
  OPPONENTS,
  TRANSFER,
  SWITCH_TURNS,
  TIMING_OPPONENTS,
  design,
  fingerprints,
} = require("./adaptive-run.cjs");
const { analyzeContinuations } = require("./continuations.cjs");

const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
const scores = (rows) => PLANS.map((_, i) => mean(rows.map((r) => r.scores[i])));
const argmax = (values) => values.indexOf(Math.max(...values));
const best = (rows) => argmax(scores(rows));

function unpack({ config, openings }) {
  const jobs = design(config);
  assert.equal(openings.length, jobs.length, "Missing or extra positions");
  const names = Object.keys(openings[0].features).sort();
  assert(
    names.length &&
      names.every((k) =>
        /^t(5|13|29)_(cohesion|contacts|horse|stale|(farm|ridge|east)_(owned|near))$/.test(k),
      ),
    "Unexpected public feature",
  );
  return openings.map(({ split, turn, features, outcomes }, index) => {
    const job = jobs[index];
    assert.equal(split, job.split);
    assert.equal(turn, DECISION_TURN);
    assert.deepEqual(Object.keys(features).sort(), names);
    assert(Object.values(features).every(Number.isFinite));
    assert.equal(outcomes.length, job.futureSeeds.length * PLANS.length);
    const trials = job.futureSeeds.map((futureSeed, j) =>
      PLANS.map((plan, i) => {
        const row = outcomes[j * PLANS.length + i];
        assert.deepEqual(
          [row.seed, row.opponent, row.plan, row.futureSeed],
          [job.seed, job.opponent, plan, futureSeed],
        );
        assert([-1, 0, 1].includes(row.winner));
        assert.equal(row.score, row.winner === 0 ? 1 : row.winner === -1 ? 0.5 : 0);
        assert(Number.isInteger(row.turns) && row.turns >= turn && row.turns <= 108);
        assert(Number.isInteger(row.empty) && row.empty >= 0 && row.empty <= row.turns);
        assert(Number.isInteger(row.margin) && typeof row.standing === "boolean");
        assert(
          Number.isInteger(row.orders) && row.orders >= 0 && row.orders <= 4 * (row.turns - row.empty),
        );
        return row.score;
      }),
    );
    return {
      split,
      seed: job.seed,
      opponent: job.opponent,
      features,
      trials,
      scores: PLANS.map((_, i) => mean(trials.map((t) => t[i]))),
    };
  });
}

// At most two binary questions. Maximize terminal score directly, without
// classifying the opponent. Splits require 10% of all training positions per leaf.
function fitSelector(rows, currentOnly = false) {
  const minLeaf = Math.max(2, Math.ceil(rows.length / 10));
  const fields = Object.keys(rows[0].features)
    .sort()
    .filter((k) => !currentOnly || k.startsWith("t" + DECISION_TURN + "_"));
  function grow(group, depth) {
    const values = scores(group);
    const fallback = { plan: PLANS[argmax(values)] };
    if (!depth) return fallback;
    let threshold,
      feature,
      high = Math.max(...values) * group.length;
    for (const key of fields) {
      const sorted = group.slice().sort((a, b) => a.features[key] - b.features[key]);
      const left = PLANS.map(() => 0),
        right = values.map((v) => v * group.length);
      for (let j = 1; j < sorted.length; j++) {
        const prev = sorted[j - 1];
        prev.scores.forEach((v, i) => {
          left[i] += v;
          right[i] -= v;
        });
        const a = prev.features[key],
          b = sorted[j].features[key];
        if (j < minLeaf || sorted.length - j < minLeaf || a === b) continue;
        const value = Math.max(...left) + Math.max(...right);
        if (value > high + 1e-9) {
          high = value;
          threshold = (a + b) / 2;
          feature = key;
        }
      }
    }
    if (!feature) return fallback;
    return {
      feature,
      threshold,
      le: grow(
        group.filter((r) => r.features[feature] <= threshold),
        depth - 1,
      ),
      gt: grow(
        group.filter((r) => r.features[feature] > threshold),
        depth - 1,
      ),
    };
  }
  return grow(rows, 2);
}

function choose(tree, features) {
  while (tree.feature) {
    const x = features[tree.feature];
    if (!Number.isFinite(x)) throw Error("Missing feature " + tree.feature);
    tree = x <= tree.threshold ? tree.le : tree.gt;
  }
  if (!PLANS.includes(tree.plan)) throw Error("Unknown plan in selector");
  return PLANS.indexOf(tree.plan);
}

function fit(rows) {
  assert(rows.length && rows.every((r) => r.split === "fit"), "Only fit positions may select a policy");
  return {
    fixed: PLANS[best(rows)],
    byOpponent: Object.fromEntries(
      OPPONENTS.map((o) => [o, PLANS[best(rows.filter((r) => r.opponent === o))]]),
    ),
    history: fitSelector(rows),
    current: fitSelector(rows, true),
  };
}

// Resample whole opening seeds, retaining the full matched opponent mixture,
// all candidate plans and every future. Intervals condition on the fitted rule.
function paired(diffs) {
  const rng = random(47731);
  const draws = Array.from({ length: 5000 }, () => {
    let sum = 0;
    for (let i = 0; i < diffs.length; i++) sum += diffs[Math.floor(rng() * diffs.length)];
    return sum / diffs.length;
  }).sort((a, b) => a - b);
  return { gain: mean(diffs), ci95: [draws[125], draws[4874]] };
}

function reversals(rows, model) {
  const pairs = [];
  for (let i = 0; i < OPPONENTS.length; i++)
    for (const b of OPPONENTS.slice(i + 1)) {
      const a = OPPONENTS[i];
      const x = PLANS.indexOf(model.byOpponent[a]),
        y = PLANS.indexOf(model.byOpponent[b]);
      if (x === y) continue;
      const gap = (opp, p, q) =>
        paired(rows.filter((r) => r.opponent === opp).map((r) => r.scores[p] - r.scores[q]));
      const left = gap(a, x, y),
        right = gap(b, y, x);
      pairs.push({
        opponents: [a, b],
        plans: [PLANS[x], PLANS[y]],
        left,
        right,
        sameDirections: left.gain > 0 && right.gain > 0,
        bothIntervalsPositive: left.ci95[0] > 0 && right.ci95[0] > 0,
      });
    }
  return pairs;
}

function evaluate(rows, model) {
  const split = rows[0].split;
  const opponents = split === "check" ? OPPONENTS : split === "transfer" ? TRANSFER : TIMING_OPPONENTS;
  const seeds = new Map();
  const positions = rows.map((r) => {
    const historyPlan = choose(model.history, r.features);
    const currentPlan = choose(model.current, r.features);
    const position = {
      historyPlan,
      currentPlan,
      fixed: r.scores[PLANS.indexOf(model.fixed)],
      history: r.scores[historyPlan],
      current: r.scores[currentPlan],
      ...(split === "check" ? { informed: r.scores[PLANS.indexOf(model.byOpponent[r.opponent])] } : {}),
    };
    if (!seeds.has(r.seed)) seeds.set(r.seed, []);
    seeds.get(r.seed).push({ position, features: r.features, scores: r.scores });
    return position;
  });
  // Exact mean over permutations of views within one seed. Use each
  // selector's own plan counts, since these can differ across selectors.
  for (const group of seeds.values()) {
    for (const r of group) {
      if (split === "switch_" + DECISION_TURN)
        assert.deepEqual(r.features, group[0].features, "Unobservable change affected a feature");
      r.position.shuffled = mean(group.map((x) => r.scores[x.position.historyPlan]));
      r.position.currentShuffled = mean(group.map((x) => r.scores[x.position.currentPlan]));
    }
  }
  const vs = (a, b) =>
    paired(Array.from(seeds.values(), (g) => mean(g.map(({ position: p }) => p[a] - p[b]))));
  function wdl(key) {
    const values = positions.flatMap((p, i) => rows[i].trials.map((v) => v[p[key]]));
    return [1, 0.5, 0].map((score) => values.filter((x) => x === score).length);
  }
  const metrics = ["fixed", "history", "current", "shuffled", "currentShuffled"];
  if (split === "check") metrics.push("informed");
  const draws = rows[0].trials.length;
  const result = {
    seeds: seeds.size,
    branches: rows.length * draws * PLANS.length,
    planScores: Object.fromEntries(
      opponents.map((o) => [o, scores(rows.filter((r) => r.opponent === o))]),
    ),
    meanScores: Object.fromEntries(metrics.map((k) => [k, mean(positions.map((r) => r[k]))])),
    historyWDL: wdl("historyPlan"),
    currentWDL: wdl("currentPlan"),
    historyVsFixed: vs("history", "fixed"),
    historyVsShuffled: vs("history", "shuffled"),
    historyVsCurrent: vs("history", "current"),
    currentVsFixed: vs("current", "fixed"),
    currentVsShuffled: vs("current", "currentShuffled"),
  };
  if (split === "check") result.reversals = reversals(rows, model);
  if (draws >= 2) {
    const { perPosition, ...replay } = analyzeContinuations(rows.map((r) => r.trials));
    result.replay = replay;
  }
  return result;
}

function report(archive) {
  const all = unpack(archive);
  const panel = (key) => all.filter((r) => r.split === key);
  const model = fit(panel("fit"));
  return {
    plans: PLANS,
    decisionTurn: DECISION_TURN,
    fitPositions: panel("fit").length,
    branches: archive.openings.reduce((n, r) => n + r.outcomes.length, 0),
    model,
    check: evaluate(panel("check"), model),
    ...(panel("transfer").length ? { transfer: evaluate(panel("transfer"), model) } : {}),
    ...(archive.config.timing
      ? {
          timing: Object.fromEntries(
            SWITCH_TURNS.map((t) => [t, evaluate(panel("switch_" + t), model)]),
          ),
        }
      : {}),
  };
}

if (require.main === module) {
  const archive = JSON.parse(
    fs.readFileSync(process.argv[2] || __dirname + "/adaptive-v1.json", "utf8"),
  );
  if (JSON.stringify(archive.sources) !== JSON.stringify(fingerprints()))
    console.warn("Simulation sources differ from the archive. Scoring the saved outcomes only.");
  console.log(JSON.stringify(report(archive), (k, v) => (typeof v === "number" ? +v.toFixed(5) : v), 2));
}
module.exports = { fitSelector, fit, choose, report, unpack, paired };
