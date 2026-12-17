// End-to-end analysis. Reconstruct the full fit before looking at test data.
// On each new position the identical prefix feeds every correction control.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { isDeepStrictEqual } = require("node:util");
const { paired } = require("./adaptive-report.cjs");
const { fingerprints } = require("./assignment-run.cjs");
const { START, CORRECT } = require("./assignment-game.cjs");
const { screen, score } = require("./assignment-screen.cjs");
const { validate, assess, train, correct, FROZEN } = require("./assignment-select.cjs");
const { folds, returnTree } = require("./review-policy.cjs");

const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
const group = (xs, key) => Object.values(Object.groupBy(xs, key));
function contrast(plays, fn) {
  const bySeed = group(plays, (p) => p.seed).map((rows) => mean(rows.map(fn)));
  return { ...paired(bySeed), byDraw: group(plays, (p) => p.draw).map((rows) => mean(rows.map(fn))) };
}
const diff = (ps, a, b) => contrast(ps, (p) => p.returns[a] - p.returns[b]);

function play(row, model) {
  const { seed, draw, futureSeed, opponent, early, branches } = row;
  const choices = {},
    results = {},
    returns = {};
  for (const [name, arm] of Object.entries(model)) {
    const branch = branches[arm.first];
    const id = correct(name, arm, early, branch.late);
    choices[name] = id;
    const y = branch.outcomes[id];
    assert(y, "Missing chosen correction");
    results[name] = y;
    returns[name] = score(y);
  }
  return { seed, draw, futureSeed, opponent, branches, choices, results, returns };
}

function permutations(plays, model) {
  // For each receiver use every donor action once, including its own.
  // The date, first assignment, destination mix and number of corrections
  // are held fixed. Only the match of second assignment to opponent changes.
  for (const siblings of group(plays, (p) => p.futureSeed)) {
    for (const name of ["fresh", "joint", "splitStart"]) {
      if (!model[name]) continue;
      const first = model[name].first;
      for (const p of siblings) {
        p.returns[name + "Shuffle"] = mean(
          siblings.map((q) => score(p.branches[first].outcomes[q.choices[name]])),
        );
      }
    }
  }
}

function armStats(plays, name, arm) {
  const ys = plays.map((p) => p.results[name]);
  const destinations = {};
  for (const p of plays) {
    const choice = p.choices[name];
    destinations[choice] = (destinations[choice] || 0) + 1;
  }
  const split = (id) => Math.floor(id / 3) !== id % 3;
  return {
    first: arm.first,
    corrections: plays.filter((p) => p.choices[name] !== arm.first).length,
    splitAfter: plays.filter((p) => split(p.choices[name])).length,
    destinations,
    score: mean(ys.map(score)),
    wdl: [0, -1, 1].map((w) => ys.filter((y) => y.winner === w).length),
    margin: mean(ys.map((y) => y.margin)),
    lostOrg: ys.filter((y) => y.lostOrg).length,
    meanOrders: mean(ys.map((y) => y.orders)),
    meanEmpty: mean(ys.map((y) => y.empty)),
  };
}
function summary(rows, model) {
  const ps = rows.map((r) => play(r, model));
  permutations(ps, model);
  const scores = (g) =>
    Object.fromEntries(Object.keys(ps[0].returns).map((k) => [k, mean(g.map((p) => p.returns[k]))]));
  const arms = Object.fromEntries(
    Object.entries(model).map(([name, arm]) => [name, armStats(ps, name, arm)]),
  );
  const byOpponent = Object.fromEntries(
    group(ps, (p) => p.opponent).map((g) => [g[0].opponent, scores(g)]),
  );
  const contrasts = {};
  for (const [arm, keys] of [
    ["split", ["alternative", "swap", "immediate", "farm", "bothRidge", "previous"]],
    [
      "fresh",
      [
        "fixed",
        "blind",
        "blindSameFirst",
        "joint",
        "jointSameFirst",
        "uncorrected",
        "freshShuffle",
        "previous",
        "split",
      ],
    ],
    ["joint", ["jointFixed", "jointShuffle", "previous"]],
    ["fixed", ["jointFixed", "uncorrected", "split", "previous"]],
    [
      "splitStart",
      [
        "jointStart",
        "farmStart",
        "ridgeStart",
        "guardOnly",
        "iOnly",
        "fresh",
        "fixed",
        "previous",
        "immediate",
        "splitStartShuffle",
      ],
    ],
    ["guardOnly", ["iOnly", "immediate"]],
    ["iOnly", ["immediate"]],
  ]) {
    if (!model[arm]) continue;
    contrasts[arm] = Object.fromEntries(keys.map((k) => [k, diff(ps, arm, k)]));
  }
  // Both = redirect I and Guard. Swap = redirect I only. Split = Guard only.
  const interaction = contrast(ps, ({ returns: r }) => r.bothRidge - r.swap - r.split + r.farm);
  return {
    games: ps.length,
    seeds: new Set(ps.map((p) => p.seed)).size,
    scores: scores(ps),
    arms,
    byOpponent,
    contrasts,
    interaction,
  };
}

function comparisonPassed(c) {
  return c.ci95[0] > 0 && c.byDraw.every((g) => g > 0);
}
function conclusions(results) {
  const both = (fn) => ["fit", "replicate"].every((key) => fn(results[key].check.contrasts.fresh));
  return {
    overFixed: both((c) => comparisonPassed(c.fixed) && c.fixed.gain >= 0.1 - 1e-10),
    usesLaterView: both((c) => comparisonPassed(c.blindSameFirst) && comparisonPassed(c.freshShuffle)),
    overJoint: both((c) => comparisonPassed(c.joint)),
  };
}

// Count step() calls for one collection. Each fork shares its prefix.
// The final campaign turn is inclusive. Replays are accounted separately.
function cost(archive) {
  let continuations = 0,
    steps = 0;
  for (const row of archive.rows) {
    steps += START - 1;
    for (const branch of Object.values(row.branches)) {
      steps += CORRECT - START;
      for (const y of Object.values(branch.outcomes)) {
        continuations++;
        steps += y.turns - CORRECT + 1;
      }
    }
  }
  return { continuations, steps };
}
function reviewTraining(training) {
  const gate = assess(training);
  return { gate, frozen: summary(training.rows, FROZEN), ...cost(training) };
}

// Supplementary comparison chosen after inspecting the fitted openings.
// No new simulations or changes to the primary models. Each alternative
// uses only the view that would result from its own first assignment.
function restricted(rows, split) {
  if (!["fit", "replicate"].includes(split)) throw Error("Expected a training split");
  const data = rows.filter((r) => r.split === split);
  const heldOut = folds(data);
  function fitMenu(first, ids) {
    const learn = (sample) => ({
      first,
      tree: returnTree(
        sample.map((r) => ({
          x: r.branches[first].late,
          y: ids.map((id) => score(r.branches[first].outcomes[id])),
        })),
        ids,
      ),
    });
    const earned = [];
    for (const { train, held } of heldOut) {
      const rule = learn(train);
      for (const r of held) {
        const b = r.branches[first];
        earned.push(score(b.outcomes[correct("restricted", rule, r.early, b.late)]));
      }
    }
    return { ...learn(data), cv: mean(earned) };
  }
  const farmStart = fitMenu(0, [0, 4]),
    ridgeStart = fitMenu(4, [0, 4]);
  return {
    farmStart,
    ridgeStart,
    splitStart: fitMenu(1, [0, 4]),
    jointStart: farmStart.cv >= ridgeStart.cv ? farmStart : ridgeStart,
    guardOnly: fitMenu(1, [0, 1]),
    iOnly: fitMenu(1, [1, 4]),
  };
}
function report(screening, training, evaluation) {
  validate(screening, "screen");
  const initial = screen(screening);
  assert.deepEqual(
    [initial.full.fixed.first, initial.full.fixed.second],
    [FROZEN.split.first, FROZEN.split.second],
  );
  const development = reviewTraining(training);
  const models = train(training);
  validate(evaluation, "test", models);
  const results = {},
    secondary = {};
  for (const [split, m] of Object.entries(models)) {
    const run = (results[split] = {});
    if (split !== "frozen") secondary[split] = restricted(training.rows, split);
    for (const panel of ["check", "shifted", "reactive"])
      run[panel] = summary(
        evaluation.rows.filter((r) => r.split === panel),
        { ...FROZEN, ...m, ...secondary[split] },
      );
  }
  return {
    initial,
    development,
    models,
    secondary,
    results,
    replicated: development.gate.advance ? conclusions(results) : null,
    costs: { screen: cost(screening), train: cost(training), test: cost(evaluation) },
  };
}
if (require.main === module) {
  function read(stage, path) {
    const archive = JSON.parse(
      fs.readFileSync(path || __dirname + "/assignment-" + stage + ".json", "utf8"),
    );
    if (!isDeepStrictEqual(archive.sources, fingerprints(stage)))
      console.warn("Source mismatch for " + stage + ". Scoring saved games only.");
    return archive;
  }
  const r =
    process.argv[2] === "--development"
      ? reviewTraining(read("train", process.argv[3]))
      : report(
          read("screen", process.argv[2]),
          read("train", process.argv[3]),
          read("test", process.argv[4]),
        );
  console.log(JSON.stringify(r, (k, v) => (typeof v === "number" ? +v.toFixed(6) : v), 2));
}
module.exports = {
  contrast,
  play,
  permutations,
  summary,
  restricted,
  cost,
  reviewTraining,
  report,
  conclusions,
};
