// A player's only input beyond the current report is a single raw count.
// The six new opponent policies are used for evaluation only.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { isDeepStrictEqual } = require("node:util");
const { FEATURES } = require("./review-game.cjs");
const { mean, keyed, flatten, validate } = require("./pressure-report.cjs");
const { passed } = require("./position-report.cjs");
const { score } = require("./assignment-screen.cjs");
const { contrast } = require("./assignment-report.cjs");
const previous = require("./recall-run.cjs");
const { familiar, novel, groups, panels, jobs, sources } = require("./roster-run.cjs");

const fits = ["fit", "replicate"];
const penalty = 0.01;
function read(views, name) {
  const product = name.indexOf("*");
  if (product >= 0) return read(views, name.slice(0, product)) * read(views, name.slice(product + 1));
  const value = name === "previousFarm" ? views[47].farm_near : views[56][name];
  assert(Number.isFinite(value), "Missing field " + name);
  return value;
}

// The ridge penalty makes the standardized normal matrix positive
// definite, including when some input columns are constant or dependent.
function solve(matrix, target) {
  const n = target.length;
  for (let i = 0; i < n; i++) {
    const pivot = matrix[i][i];
    assert(pivot > 0);
    for (let j = i + 1; j < n; j++) {
      const factor = matrix[j][i] / pivot;
      for (let k = i + 1; k < n; k++) matrix[j][k] -= factor * matrix[i][k];
      target[j] -= factor * target[i];
    }
  }
  for (let i = n - 1; i >= 0; i--) {
    for (let j = i + 1; j < n; j++) target[i] -= matrix[i][j] * target[j];
    target[i] /= matrix[i][i];
  }
  return target;
}

// Use training statistics for every term, including raw products. Reuse
// the same normal equations across regularization choices within a fold.
function fitPath(rows, memory, basis, penalties) {
  assert(rows.length && rows.every((r) => r.split === "recall"), "Expected recall training games");
  const rawFields = memory ? [...FEATURES, "previousFarm"] : FEATURES;
  const fields = [...rawFields];
  if (basis === "local") fields.push("farm_near*farm_near", "farm_near*ridge_near");
  else if (basis === "quadratic") {
    for (const [i, a] of rawFields.entries())
      for (const b of rawFields.slice(i)) fields.push(a + "*" + b);
  } else assert.equal(basis, "linear");
  const y = rows.map(({ outcomes: y }) => {
    assert([y.farm56, y.ridge].every((v) => [-1, 0, 1].includes(v.winner)));
    return score(y.farm56) - score(y.ridge);
  });
  const yMean = mean(y);
  const columns = fields.map((k) => {
    const raw = rows.map((r) => read(r.views, k));
    const center = mean(raw);
    const scale = Math.sqrt(mean(raw.map((x) => (x - center) ** 2))) || 1;
    return { center, scale, z: raw.map((x) => (x - center) / scale) };
  });
  const matrix = columns.map(({ z }) =>
    columns.map((col) => {
      let sum = 0;
      for (let k = 0; k < z.length; k++) sum += z[k] * col.z[k];
      return sum / z.length;
    }),
  );
  const target = columns.map(({ z }) => mean(z.map((x, k) => x * (y[k] - yMean))));
  return penalties.map((lambda) => {
    assert(Number.isFinite(lambda) && lambda > 0);
    const regularized = matrix.map((row, i) => row.map((v, j) => (i === j ? v + lambda : v)));
    const weights = solve(regularized, target.slice());
    const slopes = {};
    let intercept = yMean;
    for (const [i, name] of fields.entries()) {
      slopes[name] = weights[i] / columns[i].scale;
      intercept -= slopes[name] * columns[i].center;
    }
    return { intercept, slopes };
  });
}
function fit(rows, memory) {
  return fitPath(rows, memory, "linear", [penalty])[0];
}
function predict(model, views) {
  let value = model.intercept;
  for (const [name, slope] of Object.entries(model.slopes)) value += slope * read(views, name);
  return value;
}

function trainingHalves(archive) {
  validate(archive, previous.panels, previous.jobs());
  const seeds = [...new Set(archive.rows.map((r) => r.seed))];
  assert.equal(seeds.length, 128);
  return Object.fromEntries(
    fits.map((name, i) => {
      const subset = new Set(seeds.slice(i * 64, i * 64 + 64));
      const rows = flatten(archive.rows.filter((r) => subset.has(r.seed)));
      assert.equal(rows.length, 1152);
      return [name, rows];
    }),
  );
}
function train(archive) {
  const halves = trainingHalves(archive);
  return keyed(fits, (k) => ({ current: fit(halves[k], false), memory: fit(halves[k], true) }));
}
function play({ seed, draw, opponent, views: v, outcomes: y, engaged, returned }, models) {
  const farm = score(y.farm56),
    ridge = score(y.ridge);
  const back = v[47].farm_near - v[56].farm_near >= 18;
  const frozen = back ? farm : ridge;
  const arms = keyed(fits, (k) => {
    const now = predict(models[k].current, v) > 0;
    const remembered = predict(models[k].memory, v) > 0;
    return {
      current: now ? farm : ridge,
      memory: remembered ? farm : ridge,
      changed: now !== remembered,
    };
  });
  return {
    seed,
    draw,
    opponent,
    arms,
    farm,
    ridge,
    frozen,
    back,
    engaged: engaged.length,
    returned: returned.length,
  };
}
function summary(rows) {
  const avg = (f) => mean(rows.map(f));
  const arms = keyed(fits, (k) => ({
    current: avg((r) => r.arms[k].current),
    memory: avg((r) => r.arms[k].memory),
    changed: rows.filter((r) => r.arms[k].changed).length,
    vsCurrent: contrast(rows, (r) => r.arms[k].memory - r.arms[k].current),
    vsRidge: contrast(rows, (r) => r.arms[k].memory - r.ridge),
    vsFarm: contrast(rows, (r) => r.arms[k].memory - r.farm),
    vsFrozen: contrast(rows, (r) => r.arms[k].memory - r.frozen),
  }));
  return {
    games: rows.length,
    ridge: avg((r) => r.ridge),
    farm: avg((r) => r.farm),
    oracle: avg((r) => Math.max(r.ridge, r.farm)),
    frozen: avg((r) => r.frozen),
    frozenReturns: rows.filter((r) => r.back).length,
    ...arms,
    passed: fits.every((k) => passed(arms[k].vsCurrent)),
  };
}
function report(training, archive) {
  const models = train(training);
  const cost = validate(archive, panels, jobs());
  const plays = flatten(archive.rows).map((r) => play(r, models));
  const panel = (names) => summary(plays.filter((r) => names.includes(r.opponent)));
  const byGroup = keyed(Object.keys(groups), (k) => panel([k, k + "Temporary"]));
  const byOpponent = keyed(Object.keys(panels.roster.plans), (k) => {
    const rows = plays.filter((r) => r.opponent === k);
    const size = panels.roster.plans[k].corps.length;
    return {
      ...summary(rows),
      requested: size,
      meanEngaged: mean(rows.map((r) => r.engaged)),
      meanReturned: mean(rows.map((r) => r.returned)),
      allEngaged: rows.filter((r) => r.engaged === size).length,
    };
  });
  return { cost, penalty, models, novel: panel(novel), familiar: panel(familiar), byGroup, byOpponent };
}

if (require.main === module) {
  const training = require("./recall-v1.json");
  const archive = JSON.parse(fs.readFileSync(process.argv[2] || __dirname + "/roster-v1.json", "utf8"));
  if (
    !isDeepStrictEqual(training.sources, previous.sources()) ||
    !isDeepStrictEqual(archive.sources, sources())
  )
    console.warn("Source mismatch. Scoring saved games only.");
  console.log(
    JSON.stringify(report(training, archive), (k, v) => (typeof v === "number" ? +v.toFixed(6) : v), 2),
  );
}
module.exports = { fit, fitPath, predict, train, trainingHalves, report };
