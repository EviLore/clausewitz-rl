// Replay complete potential outcomes as a one-decision contextual bandit.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { createHash } = require("node:crypto");
const { random } = require("../../docs/grand/atlas.js");
const { continuationSeed } = require("./continuations.cjs");
const { validate } = require("./pair-report.cjs");
const { score } = require("./assignment-screen.cjs");
const { contrast, cost } = require("./assignment-report.cjs");

const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
const sd = (xs, m = mean(xs)) => Math.sqrt(mean(xs.map((x) => (x - m) ** 2)));
const levels = Array.from({ length: 8 }, (_, i) => i);
const updates = 3,
  epochs = 4;
const panels = ["fit", "replicate"];
const stream = (panel, factor, i) =>
  random(continuationSeed(i, 0, "credit-v1/" + panel + "/" + factor));

function schedule(rows, order) {
  const panel = rows[0]?.split;
  assert(panels.includes(panel) && rows.every((r) => r.split === panel && r.switchTurn === 29));
  const groups = Object.values(Object.groupBy(rows, (r) => r.seed));
  assert.equal(groups.length, 16);
  for (const g of groups)
    assert.deepEqual(
      g.map((r) => r.opponent),
      ["staff", "rear", "east"],
    );
  const rng = stream(panel, "order", order);
  for (let i = groups.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [groups[i], groups[j]] = [groups[j], groups[i]];
  }
  // Keep metadata, other public fields and the joint start outside the learner.
  return Array.from({ length: updates }, (_, i) =>
    groups
      .slice(5 * i, 5 * i + 5)
      .flat()
      .map(({ branches }) => ({
        contacts: branches[1].late.contacts,
        reward: (id) => score(branches[1].outcomes[id]),
      })),
  );
}

function probability([bias, slope], x) {
  return 1 / (1 + Math.exp(-(bias + slope * x)));
}

// Each term stores the old probability of the action taken. Neither its
// advantage nor its sampling weight participates in differentiation.
function collect(batch, weights, center, scale, sample) {
  const terms = [];
  for (const { contacts, reward } of batch) {
    const x = (contacts - center) / scale;
    const p = probability(weights, x);
    if (sample) {
      const ridge = sample() < p;
      const advantage = reward(ridge ? 4 : 0) - 0.5;
      terms.push({ x, ridge, old: ridge ? p : 1 - p, advantage, weight: 1 });
    } else {
      const farm = reward(0),
        ridge = reward(4);
      const value = (1 - p) * farm + p * ridge;
      terms.push({ x, ridge: false, old: 1 - p, advantage: farm - value, weight: 1 - p });
      terms.push({ x, ridge: true, old: p, advantage: ridge - value, weight: p });
    }
  }
  return { terms, count: batch.length };
}

function gradient(weights, { terms, count }) {
  const g = [0, 0];
  for (const { x, ridge, old, advantage, weight } of terms) {
    if (!old) continue;
    const p = probability(weights, x);
    const ratio = (ridge ? p : 1 - p) / old;
    if ((advantage > 0 && ratio > 1.2) || (advantage < 0 && ratio < 0.8)) continue;
    const delta = (weight * advantage * ratio * (Number(ridge) - p)) / count;
    g[0] += delta;
    g[1] += delta * x;
  }
  return g;
}

function initActor(contacts, init) {
  assert(contacts.length && contacts.every(Number.isFinite));
  return {
    center: mean(contacts),
    scale: Math.max(1, sd(contacts)),
    weights: [init() * 0.1 - 0.05, init() * 0.1 - 0.05],
    m: [0, 0],
    v: [0, 0],
    budget: { positions: 0, endings: 0, turns: 0, steps: 0, terms: 0 },
  };
}

// One full-batch update, including Adam state and the equivalent rollout costs
// for turn 38 through turn 108. All terms use the same frozen behavior actor.
function updateActor(actor, data) {
  const { weights, m, v, budget } = actor;
  budget.positions += data.count;
  budget.endings += data.terms.length;
  budget.turns += 37 * data.count + 71 * data.terms.length;
  budget.terms += epochs * data.terms.length;
  for (let epoch = 0; epoch < epochs; epoch++) {
    const g = gradient(weights, data);
    budget.steps++;
    for (let j = 0; j < 2; j++) {
      m[j] = 0.9 * m[j] + 0.1 * g[j];
      v[j] = 0.999 * v[j] + 0.001 * g[j] ** 2;
      const mh = m[j] / (1 - 0.9 ** budget.steps);
      const vh = v[j] / (1 - 0.999 ** budget.steps);
      weights[j] += (0.1 * mh) / (Math.sqrt(vh) + 1e-8);
    }
  }
  assert(weights.every(Number.isFinite));
  return actor;
}

function train(batches, init, sample) {
  const first = batches[0].slice(0, 9).map((b) => b.contacts);
  const actor = initActor(first, init);
  for (const batch of batches) {
    const positions = sample ? batch : batch.slice(0, 9);
    const data = collect(positions, actor.weights, actor.center, actor.scale, sample);
    updateActor(actor, data);
  }
  const { weights, center, scale, budget } = actor;
  return { weights, center, scale, budget };
}

function fitPanel(rows) {
  const panel = rows[0].split;
  const paired = [],
    ppo = [];
  for (const order of levels) {
    const batches = schedule(rows, order);
    for (const init of levels) {
      const start = () => stream(panel, "init", init);
      paired.push({ order, init, ...train(batches, start()) });
      for (const action of levels)
        ppo.push({
          order,
          init,
          action,
          ...train(batches, start(), stream(panel, "action", action)),
        });
    }
  }
  return { paired, ppo };
}

function evaluate(check, fits) {
  const totals = check.map(() => 0);
  const wdl = [0, 0, 0];
  let margin = 0,
    lostOrg = 0;
  const scores = fits.map(({ weights, center, scale }) => {
    let sum = 0;
    for (const [i, row] of check.entries()) {
      const { late, outcomes } = row.branches[1];
      const x = (late.contacts - center) / scale;
      const y = outcomes[probability(weights, x) > 0.5 ? 4 : 0];
      const value = score(y);
      totals[i] += value;
      sum += value;
      wdl[[0, -1, 1].indexOf(y.winner)]++;
      margin += y.margin;
      lostOrg += Number(y.lostOrg);
    }
    return sum / check.length;
  });
  const byLevel = (key) => Object.values(Object.groupBy(scores, (_, j) => fits[j][key])).map(mean);
  const games = check.length * fits.length;
  const summary = {
    fits: fits.length,
    score: mean(scores),
    fitSD: sd(scores),
    meanWDL: wdl.map((n) => n / fits.length),
    meanMargin: margin / games,
    lostOrgRate: lostOrg / games,
    byOrder: byLevel("order"),
    byInit: byLevel("init"),
    ...(fits[0].action === undefined ? {} : { byActionStream: byLevel("action") }),
  };
  return { summary, perGame: totals.map((x) => x / fits.length) };
}

function report(archive) {
  validate(archive);
  const fits = panels.map((panel) => fitPanel(archive.rows.filter((r) => r.split === panel)));
  const check = archive.rows.filter((r) => r.split === "check" && r.switchTurn === 29);
  const result = {
    archiveCost: cost(archive),
    newSimulationTurns: 0,
    equivalentPerFit: { paired: fits[0].paired[0].budget, ppo: fits[0].ppo[0].budget },
    checkGamesPerFit: check.length,
  };
  for (const [j, panel] of panels.entries()) {
    const paired = evaluate(check, fits[j].paired);
    const ppo = evaluate(check, fits[j].ppo);
    const plays = check.map(({ seed, draw }, i) => ({
      seed,
      draw,
      gain: paired.perGame[i] - ppo.perGame[i],
    }));
    result[panel] = {
      paired: paired.summary,
      ppo: ppo.summary,
      pairedMinusPPO: contrast(plays, (p) => p.gain),
    };
  }
  result.positiveSignal = panels.every((panel) => {
    const { ci95, byDraw } = result[panel].pairedMinusPPO;
    return ci95[0] > 0 && byDraw.every((x) => x > 0);
  });
  return result;
}

if (require.main === module) {
  const archived = fs.readFileSync(__dirname + "/pair-v1.json");
  const hash = (bytes) => createHash("sha256").update(bytes).digest("hex");
  const output = {
    archiveSHA256: hash(archived),
    scriptSHA256: hash(fs.readFileSync(__filename)),
    ...report(JSON.parse(archived)),
  };
  console.log(JSON.stringify(output, (k, v) => (typeof v === "number" ? +v.toFixed(6) : v), 2));
}
module.exports = {
  stream,
  schedule,
  probability,
  collect,
  gradient,
  initActor,
  updateActor,
  train,
  fitPanel,
  evaluate,
  report,
};
