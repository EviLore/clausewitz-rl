// Evaluate final actors on saved, fully enumerated binary choices. The
// actors never see sibling branches, closing reports or opponent labels.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { random } = require("../../docs/grand/atlas.js");
const { FAMILIAR, NOVEL, DATES } = require("./position-game.cjs");
const position = require("./position-report.cjs");
const live = require("./credit-live.cjs");
const { evaluate } = require("./credit.cjs");
const { contrast } = require("./assignment-report.cjs");
const { score } = require("./assignment-screen.cjs");
const { choose } = require("./pair-report.cjs");

const mean = (xs) => xs.reduce((s, x) => s + x, 0) / xs.length;

// matrix[training pair][evaluation opening]. Sample one set of columns
// per draw, shared by all selected training pairs, preserving both axes.
function crossed(matrix) {
  const n = matrix.length,
    m = matrix[0].length;
  assert(n && m && matrix.every((row) => row.length === m && row.every(Number.isFinite)));
  const rng = random(83117);
  const columns = new Uint32Array(m);
  const draws = [];
  for (let d = 0; d < 5000; d++) {
    for (let i = 0; i < m; i++) columns[i] = Math.floor(rng() * m);
    let sum = 0;
    for (let i = 0; i < n; i++) {
      const row = matrix[Math.floor(rng() * n)];
      for (let j = 0; j < m; j++) sum += row[columns[j]];
    }
    draws.push(sum / (n * m));
  }
  draws.sort((a, b) => a - b);
  return [draws[125], draws[4874]];
}

function assess(check, training) {
  function method(key) {
    const fits = training.map((r) => r[key]);
    const {
      summary: { byOrder, byInit, ...stats },
      perGame,
    } = evaluate(check, fits);
    const individual = fits.map((fit) => evaluate(check, [fit]).perGame);
    return { stats, perGame, individual };
  }
  const paired = method("paired"),
    ppo = method("ppo");
  const grouped = Object.values(
    Object.groupBy(
      check.map((r, i) => ({ seed: r.seed, i })),
      (r) => r.seed,
    ),
  );
  const matrix = training.map((r, j) =>
    grouped.map((g) => mean(g.map(({ i }) => paired.individual[j][i] - ppo.individual[j][i]))),
  );
  const fits = training.map(({ replicate }, j) => {
    const a = mean(paired.individual[j]),
      b = mean(ppo.individual[j]);
    return { replicate, paired: a, ppo: b, gain: a - b };
  });
  const conditional = contrast(
    check.map(({ seed, draw }, i) => ({ seed, draw, gain: paired.perGame[i] - ppo.perGame[i] })),
    (r) => r.gain,
  );
  const joint = { ...conditional, ci95: crossed(matrix) };
  assert(Math.abs(joint.gain - mean(matrix.map(mean))) < 1e-10);
  const reference = Object.fromEntries(
    Object.entries(position.MODELS).map(([k, m]) => [
      k,
      mean(
        check.map((r) => {
          const branch = r.branches[1];
          return score(branch.outcomes[choose(m.split.rule, branch.late.contacts)]);
        }),
      ),
    ]),
  );
  return {
    gamesPerFit: check.length,
    paired: paired.stats,
    ppo: ppo.stats,
    reference,
    pairedMinusPPO: joint,
    evaluationOnly95: conditional.ci95,
    passed: position.passed(joint),
    aheadTiedBehind: [1, 0, -1].map((sign) => fits.filter((r) => Math.sign(r.gain) === sign).length),
    fits,
  };
}
function report(training, archive) {
  live.validate(training);
  position.validate(archive);
  const { rows } = training;
  const budget = { paired: rows[0].paired.budget, ppo: rows[0].ppo.budget };
  for (const row of rows)
    for (const arm of ["paired", "ppo"]) assert.deepEqual(row[arm].budget, budget[arm]);
  const result = {
    pairs: rows.length,
    budget,
    trainingSteps: rows.length * (budget.paired.turns + budget.ppo.turns),
    trainingEndings: rows.length * (budget.paired.endings + budget.ppo.endings),
  };
  for (const [name, opponents] of Object.entries({ familiar: FAMILIAR, novel: NOVEL }))
    result[name] = Object.fromEntries(
      DATES.map((t) => [t, assess(position.panel(archive.rows, opponents, t), rows)]),
    );
  return result;
}
if (require.main === module) {
  const data = JSON.parse(
    fs.readFileSync(process.argv[2] || __dirname + "/credit-live-v1.json", "utf8"),
  );
  const evaluation = JSON.parse(
    fs.readFileSync(process.argv[3] || __dirname + "/position-v1.json", "utf8"),
  );
  console.log(
    JSON.stringify(report(data, evaluation), (k, v) => (typeof v === "number" ? +v.toFixed(6) : v), 2),
  );
}
module.exports = { crossed, assess, report };
