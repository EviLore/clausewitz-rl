// Post-review sensitivity checks. Only recall games enter model selection.
// The roster panel is already inspected, so these are descriptive comparisons.
const { folds } = require("./review-policy.cjs");
const { trainingHalves, fitPath, fit, predict } = require("./roster-report.cjs");
const { score } = require("./assignment-screen.cjs");
const { contrast } = require("./assignment-report.cjs");
const { keyed, flatten, mean, validate } = require("./pressure-report.cjs");
const { panels, jobs, novel, familiar } = require("./roster-run.cjs");

const penalties = [1, 0.1, 0.01, 0.001, 0.0001];

// Integer weights give each role four votes per draw. No new games
// enter either fit and the regularizer still applies to the mean loss.
function equalRoles(rows) {
  const weight = { ridge: 4, full: 2, small: 2, temporary: 1 };
  return rows.flatMap((row) => {
    const role = row.opponent.replace(/[0-9-]+$/, "");
    if (!Object.hasOwn(weight, role)) throw Error("Unknown recall opponent");
    return Array(weight[role]).fill(row);
  });
}

function payoff(row, model) {
  const choice = predict(model, row.views) > 0 ? "farm56" : "ridge";
  return score(row.outcomes[choice]);
}

function tune(rows, memory) {
  const totals = penalties.map(() => 0);
  for (const { train, held } of folds(rows)) {
    const candidates = fitPath(train, memory, "quadratic", penalties);
    for (const [i, model] of candidates.entries())
      for (const row of held) totals[i] += payoff(row, model);
  }
  // Prefer stronger regularization when held-out match scores tie.
  const lambda = penalties[totals.indexOf(Math.max(...totals))];
  const [model] = fitPath(rows, memory, "quadratic", [lambda]);
  return { lambda, cv: totals.map((s) => s / rows.length), model };
}

function controls(training, archive) {
  const halves = trainingHalves(training);
  const models = keyed(Object.keys(halves), (k) => {
    const rows = halves[k];
    return {
      linearMemory: fit(rows, true),
      balancedMemory: fit(equalRoles(rows), true),
      local: fitPath(rows, false, "local", [0.01])[0],
      current: tune(rows, false),
      memory: tune(rows, true),
    };
  });
  validate(archive, panels, jobs());
  const mixtures = { novel, familiar, withRidge: [...novel, "ridge"] };
  const results = keyed(Object.keys(models), (k) => {
    const { linearMemory, balancedMemory, local, current, memory } = models[k];
    const players = {
      linearMemory,
      balancedMemory,
      local,
      current: current.model,
      memory: memory.model,
    };
    const games = flatten(archive.rows).map((row) => ({
      seed: row.seed,
      draw: row.draw,
      opponent: row.opponent,
      ...keyed(Object.keys(players), (name) => payoff(row, players[name])),
    }));
    return {
      current: { lambda: current.lambda, cv: current.cv },
      memory: { lambda: memory.lambda, cv: memory.cv },
      persistentThree: keyed(["linearMemory", "balancedMemory"], (p) =>
        mean(games.filter((r) => r.opponent === "three").map((r) => r[p])),
      ),
      ...keyed(Object.keys(mixtures), (name) => {
        const rows = games.filter((r) => mixtures[name].includes(r.opponent));
        return {
          games: rows.length,
          ...keyed(Object.keys(players), (p) => mean(rows.map((r) => r[p]))),
          localVsLinearMemory: contrast(rows, (r) => r.local - r.linearMemory),
          memoryVsCurrent: contrast(rows, (r) => r.memory - r.current),
        };
      }),
    };
  });
  return { penalties, ...results };
}
if (require.main === module)
  console.log(
    JSON.stringify(controls(require("./recall-v1.json"), require("./roster-v1.json")), null, 2),
  );
module.exports = { equalRoles, tune, controls };
