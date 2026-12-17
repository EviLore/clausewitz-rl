// Post hoc diagnostics only. Replay to the two observations, keeping private
// unit positions out of the decision rules and their training archives.
const assert = require("node:assert/strict");
const { Campaign } = require("../../docs/grand/engine.js");
const { fork } = require("./continuations.cjs");
const { advance, STRESS } = require("./pressure-game.cjs");
const { observe } = require("./window-game.cjs");
const { panels, jobs } = require("./roster-run.cjs");
const { mean, validate } = require("./pressure-report.cjs");

function sight(game, expected) {
  const view = game.view(0);
  assert.deepEqual(observe(view), expected);
  const farm = game.goals[1].i;
  const local = game.team(1).filter((u) => game.map.dist(u.i, farm) <= 6);
  const seen = local.filter((u) => view.visible[u.i]).length;
  assert.equal(seen, expected.farm_near);
  return { seen, present: local.length, hidden: local.length - seen };
}

function replay(row, plans, names) {
  const g = new Campaign({ site: "waterloo", seed: row.seed });
  const counts = { orders: 0, empty: 0 };
  advance(g, counts, 0, STRESS.ridge, 29);
  const common = fork(g.save(), row.futureSeed);
  advance(common, counts, 1, STRESS.ridge, 38);
  const start = common.save();
  return names.map((name) => {
    const game = fork(start, row.futureSeed),
      totals = { ...counts };
    const { views, outcomes } = row.branches[name];
    advance(game, totals, 4, plans[name], 47);
    const early = sight(game, views[47]);
    advance(game, totals, 4, plans[name], 56);
    const late = sight(game, views[56]);
    return {
      name,
      early,
      late,
      drop: early.seen - late.seen >= 18,
      farmWin: outcomes.farm56.winner === 0,
      ridgeWin: outcomes.ridge.winner === 0,
    };
  });
}

function summarize(rows) {
  const counts = (time) =>
    Object.fromEntries(
      ["seen", "present", "hidden"].map((key) => [key, mean(rows.map((r) => r[time][key]))]),
    );
  return {
    games: rows.length,
    early: counts("early"),
    late: counts("late"),
    farmWins: rows.filter((r) => r.farmWin).length,
    ridgeWins: rows.filter((r) => r.ridgeWin).length,
  };
}
function report(archive) {
  validate(archive, panels, jobs());
  const names = ["ridge", "three", "threeTemporary", "four", "fourTemporary"];
  const rows = archive.rows.flatMap((r) => replay(r, panels.roster.plans, names));
  const attacks = rows.filter((r) => r.name !== "ridge");
  const fired = attacks.filter((r) => r.drop);
  const byCondition = Object.groupBy(attacks, (r) => r.name + (r.drop ? "Drop" : "NoDrop"));
  return {
    ridge: summarize(rows.filter((r) => r.name === "ridge")),
    fired: summarize(fired),
    ...Object.fromEntries(Object.entries(byCondition).map(([name, g]) => [name, summarize(g)])),
  };
}
if (require.main === module) console.log(JSON.stringify(report(require("./roster-v1.json")), null, 2));
module.exports = { sight, replay, report };
