const test = require("node:test");
const assert = require("node:assert/strict");
const { score, loadGames, summarize } = require("./scoring-study.cjs");
const example = {
  winner: 0,
  raw: [5, 4],
  sides: [
    { control: 1, field: 30000, standing: true },
    { control: 0, field: 10000, standing: true },
  ],
};
test("four of six is per location, includes the final turn, and allows an interruption", () => {
  const result = (masks) =>
    score(
      example,
      masks.map((m) => [m, 0]),
    ).four;
  assert.equal(result([1, 1, 0, 1, 0, 1]), 0);
  assert.equal(result([1, 1, 1, 1, 1, 0]), -1);
  assert.equal(result([1, 1, 1, 2, 2, 2]), -1);
  assert.equal(result([0, 0, 0, 1, 1, 1]), -1);
});
test("collapse overrides points for every candidate", () => {
  const r = structuredClone(example);
  r.sides[0].standing = false;
  r.winner = 1;
  assert.ok(Object.values(score(r, Array(6).fill([31, 0]))).every((x) => x === 1));
  r.sides[1].standing = false;
  r.winner = -1;
  assert.ok(Object.values(score(r, Array(6).fill([31, 0]))).every((x) => x === -1));
});
test("the balanced panel covers every seed exactly once per matchup", () => {
  const rows = [];
  for (const opponent of ["staff", "protect", "recover", "historical"]) {
    const games = loadGames(opponent);
    for (const policy of ["protect", "recover"]) {
      const group = games.filter((g) => g.policy === policy);
      assert.deepEqual(
        group.map((r) => r.seed),
        Array.from({ length: 48 }, (_, i) => 9001 + i),
      );
      rows.push(...group);
    }
  }
  const stats = summarize(rows);
  assert.deepEqual(stats, require("./scoring-results.json").balanced);
  assert.equal(stats.rules.four.noGround, 0);
  assert.equal(stats.rules.current.noGround, 31);
});

test("campaign points and replay records match the archived closing masks and independent verdicts", () => {
  const { qualify, victory } = require("../../docs/grand/cohesion.js");
  const { Campaign } = require("../../docs/grand/engine.js");
  const { goals, map } = new Campaign();
  for (const opponent of ["staff", "protect", "recover", "historical"]) {
    const games = loadGames(opponent);
    const runs = require("./universal-" + opponent + ".json");
    assert.equal(runs.length, games.length);
    for (const [i, game] of games.entries()) {
      const run = runs[i];
      assert.deepEqual([run.seed, run.policy, run.opponent], [game.seed, game.policy, opponent]);
      assert.equal(run.old, game.winner);
      assert.equal(run.winner, game.winners.four);
      assert.equal(
        run.collapse,
        game.sides.some((s) => !s.standing),
      );
      const rows = game.history.slice(map.spec.limit - victory.window).map((masks) => ({
        secured: goals.map((_, j) => masks.findIndex((mask) => mask & (1 << j))),
      }));
      assert.deepEqual(
        run.score,
        [0, 1].map((side) => qualify(goals, rows, side).score),
      );
    }
  }
});
