// Exact empirical ceiling for a common first assignment followed by one
// decision on the ten public fields. Outcomes can determine the response
// in hindsight, but identical observations require identical assignments.
const assert = require("node:assert/strict");
const { IDS } = require("./assignment-game.cjs");
const { FEATURES } = require("./review-game.cjs");
const { design } = require("./assignment-run.cjs");
const score = (y) => (y.winner === 0 ? 1 : y.winner === 1 ? 0 : 0.5);
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
const best = (xs) => xs.reduce((a, b) => (b.score > a.score ? b : a));
function bounds(rows, ids = IDS) {
  const details = ids.map((first) => {
    function choose(group) {
      return best(
        ids.map((second) => ({
          second,
          score: mean(group.map((r) => score(r.branches[first].outcomes[second]))),
        })),
      );
    }
    function conditional(key) {
      return (
        Object.values(Object.groupBy(rows, key)).reduce(
          (s, group) => s + choose(group).score * group.length,
          0,
        ) / rows.length
      );
    }
    return {
      first,
      fixed: choose(rows),
      byOpponent: conditional((r) => r.opponent),
      byObservation: conditional((r) => JSON.stringify(FEATURES.map((k) => r.branches[first].late[k]))),
    };
  });
  const fixed = best(details.map((x) => ({ first: x.first, ...x.fixed })));
  const top = (key) => best(details.map((x) => ({ first: x.first, score: x[key] })));
  const informed = top("byOpponent"),
    ceiling = top("byObservation");
  return { fixed, informed, ceiling, room: ceiling.score - fixed.score, details };
}
function screen(archive) {
  assert.equal(archive.stage, "screen");
  const { rows } = archive;
  assert.deepEqual(
    rows.map(({ early, branches, ...job }) => job),
    design("screen"),
  );
  for (let i = 0; i < rows.length; i++) {
    assert.deepEqual(rows[i].early, rows[i - (i % 3)].early);
    for (const a of IDS)
      for (const b of IDS) assert([-1, 0, 1].includes(rows[i].branches[a].outcomes[b].winner));
  }
  const full = bounds(rows),
    joint = bounds(rows, [0, 4, 8]);
  return { full, joint, advance: full.room >= 0.1 && full.informed.score > full.fixed.score };
}
if (require.main === module)
  console.log(JSON.stringify(screen(require("./assignment-screen.json")), null, 2));
module.exports = { score, screen, bounds };
