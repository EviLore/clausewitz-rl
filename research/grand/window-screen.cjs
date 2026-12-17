// Development search only. Treat the visible opponent as known, and the
// two others as indistinguishable until after their switch. This optimistic
// model of identification is replaced by public-view trees on fresh games.
const assert = require("node:assert/strict");
const { SCREEN, jobs } = require("./window-run.cjs");
const { outcome, PLANS } = require("./window-game.cjs");

const mean = (xs) => xs.reduce((s, x) => s + x, 0) / xs.length;
const score = (y) => (y.winner === 0 ? 1 : y.winner === 1 ? 0 : 0.5);
const best = (xs) => Math.max(...xs);
function screen({ panels, rows }) {
  assert.deepEqual(panels, [SCREEN]);
  assert.deepEqual(
    rows.map(({ views, stay, alternatives, ...job }) => job),
    jobs(panels),
  );
  const { turns, variants } = SCREEN;
  const grid = {},
    options = [];
  for (const incumbent of PLANS) {
    const matrix = (grid[incumbent] = {});
    for (const [opponent, switchTurn] of variants) {
      const group = rows.filter(
        (r) => r.incumbent === incumbent && r.opponent === opponent && r.switchTurn === switchTurn,
      );
      matrix[opponent + switchTurn] = turns.map((_, i) =>
        PLANS.map((p) => mean(group.map((r) => score(outcome(r, i, p))))),
      );
    }
    for (const visible of ["rear13", "east13"])
      for (const change of [38, 47, 56]) {
        for (const hidden of [
          ["staff1", "rear" + change],
          ["staff1", "east" + change],
          ["rear" + change, "east" + change],
        ]) {
          const early = matrix[visible].map(best);
          // Best shared destination before a switch. Afterwards allow one
          // destination per hidden variant, never a different one per outcome.
          const blind = turns.map((_, i) =>
            best(PLANS.map((_, j) => mean(hidden.map((h) => matrix[h][i][j])))),
          );
          const informed = turns.map((t, i) =>
            t <= change ? blind[i] : mean(hidden.map((h) => best(matrix[h][i]))),
          );
          const fixed = turns.map((_, i) => (early[i] + 2 * informed[i]) / 3);
          for (const [i, late] of turns.entries()) {
            if (late <= change) continue;
            const conditional = (early[0] + 2 * informed[i]) / 3;
            const gain = conditional - best(fixed),
              info = informed[i] - blind[i];
            // Favor a gain over every clock and a need for the late report.
            const criterion = Math.min(gain, info);
            options.push({
              incumbent,
              visible,
              hidden,
              change,
              late,
              criterion,
              gain,
              info,
              conditional,
              fixed,
              early,
              informed,
              blind,
            });
          }
        }
      }
  }
  options.sort((a, b) => b.criterion - a.criterion || b.gain - a.gain || b.conditional - a.conditional);
  return { grid, options };
}
if (require.main === module)
  console.log(JSON.stringify(screen(require("./window-screen.json")), null, 2));
module.exports = { screen };
