const logistics = process.argv.includes("--logistics");
const prefix = logistics ? "logistics" : "strategic";
// Matched French alternatives. Change only the destination of Reille's
// existing orders, preserving detachments, dispatch limits and the opponent.
const { Campaign } = require("../../docs/grand/engine.js");
const assert = require("node:assert/strict");
const rows = [];
for (const source of [prefix, prefix + "-fresh"]) {
  const refs = require("./" + source + ".json").rows.filter(
    (r) => r.condition === "reference" && r.seed !== 1815 && r.seed !== 1,
  );
  assert.equal(refs.length, 24);
  for (const ref of refs) {
    const seed = ref.seed;
    for (const goal of [0, 1, 2, 3, 4]) {
      const g = new Campaign({ seed, edition: logistics ? "logistics" : "strategic" });
      let orders = 0;
      while (!g.done) {
        g.historicalOrders(0);
        g.historicalOrders(1);
        for (const o of [...g.plans[0]]) {
          if (g.corps[o.c].role !== "Reille") continue;
          orders++;
          g.plan(0, { ...o, target: g.goals[goal].i });
        }
        g.step();
      }
      assert.ok(orders > 0);
      const strategic = g.result.sides.map((s) => s.score);
      if (goal === 0) {
        assert.deepEqual(strategic, ref.strategic);
        assert.equal(g.armies.France.brokenAt, ref.broken[0]);
        assert.equal(g.winner, ref.winner);
      }
      rows.push({
        seed,
        goal: g.goals[goal].name,
        orders,
        score: g.score,
        strategic,
        broken: g.armies.France.brokenAt,
        winner: g.winner,
        flip: g.winner !== ref.winner,
      });
    }
  }
}
console.log("[\n" + rows.map((r) => JSON.stringify(r)).join(",\n") + "\n]");
