const logistics = process.argv.includes("--logistics");
const prefix = logistics ? "logistics" : "strategic";
// Follow up the exploratory destination sweep on new seeds. This response
// sees only public ownership and the Coalition's own orders and formations.
const { Campaign } = require("../../docs/grand/engine.js");
const { Waterloo } = require("../../docs/grand/atlas.js");
const assert = require("node:assert/strict");
// A diagnostic only. Isolate the global supply cutoff without moving
// the flag, changing couriers, or touching the ordinary campaign rules.
const fallback = process.argv.includes("--fallback");
class WithFallback extends Campaign {
  supplySources(side) {
    const sources = super.supplySources(side);
    if (side === 1 && this.units[this.occ[this.hq[1]]]?.side === 0) {
      const road = this.hq[1] - 2 * this.map.w;
      assert.ok(this.map.tiles[road].road);
      sources.push(road);
    }
    return sources;
  }
}
const Scenario = fallback ? WithFallback : Campaign;
function play(seed, redirect, respond) {
  const g = new Scenario({ seed, edition: logistics ? "logistics" : "strategic" });

  const goal = g.goals[3];
  const changes = [];
  let responses = 0,
    cutTurns = 0,
    backupTurns = 0,
    emptyTurns = 0,
    disrupted = 0,
    atBreak = null;
  while (!g.done) {
    if (Waterloo.comparisonOrders(g, redirect, respond)) responses++;
    const owner = goal.owner,
      turn = g.turn;
    g.step();
    const a = g.armies["Anglo-Allied"];
    if (logistics) {
      backupTurns += Number(g.commands[1].status === "relocated");
      disrupted += Number(g.commands[1].status === "disrupted");
      emptyTurns += Number(g.team(1).some((u) => !u.supplied));
    }
    if (!atBreak) {
      const deployed = g.team(1).filter((u) => g.corps[u.c].army === a.name);
      if (deployed.length && deployed.every((u) => (logistics ? !u.connected : !u.supplied))) cutTurns++;
      if (a.brokenAt) atBreak = { remaining: a.remaining, cutTurns };
    }
    if (goal.owner !== owner) changes.push(turn);
  }
  return {
    ...(logistics ? { backupTurns, emptyTurns, disrupted } : {}),
    ...(fallback ? { fallback: true } : {}),
    seed,
    redirect,
    respond,
    changes,
    responses,
    cutTurns,
    atBreak,
    broken: Object.values(g.armies).map((a) => a.brokenAt),
    score: g.score,
    ...g.result,
  };
}
const rows = [];
for (const start of fallback ? [4001] : [1001, 3001, 4001]) {
  for (let seed = start; seed < start + 24; seed++) {
    const ref = play(seed, false, false);
    assert.deepEqual(ref.changes, []);
    const alt = play(seed, true, false),
      reply = play(seed, true, true);
    if (start < 4001) {
      const prior = require("./" + prefix + "-redirect.json").find(
        (r) => r.seed === seed && r.goal === "Mont-Saint-Jean",
      );
      assert.equal(prior.winner, alt.winner);
      assert.deepEqual(
        prior.strategic,
        alt.sides.map((s) => s.score),
      );
    }
    rows.push(ref, alt, reply);
  }
}
console.log("[\n" + rows.map((r) => JSON.stringify(r)).join(",\n") + "\n]");
