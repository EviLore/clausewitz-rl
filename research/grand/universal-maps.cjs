// Same seed list, ordinary staff on both sides, default 64 x 64 field.
const { Campaign } = require("../../docs/grand/engine.js");
const rows = [];
for (const site of ["waterloo", "austerlitz", "leipzig"]) {
  for (let seed = 10001; seed <= 10024; seed++) {
    const g = new Campaign({ edition: "sustained", site, seed });
    while (!g.done) {
      g.delegate(0);
      g.delegate(1);
      g.step();
    }
    rows.push({
      site,
      seed,
      turn: g.turn,
      winner: g.winner,
      score: g.result.sides.map((s) => s.score),
      collapse: g.result.sides.some((s) => !s.standing),
    });
  }
}
console.log("[\n" + rows.map((r) => JSON.stringify(r)).join(",\n") + "\n]");
