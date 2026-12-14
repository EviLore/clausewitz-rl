// Follow-up. Choose a temporary Hold rule using only own cohesion and a public flag.
const { pool } = require("./phase5.cjs");
const { save, sequence, rank } = require("./phase5-search.cjs");
const best = require("../../docs/grand/cycle-finalist.js");
function candidates() {
  return [40, 42, 44, 46, 48, 50].flatMap((limit) =>
    [false, true].map((conditional) => [...best, limit, conditional]),
  );
}
async function main() {
  const p = pool(5, __dirname + "/results/phase5");
  try {
    const validation = await p.evaluate(candidates(), sequence(43001, 24));
    save("feedback-selection", validation);
    const choice = rank(validation)[0].plan;
    console.log("feedback", rank(validation).slice(0, 3));
    const test = await p.evaluate([best, choice, "staff"], sequence(44001, 64));
    save("feedback-test", test);
    console.log(rank(test));
  } finally {
    await p.close();
  }
}
if (require.main === module)
  main().catch((e) => {
    console.error(e);
    process.exitCode = 1;
  });
module.exports = { candidates };
