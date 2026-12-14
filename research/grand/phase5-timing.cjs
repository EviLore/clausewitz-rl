// Match the opportunity to clear local orders separately from planned Press time.
const { pool } = require("./phase5.cjs");
const { save, sequence } = require("./phase5-search.cjs");
const { alternatives } = require("./phase5-testset.cjs");
const best = require("../../docs/grand/cycle-finalist.js");
function timing() {
  const { block, continuous } = alternatives(best);
  return {
    selected: best,
    block,
    blockRefresh: [...block, 0, false, { refresh: best }],
    continuousRefresh: [...continuous, 0, false, { refresh: best }],
    shortFirst: [...best, 0, false, { durations: [4, 6, 4, 6, 4, 6, 4, 6, 5] }],
    longFirst: [...best, 0, false, { durations: [6, 4, 6, 4, 6, 4, 6, 4, 5] }],
  };
}
async function main() {
  const p = pool(5, __dirname + "/results/phase5");
  try {
    save("timing", await p.evaluate(Object.values(timing()), sequence(45001, 48)));
  } finally {
    await p.close();
  }
}
if (require.main === module)
  main().catch((e) => {
    console.error(e);
    process.exitCode = 1;
  });
module.exports = { timing };
