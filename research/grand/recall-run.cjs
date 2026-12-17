const fs = require("node:fs");
const { createHash } = require("node:crypto");
const { ALL, STRESS } = require("./pressure-game.cjs");
const pressure = require("./pressure-run.cjs");
const earlier = require("./reconsider-run.cjs");
const groups = {},
  plans = { ridge: STRESS.ridge };
for (const from of [41, 43]) {
  const full = "full" + from,
    small = "small" + from;
  plans[full] = { from, until: null, corps: ALL };
  plans[small] = { from, until: null, corps: [3, 4] };
  for (const until of [48, 52]) {
    const key = from + "-" + until,
      temporary = "temporary" + key;
    plans[temporary] = { from, until, corps: ALL };
    groups[key] = ["ridge", full, temporary, small];
  }
}
const panels = { recall: { n: 128, draws: 2, plans, includeFarm38: false } };
function jobs() {
  const used = pressure.previousStreams();
  for (const j of [...pressure.jobs(), ...earlier.jobs()]) used.add(j.seed).add(j.futureSeed);
  return pressure.makeJobs("recall-v1", panels, used);
}
function sources() {
  const files = earlier.sources();
  files["./recall-run.cjs"] = createHash("sha256").update(fs.readFileSync(__filename)).digest("hex");
  return files;
}
if (require.main === module)
  pressure.run(jobs(), panels, sources).catch((e) => {
    console.error(e);
    process.exitCode = 1;
  });
module.exports = { groups, panels, jobs, sources };
