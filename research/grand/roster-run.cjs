const fs = require("node:fs");
const { createHash } = require("node:crypto");
const pressure = require("./pressure-run.cjs");
const reconsider = require("./reconsider-run.cjs");
const recall = require("./recall-run.cjs");

const familiar = recall.groups["41-52"];
const plans = Object.fromEntries(familiar.map((k) => [k, recall.panels.recall.plans[k]]));
const groups = { two: [6, 7], three: [3, 5, 7], four: [3, 4, 5, 6] };
for (const [name, corps] of Object.entries(groups)) {
  plans[name] = { from: 41, until: null, corps };
  plans[name + "Temporary"] = { from: 41, until: 52, corps };
}
const novel = Object.keys(plans).filter((k) => !familiar.includes(k));
const panels = { roster: { n: 64, draws: 2, plans, includeFarm38: false } };
function jobs() {
  const used = pressure.previousStreams();
  for (const j of [...pressure.jobs(), ...reconsider.jobs(), ...recall.jobs()])
    used.add(j.seed).add(j.futureSeed);
  return pressure.makeJobs("roster-v1", panels, used);
}
function sources() {
  const files = recall.sources();
  files["./roster-run.cjs"] = createHash("sha256").update(fs.readFileSync(__filename)).digest("hex");
  return files;
}
if (require.main === module)
  pressure.run(jobs(), panels, sources).catch((e) => {
    console.error(e);
    process.exitCode = 1;
  });
module.exports = { familiar, novel, groups, panels, jobs, sources };
