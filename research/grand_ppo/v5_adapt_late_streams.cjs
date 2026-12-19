"use strict";
const pressure = require("../grand/pressure-run.cjs");
const used = pressure.previousStreams();
for (const k of ["pressure", "reconsider", "recall", "roster"]) {
  for (const j of require("../grand/" + k + "-run.cjs").jobs()) used.add(j.seed).add(j.futureSeed);
}
const prior = require("node:fs").readFileSync(0, "utf8");
for (const j of JSON.parse(prior)) used.add(j.seed).add(j.futureSeed);
const jobs = pressure.makeJobs("v5-late-v1", { transfer: { n: 63, draws: 2 } }, used);
process.stdout.write(JSON.stringify(jobs));
