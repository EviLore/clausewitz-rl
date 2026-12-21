"use strict";
const pressure = require("../grand/pressure-run.cjs");
const used = pressure.previousStreams();
for (const k of ["pressure", "reconsider", "recall", "roster"]) {
  for (const j of require("../grand/" + k + "-run.cjs").jobs()) used.add(j.seed).add(j.futureSeed);
}
const { prior, panels } = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
for (const j of prior) used.add(j.seed).add(j.futureSeed);
process.stdout.write(JSON.stringify(pressure.makeJobs("v5-exposure-v1", panels, used)));
