"use strict";
const pressure = require("../grand/pressure-run.cjs");
const { FEATURES } = require("../grand/review-game.cjs");
const used = pressure.previousStreams();
for (const k of ["pressure", "reconsider", "recall", "roster"]) {
  for (const j of require("../grand/" + k + "-run.cjs").jobs()) used.add(j.seed).add(j.futureSeed);
}
const jobs = pressure.makeJobs(
  "v5-adapt-v1",
  { a: { n: 60, draws: 1 }, b: { n: 60, draws: 1 }, transfer: { n: 63, draws: 2 } },
  used,
);
process.stdout.write(JSON.stringify({ fields: FEATURES, jobs }));
