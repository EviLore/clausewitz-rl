// Two preselected starts and two outcomes per start. Reuse the worker pool
// with four constant schedules, independent of the reports or fit results.
const fs = require("node:fs");
const { createHash } = require("node:crypto");
const { isDeepStrictEqual, parseArgs } = require("node:util");
const { collect, design, fingerprints } = require("./assignment-run.cjs");
const { continuationSeed } = require("./continuations.cjs");
const DATES = [29, 33, 37, 38];
const MENUS = { joint: 0, split: 1 };
const JOBS = { fit: [16, 1], replicate: [16, 1], check: [32, 2] };
const policies = {
  fixed: Object.fromEntries(
    Object.entries(MENUS).flatMap(([name, first]) =>
      [0, 4].map((second) => [name + second, { first, second }]),
    ),
  ),
};
function jobs() {
  const used = new Set(
    ["screen", "train", "test"].flatMap((s) => design(s).flatMap((j) => [j.seed, j.futureSeed])),
  );
  function fresh(s) {
    if (used.has(s)) throw Error("Seed collision");
    used.add(s);
    return s;
  }
  const list = [];
  for (const [split, [n, draws]] of Object.entries(JOBS)) {
    for (let i = 0; i < n; i++) {
      const seed = fresh(continuationSeed(i, 0, "pair-v1/" + split + "/opening"));
      for (let draw = 0; draw < draws; draw++) {
        const futureSeed = fresh(continuationSeed(seed, draw, "pair-v1/" + split + "/future"));
        const base = { split, seed, draw, futureSeed };
        list.push({ ...base, opponent: "staff", switchTurn: 29 });
        for (const switchTurn of split === "check" ? DATES : [29])
          for (const opponent of ["rear", "east"]) list.push({ ...base, opponent, switchTurn });
      }
    }
  }
  return list;
}
function sources() {
  return {
    ...fingerprints("test"),
    "./pair-run.cjs": createHash("sha256").update(fs.readFileSync(__filename)).digest("hex"),
  };
}
async function main() {
  const {
    values: { out, workers },
  } = parseArgs({ options: { out: { type: "string" }, workers: { type: "string", default: "4" } } });
  if (!out || fs.existsSync(out)) throw Error("Use a fresh --out FILE");
  const before = sources();
  const rows = await collect(jobs(), Number(workers), policies, (n, m) => {
    if (n % 96 === 0 || n === m) console.error("Positions", n, "/", m);
  });
  if (!isDeepStrictEqual(before, sources())) throw Error("Simulation sources changed");
  fs.writeFileSync(
    out,
    '{"sources":' +
      JSON.stringify(before) +
      ',"rows":[\n' +
      rows.map((r) => JSON.stringify(r)).join(",\n") +
      "\n]}\n",
    { flag: "wx" },
  );
}
if (require.main === module)
  main().catch((e) => {
    console.error(e);
    process.exitCode = 1;
  });
module.exports = { jobs, sources, DATES, MENUS };
