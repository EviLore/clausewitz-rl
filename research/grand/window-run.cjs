// Reproducible development panels. Worker count cannot change archive order.
const { Worker, isMainThread, workerData, parentPort } = require("node:worker_threads");
const { parseArgs, isDeepStrictEqual } = require("node:util");
const { createHash } = require("node:crypto");
const fs = require("node:fs");
const { continuationSeed } = require("./continuations.cjs");
const { sources } = require("./review-run.cjs");
const { simulate, PLANS } = require("./window-game.cjs");

const SCREEN = {
  split: "screen",
  n: 6,
  draws: 1,
  incumbents: PLANS,
  turns: [38, 47, 56, 65, 74],
  variants: [
    ["staff", 1],
    ...[13, 38, 47, 56].flatMap((t) => [
      ["rear", t],
      ["east", t],
    ]),
  ],
};

function jobs(panels) {
  const jobs = [],
    used = new Set();
  function unique(seed) {
    if (used.has(seed)) throw Error("Repeated stream across openings");
    used.add(seed);
    return seed;
  }
  for (const { split, n, draws, incumbents, turns, variants } of panels) {
    for (let i = 0; i < n; i++) {
      const seed = unique(continuationSeed(i, 0, "window-v1/" + split + "/opening"));
      for (let d = 0; d < draws; d++) {
        const futureSeed = unique(continuationSeed(seed, d, "window-v1/" + split + "/future"));
        for (const incumbent of incumbents)
          for (const [opponent, switchTurn] of variants)
            jobs.push({ split, seed, draw: d, futureSeed, incumbent, opponent, switchTurn, turns });
      }
    }
  }
  return jobs;
}

function fingerprints() {
  const { ["./review-run.cjs"]: omit, ...files } = sources();
  for (const file of ["./window-game.cjs", "./window-run.cjs"])
    files[file] = createHash("sha256")
      .update(fs.readFileSync(require.resolve(file)))
      .digest("hex");
  return files;
}
async function collect(list, n, progress = () => {}) {
  if (!Number.isInteger(n) || n < 1 || n > 16) throw Error("Need 1 to 16 workers");
  const workers = [],
    rows = new Array(list.length);
  let done = 0;
  try {
    const batches = Array.from({ length: Math.min(n, list.length) }, () => []);
    list.forEach((job, i) => batches[i % batches.length].push({ job, i }));
    await Promise.all(
      batches.map(
        (batch) =>
          new Promise((resolve, reject) => {
            const w = new Worker(__filename, { workerData: batch });
            workers.push(w);
            w.on("message", ({ i, row }) => {
              rows[i] = row;
              progress(++done, list.length);
            });
            w.on("error", reject);
            w.on("exit", (code) =>
              code ? reject(Error("Simulation worker exited " + code)) : resolve(),
            );
          }),
      ),
    );
    if (done !== list.length) throw Error("Incomplete archive");
    return rows;
  } finally {
    await Promise.all(workers.map((w) => w.terminate()));
  }
}
async function main() {
  const {
    values: { workers, out, screen, config },
  } = parseArgs({
    options: {
      workers: { type: "string", default: "6" },
      out: { type: "string" },
      screen: { type: "boolean" },
      config: { type: "string" },
    },
  });
  if (Boolean(screen) === Boolean(config) || !out || fs.existsSync(out))
    throw Error("Use --screen or --config FILE and a fresh --out FILE");
  const panels = screen ? [SCREEN] : JSON.parse(fs.readFileSync(config, "utf8"));
  const sources = fingerprints();
  const rows = await collect(jobs(panels), Number(workers), (n, m) => {
    if (n % 36 === 0 || n === m) console.error("Positions", n, "/", m);
  });
  if (!isDeepStrictEqual(sources, fingerprints())) throw Error("Simulation sources changed");
  const header = JSON.stringify({ panels, sources }).slice(0, -1);
  fs.writeFileSync(
    out,
    header + ',"rows":[\n' + rows.map((r) => JSON.stringify(r)).join(",\n") + "\n]}\n",
    { flag: "wx" },
  );
}
if (require.main === module) {
  if (isMainThread)
    main().catch((e) => {
      console.error(e);
      process.exitCode = 1;
    });
  else for (const { i, job } of workerData) parentPort.postMessage({ i, row: simulate(job) });
}
module.exports = { SCREEN, jobs, collect, fingerprints };
