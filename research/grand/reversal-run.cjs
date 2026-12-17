// Both opponents are identical until the reversal. A position is the
// complete matrix of outcomes for one opening and continuation stream.
const fs = require("node:fs");
const { Worker, isMainThread, parentPort, workerData } = require("node:worker_threads");
const { createHash } = require("node:crypto");
const { parseArgs } = require("node:util");
const assert = require("node:assert/strict");
const { Campaign } = require("../../docs/grand/engine.js");
const { continuationSeed, fork } = require("./continuations.cjs");
const { reviewFeatures } = require("./review-game.cjs");
const { orders } = require("./assignment-game.cjs");
const { seat, coalition } = require("./position-game.cjs");
const previous = require("./position-run.cjs");

const DATES = Object.freeze([39, 43, 47]);
const SPATIAL_DATES = Object.freeze([39, 41, 43, 47]);
const PANELS = { fit: [16, 1], replicate: [16, 1], check: [64, 2], spatial: [96, 2] };
function jobs(spatial = false) {
  const used = new Set(
    [
      ...previous.jobs(),
      ...require("./pair-run.cjs").jobs(),
      ...require("./credit-live.cjs")
        .jobs()
        .flatMap((p) => p.batches.flat()),
    ].flatMap((j) => [j.seed, j.futureSeed]),
  );
  function fresh(seed) {
    assert(!used.has(seed), "Repeated seed");
    used.add(seed);
    return seed;
  }
  const list = [];
  for (const [split, [n, draws]] of Object.entries(PANELS)) {
    for (let i = 0; i < n; i++) {
      const seed = fresh(continuationSeed(i, 0, "reversal-v1/" + split + "/opening"));
      for (let draw = 0; draw < draws; draw++) {
        const futureSeed = fresh(continuationSeed(seed, draw, "reversal-v1/" + split + "/future"));
        if ((split === "spatial") === spatial) list.push({ split, seed, draw, futureSeed });
      }
    }
  }
  return list;
}
function advance(g, counts, id, reverse, until = Infinity) {
  while (!g.done && g.turn < until) {
    const french = orders(seat(g, 0), id);
    counts.orders += french.length;
    counts.empty += Number(!french.length);
    for (const o of french) g.plan(0, o);
    if (g.turn < 33) g.delegate(1);
    else {
      const opponent = g.turn >= reverse ? "press" : "rear";
      const { manual, assigned } = coalition(seat(g, 1), opponent, 33);
      for (const o of manual) g.plan(1, o);
      for (const o of g.advise(1)) if (!assigned.includes(o.c)) g.plan(1, o);
    }
    g.step();
  }
}
function finish(saved, seed, counts, id, reverse) {
  const g = fork(saved, seed);
  advance(g, counts, id, reverse);
  const [a, b] = g.result.sides;
  return { winner: g.winner, margin: a.score - b.score, lostOrg: !a.standing, turns: g.turn, ...counts };
}
function reportView(g) {
  const view = g.view(0);
  return {
    ...reviewFeatures(view),
    hash: createHash("sha256").update(JSON.stringify(view)).digest("hex"),
  };
}
function simulate(job) {
  const { seed, futureSeed, split } = job;
  const g = new Campaign({ site: "waterloo", seed }),
    counts = { orders: 0, empty: 0 };
  advance(g, counts, 0, Infinity, 29);
  const shared = fork(g.save(), futureSeed);
  advance(shared, counts, 1, Infinity, 38);
  const early = reportView(shared),
    saved = shared.save();
  const branches = {};
  for (const key of [
    "rear",
    ...(split === "spatial" ? SPATIAL_DATES : split === "check" ? DATES : [39]),
  ]) {
    const reverse = key === "rear" ? Infinity : key;
    const game = fork(saved, futureSeed),
      mid = { ...counts };
    advance(game, mid, 4, reverse, 47);
    const late = reportView(game),
      review = game.save();
    const outcomes = {};
    for (const id of [0, 4]) outcomes[id] = finish(review, futureSeed, { ...mid }, id, reverse);
    // The early farm branch is used only for the evaluation ceiling.
    const branch = { late, outcomes };
    if (split === "check" || split === "spatial")
      branch.farm = finish(saved, futureSeed, { ...counts }, 0, reverse);
    branches[key] = branch;
  }
  return { ...job, early, branches };
}
function sources() {
  const files = previous.sources();
  for (const name of ["./credit-live.cjs", "./reversal-run.cjs"])
    files[name] = createHash("sha256")
      .update(fs.readFileSync(require.resolve(name)))
      .digest("hex");
  return files;
}
async function main() {
  const {
    values: { out, workers, spatial },
  } = parseArgs({
    options: {
      spatial: { type: "boolean" },
      out: { type: "string" },
      workers: { type: "string", default: "6" },
    },
  });
  if (!out || fs.existsSync(out)) throw Error("Use a fresh --out FILE");
  const n = Number(workers);
  if (!Number.isInteger(n) || n < 1 || n > 16) throw Error("Use 1 to 16 workers");
  const before = sources(),
    list = jobs(spatial),
    pool = [],
    rows = [];
  let done = 0;
  try {
    await Promise.all(
      Array.from(
        { length: n },
        (_, id) =>
          new Promise((resolve, reject) => {
            const batch = list.map((job, i) => ({ job, i })).filter((r) => r.i % n === id);
            const w = new Worker(__filename, { workerData: batch });
            pool.push(w);
            w.on("message", ({ i, row }) => {
              rows[i] = row;
              if (++done % 16 === 0) console.error("Blocks", done, "/", list.length);
            });
            w.on("error", reject);
            w.on("exit", (code) =>
              code ? reject(Error("Worker exited with code " + code)) : resolve(),
            );
          }),
      ),
    );
  } finally {
    await Promise.all(pool.map((w) => w.terminate()));
  }
  assert.equal(done, list.length);
  assert.deepEqual(sources(), before);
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
module.exports = { DATES, SPATIAL_DATES, jobs, sources, simulate };
if (require.main === module) {
  if (isMainThread)
    main().catch((e) => {
      console.error(e);
      process.exitCode = 1;
    });
  else for (const { i, job } of workerData) parentPort.postMessage({ i, row: simulate(job) });
}
