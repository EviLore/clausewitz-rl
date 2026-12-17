// Independent live fits. The two arms replay their shared prefixes separately.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { createHash } = require("node:crypto");
const { parseArgs } = require("node:util");
const { Worker, isMainThread, workerData, parentPort } = require("node:worker_threads");
const game = require("./assignment-game.cjs");
const { score } = require("./assignment-screen.cjs");
const { FEATURES } = require("./review-game.cjs");
const { continuationSeed } = require("./continuations.cjs");
const { initActor, updateActor, stream, probability, collect } = require("./credit.cjs");
const position = require("./position-run.cjs");
const pair = require("./pair-run.cjs");

const panel = "credit-live-v1";
function jobs() {
  const used = new Set([...position.jobs(), ...pair.jobs()].flatMap((j) => [j.seed, j.futureSeed]));
  function fresh(seed) {
    assert(!used.has(seed), "Seed collision");
    used.add(seed);
    return seed;
  }
  return Array.from({ length: 16 }, (_, replicate) => {
    const batches = Array.from({ length: 3 }, (_, update) =>
      Array.from({ length: 5 }, (_, i) => {
        const index = 15 * replicate + 5 * update + i;
        const seed = fresh(continuationSeed(index, 0, panel + "/opening"));
        const futureSeed = fresh(continuationSeed(seed, 0, panel + "/future"));
        return ["staff", "rear", "east"].map((opponent) => ({
          seed,
          futureSeed,
          draw: 0,
          opponent,
          switchTurn: 29,
        }));
      }).flat(),
    );
    return { replicate, batches };
  });
}

function sources() {
  const files = position.sources();
  for (const name of ["./credit.cjs", "./credit-live.cjs"])
    files[name] = createHash("sha256")
      .update(fs.readFileSync(require.resolve(name)))
      .digest("hex");
  return files;
}

function pairedGame(job) {
  const { early, branches } = game.simulate(job, [1], () => [0, 4]);
  return { job, first: 1, early, ...branches[1] };
}

function sampledGame(job, { weights, center, scale }, sample) {
  let uniform;
  const result = game.live(job, 1, (_, { contacts }) => {
    uniform = sample();
    return uniform < probability(weights, (contacts - center) / scale) ? 4 : 0;
  });
  return { job, uniform, ...result };
}

// Check both methods against each other using the actual sampled endpoint.
// The paired prefix is physically played once per position, PPO's once per game.
function audit(batch, paired, ppo) {
  assert.equal(paired.length, 9);
  assert.equal(ppo.length, 15);
  function turns(y) {
    assert(
      [-1, 0, 1].includes(y.winner) && Number.isInteger(y.margin) && typeof y.lostOrg === "boolean",
    );
    assert.equal(y.turns, 108);
    assert(Number.isInteger(y.empty) && y.empty >= 0 && y.empty <= y.turns);
    const active = y.turns - y.empty;
    assert(Number.isInteger(y.orders) && y.orders >= active && y.orders <= 4 * active);
    return y.turns;
  }
  const total = { paired: 0, ppo: 0 };
  for (const [i, play] of ppo.entries()) {
    assert.deepEqual(play.job, batch[i]);
    assert.equal(play.first, 1);
    assert([0, 4].includes(play.second) && !("outcomes" in play));
    assert.deepEqual(play.early, ppo[i - (i % 3)].early);
    for (const view of [play.early, play.late]) {
      assert(FEATURES.every((k) => Number.isFinite(view[k])));
      assert(Number.isInteger(view.contacts) && view.contacts >= 0);
    }
    total.ppo += turns(play.outcome);
    if (i < paired.length) {
      const other = paired[i];
      assert.deepEqual(other.job, batch[i]);
      assert.equal(other.first, 1);
      assert.deepEqual(other.early, play.early);
      assert.deepEqual(other.late, play.late);
      assert.deepEqual(Object.keys(other.outcomes), ["0", "4"]);
      assert.deepEqual(other.outcomes[play.second], play.outcome);
      total.paired += turns(other.outcomes[0]) + turns(other.outcomes[4]) - (game.CORRECT - 1);
    }
  }
  return total;
}

function update(actor, games, sampled) {
  let draws = 0,
    reads = 0;
  const batch = games.map((g, i) => ({
    contacts: g.late.contacts,
    reward(id) {
      if (!sampled) return score(g.outcomes[id]);
      assert.equal(draws, i + 1);
      assert.equal(reads++, i);
      assert.equal(id, g.second, "PPO used an unplayed action");
      return score(g.outcome);
    },
  }));
  const { weights, center, scale } = actor;
  const sample = sampled ? () => games[draws++].uniform : undefined;
  const data = collect(batch, weights, center, scale, sample);
  if (sampled) assert.equal(reads, games.length);
  updateActor(actor, data);
}

function run({ replicate, batches: plan }, saved) {
  const sample = stream(panel, "action", replicate);
  const actors = {},
    batches = [],
    physical = { paired: 0, ppo: 0 };
  const timing = {
    replicate,
    paired: { simulationMs: 0, optimizerMs: 0 },
    ppo: { simulationMs: 0, optimizerMs: 0 },
  };
  function timed(arm, key, fn) {
    const t = performance.now();
    const result = fn();
    timing[arm][key] += performance.now() - t;
    return result;
  }
  for (const [i, batch] of plan.entries()) {
    const paired = saved
      ? saved.batches[i].paired
      : timed("paired", "simulationMs", () => batch.slice(0, 9).map(pairedGame));
    if (!i) {
      const contacts = paired.map((g) => g.late.contacts);
      for (const arm of ["paired", "ppo"])
        actors[arm] = timed(arm, "optimizerMs", () =>
          initActor(contacts, stream(panel, "init", replicate)),
        );
    }
    const ppo = saved
      ? saved.batches[i].ppo
      : timed("ppo", "simulationMs", () => batch.map((job) => sampledGame(job, actors.ppo, sample)));
    if (saved) for (const g of ppo) assert.equal(g.uniform, sample(), "Wrong action stream");
    const turns = audit(batch, paired, ppo);
    const games = { paired, ppo };
    batches.push(games);
    for (const arm of ["paired", "ppo"]) {
      const actor = actors[arm];
      timed(arm, "optimizerMs", () => update(actor, games[arm], arm === "ppo"));
      physical[arm] += turns[arm];
      assert.equal(actor.budget.turns, physical[arm]);
    }
  }
  function fit({ weights, center, scale, budget }) {
    return { weights, center, scale, budget };
  }
  const row = { replicate, paired: fit(actors.paired), ppo: fit(actors.ppo), batches };
  return { row, timing };
}

// Reconstruct all behavior policies and fitted weights without simulating anything.
function validate(archive) {
  assert.deepEqual(archive.sources, sources(), "Training sources changed");
  const plans = jobs();
  assert.equal(archive.rows.length, plans.length);
  for (const plan of plans) {
    const saved = archive.rows[plan.replicate];
    assert.equal(saved.replicate, plan.replicate);
    assert.equal(saved.batches.length, plan.batches.length);
    const replay = run(plan, saved).row;
    // Math.exp differs in its last bits across Node versions. Keep the
    // exact action checks in update(), then allow roundoff only in weights.
    for (const arm of ["paired", "ppo"]) {
      const actual = replay[arm].weights;
      const expected = saved[arm].weights;
      assert.equal(expected.length, actual.length);
      for (const [i, weight] of actual.entries()) {
        assert(
          Number.isFinite(expected[i]) && Math.abs(weight - expected[i]) <= 1e-12,
          "Fitted weight changed",
        );
      }
      replay[arm].weights = expected;
    }
    assert.deepEqual(replay, saved);
  }
}

async function main() {
  const { values } = parseArgs({
    options: { out: { type: "string" }, workers: { type: "string", default: "3" } },
  });
  const { out } = values,
    workers = Number(values.workers);
  const sidecar = out + ".timing.json";
  if (!out || fs.existsSync(out) || fs.existsSync(sidecar)) throw Error("Use a fresh --out FILE");
  if (!Number.isInteger(workers) || workers < 1 || workers > 16) throw Error("Use 1 to 16 workers");
  const before = sources(),
    plans = jobs(),
    pool = [],
    rows = [],
    times = [];
  const start = performance.now();
  let done = 0;
  try {
    await Promise.all(
      Array.from(
        { length: workers },
        (_, i) =>
          new Promise((resolve, reject) => {
            const workerData = plans.filter((p) => p.replicate % workers === i);
            const w = new Worker(__filename, { workerData });
            pool.push(w);
            w.on("message", ({ row, timing }) => {
              rows[row.replicate] = row;
              times[row.replicate] = timing;
              console.error("Training pairs", ++done, "/", plans.length);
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
  const wallMs = performance.now() - start;
  assert.equal(done, plans.length);
  validate({ sources: before, rows });
  const data =
    '{"sources":' +
    JSON.stringify(before) +
    ',"rows":[\n' +
    rows.map((row) => JSON.stringify(row)).join(",\n") +
    "\n]}\n";
  fs.writeFileSync(out, data, { flag: "wx" });
  fs.writeFileSync(sidecar, JSON.stringify({ workers, wallMs, rows: times }, null, 2) + "\n", {
    flag: "wx",
  });
}

module.exports = { jobs, sources, run, validate };
if (require.main === module) {
  if (isMainThread)
    main().catch((e) => {
      console.error(e);
      process.exitCode = 1;
    });
  else for (const plan of workerData) parentPort.postMessage(run(plan));
}
