const test = require("node:test");
const assert = require("node:assert/strict");
const { design, collect } = require("./review-run.cjs");
const { scatteredJobs } = require("./review-scatter.cjs");
const { ACTIONS, playLive } = require("./review-game.cjs");
const { choose } = require("./review-policy.cjs");
const { validate, train, sequential, summarize, report } = require("./review-report.cjs");
const archive = require("./review-v1.json");

test("panels preserve pairing, isolate their opening seeds and avoid the locked range", () => {
  const jobs = design();
  const extra = scatteredJobs();
  assert.equal(jobs.length, 864);
  assert.equal(extra.length, 320);
  const grouped = new Map();
  for (const { seed, futureSeed, split, opponent, switchTurn } of [...jobs, ...extra]) {
    assert.equal(seed, futureSeed);
    assert(seed > 92016);
    if (split === "scattered") assert(seed >= 1000000);
    if (!grouped.has(seed)) grouped.set(seed, { split, variants: new Set() });
    const group = grouped.get(seed);
    assert.equal(group.split, split);
    group.variants.add(opponent + "@" + switchTurn);
  }
  assert.equal(grouped.size, 256);
  for (const { split, variants } of grouped.values())
    assert.equal(variants.size, split === "reactive" ? 2 : 5);
  for (const split of ["check", "shifted", "reactive", "scattered"])
    assert.throws(() => train(archive.rows, split), /designated fit/);
});

test("archive validation rejects scenario, feature, timing and outcome leakage", () => {
  validate(archive.rows);
  const corrupt = (edit) => {
    const rows = archive.rows.slice();
    rows[3] = structuredClone(rows[3]); // Rear switch on 29. The initial view must match staff.
    edit(rows[3]);
    return rows;
  };
  assert.throws(() => validate(corrupt((r) => (r.split = "check"))), /scenario/);
  assert.throws(() => validate(corrupt((r) => (r.views[2].seed = r.seed))), /public/);
  assert.throws(() => validate(corrupt((r) => r.views[0].contacts++)), /future change/);
  assert.throws(() => validate(corrupt((r) => (r.outcomes[0].score = -1))));
  assert.throws(() => validate(corrupt((r) => (r.outcomes[3].orders = 999))));
  assert.throws(() => validate(archive.rows.slice(1)), /jobs/);
});

test("early commitment cannot inspect later observations", () => {
  const views = [{ horse: 1 }];
  Object.defineProperty(views, 1, {
    get() {
      throw Error("Future accessed");
    },
  });
  const model = {
    sequential: { 29: { feature: "horse", threshold: 2, le: { plan: "east" }, gt: { plan: "wait" } } },
  };
  assert.deepEqual(sequential(model, views), { turn: 29, action: "east29" });
});

test("matched controls preserve stopping date even when a late farm commitment has no date in its action", () => {
  const model = {
    fixedTurn: 29,
    unconditional: "farm",
    fixed: { 29: { plan: "ridge" }, 38: { plan: "east" }, 47: { plan: "farm" } },
    sequential: {
      29: { feature: "horse", threshold: 0, le: { plan: "ridge" }, gt: { plan: "wait" } },
      38: { plan: "farm" },
    },
  };
  // At 29 the first opponent loses to ridge. At 38 the second loses to
  // east and draws against farm. Swapping times uses east, swapping actions uses farm.
  const rows = [0, 1].map((i) => ({
    seed: 141010,
    opponent: ["staff", "rear"][i],
    switchTurn: 1,
    views: [{ horse: i }, {}, {}],
    outcomes: ACTIONS.map((a) => {
      const score = i === 0 ? Number(a === "ridge29") : a === "farm" ? 0.5 : Number(a === "east38");
      return { score, winner: score === 1 ? 0 : score === 0 ? 1 : -1, margin: 0, lostOrg: false };
    }),
  }));
  const r = summarize(rows, model, { plan: "farm" });
  assert.deepEqual(r.turns, { 29: 1, 38: 1, 47: 0 });
  assert.equal(r.scores.sequential, 0.75);
  assert.equal(r.scores.shuffleAction, 0.375);
  assert.equal(r.scores.sameTime, 1);
  assert.equal(r.scores.shuffleTime, 0.5);
  assert.deepEqual(r.timingOnly, { gain: 0.5, ci95: [0.5, 0.5] });
});

test("worker batches replay original and reactive positions in submitted order", async () => {
  const rows = [archive.rows.at(-1), archive.rows[2], archive.rows.at(-2)];
  const jobs = rows.map(({ views, outcomes, ...job }) => job);
  assert.deepEqual(await collect(jobs, 2), rows);
  await assert.rejects(collect(jobs, 0), /workers/);
  await assert.rejects(collect([{ ...jobs[0], opponent: "unknown" }], 1), /opponent/);
});

test("the recorded decisions and game results are reproducible in live play", () => {
  const model = train(archive.rows, "fit");
  const seen = new Set();
  for (const row of archive.rows) {
    if (row.split !== "check") continue;
    const decision = sequential(model, row.views);
    if (seen.has(decision.turn)) continue;
    seen.add(decision.turn);
    let last;
    const live = playLive(row, (turn, history) => {
      last = turn;
      return choose(model.sequential[turn], history.at(-1));
    });
    assert.equal(last, decision.turn);
    assert.equal(live.action, decision.action);
    assert.deepEqual(live.outcome, row.outcomes[ACTIONS.indexOf(decision.action)]);
  }
  assert.deepEqual([...seen].sort(), [29, 38, 47]);
});

test("reproduce the two training choices and the comparison on unchanged evaluation games", () => {
  const scattered = require("./review-scatter-v1.json");
  const r = report(archive, scattered);
  assert.equal(r.continuations, 6048);
  assert.equal(r.supplementaryContinuations, 2240);
  assert.equal(r.replicated, false);
  assert.equal(r.fit.model.fixedTurn, 47);
  assert.equal(r.replicate.model.fixedTurn, 38);
  assert.deepEqual(r.fit.check.byPolicy.sequential.wdl, [275, 7, 38]);
  assert.deepEqual(r.replicate.check.byPolicy.sequential.wdl, [262, 8, 50]);
  for (const run of [r.fit, r.replicate]) {
    assert.equal(run.check.games, 320);
    assert.equal(run.check.seeds, 64);
    assert.equal(run.scattered.seeds, 64);
    assert.equal(run.check.hindsight.all, 309 / 320);
    assert(run.check.vsFixed.ci95[0] < 0 && run.check.vsFixed.ci95[1] > 0);
    assert(run.check.timingOnly.ci95[0] > 0);
    assert.equal(run.reactive.actions.farm, 64);
    assert.equal(run.reactive.vsShuffled.gain, 0);
    assert.deepEqual(
      run.model,
      train(
        archive.rows.filter((r) => r.split === "fit" || r.split === "replicate"),
        run === r.fit ? "fit" : "replicate",
      ),
    );
  }
});
