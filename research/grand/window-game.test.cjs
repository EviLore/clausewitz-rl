const test = require("node:test");
const assert = require("node:assert/strict");
const { Campaign } = require("../../docs/grand/engine.js");
const { continuationSeed } = require("./continuations.cjs");
const { FEATURES, REVIEW_TURNS, ACTIONS, playAll } = require("./review-game.cjs");
const { simulate, live, outcome, PLANS } = require("./window-game.cjs");
const { jobs, collect } = require("./window-run.cjs");

const job = {
  seed: 151001,
  futureSeed: continuationSeed(151001, 0, "window-game-tests"),
  incumbent: "farm",
  opponent: "rear",
  switchTurn: 13,
  turns: REVIEW_TURNS,
};

test("the farm opening reproduces all seven earlier branches on the same future draw", () => {
  const old = playAll(job);
  const row = simulate(job);
  const values = new Campaign({ site: "waterloo", seed: job.seed }).view(0).goals.map((g) => g.value);
  assert.deepEqual(row.views, old.views);
  for (const [i, turn] of job.turns.entries()) {
    for (const plan of PLANS) {
      const { goals, ...played } = outcome(row, i, plan);
      const id = plan === "farm" ? "farm" : plan + turn;
      const { score, ...expected } = old.outcomes[ACTIONS.indexOf(id)];
      assert.deepEqual(played, expected);
      assert.equal(goals.length, values.length);
      assert(goals.every((s) => [-1, 0, 1].includes(s)));
      const margin = goals.reduce((n, s, k) => n + (s === -1 ? 0 : s === 0 ? values[k] : -values[k]), 0);
      assert.equal(margin, expected.margin);
    }
  }
});

test("a ridge opening replays all revisions and the shared stay path using only current public fields", () => {
  const options = { ...job, incumbent: "ridge", opponent: "east", switchTurn: 47, turns: [38, 74] };
  const row = simulate(options);
  for (const [i, turn] of options.turns.entries()) {
    assert.equal(outcome(row, i, "ridge"), row.stay);
    for (const plan of PLANS) {
      const seen = [];
      const actual = live(options, (...args) => {
        assert.equal(args.length, 2);
        const [t, view] = args;
        assert(Object.isFrozen(view));
        assert.deepEqual(Object.keys(view), FEATURES);
        assert(Object.values(view).every(Number.isFinite));
        assert.deepEqual(view, row.views[seen.length]);
        seen.push(t);
        return t < turn ? "wait" : plan;
      });
      assert.deepEqual(seen, options.turns.slice(0, i + 1));
      assert.deepEqual(actual, { turn, plan, outcome: outcome(row, i, plan) });
      const { orders, turns, empty } = actual.outcome;
      assert(orders <= 4 * (turns - empty));
    }
  }
  assert.throws(() => outcome(row, 2, "ridge"), /Unknown action/);
  assert.throws(() => outcome(row, 0, "wait"), /Unknown action/);
});

const panel = {
  split: "window-game-tests",
  n: 1,
  draws: 2,
  incumbents: ["east"],
  variants: [
    ["staff", 1],
    ["rear", 56],
  ],
  turns: [38, 56],
};

test("job creation pairs all incumbents and opponents and keeps opening and future streams disjoint", () => {
  const panels = ["tests-a", "tests-b"].map((split) => ({ ...panel, split, n: 2, incumbents: PLANS }));
  const list = jobs(panels);
  assert.deepEqual(jobs(panels), list);
  assert.equal(list.length, 48);
  const streams = new Set();
  for (let i = 0; i < list.length; i += 12) {
    const group = list.slice(i, i + 12);
    assert(group.every((r) => r.seed === group[0].seed));
    streams.add(group[0].seed);
    for (const draw of [0, 1]) {
      const siblings = group.filter((r) => r.draw === draw);
      assert(siblings.every((r) => r.futureSeed === siblings[0].futureSeed));
      streams.add(siblings[0].futureSeed);
      assert.deepEqual(
        siblings.map((r) => [r.incumbent, r.opponent]),
        PLANS.flatMap((p) => [
          [p, "staff"],
          [p, "rear"],
        ]),
      );
    }
  }
  assert.equal(streams.size, 12);
  assert([...streams].every((s) => s >= 1000000));
  assert.throws(() => jobs([panel, panel]), /Repeated stream/);
});

test("worker order is reproducible and future draws and hidden switches cannot affect the first review", async () => {
  const list = jobs([panel]).reverse();
  const progress = [];
  const rows = await collect(list, 2, (done, n) => progress.push([done, n]));
  assert.deepEqual(progress, [
    [1, 4],
    [2, 4],
    [3, 4],
    [4, 4],
  ]);
  assert.deepEqual(
    rows.map(({ views, stay, alternatives, ...keys }) => keys),
    list,
  );
  assert.deepEqual(rows[0], simulate(list[0]));
  for (const row of rows) assert.deepEqual(row.views[0], rows[0].views[0]);
  // No orders for turn 56 have executed when the turn-56 view is sampled.
  assert.deepEqual(rows[0].views, rows[1].views);
  assert.deepEqual(rows[2].views, rows[3].views);
  assert.notDeepEqual(rows[0].views[1], rows[2].views[1]);
});

test("the runner rejects illegal windows, actions and worker requests", async () => {
  for (const patch of [
    { seed: -1 },
    { futureSeed: 2 ** 32 },
    { incumbent: "missing" },
    { opponent: "missing" },
    { switchTurn: 0 },
    { switchTurn: 109 },
    { turns: [38] },
    { turns: [29, 39] },
    { turns: [38, 38] },
    { turns: [56, 47] },
    { turns: [20, 38] },
    { turns: [38, 110] },
  ])
    assert.throws(() => simulate({ ...job, ...patch }), /Invalid decision window/);
  assert.throws(() => live(job, () => "missing"), /Illegal live decision/);
  assert.throws(() => live(job, () => "wait"), /Illegal live decision/);
  await assert.rejects(collect([job], 0), /workers/);
  await assert.rejects(collect([{ ...job, opponent: "missing" }], 1), /Invalid decision window/);
});
