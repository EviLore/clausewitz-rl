const test = require("node:test");
const assert = require("node:assert/strict");
const { Campaign } = require("../../docs/grand/engine.js");
const cycles = require("../../docs/grand/cycles.js");
const { challenger } = require("../../docs/grand/cycle-followup.js");
const { continuationSeed } = require("./continuations.cjs");
const {
  PLAN_IDS,
  OPPONENT_IDS,
  HELDOUT_OPPONENT_IDS,
  DECISION_TURN,
  frenchOrders,
  publicFeatures,
  play,
  playAll,
} = require("./adaptive.cjs");

test("the public opening agrees with the Phase 5 challenger at the four-order cap", () => {
  const g = new Campaign({ seed: 130004 });
  let orders = 0,
    empty = 0;
  while (!g.done) {
    const view = g.view(0);
    cycles.orders(g, challenger);
    g.plans[0] = g.plans[0].slice(0, 4);
    const expected = g.plans[0].map(({ c, mode, target }) => ({ c, mode, target }));
    const actual = frenchOrders(view, "farm");
    assert.deepEqual(actual, expected);
    if (g.turn < DECISION_TURN) {
      for (const p of PLAN_IDS) assert.deepEqual(frenchOrders(view, p), actual);
    } else if (g.turn === DECISION_TURN) {
      assert.equal(g.turn, 29);
      for (const [p, j] of [
        ["farm", 1],
        ["ridge", 3],
        ["east", 2],
      ]) {
        const choice = frenchOrders(view, p);
        assert.deepEqual(
          choice.map((o) => o.c),
          [0, 5],
        );
        assert.ok(choice.every((o) => o.mode === "press" && o.target === view.goals[j].i));
      }
    }
    orders += actual.length;
    empty += Number(!actual.length);
    g.delegate(1);
    g.step();
  }
  const r = play({ seed: 130004, plan: "farm" });
  assert.equal(r.winner, g.winner);
  assert.equal(r.margin, g.result.sides[0].score - g.result.sides[1].score);
  assert.equal(r.standing, g.result.sides[0].standing);
  assert.equal(r.turns, g.turn);
  assert.deepEqual([r.orders, r.empty], [orders, empty]);
});

test("features and French orders work on stripped public fields with no staff hints", () => {
  const g = new Campaign({ seed: 130004 });
  const v = g.view(0);
  const publicOnly = {
    turn: DECISION_TURN,
    side: 0,
    done: false,
    strategy: {
      armies: v.strategy.armies.map(({ name, cohesion, brokenAt }) => ({
        name,
        cohesion,
        brokenAt,
      })),
    },
    goals: v.goals.map(({ i, owner }) => ({ i, owner })),
    units: v.units.map(({ c }) => ({ c })),
    corps: v.corps.map(({ id, number, army, pending, order }) => ({
      id,
      number,
      army,
      pending,
      order,
    })),
    contacts: [
      { turn: DECISION_TURN, type: "horse", i: v.goals[1].i },
      { turn: DECISION_TURN - 1, type: "horse", i: v.goals[1].i },
    ],
  };
  assert.equal(frenchOrders(publicOnly, "farm").length, 2);
  const f = publicFeatures(publicOnly);
  assert.ok(Object.values(f).every(Number.isFinite));
  assert.deepEqual([f.t29_contacts, f.t29_stale, f.t29_horse, f.t29_farm_near], [1, 1, 1, 1]);
  for (const extra of [{ done: true }, { side: 1 }, { turn: 30 }]) {
    assert.throws(() => publicFeatures({ ...publicOnly, ...extra }), /live French opening/);
  }
});

test("one prefix and one future are shared across plans independently of evaluation order", () => {
  const seed = 130005,
    opponent = "east",
    futureSeed = continuationSeed(seed, 0);
  const rows = playAll({
    seed,
    opponent,
    plans: ["east", "farm"],
    futureSeeds: [seed, futureSeed],
  });
  assert.deepEqual(
    rows.map((r) => [r.futureSeed, r.plan]),
    [
      [seed, "east"],
      [seed, "farm"],
      [futureSeed, "east"],
      [futureSeed, "farm"],
    ],
  );
  assert.deepEqual(play({ seed, opponent, plan: "farm", futureSeed }), rows[3]);
  for (const r of rows) {
    assert.deepEqual(r.features, rows[0].features);
    assert.ok(Object.keys(r.features).every((k) => /^t(5|13|29)_/.test(k)));
    assert.equal(r.score, r.winner === 0 ? 1 : r.winner === 1 ? 0 : 0.5);
    assert.ok(r.orders <= 4 * (r.turns - r.empty));
  }
});

test("the training scout has a three-way reversal with no transfer policy used", () => {
  assert.deepEqual(PLAN_IDS, ["farm", "ridge", "east"]);
  assert.deepEqual(OPPONENT_IDS, ["staff", "rear", "east"]);
  assert.equal(
    new Set([...OPPONENT_IDS, ...HELDOUT_OPPONENT_IDS]).size,
    OPPONENT_IDS.length + HELDOUT_OPPONENT_IDS.length,
  );
  const matrix = OPPONENT_IDS.map((opponent) =>
    playAll({ seed: 130004, opponent }).map((r) => r.score),
  );
  assert.deepEqual(matrix, [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ]);
});

test("reject malformed panels before any games run", () => {
  for (const bad of [
    { plans: [] },
    { plans: ["farm", "farm"] },
    { plans: ["unknown"] },
    { opponent: "unknown" },
    { futureSeeds: [] },
    { futureSeeds: [3, 3] },
    { futureSeed: -1 },
    { futureSeeds: [1], futureSeed: 1 },
  ]) {
    assert.throws(() => playAll({ seed: 130004, ...bad }));
  }
  assert.throws(() => playAll({}), /seed/);
});
