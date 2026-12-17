const test = require("node:test");
const assert = require("node:assert/strict");
const { FEATURES } = require("./review-game.cjs");
const { fit, fitDensity, chooseGate, choosePlan } = require("./pressure-policy.cjs");

const view = (farm_near, ridge_near = 0) => ({
  ...Object.fromEntries(FEATURES.map((k) => [k, 0])),
  farm_near,
  ridge_near,
});
const result = (winner) => ({ winner });
function fixture() {
  // Returning early wins against the first opponent. The others look
  // identical on 47, then require opposite actions on 56.
  return Array.from({ length: 8 }, (_, seed) =>
    ["small", "full", "temporary"].map((opponent, i) => ({
      seed,
      opponent,
      draw: 0,
      split: "fit",
      views: { 43: view(3), 47: view(i === 0 ? 8 : 20), 56: view(i === 1 ? 30 : 2) },
      outcomes: {
        farm47: result(i === 0 ? 0 : 1),
        farm56: result(i === 1 ? 0 : 1),
        ridge: result(i === 2 ? 0 : 1),
      },
    })),
  ).flat();
}

test("the timing gate calls the same rules as fixed dates and cannot see a later view", () => {
  const rows = fixture();
  const model = fit(rows);
  assert.equal(model.fixedTurn, 47);
  assert.deepEqual(model.cv, { 47: 2 / 3, 56: 2 / 3 });
  const choices = rows
    .slice(0, 3)
    .map(({ views }) => [
      chooseGate(model.gate, views[47]),
      choosePlan(model.scheduled[47], views[47]),
      choosePlan(model.blind, views[47]),
      choosePlan(model.scheduled[56], views[56]),
    ]);
  assert.deepEqual(choices, [
    ["act", "farm", "farm", "ridge"],
    ["wait", "ridge", "farm", "farm"],
    ["wait", "ridge", "farm", "ridge"],
  ]);
  // The primary model never reads 43, evaluation metadata or hidden labels.
  for (const row of rows) {
    row.split = "replicate";
    delete row.views[43];
    row.opponent = "hidden";
    row.engaged = 999;
    row.hashes = { 47: "redacted" };
  }
  assert.deepEqual(fit(rows.reverse()), model);
  assert.deepEqual(JSON.parse(JSON.stringify(model)), model);
});

test("blind rule targets the late return even when its observation is from 47", () => {
  const rows = fixture();
  for (const r of rows) r.outcomes = { farm47: result(1), farm56: result(0), ridge: result(-1) };
  const model = fit(rows);
  assert.deepEqual(model.cv, { 47: 0.5, 56: 1 });
  assert.equal(model.fixedTurn, 56);
  assert.deepEqual(model.scheduled[47], { plan: "ridge" });
  assert.deepEqual(model.blind, { plan: "farm" });
  assert.deepEqual(model.gate, { plan: "wait" });
  for (const row of rows) row.outcomes.farm47 = result(0);
  assert.deepEqual(fit(rows).gate, { plan: "act" });
});

test("all draws and opponents of a held seed stay out of both timing labels", () => {
  // Alternating opening payoffs are exploitable in sample. Excluding
  // every sibling of one opening puts its closest neighbors on the wrong side.
  for (const hard of [47, 56]) {
    const safe = hard === 47 ? 56 : 47;
    const rows = fixture()
      .slice(0, 12)
      .flatMap((r) =>
        [0, 1].map((draw) => ({
          ...r,
          draw,
          views: { 47: view(r.seed), 56: view(r.seed) },
          outcomes: {
            ridge: result(-1),
            ["farm" + safe]: result(-1),
            ["farm" + hard]: result(r.seed % 2),
          },
        })),
      );
    const model = fit(rows);
    assert.equal(model.cv[hard], 0.25);
    assert.equal(model.cv[safe], 0.5);
    assert.equal(model.fixedTurn, safe);
    const choices = rows.map((r) => choosePlan(model.scheduled[hard], r.views[hard]));
    assert(choices.includes("farm") && choices.includes("ridge"));
    if (hard === 47) assert(rows.some((r) => chooseGate(model.gate, r.views[47]) === "wait"));
    else assert.deepEqual(model.gate, { plan: "act" });
  }
});

test("density change uses the current review and the same turn-43 reference", () => {
  const rows = fixture();
  for (const r of rows) {
    r.views[43] = view(r.opponent === "small" ? 0 : 8);
    r.views[47] = view(10);
    r.views[47].horse = Number(r.opponent === "small");
  }
  const model = fitDensity(rows);
  assert.equal(model.gate.feature, "farmChange");
  assert.equal(model.gate.threshold, 6);
  assert.equal(chooseGate(model.gate, view(10), view(0)), "act");
  assert.equal(chooseGate(model.gate, view(10), view(8)), "wait");
  assert.equal(choosePlan(model.scheduled[56], view(30), view(8)), "farm");
  assert.equal(choosePlan(model.scheduled[56], view(2), view(8)), "ridge");
  for (const r of rows) r.views[47].horse = 0;
  assert.deepEqual(fitDensity(rows), model);
  const rule = {
    density: true,
    feature: "balanceChange",
    threshold: 2,
    le: { plan: "farm" },
    gt: { plan: "ridge" },
  };
  assert.equal(choosePlan(rule, view(9, 2), view(6, 1)), "farm");
  assert.equal(choosePlan(rule, view(9, 2), view(6, 2)), "ridge");
  assert.throws(() => chooseGate(model.gate, view(10)), /public/);
});

test("training rejects invalid splits, scores and hidden inputs, and choices enforce their own menu", () => {
  for (const edit of [
    (r) => (r.split = "check"),
    (r) => (r.split = "replicate"),
    (r) => (r.seed = Infinity),
    (r) => delete r.views[56],
    (r) => (r.views[47].opponent = 1),
    (r) => (r.views[56].contacts = NaN),
    (r) => delete r.outcomes.ridge,
    (r) => (r.outcomes.farm47.winner = 2),
  ]) {
    const rows = fixture();
    edit(rows[0]);
    assert.throws(() => fit(rows));
  }
  assert.throws(() => fit([]), /training/);
  assert.throws(() => fit(fixture().slice(0, 9)), /seeds/);
  assert.throws(() => fit(fixture().map((r) => ({ ...r, split: "check" }))), /training/);
  assert.throws(() => chooseGate({ plan: "farm" }, view(1)), /action/);
  assert.throws(() => choosePlan({ plan: "wait" }, view(1)), /action/);
  assert.throws(() => choosePlan({ feature: "seed" }, view(1)), /feature/);
  assert.throws(() => chooseGate({ density: true, feature: "horse" }, view(1), view(1)), /feature/);
  assert.throws(() => choosePlan({ plan: "farm" }, { ...view(1), draw: 1 }), /public/);
});
