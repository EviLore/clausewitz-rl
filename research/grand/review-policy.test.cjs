const test = require("node:test");
const assert = require("node:assert/strict");
const { FEATURES } = require("./review-game.cjs");
const { fit, choose, TURNS, PLANS } = require("./review-policy.cjs");

function view(horse) {
  return { ...Object.fromEntries(FEATURES.map((k) => [k, 0])), horse };
}

// Four equally frequent situations. An early farm commitment protects a
// draw in one. The two middle choices favor different times to revise.
// The last situation needs the second wait to select a winning revision.
function scenarios() {
  return Array.from({ length: 8 }, (_, i) =>
    [0, 1, 2, 3].map((type) => {
      const farm = type === 0 ? 0.5 : 0;
      return {
        split: "fit",
        seed: i + 1,
        features: {
          29: view(type),
          38: view(Number(type === 1 || type === 2)),
          47: view(0),
        },
        scores: {
          29: [farm, Number(type === 1), 0],
          38: [farm, 0, Number(type === 2)],
          47: [farm, Number(type === 3), 0],
        },
      };
    }),
  ).flat();
}

test("a public decision can stay, revise now, or wait one or two cycles", () => {
  const rows = scenarios();
  const model = fit(rows);
  assert.equal(model.folds, 4);
  assert.deepEqual(model.fixedCV, { 29: 0.375, 38: 0.375, 47: 0.25 });
  assert.equal(model.fixedTurn, 29);
  assert.deepEqual(model.sequential[47], model.fixed[47]);
  const choices = rows.slice(0, 4).map((r) => {
    const path = [];
    for (const t of TURNS) {
      assert(PLANS.includes(choose(model.fixed[t], r.features[t])));
      const action = choose(model.sequential[t], r.features[t]);
      path.push(action);
      if (action !== "wait") break;
    }
    return path;
  });
  assert.deepEqual(choices, [["farm"], ["ridge"], ["wait", "east"], ["wait", "wait", "ridge"]]);
  assert.deepEqual(fit(rows.reverse()), model);
  assert.deepEqual(JSON.parse(JSON.stringify(model)), model);
});

test("all siblings stay in one fold and future labels use the return of a held-out choice", () => {
  // Holding out an entire seed leaves an alternating pattern in which the
  // trained turn-38 tree guesses the wrong destination for every held seed.
  // Looking at the maximum realized future score would instead give 100%.
  const rows = scenarios().slice(0, 16);
  for (const row of rows) {
    const x = row.seed - 1;
    row.features = { 29: view(0), 38: view(x), 47: view(0) };
    row.scores = { 29: [0, 0.5, 0], 38: [0, 1 - (x % 2), x % 2], 47: [0, 0, 0] };
  }
  const model = fit(rows);
  assert.equal(model.fixedCV[38], 0);
  assert.equal(model.fixedTurn, 29);
  assert.deepEqual(model.sequential[29], { plan: "ridge" });
  const inSample = rows.map((r) => r.scores[38][PLANS.indexOf(choose(model.fixed[38], r.features[38]))]);
  assert(inSample.reduce((a, b) => a + b) / rows.length > 0.5);
});

test("the earlier wait label also excludes its seed from every inner fold", () => {
  // One seed pays ridge at the final review, three pay east. Leaving out
  // one east seed means the other two east labels each train against a
  // ridge/east tie, which chooses ridge. All the middle wait labels are
  // then zero, so this fold stops at turn 38. The held ridge seed waits
  // and loses. Reusing the full-panel inner labels would earn 3/4 instead.
  const rows = scenarios().slice(0, 16);
  for (const row of rows) {
    row.features = { 29: view(0), 38: view(0), 47: view(0) };
    row.scores = {
      29: [0, 0.5, 0],
      38: [0, 0, 0],
      47: row.seed === 1 ? [0, 1, 0] : [0, 0, 1],
    };
  }
  const model = fit(rows);
  assert.equal(model.fixedTurn, 47);
  assert.equal(model.fixedCV[47], 0.75);
  assert.deepEqual(model.sequential, {
    29: { plan: "ridge" },
    38: { plan: "wait" },
    47: { plan: "east" },
  });
});

test("equal returns prefer acting immediately, with farm first and the earliest fixed review", () => {
  const rows = scenarios();
  for (const r of rows) for (const t of TURNS) r.scores[t] = [0.5, 0.5, 0.5];
  const model = fit(rows);
  assert.equal(model.fixedTurn, 29);
  for (const t of TURNS) {
    assert.deepEqual(model.sequential[t], { plan: "farm" });
    assert.deepEqual(model.fixed[t], { plan: "farm" });
  }
});

test("invalid public views, contradictory payoffs and mixed panels are rejected", () => {
  for (const edit of [
    (r) => (r.split = "check"),
    (r) => (r.features[29].opponent = 1),
    (r) => (r.features[29].horse = NaN),
    (r) => delete r.features[38].stale,
    (r) => (r.scores[29][0] = 0),
    (r) => (r.scores[47][1] = 1.1),
    (r) => r.scores[38].push(1),
    (r) => delete r.scores[47],
  ]) {
    const rows = scenarios();
    edit(rows[0]);
    assert.throws(() => fit(rows));
  }
  assert.throws(() => fit(scenarios().slice(0, 12)), /seeds/);
  assert.throws(() => choose({ feature: "seed", threshold: 0 }, { seed: 1 }), /feature/);
  assert.throws(() => choose({ plan: "secret" }, view(0)), /action/);
});
