const test = require("node:test");
const assert = require("node:assert/strict");
const { FEATURES, PLANS } = require("./review-game.cjs");
const { fit, choose } = require("./window-policy.cjs");

const view = (horse) => ({ ...Object.fromEntries(FEATURES.map((k) => [k, 0])), horse });

// The first opponent rewards an immediate ridge commitment. The other two
// are indistinguishable early but need different late destinations.
function scenarios() {
  return Array.from({ length: 8 }, (_, i) =>
    [0, 1, 2].map((type) => ({
      split: "fit",
      seed: i + 1,
      views: [view(Number(type !== 0)), view(0), view(type)],
      scores: [
        [0, Number(type !== 2), Number(type === 2)],
        [0, 0.5, 0],
        [0, Number(type === 2), Number(type === 1)],
      ],
    })),
  ).flat();
}

test("indistinguishable opponents wait together and fresh reports change the late destination", () => {
  const rows = scenarios();
  const model = fit(rows, 2);
  assert.deepEqual(model.cv, [2 / 3, 0.5, 2 / 3]);
  assert.equal(model.bestIndex, 0);
  assert.equal(model.lateIndex, 2);
  const decisions = rows
    .slice(0, 3)
    .map(({ views }) => [
      choose(model.gate, views[0]),
      choose(model.scheduled[0], views[0]),
      choose(model.blind, views[0]),
      choose(model.scheduled[2], views[2]),
    ]);
  assert.deepEqual(decisions, [
    ["act", "ridge", "ridge", "east"],
    ["wait", "ridge", "ridge", "east"],
    ["wait", "ridge", "ridge", "ridge"],
  ]);
  assert.deepEqual(fit(rows.reverse(), 2), model);
  assert.deepEqual(JSON.parse(JSON.stringify(model)), model);
});

test("the blind control learns late rewards and a better intermediate review stays a separate control", () => {
  const rows = scenarios();
  for (const r of rows)
    r.scores = [
      [0, 0.5, 0],
      [0, 1, 0],
      [0, 0, 0.5],
    ];
  const model = fit(rows, 2);
  assert.deepEqual(model.scheduled[0], { plan: "ridge" });
  assert.deepEqual(model.blind, { plan: "east" });
  assert.deepEqual(model.gate, { plan: "act" });
  assert.deepEqual(model.cv, [0.5, 1, 0.5]);
  assert.equal(model.bestIndex, 1);
  assert.equal(model.lateIndex, 2);
  assert.deepEqual(fit(rows, 1).gate, { plan: "wait" });
});

test("neither timing label can use the held seed, its siblings, or the best realized destination", () => {
  // Leaving one seed out makes the alternating hidden payoff unpredictable.
  // Fitting on all rows or taking a maximum makes this arm beat a safe draw.
  for (const difficult of [0, 1]) {
    const rows = scenarios().slice(0, 12);
    for (const r of rows) {
      const x = r.seed - 1;
      r.views = [view(x), view(x)];
      r.scores = [
        [0, 0.5, 0],
        [0, 0.5, 0],
      ];
      r.scores[difficult] = [0, 1 - (x % 2), x % 2];
    }
    const model = fit(rows, 1);
    assert.equal(model.cv[difficult], 0);
    assert.equal(model.bestIndex, 1 - difficult);
    assert.deepEqual(model.gate, { plan: difficult === 0 ? "wait" : "act" });
    const realized = rows.map((r) => {
      const plan = choose(model.scheduled[difficult], r.views[difficult]);
      return r.scores[difficult][PLANS.indexOf(plan)];
    });
    assert(realized.reduce((s, v) => s + v, 0) > rows.length / 2);
  }
});

test("reject invalid review arrays, hidden fields, mixed panels and impossible terminal scores", () => {
  for (const edit of [
    (r) => (r.split = "check"),
    (r) => (r.seed = NaN),
    (r) => r.views.pop(),
    (r) => r.scores.pop(),
    (r) => (r.views[0].opponent = 0),
    (r) => delete r.views[1].horse,
    (r) => (r.views[2].cohesion = Infinity),
    (r) => r.scores[0].push(0),
    (r) => (r.scores[2][1] = 0.75),
  ]) {
    const rows = scenarios();
    edit(rows[0]);
    assert.throws(() => fit(rows, 2));
  }
  for (const t of [-1, 0, 1.5, 3, NaN]) assert.throws(() => fit(scenarios(), t), /index/);
  assert.throws(() => fit(scenarios().slice(0, 9), 2), /seeds/);
  assert.throws(() => choose({ feature: "seed", threshold: 2 }, { seed: 4 }), /feature/);
  assert.throws(() => choose({ plan: "unknown" }, view(0)), /action/);
});
