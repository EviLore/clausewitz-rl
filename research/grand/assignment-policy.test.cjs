const test = require("node:test");
const assert = require("node:assert/strict");
const { FEATURES } = require("./review-game.cjs");
const { fit, predict } = require("./assignment-policy.cjs");

const view = (horse) => ({ ...Object.fromEntries(FEATURES.map((k) => [k, 0])), horse });

function rows(n = 8) {
  return Array.from({ length: n }, (_, seed) =>
    Array.from({ length: 3 }, () => ({
      split: "fit",
      seed,
      early: view(0),
      late: Array.from({ length: 9 }, () => view(0)),
      scores: Array.from({ length: 9 }, () => Array(9).fill(0)),
    })),
  ).flat();
}

test("every control competes on its own permitted opening, observations and corrections", () => {
  const data = rows();
  for (const [index, r] of data.entries()) {
    const type = index % 3;
    // Only two openings produce informative reports. The joint control
    // cannot make the first assignment 2 or use its specialized corrections.
    r.late[2] = view(type);
    r.scores[2][[3, 6, 7][type]] = 1;
    r.late[4] = view(type);
    r.scores[4][0] = Number(type === 0);
    r.scores[4][8] = Number(type === 1);
    r.scores[3][5] = type === 0 ? 1 : 0.5;
    r.scores[7][7] = 0.5;
  }
  const model = fit(data);
  assert.deepEqual(model.fixed, { first: 3, second: 5 });
  assert.deepEqual(model.jointFixed, { first: 4, second: 0 });
  assert.deepEqual(model.uncorrected, { first: 7, second: 7 });
  assert.equal(predict(model.fixed), 5);
  assert.equal(model.fresh.first, 2);
  assert.equal(model.fresh.cv[2], 1);
  assert.equal(model.blind.first, 3);
  assert.equal(model.blind.cv[3], 2 / 3);
  assert.equal(model.blindSameFirst.first, 2);
  assert.equal(model.blindSameFirst.cv[2], 1 / 3);
  assert.equal(model.joint.first, 4);
  assert.deepEqual(model.joint.cv, { 0: 0, 4: 2 / 3, 8: 0 });
  for (const [type, r] of data.slice(0, 3).entries()) {
    assert.equal(predict(model.fresh, r.late[2]), [3, 6, 7][type]);
    assert.equal(predict(model.blind, r.early), 5);
    assert.equal(predict(model.blindSameFirst, r.early), 3);
    // The last two opponents share a leaf. The third loses under every
    // joint correction, so a further split would add no value.
    assert.equal(predict(model.joint, r.late[4]), type === 0 ? 0 : 8);
  }
  assert.deepEqual(fit(data.reverse()), model);
  assert.deepEqual(JSON.parse(JSON.stringify(model)), model);
});

test("only the chosen first assignment supplies the later observation", () => {
  const data = rows();
  for (const [index, r] of data.entries()) {
    const type = index % 3;
    r.early = view(type);
    r.late[8] = view(type);
    r.scores[6][type] = 1;
    r.scores[1][8] = 0.5;
  }
  const model = fit(data);
  assert.equal(model.blind.first, 6);
  assert.equal(model.blind.cv[6], 1);
  assert.equal(model.fresh.cv[6], 1 / 3);
  assert.equal(model.fresh.first, 1);
  for (const [type, r] of data.slice(0, 3).entries()) assert.equal(predict(model.blind, r.early), type);
});

test("grouped validation scores the actual correction on excluded seeds and all their siblings", () => {
  const data = rows(4);
  for (const r of data) {
    // Alternating labels: the nearest training neighbor of each omitted
    // seed requires a different correction. In-sample scoring or a maximum
    // over the held row would favor opening 0 over the guaranteed draw.
    r.early = view(r.seed);
    r.late[0] = view(r.seed);
    r.scores[0][r.seed % 2 ? 4 : 8] = 1;
    r.scores[4][4] = 0.5;
  }
  const { fresh, blind, joint } = fit(data);
  for (const arm of [fresh, blind, joint]) {
    assert.equal(arm.cv[0], 0);
    assert.equal(arm.cv[4], 0.5);
    assert.equal(arm.first, 4);
  }
});

test("all ties go to the smallest legal IDs", () => {
  for (const arm of Object.values(fit(rows()))) {
    assert.equal(arm.first, 0);
    assert.equal(predict(arm, view(0)), 0);
  }
});

test("reject non-fit panels, non-public views, invalid IDs and incomplete or invalid payoffs", () => {
  for (const edit of [
    (r) => (r.split = "check"),
    (r) => (r.seed = -1),
    (r) => (r.early.opponent = 1),
    (r) => (r.late[5].seed = 0),
    (r) => delete r.late[0].contacts,
    (r) => (r.late[1].horse = NaN),
    (r) => r.late.pop(),
    (r) => r.scores.pop(),
    (r) => r.scores[0].push(1),
    (r) => delete r.scores[0][8],
    (r) => (r.scores[8][6] = 0.75),
  ]) {
    const data = rows();
    edit(data[0]);
    assert.throws(() => fit(data));
  }
  assert.throws(() => fit(rows(3)), /seeds/);
  assert.throws(() => predict({ first: 0, second: 9 }), /assignment/);
  assert.throws(() => predict({ tree: { plan: -1 } }, view(0)), /action/);
  assert.throws(() => predict({ tree: { feature: "seed" } }, view(0)), /public/);
});
