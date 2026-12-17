// Model selection and the frozen comparison set. Screening and evaluating
// fixed schedules are possible without fitting any new decision tree.
const assert = require("node:assert/strict");
const { design } = require("./assignment-run.cjs");
const { IDS } = require("./assignment-game.cjs");
const { FEATURES } = require("./review-game.cjs");
const { fit, predict } = require("./assignment-policy.cjs");
const { returnTree } = require("./review-policy.cjs");
const { score, bounds } = require("./assignment-screen.cjs");

const JOINT = [0, 4, 8];
const fields = [...FEATURES].sort();
const pair = (first, second) => ({ first, second });
const FROZEN = {
  split: pair(0, 1),
  alternative: pair(3, 1),
  swap: pair(0, 3),
  immediate: pair(1, 1),
  farm: pair(0, 0),
  bothRidge: pair(0, 4),
  // Both training panels in the earlier three-review study chose this
  // exact turn-38 tree. The farm prefix is essential to that comparison.
  previous: {
    first: 0,
    tree: {
      feature: "farm_near",
      threshold: 20.5,
      le: { feature: "east_near", threshold: 0.5, le: { plan: 4 }, gt: { plan: 8 } },
      gt: { plan: 0 },
    },
  },
};
const byId = (a, b) => a - b;
const keys = (o) => Object.keys(o).map(Number).sort(byId);
function view(x) {
  assert.deepEqual(Object.keys(x).sort(), fields, "Unexpected view field");
  assert(Object.values(x).every(Number.isFinite));
}

function validate(archive, stage, models) {
  assert.equal(archive.stage, stage);
  assert.deepEqual(archive.models, models, "Wrong frozen models");
  const jobs = design(stage);
  assert.equal(archive.rows.length, jobs.length, "Wrong panel size");
  const [firsts, requested] = models ? requests(models) : [IDS, () => IDS];
  const openings = new Map();
  for (const [i, row] of archive.rows.entries()) {
    const { early, branches, ...job } = row;
    assert.deepEqual(job, jobs[i], "Unexpected scenario");
    view(early);
    if (!openings.has(job.seed)) openings.set(job.seed, early);
    assert.deepEqual(early, openings.get(job.seed), "First observation reveals opponent or future");
    assert.deepEqual(keys(branches), firsts, "Incorrect first choices");
    for (const a of firsts) {
      const { late, outcomes } = branches[a];
      view(late);
      assert.deepEqual(keys(outcomes), requested(a, early, late), "Incorrect correction set");
      for (const y of Object.values(outcomes)) {
        assert([-1, 0, 1].includes(y.winner) && Number.isInteger(y.margin) && Math.abs(y.margin) <= 9);
        assert(typeof y.lostOrg === "boolean" && !(y.lostOrg && y.winner === 0));
        assert(Number.isInteger(y.turns) && y.turns >= 38 && y.turns <= 108);
        assert(Number.isInteger(y.empty) && y.empty >= 0 && y.empty <= y.turns);
        assert(
          Number.isInteger(y.orders) &&
            y.orders >= y.turns - y.empty &&
            y.orders <= 4 * (y.turns - y.empty),
        );
      }
    }
  }
}

// This check is performed on the larger matrix before selecting trees.
// A failure still evaluates all previously frozen fixed comparisons.
function assess(archive) {
  validate(archive, "train");
  const full = bounds(archive.rows),
    joint = bounds(archive.rows, JOINT);
  return { full, joint, advance: full.room >= 0.1 && full.informed.score > full.fixed.score };
}
function train(archive) {
  const { advance } = assess(archive);
  const models = { frozen: FROZEN };
  if (!advance) return models;
  for (const split of ["fit", "replicate"]) {
    const examples = archive.rows
      .filter((r) => r.split === split)
      .map((r) => ({
        split: "fit",
        seed: r.seed,
        early: r.early,
        late: IDS.map((i) => r.branches[i].late),
        scores: IDS.map((i) => IDS.map((j) => score(r.branches[i].outcomes[j]))),
      }));
    const model = fit(examples);
    // Keep the chosen first assignment and restrict only the correction.
    const first = model.fresh.first;
    model.jointSameFirst = {
      first,
      tree: returnTree(
        examples.map((r) => ({ x: r.late[first], y: JOINT.map((j) => r.scores[first][j]) })),
        JOINT,
      ),
    };
    models[split] = model;
  }
  return models;
}

function correct(name, arm, early, late) {
  const blind = name === "blind" || name === "blindSameFirst";
  return predict(arm, blind ? early : late);
}
function leaves(tree) {
  return tree.feature ? [...leaves(tree.le), ...leaves(tree.gt)] : [tree.plan];
}
// For permutation controls, request every possible response of a fresh
// tree at its own first assignment. Other arms need only the choice made.
function requests(models) {
  const arms = Object.values(models).flatMap((m) => Object.entries(m));
  const firsts = [...new Set(arms.map(([, arm]) => arm.first))].sort(byId);
  function requested(first, early, late) {
    const ids = new Set();
    for (const [name, arm] of arms) {
      if (arm.first !== first) continue;
      if (name === "fresh" || name === "joint") for (const j of leaves(arm.tree)) ids.add(j);
      else ids.add(correct(name, arm, early, late));
    }
    return [...ids].sort(byId);
  }
  return [firsts, requested];
}
module.exports = { FROZEN, validate, assess, train, correct, requests };
