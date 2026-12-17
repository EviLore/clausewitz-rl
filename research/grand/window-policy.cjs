// Learn which of two fixed destination rules to use. The alternatives in the
// timing comparison are identical to those used by the scheduled controls.
const { FEATURES, PLANS } = require("./review-game.cjs");
const { FOLDS, folds, returnTree, chooseAction } = require("./review-policy.cjs");

const DECISIONS = ["act", "wait"]; // Ties favor acting immediately.
const ACTIONS = [...PLANS, ...DECISIONS];

function validate(rows, lateIndex) {
  if (!Array.isArray(rows) || !rows.length || !rows.every((r) => r?.split === "fit"))
    throw Error("Only fit rows may train the policies");
  const count = rows[0].views?.length;
  if (!Number.isInteger(lateIndex) || !(lateIndex >= 1 && lateIndex < count))
    throw Error("Expected a later review index");
  if (new Set(rows.map((r) => r.seed)).size < FOLDS)
    throw Error("Need at least four distinct fit seeds");
  for (const row of rows) {
    if (!Number.isSafeInteger(row.seed)) throw Error("Invalid fit seed");
    if (
      !Array.isArray(row.views) ||
      row.views.length !== count ||
      !Array.isArray(row.scores) ||
      row.scores.length !== count
    )
      throw Error("Each review must have a view and terminal scores");
    for (let i = 0; i < count; i++) {
      const view = row.views[i],
        scores = row.scores[i];
      if (
        !view ||
        Object.keys(view).length !== FEATURES.length ||
        !FEATURES.every((key) => Object.hasOwn(view, key) && Number.isFinite(view[key]))
      )
        throw Error("Expected a complete public view");
      if (
        !Array.isArray(scores) ||
        scores.length !== PLANS.length ||
        !PLANS.every((_, j) => [0, 0.5, 1].includes(scores[j]))
      )
        throw Error("Invalid terminal scores");
    }
  }
}

function choose(tree, view) {
  return chooseAction(tree, view, ACTIONS);
}

function selector(rows, time, observation = time) {
  return returnTree(
    rows.map((r) => ({ x: r.views[observation], y: r.scores[time] })),
    PLANS,
  );
}

function fit(rows, lateIndex) {
  validate(rows, lateIndex);
  const times = Array.from(rows[0].views.keys());
  const totals = times.map(() => 0);
  const examples = [];
  // Hold out each seed with every opponent and future draw. A gate example
  // receives only the realized scores of the two held-out destination choices.
  for (const { train, held } of folds(rows)) {
    const rules = times.map((t) => selector(train, t));
    for (const r of held) {
      const earned = rules.map((rule, t) => {
        const plan = choose(rule, r.views[t]);
        const score = r.scores[t][PLANS.indexOf(plan)];
        totals[t] += score;
        return score;
      });
      examples.push({ x: r.views[0], y: [earned[0], earned[lateIndex]] });
    }
  }
  const cv = totals.map((total) => total / rows.length);
  return {
    scheduled: times.map((t) => selector(rows, t)),
    // Optimized for late execution, given only the early observation.
    blind: selector(rows, lateIndex, 0),
    gate: returnTree(examples, DECISIONS),
    cv,
    bestIndex: cv.indexOf(Math.max(...cv)),
    lateIndex,
  };
}

module.exports = { fit, choose };
