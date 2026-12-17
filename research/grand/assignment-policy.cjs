// One first assignment across every game. The only learned decision during
// play is the second assignment, given one view from the permitted date.
const { FEATURES } = require("./review-game.cjs");
const { FOLDS, folds, returnTree, chooseAction } = require("./review-policy.cjs");

// I Corps is the row and Guard the column, each in farm / ridge / east order.
const ALL = Array.from({ length: 9 }, (_, i) => i);
const JOINT = [0, 4, 8];

function validView(view) {
  return (
    view &&
    Object.keys(view).length === FEATURES.length &&
    FEATURES.every((k) => Object.hasOwn(view, k) && Number.isFinite(view[k]))
  );
}

function validate(rows) {
  if (!Array.isArray(rows) || !rows.length || !rows.every((r) => r?.split === "fit"))
    throw Error("Only fit rows may train the policies");
  for (const r of rows) {
    if (!Number.isSafeInteger(r.seed) || r.seed < 0 || r.seed > 0xffffffff)
      throw Error("Invalid opening seed");
    if (
      !validView(r.early) ||
      !Array.isArray(r.late) ||
      r.late.length !== ALL.length ||
      !ALL.every((i) => validView(r.late[i]))
    )
      throw Error("Expected the early public view and one late public view per assignment");
    if (
      !Array.isArray(r.scores) ||
      r.scores.length !== ALL.length ||
      !ALL.every(
        (i) =>
          Array.isArray(r.scores[i]) &&
          r.scores[i].length === ALL.length &&
          ALL.every((j) => [0, 0.5, 1].includes(r.scores[i][j])),
      )
    )
      throw Error("Expected a 9 by 9 matrix of terminal scores");
  }
  if (new Set(rows.map((r) => r.seed)).size < FOLDS)
    throw Error("Need at least four distinct fit seeds");
}

function predict(policy, view) {
  if (policy.tree) return chooseAction(policy.tree, view, ALL);
  if (!ALL.includes(policy.second)) throw Error("Invalid correction assignment");
  return policy.second;
}

function fixedSchedule(rows, ids, keep = false) {
  let best = -1,
    policy;
  // Strict improvement gives ties to the lowest first, then second, ID.
  for (const first of ids) {
    for (const second of keep ? [first] : ids) {
      const total = rows.reduce((sum, r) => sum + r.scores[first][second], 0);
      if (total > best) {
        best = total;
        policy = { first, second };
      }
    }
  }
  return policy;
}

const current = (r, first) => r.late[first];
const opening = (r) => r.early;

function selector(rows, first, ids, view) {
  return returnTree(
    rows.map((r) => ({ x: view(r, first), y: ids.map((j) => r.scores[first][j]) })),
    ids,
  );
}

function conditional(rows, splits, ids, view) {
  const cv = {};
  let first = ids[0];
  for (const i of ids) {
    let total = 0;
    for (const { train, held } of splits) {
      const tree = selector(train, i, ids, view);
      for (const r of held) {
        // A held opening contributes the realized return of the predicted
        // correction. Its siblings and other possible paths are held too.
        const second = chooseAction(tree, view(r, i), ids);
        total += r.scores[i][second];
      }
    }
    cv[i] = total / rows.length;
    if (cv[i] > cv[first]) first = i;
  }
  return { first, tree: selector(rows, first, ids, view), cv };
}

function fit(rows) {
  validate(rows);
  const splits = folds(rows);
  const fresh = conditional(rows, splits, ALL, current);
  const blind = conditional(rows, splits, ALL, opening);
  return {
    fixed: fixedSchedule(rows, ALL),
    fresh,
    blind,
    // Holding the first assignment fixed isolates the value of the later
    // observation, even when the optimized blind strategy starts elsewhere.
    blindSameFirst: {
      first: fresh.first,
      tree: selector(rows, fresh.first, ALL, opening),
      cv: blind.cv,
    },
    joint: conditional(rows, splits, JOINT, current),
    jointFixed: fixedSchedule(rows, JOINT),
    uncorrected: fixedSchedule(rows, ALL, true),
  };
}

module.exports = { fit, predict };
