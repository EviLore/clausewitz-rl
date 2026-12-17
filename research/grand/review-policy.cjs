// Learn a single irrevocable revision from public views on the waiting path.
// Each score is the final engine verdict after executing that choice at that turn.
const { createHash } = require("node:crypto");
const { REVIEW_TURNS: TURNS, PLANS, FEATURES } = require("./review-game.cjs");

const FOLDS = 4;
const ACTIONS = [...PLANS, "wait"]; // Prefer acting now when the return ties.
const FIELDS = [...FEATURES].sort();
const EPS = 1e-9;

function validate(rows) {
  if (!Array.isArray(rows) || !rows.length || !rows.every((row) => row.split === "fit"))
    throw Error("Only fit rows may train the policies");
  if (new Set(rows.map((row) => row.seed)).size < FOLDS)
    throw Error("Need at least four distinct fit seeds");
  for (const row of rows) {
    if (!Number.isSafeInteger(row.seed)) throw Error("Invalid fit seed");
    for (const t of TURNS) {
      const view = row.features?.[t];
      if (
        !view ||
        Object.keys(view).length !== FIELDS.length ||
        !FIELDS.every((key) => Object.hasOwn(view, key) && Number.isFinite(view[key]))
      )
        throw Error("Expected a complete public view at turn " + t);
      const scores = row.scores?.[t];
      if (
        !Array.isArray(scores) ||
        scores.length !== PLANS.length ||
        !PLANS.every((_, i) => Number.isFinite(scores[i]) && scores[i] >= 0 && scores[i] <= 1)
      )
        throw Error("Invalid terminal scores at turn " + t);
      if (scores[0] !== row.scores[TURNS[0]][0]) throw Error("Farm must be the shared waiting path");
    }
  }
}

// A fold retains all opponents and future draws of each prefix seed. The
// hash avoids aliasing a periodic assignment of opponent switches to seeds.
function folds(rows) {
  const order = [...new Set(rows.map((r) => r.seed))]
    .map((seed) => [
      seed,
      createHash("sha256")
        .update("review-fold-v1/" + seed)
        .digest(),
    ])
    .sort((a, b) => Buffer.compare(a[1], b[1]));
  const k = Math.min(FOLDS, order.length);
  const group = new Map(order.map(([seed], i) => [seed, i % k]));
  return Array.from({ length: k }, (_, i) => ({
    train: rows.filter((r) => group.get(r.seed) !== i),
    held: rows.filter((r) => group.get(r.seed) === i),
  }));
}

function best(values) {
  const max = Math.max(...values);
  return values.findIndex((v) => v >= max - EPS);
}

function tree(rows, t, waitScores) {
  const examples = rows.map((r) => ({
    x: r.features[t],
    y: waitScores ? [...r.scores[t], waitScores.get(r)] : r.scores[t],
  }));
  return returnTree(examples, ACTIONS);
}

function returnTree(examples, actions) {
  const minLeaf = Math.max(2, Math.ceil(examples.length / 10));
  // Greedy depth-two return tree, shared across fixed and sequential policies.
  // Break equal split gains by field name, then by increasing threshold.
  function grow(group, depth) {
    const sums = group[0].y.map((_, i) => group.reduce((s, r) => s + r.y[i], 0));
    const leaf = { plan: actions[best(sums)] };
    if (!depth || group.length < 2 * minLeaf) return leaf;
    let high = Math.max(...sums),
      feature,
      threshold;
    for (const key of FIELDS) {
      const sorted = group.slice().sort((a, b) => a.x[key] - b.x[key]);
      const left = sums.map(() => 0),
        right = sums.slice();
      for (let j = 1; j < sorted.length; j++) {
        const prev = sorted[j - 1];
        prev.y.forEach((v, i) => {
          left[i] += v;
          right[i] -= v;
        });
        const a = prev.x[key],
          b = sorted[j].x[key];
        if (j < minLeaf || sorted.length - j < minLeaf || a === b) continue;
        const total = Math.max(...left) + Math.max(...right);
        if (total > high + EPS) {
          high = total;
          feature = key;
          threshold = (a + b) / 2;
        }
      }
    }
    if (!feature) return leaf;
    return {
      feature,
      threshold,
      le: grow(
        group.filter((r) => r.x[feature] <= threshold),
        depth - 1,
      ),
      gt: grow(
        group.filter((r) => r.x[feature] > threshold),
        depth - 1,
      ),
    };
  }
  return grow(examples, 2);
}

function choose(node, features) {
  return chooseAction(node, features, ACTIONS);
}

function chooseAction(node, features, actions) {
  while (node.feature) {
    const key = node.feature;
    if (!FIELDS.includes(key) || !Number.isFinite(features[key]))
      throw Error("Invalid public feature " + key);
    node = features[key] <= node.threshold ? node.le : node.gt;
  }
  if (!actions.includes(node.plan)) throw Error("Invalid review action");
  return node.plan;
}

function realizedReturn(policy, row, start) {
  for (let i = start; i < TURNS.length; i++) {
    const t = TURNS[i];
    const action = choose(policy[t], row.features[t]);
    if (action !== "wait") return row.scores[t][PLANS.indexOf(action)];
  }
  throw Error("Cannot wait past the final review");
}

function backward(rows, start) {
  const t = TURNS[start];
  if (start === TURNS.length - 1) return { [t]: tree(rows, t) };
  const waitScores = new Map();
  for (const { train, held } of folds(rows)) {
    // Refit the entire suffix, including its inner folds. Otherwise a held
    // seed could influence its own successor through another row's wait label.
    const next = backward(train, start + 1);
    for (const row of held) waitScores.set(row, realizedReturn(next, row, start + 1));
  }
  return { [t]: tree(rows, t, waitScores), ...backward(rows, start + 1) };
}

function fit(rows) {
  validate(rows);
  const fixed = {},
    fixedCV = {};
  const splits = folds(rows);
  for (const t of TURNS) {
    let total = 0;
    for (const { train, held } of splits) {
      const model = tree(train, t);
      for (const r of held) total += r.scores[t][PLANS.indexOf(choose(model, r.features[t]))];
    }
    fixedCV[t] = total / rows.length;
    fixed[t] = tree(rows, t);
  }
  const fixedTurn = TURNS[best(TURNS.map((t) => fixedCV[t]))]; // Earliest tie.
  return { folds: FOLDS, fixedTurn, fixedCV, fixed, sequential: backward(rows, 0) };
}

module.exports = { fit, choose, TURNS, PLANS, FOLDS, folds, returnTree, chooseAction };
