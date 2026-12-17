// An irreversible choice on 47, or nine turns on the ridge followed by
// another choice on 56. Both scheduled baselines use the gate's own trees.
const { FEATURES } = require("./review-game.cjs");
const { FOLDS, folds, returnTree, chooseAction } = require("./review-policy.cjs");
const { score } = require("./assignment-screen.cjs");

const PLANS = ["farm", "ridge"];
const TIMING = ["act", "wait"];
const TURNS = [47, 56];

function checkView(view) {
  if (
    !view ||
    Object.keys(view).length !== FEATURES.length ||
    !FEATURES.every((k) => Object.hasOwn(view, k) && Number.isFinite(view[k]))
  )
    throw Error("Expected exactly ten public review features");
}

// The second experiment supplies only six columns. Their order breaks
// equal improvements in favor of current counts, then changes since 43.
const DENSITY = [
  "farm_near",
  "ridge_near",
  "farmMinusRidge",
  "farmChange",
  "ridgeChange",
  "balanceChange",
];
function density(view, first) {
  checkView(first);
  const farm = view.farm_near,
    ridge = view.ridge_near;
  const df = farm - first.farm_near,
    dr = ridge - first.ridge_near;
  return [farm, ridge, farm - ridge, df, dr, df - dr];
}

// returnTree enumerates the original ten field names in sorted order.
// Use that order as temporary columns. Restore the true feature names
// before exporting any density model so its splits are interpretable.
const COLUMNS = [...FEATURES].sort();
function project(view, first) {
  const values = density(view, first);
  return Object.fromEntries(COLUMNS.map((k, i) => [k, values[i] ?? 0]));
}
function labelDensity(node) {
  if (!node.feature) return node;
  return {
    feature: DENSITY[COLUMNS.indexOf(node.feature)],
    threshold: node.threshold,
    le: labelDensity(node.le),
    gt: labelDensity(node.gt),
  };
}

function choose(tree, view, first, actions) {
  checkView(view);
  if (tree.density) {
    const values = density(view, first);
    while (tree.feature) {
      const i = DENSITY.indexOf(tree.feature);
      if (i < 0) throw Error("Invalid density feature");
      tree = values[i] <= tree.threshold ? tree.le : tree.gt;
    }
  }
  return chooseAction(tree, view, actions);
}
const chooseGate = (tree, view, first) => choose(tree, view, first, TIMING);
const choosePlan = (tree, view, first) => choose(tree, view, first, PLANS);

function examples(rows, useDensity) {
  const split = rows?.[0]?.split;
  if (
    !Array.isArray(rows) ||
    !["fit", "replicate"].includes(split) ||
    rows.some((r) => r?.split !== split)
  )
    throw Error("Expected a single training panel");
  if (new Set(rows.map((r) => r.seed)).size < FOLDS) throw Error("Need at least four opening seeds");
  return rows.map(({ seed, views, outcomes }) => {
    if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) throw Error("Invalid opening seed");
    const x = {},
      y = {};
    for (const t of TURNS) {
      checkView(views?.[t]);
      x[t] = useDensity ? project(views[t], views[43]) : views[t];
      y[t] = ["farm" + t, "ridge"].map((key) => {
        const result = outcomes?.[key];
        if (![-1, 0, 1].includes(result?.winner)) throw Error("Invalid terminal outcome for " + key);
        return score(result);
      });
    }
    return { seed, x, y };
  });
}

function selector(rows, t, observe = t) {
  return returnTree(
    rows.map((row) => ({ x: row.x[observe], y: row.y[t] })),
    PLANS,
  );
}

function learn(rows, useDensity) {
  const sample = examples(rows, useDensity);
  const gate = [],
    cv = { 47: 0, 56: 0 };
  for (const { train, held } of folds(sample)) {
    const rules = TURNS.map((t) => selector(train, t));
    for (const row of held) {
      // The two labels are realized payoffs of decisions trained without
      // any opponent or continuation from this opening.
      const y = TURNS.map((t, i) => {
        const plan = chooseAction(rules[i], row.x[t], PLANS);
        const payoff = row.y[t][PLANS.indexOf(plan)];
        cv[t] += payoff;
        return payoff;
      });
      gate.push({ x: row.x[47], y });
    }
  }
  for (const t of TURNS) cv[t] /= sample.length;
  const finish = (tree) => (useDensity ? { ...labelDensity(tree), density: true } : tree);
  return {
    scheduled: { 47: finish(selector(sample, 47)), 56: finish(selector(sample, 56)) },
    blind: finish(selector(sample, 56, 47)),
    gate: finish(returnTree(gate, TIMING)),
    cv,
    fixedTurn: cv[47] >= cv[56] ? 47 : 56,
  };
}
const fit = (rows) => learn(rows, false);
const fitDensity = (rows) => learn(rows, true);
module.exports = { fit, fitDensity, chooseGate, choosePlan };
