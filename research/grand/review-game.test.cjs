const test = require("node:test");
const assert = require("node:assert/strict");
const { Campaign } = require("../../docs/grand/engine.js");
const adaptive = require("./adaptive.cjs");
const { continuationSeed } = require("./continuations.cjs");
const {
  REVIEW_TURNS,
  ACTIONS,
  FEATURES,
  playAll,
  playLive,
  priorities,
  reviewFeatures,
} = require("./review-game.cjs");

const seed = 141001;
const futureSeed = continuationSeed(seed, 0, "review-game-tests");

test("turn 29 leaves reproduce the original public selector benchmark with paired future randomness", () => {
  assert.deepEqual(REVIEW_TURNS, [29, 38, 47]);
  assert.deepEqual(ACTIONS, ["farm", "ridge29", "east29", "ridge38", "east38", "ridge47", "east47"]);
  const options = { seed, futureSeed, switchTurn: 17 };
  const r = playAll({ ...options, opponent: "east" });
  const earlier = adaptive.playAll({ ...options, opponent: "pivot_east" });
  assert.equal(r.outcomes.length, 7);
  for (const [i, v] of earlier.entries()) {
    assert.deepEqual(r.outcomes[i], {
      winner: v.winner,
      score: v.score,
      margin: v.margin,
      lostOrg: !v.standing,
      turns: v.turns,
      orders: v.orders,
      empty: v.empty,
    });
  }
  for (const key of FEATURES) assert.equal(r.views[0][key], earlier[0].features["t29_" + key]);
});

test("every delayed action agrees with its unbranched live replay, including nested future streams", () => {
  const job = {
    seed: 141002,
    opponent: "rear",
    switchTurn: 29,
    futureSeed: continuationSeed(141002, 1, "review-game-tests"),
  };
  const r = playAll(job);
  for (const [i, action] of ACTIONS.entries()) {
    const stop = action === "farm" ? 47 : Number(action.slice(-2));
    const seen = [];
    const live = playLive(job, (turn, history) => {
      seen.push(turn);
      assert.deepEqual(history, r.views.slice(0, seen.length));
      for (const view of history) {
        assert.deepEqual(Object.keys(view), FEATURES);
        assert(Object.values(view).every(Number.isFinite));
      }
      if (turn < stop) return "wait";
      return action === "farm" ? "farm" : action.slice(0, -2);
    });
    assert.deepEqual(
      seen,
      REVIEW_TURNS.filter((turn) => turn <= stop),
    );
    assert.equal(live.action, action);
    assert.deepEqual(live.outcome, r.outcomes[i]);
    assert(live.outcome.orders <= 4 * (live.outcome.turns - live.outcome.empty));
  }
  assert.deepEqual(playLive(job, () => "farm").outcome, r.outcomes[0]);
});

test("a switch issued on turn 47 cannot change earlier or simultaneous observations", () => {
  const histories = [];
  for (const opponent of ["staff", "rear", "east", "screen", "reinforce"]) {
    playLive({ seed: 141003, opponent, switchTurn: 47 }, (turn, history) => {
      if (turn < 47) return "wait";
      histories.push(history);
      return "ridge";
    });
  }
  assert.equal(histories.length, 5);
  for (const views of histories) assert.deepEqual(views, histories[0]);
});

test("both reactive policies act on fresh Coalition reports and skip pending or broken corps", () => {
  const v = new Campaign({ seed: 141004 }).view(1);
  const target = v.goals[1].i;
  const left = v.corps.find((c) => c.number === 5);
  const horse = v.corps.find((c) => c.number === 6);
  v.units.find((u) => u.c === left.id).i = target + 1;
  v.units.find((u) => u.c === horse.id).i = target + 2;
  horse.pending = { mode: "hold", target: -1 };
  v.contacts = [{ i: target, turn: v.turn }];
  const reinforce = priorities(v, "reinforce");
  assert.equal(reinforce.length, 3);
  assert(reinforce.every((o) => o.c !== horse.id && o.mode === "march" && o.target === target));
  assert.deepEqual(priorities(v, "screen"), [{ c: left.id, mode: "screen", target }]);
  v.contacts[0].turn--;
  for (const id of ["reinforce", "screen"]) assert.deepEqual(priorities(v, id), []);
  v.contacts[0].turn++;
  v.strategy.armies.find((a) => a.name === left.army).brokenAt = v.turn;
  for (const id of ["reinforce", "screen", "rear", "east"]) assert.deepEqual(priorities(v, id), []);
});

test("later public features preserve contact ages and exclude hidden hints", () => {
  const v = new Campaign({ seed: 141005 }).view(0);
  v.turn = 38;
  v.contacts = [
    { i: v.goals[2].i, turn: 38, type: "horse" },
    { i: v.goals[1].i, turn: 37, type: "horse" },
  ];
  const f = reviewFeatures(v);
  assert.equal(f.east_near, 1);
  assert.equal(f.farm_near, 0);
  assert.equal(f.horse, 1);
  assert.equal(f.stale, 1);
  assert.deepEqual(reviewFeatures({ ...v, seed: 42, opponent: "staff", futureSeed: 777, corps: [] }), f);
  assert.throws(() => reviewFeatures({ ...v, turn: 30 }), /review/);
  assert.throws(() => reviewFeatures({ ...v, side: 1 }), /French/);
});

test("reject invalid jobs, unreadable decisions and waiting beyond the final review", () => {
  for (const bad of [
    { seed: -1 },
    { futureSeed: 2 ** 32 },
    { opponent: "missing" },
    { switchTurn: 48 },
    { switchTurn: 0 },
  ]) {
    assert.throws(() => playAll({ seed, ...bad }));
  }
  assert.throws(() => playLive({ seed }, () => "later"), /turn 29/);
  assert.throws(() => playLive({ seed }, () => "wait"), /turn 47/);
});
