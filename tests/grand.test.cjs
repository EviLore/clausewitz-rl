const test = require("node:test");
const assert = require("node:assert/strict");
const { Campaign, active } = require("../docs/grand/engine.js");
const { Atlas, sites } = require("../docs/grand/atlas.js");

test("odd-row geometry, boundary cases and optimal routes", () => {
  const m = new Atlas("leipzig", 64, 40, 18);
  assert.throws(() => new Atlas("leipzig", 12, 64, 0));
  assert.throws(() => new Campaign({ site: "unknown" }));
  for (let i = 0; i < m.n; i++) {
    assert.equal(m.at(...m.xy(i)), i);
    for (const j of m.ns[i]) {
      assert.equal(m.dist(i, j), 1);
      assert.ok(m.ns[j].includes(i));
    }
  }
  for (const rain of [false, true]) {
    const target = m.goal[1].i,
      f = m.field(target, rain);
    for (const { i } of m.goal) {
      const path = m.path(i, target, rain);
      assert.equal(path.at(-1), target);
      assert.equal(
        path.slice(1).reduce((sum, j) => sum + m.price(j, rain), 0),
        f[i],
      );
      for (const j of path) assert.ok(m.tiles[j].cost);
    }
  }
});

function checkBoard(g) {
  const live = g.units.filter(active);
  assert.equal(g.occ.filter((id) => id !== -1).length, live.length);
  for (const u of live) {
    assert.equal(g.occ[u.i], u.id);
    assert.ok(g.map.tiles[u.i].cost);
    assert.ok(u.morale >= 0 && u.morale <= 100 && u.fatigue >= 0 && u.fatigue <= 100);
  }
}
for (const site of Object.keys(sites)) {
  test(site + " works at every campaign scale", () => {
    for (const width of [24, 32, 48, 64, 80, 96, 128]) {
      const g = new Campaign({ site, width, seed: 1 });
      assert.ok(g.hq.every((i) => g.map.tiles[i].cost));
      assert.equal(new Set(g.goals.map((o) => o.i)).size, 5);
      checkBoard(g);
      for (const goal of g.goals) {
        const d = g.map.field(goal.i);
        for (const u of g.units.filter(active)) assert.notEqual(d[u.i], 65535);
      }
      for (let t = 0; t < 3; t++) {
        g.delegate(0);
        g.delegate(1);
        g.step();
        checkBoard(g);
      }
    }
  });
  test(site + " reproducible through arrivals, save, reload and victory", () => {
    const g = new Campaign({ site, seed: 37 });
    assert.equal(g.units.length, site === "waterloo" ? 107 : 96);
    assert.equal(g.team(0).length, site === "waterloo" ? 41 : 36);
    while (g.turn < 19) {
      g.delegate(0);
      g.delegate(1);
      g.step();
    }
    g.delegate(0);
    const h = Campaign.restore(JSON.parse(JSON.stringify(g.save())));
    assert.deepEqual(g.view(0), h.view(0));
    while (!g.done) {
      for (const game of [g, h]) {
        game.delegate(0);
        game.delegate(1);
        game.step();
      }
      checkBoard(g);
      assert.ok(g.turn <= g.map.spec.limit);
      for (const c of g.corps.filter((c) => c.due === g.turn))
        assert.equal(g.members(c.id).length, c.ids.length);
    }
    assert.deepEqual(g.save(), h.save());
    assert.throws(() => g.step());
  });
}

test("command limit, overrides, and no mutation after invalid input", () => {
  const g = new Campaign();
  for (let c = 0; c < 5; c++) g.plan(0, { c, mode: "hold" });
  const state = g.save();
  for (const o of [
    { c: 5, mode: "rally" },
    { c: 1, mode: "press", target: 99999 },
    { c: 8, mode: "hold" },
    { c: 1, unit: 0, mode: "hold" },
    { c: 1, mode: "march", target: g.map.tiles.findIndex((t) => !t.cost) },
  ]) {
    assert.throws(() => g.plan(0, o));
    assert.deepEqual(g.save(), state);
  }
  g.step();
  g.plan(0, { c: 0, mode: "march", target: g.goals[1].i });
  g.plan(0, { c: 0, unit: 0, mode: "hold" });
  const before = g.units[0].i;
  g.step();
  assert.equal(g.units[0].i, before);
  g.plan(0, { c: 0, mode: "rally" });
  g.step();
  assert.equal(g.units[0].order, null);
});

test("fog, report age, delayed dispatch and separate observations", () => {
  const g = new Campaign({ site: "austerlitz" });
  assert.deepEqual(g.view(0).contacts, []);
  g.plan(1, { c: 8, mode: "hold" });
  assert.deepEqual(g.view(0).orders, []);
  const u = g.units[0],
    origin = u.i;
  g.plan(0, { c: 0, mode: "march", target: g.goals[1].i });
  g.step();
  assert.equal(u.i, origin);
  assert.equal(g.corps[0].pending.mode, "march");
  g.step();
  assert.notEqual(u.i, origin);
  const enemy = g.team(1).at(-1),
    home = enemy.i;
  g.relocate(
    enemy,
    g.map.ns[u.i].find((i) => g.occ[i] === -1 && g.map.tiles[i].cost),
  );
  g.refresh();
  const report = g.view(0).contacts.find((x) => x.id === enemy.id);
  assert.ok(report);
  assert.equal(report.order, undefined);
  g.relocate(enemy, home);
  g.refresh();
  assert.equal(g.memory[0][enemy.id], undefined); // freshly observed empty hex
  const far = g.map.tiles.findIndex(
    (t, i) => t.cost && g.occ[i] === -1 && !g.sight[0][i] && g.map.dist(home, i) > 4,
  );
  report.i = far;
  g.memory[0][enemy.id] = { ...report };
  g.turn += 4;
  g.refresh();
  assert.deepEqual(g.memory[0][enemy.id], report);
  g.turn++;
  g.refresh();
  assert.equal(g.memory[0][enemy.id], undefined);
});

test("decision lab plays both continuations from the same unmodified save", () => {
  const makeProbe = require("../docs/grand/probe.js");
  const probe = makeProbe("waterloo", 9, 0);
  const state = probe.g.save();
  const returns = (i) => probe.run(probe.options[i]).map((t) => t.reward);
  assert.deepEqual(returns(0), [-1, 1]);
  assert.deepEqual(returns(2), [1, -1]);
  assert.deepEqual(probe.g.save(), state);
});

test("Waterloo uses a fixed north-up field and bounded landmark snapping at all presets", () => {
  const { Waterloo } = require("../docs/grand/atlas.js");
  for (const width of [24, 26, 32, 48, 64, 80, 96, 128]) {
    const m = new Atlas("waterloo", width, width, 1);
    assert.deepEqual(m.tiles, new Atlas("waterloo", width, width, 99).tiles);
    assert.equal(m.geo.pitch, 5600 / width);
    assert.equal(m.rivers.length, 0);
    for (const [name, ll] of Object.entries(Waterloo.landmarks)) {
      const [x, y] = Waterloo.local(ll),
        [a, b] = m.geo.metres(m.geo.sites[name]);
      assert.ok(Math.hypot(x - a, y - b) <= m.geo.pitch / Math.sqrt(3) + 1e-6, name);
    }
  }
  const m = new Atlas("waterloo", 64, 64, 7);
  assert.equal(m.geo.sites["La Haye Sainte"], 1438);
  assert.equal(m.geo.sites.Hougoumont, 33 * 64 + 16);
  assert.equal(m.geo.sites.Papelotte, 19 * 64 + 48);
  const a = m.geo.locate([0, -650]),
    b = m.geo.locate([0, -1270]);
  assert.ok(m.disk(a, 14).includes(b));
  assert.ok(!m.visible(a, 14).includes(b));
  assert.ok(!m.visible(b, 14).includes(a));
  assert.ok(m.visible(a, 14).includes(m.ns[a][1]));
});

test("Waterloo starts occupied, changes ground condition and admits only the eastern reliefs", () => {
  const g = new Campaign();
  assert.equal(g.clock(), "11:30");
  assert.equal(g.clock(109), "20:30");
  assert.deepEqual(g.score, [3, 6]);
  assert.deepEqual(
    g.goals.slice(0, 3).map((o) => g.corps[g.units[g.occ[o.i]].c].name),
    ["Guards", "KGL", "Nassau"],
  );
  assert.deepEqual(
    ["France", "Anglo-Allied", "Prussia"].map((a) =>
      g.units.filter((u) => g.corps[u.c].army === a).reduce((t, u) => t + u.men, 0),
    ),
    [72000, 68000, 48000],
  );
  assert.ok(
    g.corps
      .filter((c) => c.due > 1)
      .every((c) => c.army === "Prussia" && g.map.geo.metres(c.origin)[0] > 2100),
  );
  assert.deepEqual(
    g.corps.filter((c) => c.due > 1).map((c) => g.clock(c.due)),
    ["16:30", "17:10", "18:00", "18:00"],
  );
  while (!g.done) {
    const t = g.turn;
    assert.equal(g.weather, t <= 30 ? "Damp" : "Fair");
    assert.equal(g.team(1).length, t < 61 ? 40 : t < 69 ? 46 : t < 79 ? 53 : 66);
    g.step();
    assert.deepEqual(g.score, [3, 6]);
  }
  assert.equal(g.turn, 108);
});

test("holding a district requires two consecutive majorities, not a race to a point", () => {
  const g = new Campaign(),
    goal = g.goals[4];
  assert.equal(goal.radius, 3);
  const v = g.team(1)[0];
  g.relocate(v, goal.i);
  assert.equal(g.controller(goal), 0);
  const history = Campaign.restore(g.save());
  assert.equal(history.controller(history.goals[4]), 1);
  assert.ok(!("challenge" in g.view(0).goals[4]));
  g.relocate(v, g.map.geo.sites.Hougoumont);
  assert.equal(g.controller(goal), 0);
  assert.equal(goal.challenge, 0);
});

test("reserve, main effort, timed execution, withdrawal and alternate outcomes", () => {
  const g = new Campaign(),
    target = g.goals[1].i;
  g.plan(0, { c: 0, mode: "reserve" });
  g.step();
  assert.ok(!g.advise(0).some((o) => o.c === 0));
  assert.ok(g.advise(0, target).every((o) => o.target === target));
  const before = g.members(0).map((u) => u.i);
  for (const c of [0, 1]) g.plan(0, { c, mode: "march", target, at: 5 });
  while (g.turn < 5) {
    g.step();
    assert.deepEqual(
      g.members(0).map((u) => u.i),
      before,
    );
  }
  const restored = Campaign.restore(g.save());
  for (const x of [g, restored]) {
    x.step();
    for (const c of [0, 1]) assert.equal(x.corps[c].order.target, target);
    assert.notDeepEqual(
      x.members(0).map((u) => u.i),
      before,
    );
    x.plan(0, { c: 0, mode: "withdraw", target: x.hq[0] });
    x.step();
    assert.equal(x.corps[0].order.mode, "withdraw");
    assert.ok(!x.advise(0).some((o) => o.c === 0));
  }
  assert.deepEqual(g.save(), restored.save());
  // The original staff-only win relied on the archived supply cutoff.
  const french = new Campaign({ edition: "strategic" });
  while (!french.done) {
    french.delegate(0);
    french.step();
  }
  assert.equal(french.winner, 0);
});

test("a supplied garrison can be relieved without changing ownership or duplicating units", () => {
  const g = new Campaign(),
    farm = g.goals[0],
    u = g.units[g.occ[farm.i]];
  const fresh = g.members(11)[0];
  g.relocate(
    fresh,
    g.map.ns[u.i].find((i) => g.occ[i] < 0),
  );
  u.hp = 40;
  fresh.order = { mode: "march", target: farm.i };
  u.supplied = false;
  g.relieve();
  assert.equal(g.occ[farm.i], u.id);
  u.supplied = true;
  g.relieve();
  assert.equal(g.occ[farm.i], fresh.id);
  assert.equal(u.order.mode, "rally");
  assert.equal(farm.owner, 1);
  checkBoard(g);
});

test("historical timetable uses only legal live commands and never edits the result", () => {
  const { Waterloo } = require("../docs/grand/atlas.js");
  for (const width of [24, 64, 128]) {
    const g = new Campaign({ width });
    while (!g.done) {
      const phase = Waterloo.phases.find((p) => p.turn === g.turn);
      const old = g.score.slice();
      g.historicalOrders(0);
      g.historicalOrders(1);
      assert.deepEqual(g.score, old);
      for (const s of [0, 1]) {
        assert.ok(g.plans[s].length <= g.capacity);
        for (const p of g.plans[s]) g.validate(s, p);
      }
      if (!phase) assert.deepEqual(g.plans, [[], []]);
      if (g.turn === 69) assert.ok(g.plans[1].some((o) => g.corps[o.c].name === "IV · B"));
      g.step();
      checkBoard(g);
    }
  }
});

test("v2 pilot checkpoints restore in isolation and reproduce the archived opening", () => {
  const g = new Campaign({ edition: "pilot" });
  const data = g.save();
  data.version = 2;
  delete data.config.edition;
  const old = Campaign.restore(data);
  assert.equal(old.pilot, true);
  assert.equal(old.units.length, 96);
  assert.equal(old.clock(), "11:00");
  assert.throws(() => old.historicalOrders(0));
  while (!old.done) {
    old.delegate(0);
    old.delegate(1);
    old.step();
  }
  assert.deepEqual(old.score, [553, 334]);
});

test("a friendly traffic jam admits a detour that initially leads away from the destination", () => {
  const g = new Campaign(),
    m = g.map;
  const u = g.units[0],
    dest = m.geo.sites["La Haye Sainte"],
    f = m.field(dest);
  const free = m.ns[u.i].filter((i) => f[i] < f[u.i] && g.occ[i] === -1);
  free.forEach((i, k) => g.relocate(g.units[10 + k], i));
  assert.ok(m.ns[u.i].filter((i) => f[i] < f[u.i]).every((i) => g.units[g.occ[i]].side === 0));
  const path = g.bypass(u, dest, f);
  assert.ok(path.length > 1 && f[path[0]] >= f[u.i] && f[path.at(-1)] < f[u.i]);
  assert.ok(path.every((i, k) => g.occ[i] < 0 && m.ns[k ? path[k - 1] : u.i].includes(i)));
  u.order = { mode: "march", target: dest };
  const start = u.i;
  g.advance(u);
  assert.notEqual(u.i, start);
  checkBoard(g);
});

test("the historical walkthrough can reach the central ridge with the last Guard group", () => {
  const g = new Campaign();
  let reached = false;
  while (!g.done) {
    g.historicalOrders(0);
    g.historicalOrders(1);
    g.step();
    if (g.turn > 91)
      for (const id of g.corps[5].ids.slice(-4)) {
        const u = g.units[id];
        if (active(u) && g.map.disk(u.i, 1).some((i) => g.map.tiles[i].crest)) reached = true;
      }
  }
  assert.equal(reached, true);
});

const Cohesion = require("../docs/grand/cohesion.js");

test("cohesion is private, reflects deployed strength and can recover before collapse", () => {
  const g = new Campaign();
  assert.deepEqual(
    g.view(0).strategy.armies.map((a) => a.name),
    ["France"],
  );
  assert.deepEqual(
    g.view(1).strategy.armies.map((a) => a.name),
    ["Anglo-Allied", "Prussia"],
  );
  const obs = g.view(0);
  obs.strategy.armies[0].cohesion = 0;
  assert.ok(g.armies.France.cohesion > 90);
  assert.equal(obs.strategy.result, null);
  const a = g.armies.France;
  function tick(hp) {
    for (const u of g.team(0)) u.hp = hp;
    g.step();
    return a.status;
  }
  assert.equal(tick(35), "critical");
  Cohesion.assess(g, false);
  assert.equal(a.critical, 1);
  assert.equal(tick(50), "wavering");
  assert.equal(a.critical, 0);
  assert.equal(tick(54), "wavering");
  assert.equal(tick(80), "steady");
  assert.equal(g.armies.Prussia.committed, 0);
  assert.equal(g.armies.Prussia.status, "expected");
  assert.equal(g.armies.Prussia.critical, 0);
  assert.ok(!g.view(1).messages.some((e) => e.text.includes("critical")));
});

test("local shock caps per turn, expires and disorder can rally", () => {
  const g = new Campaign(),
    u = g.team(0)[0],
    enemy = g.team(1)[0];
  const before = enemy.morale,
    morale = u.morale;
  Cohesion.propagate(g, Array(5).fill({ c: g.corps[u.c], i: u.i, men: u.men }));
  assert.equal(u.morale, morale - 18);
  assert.equal(enemy.morale, before);
  assert.equal(g.armies["Anglo-Allied"].shock, 0);
  const shock = g.armies.France.shock;
  assert.ok(shock > 0);
  g.step();
  assert.equal(g.armies.France.shock, shock * 0.7);
  Object.assign(u, { disorder: true, morale: 24, order: { mode: "rally", target: -1 } });
  assert.equal(Cohesion.ready(u), 0);
  g.advance(u);
  assert.ok(Cohesion.ready(u) > 0);
});

test("break cancels couriers, forces a retreat and survives a checkpoint", () => {
  const g = new Campaign();
  const u = g.team(0)[0];
  for (const v of g.team(0)) v.hp = 30;
  g.plan(0, { c: u.c, mode: "hold", at: 10 });
  g.step();
  assert.equal(g.armies.France.status, "critical");
  const h = Campaign.restore(g.save());
  for (const x of [g, h]) {
    x.step();
    assert.equal(x.armies.France.brokenAt, 2);
    assert.equal(x.corps[u.c].pending, null);
    assert.ok(x.team(0).every((v) => v.routed));
    assert.throws(() => x.plan(0, { c: u.c, mode: "hold" }), /unavailable/);
    assert.deepEqual(x.advise(0), []);
    const v = x.units[u.id];
    assert.equal(x.controller({ owner: 1, i: v.i }), 1);
    assert.equal(Cohesion.verdict(x).winner, 1);
    x.step();
    checkBoard(x);
  }
  assert.deepEqual(g.save(), h.save());
  const edge = g.map.tiles.findIndex(
    (t, i) => g.map.row(i) === g.map.h - 1 && t.cost && g.occ[i] === -1,
  );
  assert.ok(edge >= 0);
  g.relocate(u, edge);
  g.advance(u);
  assert.equal(u.i, -1);
  assert.ok(u.escaped && u.hp > 0);
  Cohesion.assess(g, false);
  assert.ok(g.armies.France.escaped > 0);
  assert.equal(g.armies.France.ready, 0);
});

test("coalition armies break independently and simultaneous collapse draws", () => {
  const g = new Campaign();
  for (const u of g.team(1)) u.hp = 25;
  g.step();
  g.step();
  assert.equal(g.armies["Anglo-Allied"].status, "broken");
  assert.equal(g.armies.Prussia.status, "expected");
  assert.equal(g.done, false);
  while (g.armies.Prussia.status === "expected") g.step();
  assert.equal(g.armies.Prussia.status, "steady");
  assert.ok(g.advise(1).length);
  assert.ok(Cohesion.calculate(g)[1].standing);
  for (const u of g.units.filter(active)) u.hp = 25;
  g.step();
  g.step();
  assert.equal(Cohesion.verdict(g).winner, -1);
  assert.equal(g.armies.Prussia.status, "broken");
  assert.equal(g.armies.France.status, "broken");
});

test("both sides need supply and local presence, with overlapping field strength counted once", () => {
  for (const side of [0, 1]) {
    const g = new Campaign();
    for (const u of g.units) u.supplied = false;
    const a = g.team(side)[0],
      b = g.team(1 - side)[0];
    const neighbor = g.map.ns[a.i].find((i) => g.occ[i] === -1 && g.map.tiles[i].cost);
    g.relocate(b, neighbor);
    a.supplied = b.supplied = true;
    a.men = 1000;
    b.men = 2100;
    g.goals = [a.i, neighbor].map((i, k) => ({ name: String(k), owner: side, value: 2, i }));
    const field = Cohesion.calculate(g)[side];
    assert.equal(field.control, 0);
    assert.equal(field.field, Math.round(Cohesion.ready(a)));
    b.men = 2000;
    assert.equal(Cohesion.calculate(g)[side].control, 4);
    a.supplied = false;
    assert.equal(Cohesion.calculate(g)[side].control, 0);
    assert.equal(Cohesion.calculate(g)[side].field, 0);
  }
});

test("archived v3 resumes flag scoring, strategic play can reverse a flag defeat", () => {
  const old = new Campaign({ edition: "control" }).save();
  old.config.edition = "campaign";
  old.version = 3;
  assert.equal(Campaign.restore(old).view(0).scoring, "final");
  const g = new Campaign({ seed: 1001, edition: "strategic" });
  while (!g.done) {
    for (const side of [0, 1]) g.historicalOrders(side);
    g.plans[1] = g.plans[1].filter((o) => g.corps[o.c].army !== "Prussia");
    g.step();
  }
  assert.deepEqual(g.score, [4, 5]);
  assert.equal(g.winner, 0);
  assert.deepEqual(
    g.result.sides.map((s) => s.control),
    [4, 2],
  );
  assert.deepEqual(g.view(1).strategy.result, g.result);
  assert.deepEqual(Campaign.restore(g.save()).view(0), g.view(0));
});

test("the archived strategic comparison uses legal orders and leaves the historical script intact", () => {
  const { Waterloo } = require("../docs/grand/atlas.js");
  const before = JSON.stringify(Waterloo.phases);
  for (const plan of [0, 1, 2]) {
    const g = new Campaign({ edition: "strategic" });
    let responses = 0;
    while (!g.done) {
      if (Waterloo.comparisonOrders(g, plan > 0, plan === 2)) responses++;
      for (const s of [0, 1]) {
        assert.ok(g.plans[s].length <= g.capacity);
        for (const o of g.plans[s]) g.validate(s, o);
      }
      g.step();
    }
    assert.equal(responses > 0, plan === 2);
    assert.equal(g.winner, plan === 1 ? 0 : 1);
    assert.equal(g.armies["Anglo-Allied"].status === "broken", plan === 1);
    assert.equal(g.armies.Prussia.status === "broken", false);
  }
  assert.equal(JSON.stringify(Waterloo.phases), before);
});

test("equal strategic scores draw and one standing side takes precedence over the flags", () => {
  const g = new Campaign();
  for (const u of g.units) u.supplied = false;
  assert.equal(Cohesion.verdict(g).winner, -1);
  assert.deepEqual(g.score, [3, 6]);
  for (const u of g.team(1)) u.hp = 20;
  g.step();
  g.step();
  assert.deepEqual(g.score, [3, 6]);
  assert.equal(Cohesion.verdict(g).winner, 0);
});

const Logistics = require("../docs/grand/logistics.js");
test("reserves drain once per turn, lower readiness gradually, then refill on reconnection", () => {
  const g = new Campaign(),
    u = g.team(0)[0],
    max = Logistics.rules.capacity;
  const full = Cohesion.ready(u);
  Logistics.provision(u, false, false);
  assert.equal(u.stock, max);
  Logistics.provision(u, false, true);
  assert.ok(Cohesion.ready(u) < full && Cohesion.ready(u) > full * 0.65);
  for (let i = 1; i < max; i++) {
    assert.equal(u.supplied, true);
    Logistics.provision(u, false, true);
  }
  assert.equal(u.supplied, false);
  assert.equal(u.stock, 0);
  Logistics.provision(u, true, true);
  assert.equal(u.stock, Logistics.rules.refill);
  assert.equal(u.supplied, true);
  for (let i = 0; i < max; i++) Logistics.provision(u, true, true);
  assert.equal(u.stock, max);
});

test("loss of either headquarters disrupts couriers, allows local recovery and relocates supply", () => {
  for (const side of [0, 1]) {
    const g = new Campaign(),
      h = g.commands[side],
      u = g.team(side)[0];
    const invader = g.team(1 - side)[0],
      old = invader.i;
    g.relocate(invader, h.hq);
    for (let i = 0; i < Logistics.rules.relocateTurns; i++) {
      g.step();
      assert.equal(h.status, "disrupted");
      assert.equal(g.supplySources(side).length, 0);
      assert.equal(u.connected, false);
      assert.equal(u.supplied, true);
      assert.equal(u.stock, Logistics.rules.capacity - i - 1);
      assert.equal(g.delay({ c: u.c, mode: "rally" }), 0);
      assert.equal(g.friction({ c: u.c, mode: "march" }), "command disrupted");
      assert.equal(g.view(1 - side).strategy.logistics.commands.length, 1);
      assert.equal(g.view(1 - side).strategy.logistics.commands[0].side, 1 - side);
      assert.ok(!g.view(1 - side).messages.some((e) => e.text.includes("Headquarters")));
      g.refresh();
      assert.equal(u.stock, Logistics.rules.capacity - i - 1);
    }
    const restored = Campaign.restore(g.save());
    for (const x of [g, restored]) x.step();
    assert.deepEqual(g.save(), restored.save());
    assert.equal(h.status, "relocated");
    assert.deepEqual(g.supplySources(side), [h.backup]);
    assert.ok(g.team(side).some((v) => v.connected));
    g.relocate(invader, old);
    g.step();
    assert.equal(h.status, "relocated");
    g.step();
    assert.equal(h.status, "normal");
    assert.equal(h.elapsed, 0);
    assert.deepEqual(g.supplySources(side), [h.hq]);
  }
});

test("a blocked rear base cannot resupply and command recovery requires consecutive clear turns", () => {
  const g = new Campaign(),
    h = g.commands[1],
    [a, b] = g.team(0);
  const old = a.i;
  g.relocate(a, h.hq);
  g.relocate(b, h.backup);
  for (let i = 0; i < Logistics.rules.capacity; i++) g.step();
  assert.equal(h.status, "isolated");
  assert.ok(g.team(1).every((u) => u.stock === 0 && !u.supplied));
  assert.equal(g.armies["Anglo-Allied"].brokenAt, null);
  g.relocate(a, old);
  g.step();
  assert.equal(h.clear, 1);
  g.relocate(a, h.hq);
  g.step();
  assert.equal(h.clear, 0);
  assert.equal(h.status, "isolated");
});

test("Prussian couriers remain independent and v4 saves retain the old rules", () => {
  const g = new Campaign();
  while (g.armies.Prussia.status === "expected") g.step();
  const c = g.corps.find((c) => c.army === "Prussia");
  g.relocate(g.team(0)[0], g.hq[1]);
  g.step();
  assert.equal(g.commands[1].status, "disrupted");
  assert.equal(Logistics.courier(g, c), c.origin);
  assert.ok(g.supplySources(1).includes(c.origin));
  const old = new Campaign({ edition: "strategic" }).save();
  old.config.edition = "campaign";
  old.version = 4;
  const legacy = Campaign.restore(old);
  assert.equal(legacy.config.edition, "strategic");
  assert.equal(legacy.view(1).strategy.logistics, undefined);
  assert.equal(new Campaign({ site: "leipzig", edition: "sustained" }).commands, undefined);
});

test("the default redirect no longer breaks the Allied army and the eastern opening needs no HQ disruption", () => {
  const w = require("../docs/grand/waterloo.js");
  for (const plan of ["redirect", "historical", "response"]) {
    const g = new Campaign();
    let disrupted = 0,
      orders = 0;
    while (!g.done) {
      if (plan === "redirect") w.comparisonOrders(g, true, false);
      else w.trialOrders(g, w.easternPlan, plan);
      orders += g.plans[0].length;
      g.step();
      if (g.commands[1].status !== "normal") disrupted++;
    }
    assert.equal(g.armies["Anglo-Allied"].brokenAt, null);
    assert.equal(g.winner, plan === "historical" ? 0 : 1);
    if (plan === "redirect") assert.ok(disrupted > 0);
    else {
      assert.equal(orders, 8);
      assert.equal(disrupted, 0);
    }
  }
});

test("archived v6 staff plans diverge only after the regrouping period and work through save and restore", () => {
  const w = require("../docs/grand/waterloo.js");
  const hold = new Campaign({ seed: 9002, edition: "sustained" });
  let capture = new Campaign({ seed: 9002, edition: "sustained" });
  const a = {},
    b = {};
  let detached = 0;
  while (!hold.done && !capture.done) {
    w.staffTrial(hold, "protect", "protect", a);
    w.staffTrial(capture, "recover", "protect", b);
    if (!b.France || capture.turn < b.France + 6) assert.deepEqual(capture.plans, hold.plans);
    for (const side of [0, 1]) {
      assert.ok(capture.plans[side].length <= capture.capacity);
      for (const o of capture.plans[side]) {
        capture.validate(side, o);
        assert.notEqual(o.target, capture.hq[1 - side]);
        if (side === 0 && o.unit != null && o.mode === "press") detached++;
      }
    }
    hold.step();
    capture.step();
    if (capture.turn === 34) capture = Campaign.restore(capture.save());
    assert.equal(capture.commands[1].status, "normal");
    assert.ok(capture.team(1).every((u) => u.supplied));
  }
  assert.ok(detached > 0);
  assert.equal(a.France, b.France);
  assert.equal(hold.winner, 1);
  assert.equal(capture.winner, 0);
  assert.ok(capture.score[0] > capture.score[1]);
  assert.ok(capture.result.sides[0].control > capture.result.sides[1].control);
  assert.ok(capture.result.sides[0].field > capture.result.sides[1].field);
});

test("four checks can be interrupted but must include the close, with each value counted once", () => {
  const goals = [1, 3, 4, 2].map((value, i) => ({ value, name: String(i) }));
  for (const side of [0, 1]) {
    const rows = Array.from({ length: 6 }, (_, i) => ({
      secured: [i % 2 || i === 0 ? side : -1, side, i < 5 ? side : -1, i >= 3 ? side : -1],
    }));
    assert.deepEqual(Cohesion.qualify(goals, rows, side), {
      counts: [4, 6, 5, 3],
      qualified: ["0", "1"],
      score: 4,
    });
    assert.equal(Cohesion.qualify(goals, rows.slice(-3), side).score, 0);
    assert.equal(Cohesion.qualify(goals, [], side).score, 0);
  }
});

test("neither ready strength nor flag values break a tie, and collapse outranks points", () => {
  const g = new Campaign();
  for (const u of g.units) u.supplied = false;
  const a = g.team(0)[0];
  a.supplied = true;
  g.goals = [
    { i: a.i, name: "A", value: 2, owner: 0 },
    { i: g.team(1)[0].i, name: "B", value: 2, owner: 1 },
  ];
  g.window = Array.from({ length: 6 }, (_, i) => ({ turn: 103 + i, secured: [0, 1] }));
  const result = Cohesion.verdict(g);
  assert.ok(result.sides[0].field > result.sides[1].field);
  assert.notEqual(g.score[0], g.score[1]);
  assert.equal(result.winner, -1);
  for (const r of g.window) r.secured[1] = -1;
  assert.equal(Cohesion.verdict(g).winner, 0);
  g.armies.France.brokenAt = 108;
  assert.equal(Cohesion.verdict(g).winner, 1);
  for (const army of Object.values(g.armies)) army.brokenAt = 108;
  assert.equal(Cohesion.verdict(g).winner, -1);
});

test("live support shows the player's own claim even when hidden opposition denies it", () => {
  const g = new Campaign();
  const a = g.team(0)[0],
    b = g.team(1)[0];
  for (const u of g.units) u.supplied = false;
  g.relocate(
    b,
    g.map.ns[a.i].find((i) => g.occ[i] === -1 && g.map.tiles[i].cost),
  );
  a.supplied = b.supplied = true;
  b.men = 10 * a.men;
  g.goals = [{ name: "A", i: a.i, owner: 0, value: 1 }];
  g.turn = 103;
  Cohesion.record(g);
  assert.equal(g.window[0].secured[0], -1);
  for (const side of [0, 1]) {
    const s = g.view(side).strategy;
    assert.deepEqual(s.victory.observations, [{ turn: 103, supported: [side === 0] }]);
    assert.equal(s.result, null);
    assert.equal(s.rules.strengthPerPoint, undefined);
  }
});

test("all campaign maps share the final six checks and survive a mid-window save", () => {
  for (const site of ["waterloo", "austerlitz", "leipzig"]) {
    const g = new Campaign({ site, width: 32 });
    const { limit, target } = g.map.spec;
    assert.equal(
      target,
      g.goals.reduce((n, o) => n + o.value, 0),
    );
    assert.equal(g.view(0).scoring, "sustained");
    assert.equal(g.strategy(0).victory.start, limit - 5);
    assert.equal(
      g.score[0] + g.score[1],
      g.goals.reduce((n, o) => n + (o.owner < 0 ? 0 : o.value), 0),
    );
    while (!g.done && g.turn < limit - 5) g.step();
    assert.equal(g.window.length, 0);
    for (let i = 0; i < 3; i++) g.step();
    const saved = g.save(),
      copy = Campaign.restore(saved);
    assert.deepEqual(copy.view(0).strategy, g.view(0).strategy);
    assert.equal(copy.window.length, 3);
    saved.window.pop();
    assert.throws(() => Campaign.restore(saved), /scoring window/);
    while (!g.done) {
      g.step();
      copy.step();
    }
    assert.equal(g.turn, limit);
    assert.deepEqual(
      g.result.observations.map((r) => r.turn),
      Array.from({ length: 6 }, (_, i) => limit - 5 + i),
    );
    assert.deepEqual(g.result, copy.result);
    assert.deepEqual(Campaign.restore(g.save()).result, g.result);
    assert.deepEqual(g.result.sides, Cohesion.calculate(g));
  }
});

test("a v5 save retains the weighted verdict on the same Waterloo position", () => {
  const w = require("../docs/grand/waterloo.js");
  const saved = new Campaign({ edition: "logistics", seed: 9001 }).save();
  saved.version = 5;
  saved.config.edition = "campaign";
  const old = Campaign.restore(saved),
    live = new Campaign({ seed: 9001, edition: "sustained" });
  assert.equal(old.view(0).scoring, "strategic");
  for (const g of [old, live]) {
    const switches = {};
    while (!g.done) {
      w.staffTrial(g, "protect", "staff", switches);
      g.step();
    }
  }
  assert.deepEqual(old.units, live.units);
  assert.deepEqual(old.score, live.score);
  assert.equal(old.winner, 0);
  assert.equal(live.winner, 1);
  assert.deepEqual(
    live.result.sides.map((s) => s.score),
    [0, 1],
  );
});

test("v6 checkpoints keep their old supply model while all new campaigns carry reserves", () => {
  for (const site of ["leipzig", "austerlitz", "waterloo"]) {
    const old = new Campaign({ site, edition: "sustained" });
    const snapshot = old.save();
    snapshot.version = 6;
    snapshot.config.edition = "campaign";
    const restored = Campaign.restore(snapshot);
    assert.equal(restored.config.edition, "sustained");
    old.delegate(0);
    restored.delegate(0);
    old.step();
    restored.step();
    assert.deepEqual(restored.view(0), old.view(0));
    const g = new Campaign({ site });
    assert.equal(g.save().version, 7);
    assert.equal(g.commands.length, 2);
    assert.ok(g.units.every((u) => u.stock === Logistics.rules.capacity));
    assert.ok(g.view(0).strategy.armies.every((a) => a.side === 0));
    assert.equal(g.view(0).strategy.logistics.commands.length, 1);
  }
});

test("staff rests in the warning band and orders recovery only for available corps", () => {
  const g = new Campaign();
  const c = g.corps[0];
  const us = g.members(0);
  c.order = { mode: "press", target: g.goals[1].i };
  g.armies.France.status = "wavering";
  assert.equal(g.advise(0).find((o) => o.c === 0).mode, "hold");
  assert.equal(g.advise(0, g.goals[2].i).find((o) => o.c === 0).target, g.goals[2].i);
  g.armies.France.status = "steady";
  for (const u of us) u.fatigue = 70;
  assert.equal(g.advise(0).find((o) => o.c === 0).mode, "rally");
  c.order = { mode: "rally", target: -1 };
  for (const u of us) u.fatigue = 42;
  assert.equal(g.restOrder(c, us), "rally");
  for (const u of us) u.fatigue = 20;
  assert.equal(g.restOrder(c, us), null);
  us[0].connected = false;
  us[0].stock = 2;
  assert.equal(g.advise(0).find((o) => o.c === 0).target, g.hq[0]);
  c.order.mode = "reserve";
  assert.ok(!g.advise(0).some((o) => o.c === 0));
});

test("resting neighbors can disengage and local pressure can stop an exhausted push on either side", () => {
  for (const side of [0, 1]) {
    const g = new Campaign(),
      u = g.team(side)[0],
      v = g.team(1 - side)[0],
      friend = g.team(side)[1];
    for (const unit of g.units.filter(active)) g.relocate(unit, -1);
    const i = g.map.place(30, 32);
    g.relocate(u, i);
    g.relocate(v, g.map.ns[i][0]);
    u.order = { mode: "hold", target: -1 };
    v.order = { mode: "rally", target: -1 };
    g.contest(() => 0.5);
    assert.deepEqual([u.hp, v.hp], [100, 100]);
    u.order = { mode: "press", target: v.i };
    u.men = v.men = friend.men = 1500;
    u.morale = 70;
    assert.equal(g.checked(u, 4), false);
    u.fatigue = 95;
    assert.equal(g.checked(u, 0), false);
    assert.ok(g.checked(u, 4));
    g.relocate(friend, g.map.ns[i][2]);
    assert.equal(g.checked(u, 4), false);
    g.relocate(friend, -1);
    g.contest(() => 0.5);
    assert.ok(u.hp < 100 && v.hp < 100);
    assert.ok(u.disorder);
    assert.deepEqual(u.setback, { turn: 1, from: i, to: u.i, reason: "pressure" });
    const back = g.map.field(g.hq[side]);
    assert.ok(back[u.i] < back[i]);
    assert.equal(u.order.mode, "rally");
    assert.equal(g.armies[g.corps[u.c].army].brokenAt, null);
    assert.ok(!g.view(1 - side).contacts.some((r) => r.setback));
  }
});

test("the Guard observer rejects unrelated, blocked, voluntary and army-wide retreats", () => {
  const w = require("../docs/grand/waterloo.js");
  const g = new Campaign(),
    { trace, observe } = w.guardTrace(g.map, g.corps);
  const [a, b] = g.corps[5].ids.slice(-4).map((id) => g.units[id]);
  const ridge = g.map.tiles.findIndex((tile) => tile.crest);
  a.i = ridge;
  a.order = { mode: "rally", target: -1 };
  b.setback = { turn: 94, from: b.i, to: b.i + 1 };
  observe(94, g.units, null);
  assert.equal(trace.arrived, 94);
  assert.equal(trace.repulsed, null);
  a.setback = { turn: 95, from: ridge, to: ridge };
  observe(95, g.units, null);
  assert.equal(trace.blocked, 1);
  assert.equal(trace.repulsed, null);
  a.setback = { turn: 96, from: ridge, to: ridge + 1 };
  observe(96, g.units, 96);
  assert.equal(trace.repulsed, null);
});

test("a forced Guard fallback can precede the general retreat and persist across saves", () => {
  const w = require("../docs/grand/waterloo.js");
  let g = new Campaign({ seed: 1005 });
  const { observe, trace } = w.guardTrace(g.map, g.corps);
  while (!g.done) {
    const t = g.turn;
    g.historicalOrders(0);
    g.historicalOrders(1);
    g.step();
    if (t === 102) g = Campaign.restore(g.save());
    observe(t, g.units, g.armies.France.brokenAt);
  }
  assert.equal(trace.repulsed.reason, "pressure");
  assert.ok(trace.arrived <= trace.repulsed.turn && trace.repulsed.turn < g.armies.France.brokenAt);
  assert.notEqual(trace.repulsed.to, trace.repulsed.from);
  assert.ok(g.armies.France.readiness.ready > 0);
  assert.equal(g.armies.France.ready, 0);
});
