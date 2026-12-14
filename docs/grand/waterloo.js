// Waterloo, June 18. See research/grand/waterloo.md for sources and uncertainty.
// One coordinate system for the map, orders of battle and audits. Local metres
// east and south of 50.6715 N, 4.4136 E. Relief is relative, not surveyed.
(function (root) {
  "use strict";
  const landmarks = {
    Hougoumont: [50.6706306, 4.3948],
    "La Haye Sainte": [50.67806, 4.4118528],
    Papelotte: [50.68028, 4.43389],
    "Mont-Saint-Jean": [50.68561, 4.40992],
    Plancenoit: [50.6606611, 4.4295111],
    "La Belle Alliance": [50.668333, 4.413611],
    Rossomme: [50.65675, 4.4133306],
    Decoster: [50.6640889, 4.4138111],
    "Wellington’s elm": [50.6801611, 4.4116889],
    "La Haye": [50.6804306, 4.4362194],
    Smohain: [50.6807306, 4.4425194],
    Frischermont: [50.6776306, 4.4449],
  };
  const spec = {
    name: "Waterloo",
    date: "18 June 1815",
    subtitle: "The Hundred Days",
    hour: 11,
    minute: 30,
    weather: "Damp",
    limit: 108,
    target: 9,
    finalControl: true,
    banner: "britain",
    sides: ["France", "Coalition"],
    aim: "The Coalition holds the three outposts and Mont-Saint-Jean. France holds Plancenoit. Prussian formations enter from the east.",
    goals: Object.keys(landmarks)
      .slice(0, 5)
      .map((name, j) => [name, 0, 0, j < 3 ? 1 : 3]),
  };
  function local([lat, lon]) {
    return [(lon - 4.4136) * 70700, (50.6715 - lat) * 111240];
  }
  function create(m) {
    const pitch = 5600 / Math.min(m.w, m.h),
      row = (pitch * Math.sqrt(3)) / 2;
    function locate(p) {
      const [x, y] = typeof p === "string" ? local(landmarks[p]) : p;
      const i = m.at((x / pitch + (m.w + 0.5) / 2) * Math.sqrt(3), 1 + 1.5 * (y / row + (m.h - 1) / 2));
      if (i < 0) throw Error("Outside Waterloo field: " + p);
      return i;
    }
    function metres(i) {
      const r = m.row(i);
      return [((i % m.w) + 0.5 + (r & 1) * 0.5 - (m.w + 0.5) / 2) * pitch, (r - (m.h - 1) / 2) * row];
    }
    // Adapt to the atlas route builder, which accepts 0..63 normalized coordinates.
    function point(p) {
      const i = locate(p);
      return [((i % m.w) * 63) / (m.w - 1), (m.row(i) * 63) / (m.h - 1)];
    }
    const roads = [
      [
        [-360, -2260],
        "Mont-Saint-Jean",
        "Wellington’s elm",
        [-35, -710],
        "La Belle Alliance",
        "Decoster",
        "Rossomme",
        [180, 2250],
      ],
      [[-2600, -710], [-1290, -730], "Wellington’s elm", [850, -1080], [1530, -1260], [2560, -1460]],
      [
        [-1580, -2260],
        [-1850, -1190],
        [-2010, -300],
        [-2410, 600],
        [-2570, 2230],
      ],
      [[-2000, -420], "Hougoumont", [-1110, -760]],
      [[760, -1070], "Papelotte", "La Haye", "Smohain", [2560, -1180]],
      ["Smohain", "Frischermont", [2570, -460]],
      ["La Belle Alliance", [560, 650], "Plancenoit", [2180, 1410]],
      ["Rossomme", "Plancenoit", [1570, 930], [2040, 720], [2630, 340]],
    ].map((path) => path.map(point));
    const sites = Object.fromEntries(Object.keys(landmarks).map((name) => [name, locate(name)]));
    const goals = spec.goals.map(([name, , , value]) => [name, ...point(name), value]);
    const towns = Object.keys(landmarks)
      .slice(5)
      .map((name) => [name, ...point(name)]);
    const woods = [
      [-1370, 390, 225, 266],
      [-1110, 100, 160, 144],
      [2430, 270, 460, 410],
      [2230, 920, 265, 209],
      [1690, 1940, 410, 345],
      [-2440, -60, 220, 295],
      [2100, -885, 150, 185],
    ];
    const terrain = (i) => {
      const [x, y] = metres(i);
      const ridge = -960 - 0.13 * x;
      const crest = Math.abs(y - ridge) < Math.max(58, row * 0.52) && x > -2100 && x < 1600;
      const bell = (d, r) => Math.exp(-((d / r) ** 2));
      const z =
        0.22 +
        0.72 * bell(y - ridge, 340) * bell(x, 2370) +
        0.56 * bell(y - 367 - 0.00009 * x * x, 322) * bell(x, 2290) +
        0.25 * bell(y - 1580, 300) * bell(x, 670) +
        0.05 * Math.sin(x / 184 + y / 191);
      const trees = woods.some(([u, v, a, b]) => ((x - u) / a) ** 2 + ((y - v) / b) ** 2 < 1);
      const marsh = x > 1250 && Math.abs(y + 920 + 0.11 * (x - 1430)) < 75;
      return {
        z: crest ? Math.max(0.99, z) : z,
        crest,
        marsh,
        trees,
        road: false,
        village: false,
        water: false,
      };
    };
    return { pitch, sites, locate, metres, terrain, spec: { ...spec, roads, goals, towns, rivers: [] } };
  }
  // Counter groups approximate field commands. Headcounts are allocation weights,
  // not nominal regimental strengths. Named outposts are positioned first.
  // side, label, role, centre (metres), counter types, headcount, staff objective,
  // optional arrival time in minutes after 11:30, optional spread in metres.
  const commands = [
    [0, "I", "D’Erlon", [790, 205], "llillillih", 18000, 1, 0, 1370],
    [0, "II", "Reille", [-920, 440], "illllilli", 15000, 0, 0, 1190],
    [0, "VI", "Lobau", [370, 960], "llil", 7000, 4, 0, 470],
    [0, "III", "Kellermann", [-760, 850], "hhh", 5000, 0],
    [0, "IV", "Milhaud", [990, 570], "hhh", 5000, 2],
    [0, "Guard", "Drouot", [-75, 1270], "gggggggg", 14000, 1, 0, 680],
    [0, "Guard horse", "Guyot", [-490, 1510], "hh", 4000, 1],
    [0, "Light horse", "Domon", [1470, 410], "hh", 4000, 2],
    [1, "Guards", "Hougoumont", "Hougoumont", "g", 1400, 0],
    [1, "KGL", "La Haye Sainte", "La Haye Sainte", "i", 400, 1],
    [1, "Nassau", "Papelotte", "Papelotte", "i", 1200, 2],
    [1, "I", "Orange", [-820, -1020], "ggllilll", 14000, 0, 0, 1020],
    [1, "II", "Hill", [-1930, -1000], "llllilll", 14000, 0, 0, 760],
    [1, "Left", "Picton", [590, -1300], "lillilli", 14000, 2, 0, 1210],
    [1, "Horse", "Uxbridge", [-115, -1420], "hhhhhhh", 12000, 1, 0, 1600],
    [1, "Reserve", "Wellington", [-570, -1840], "llilll", 11000, 3, 0, 690],
    [1, "IV · A", "Bülow", [2290, 320], "llilih", 12000, 4, 300, 440],
    [1, "IV · B", "Bülow", [2540, 310], "llhilll", 13000, 4, 340, 280],
    [1, "I · Pr", "Zieten", [2360, -1320], "llllihh", 13000, 2, 390, 410],
    [1, "II · Pr", "Pirch", [2410, 1250], "illllh", 10000, 4, 390, 390],
  ];
  const types = { l: "line", i: "light", g: "guard", h: "horse" };
  function build(g) {
    const { locate, metres } = g.map.geo;
    for (const [side, name, role, p, tokens, men, goal, minutes = 0, spread = 300] of commands) {
      const origin = locate(p),
        number = g.corps.filter((c) => c.side === side).length;
      const army = side === 0 ? "France" : minutes ? "Prussia" : "Anglo-Allied";
      const c = {
        id: g.corps.length,
        side,
        name,
        role,
        army,
        number,
        origin,
        men,
        goal,
        due: 1 + minutes / 5,
        ids: [],
        order: { mode: "hold", target: -1 },
        pending: null,
      };
      g.corps.push(c);
      const [x, y] = typeof p === "string" ? metres(origin) : p;
      for (const [k, code] of [...tokens].entries()) {
        const id = g.units.length,
          offset = tokens.length === 1 ? 0 : spread * (k / (tokens.length - 1) - 0.5);
        const start =
          tokens.length === 1
            ? origin
            : locate([
                Math.min(x + offset, 2620),
                y + (k % 2 ? 32 : -32) - (side && minutes === 0 ? 0.13 * offset : 0),
              ]);
        c.ids.push(id);
        g.units.push({
          id,
          c: c.id,
          side,
          start,
          men: Math.floor(men / tokens.length) + Number(k < men % tokens.length),
          type: types[code],
          hp: 100,
          morale: 90,
          fatigue: minutes ? 20 : 0,
          i: -1,
          supplied: true,
          order: null,
          pending: null,
        });
      }
    }
    // Small boards still reserve the actual outpost cells for their garrisons.
    for (const c of g.corps.filter((c) => c.due === 1).sort((a, b) => a.ids.length - b.ids.length))
      g.deploy(c);
    g.event("11:30 · The outposts are occupied. The ground is wet from overnight rain.");
  }
  // Approximate historical intentions, grouped into dispatches. No state editing.
  // Times are elapsed minutes from the opening. All targets use ordinary hex orders.
  const phases = [
    [
      0,
      "Hougoumont",
      "The Coalition held the outposts. Reille’s wing began the action at Hougoumont.",
      [
        [0, "II", 0, "press", [0, 1, 2]],
        [1, "I", 0],
        [1, "II", [-1690, -530], "march"],
      ],
    ],
    [
      60,
      "The western farm",
      "The struggle intensified at Hougoumont. The garrison held the compound.",
      [[0, "II", 0, "press", [3, 4, 5]]],
    ],
    [
      120,
      "The centre",
      "D’Erlon’s advance reached the Allied ridge. The Anglo-Allied line survived the first assault.",
      [
        [0, "I", [265, -1060]],
        [0, "Light horse", [1580, -80], "screen"],
        [1, "Left", [275, -1010], "march"],
        [1, "Horse", [-50, -520]],
      ],
    ],
    [
      165,
      "Regrouping",
      "Allied horsemen had crossed the valley. The fight around the western farm continued.",
      [
        [0, "II", 0],
        [0, "IV", [280, -390]],
        [1, "Horse", [-235, -1150], "withdraw"],
        [0, "I", [500, 175], "withdraw"],
      ],
    ],
    [
      270,
      "Renewed pressure",
      "French mounted formations moved against the centre. The three outposts had stayed in Allied hands through the opening.",
      [
        [0, "III", [-470, -970]],
        [0, "IV", [-320, -920]],
        [0, "VI", [1450, 785], "march"],
        [1, "Reserve", [-420, -1020], "march"],
      ],
    ],
    [
      300,
      "Prussian intervention",
      "Elements of Bülow’s IV Corps entered the fighting from the east.",
      [
        [1, "IV · A", 4, "press", [0, 1, 2, 3]],
        [1, "IV · A", "Frischermont", "screen", [4]],
        [0, "VI", 4],
      ],
    ],
    [
      340,
      "Eastern approaches",
      "More of IV Corps came into action. Plancenoit drew in French reserves.",
      [
        [1, "IV · B", 4, "press", [0, 1, 2, 3]],
        [0, "I", 1],
      ],
    ],
    [
      390,
      "La Haye Sainte",
      "Around this time the French took La Haye Sainte. Plancenoit changed hands. Zieten supported Wellington’s left.",
      [
        [1, "I · Pr", 2],
        [0, "VI", 4],
        [0, "Guard", 4, "press", [0, 1, 2, 3]],
      ],
    ],
    [
      450,
      "Last commitment",
      "The Imperial Guard advanced toward the Allied ridge and was repulsed.",
      [
        [0, "Guard", [-420, -980], "press", [4, 5, 6, 7]],
        [1, "II · Pr", 4],
        [1, "Reserve", [-420, -980]],
        [1, "Horse", 1],
      ],
    ],
    [
      495,
      "The Allied advance",
      "Wellington’s army advanced as the French army broke. Hougoumont remained in Allied hands.",
      [
        [1, "II", "La Belle Alliance"],
        [1, "Left", "La Belle Alliance"],
        [1, "Horse", "La Belle Alliance"],
        [1, "Reserve", 1],
      ],
    ],
    [
      540,
      "Close of play",
      "The historical battle ended in a Coalition victory. Compare control of Hougoumont, La Haye Sainte and Plancenoit with the simulation.",
      [],
    ],
  ].map(([minutes, title, account, commands]) => ({ turn: 1 + minutes / 5, title, account, commands }));

  function historicalOrders(game, side) {
    if (!game.map.geo) throw Error("Historical orders require Waterloo");
    const phase = phases.find((p) => p.turn === game.turn);
    if (!phase || game.done) return;
    for (const [seat, name, where, mode = "press", parts] of phase.commands) {
      if (seat !== side) continue;
      const c = game.corps.find((c) => c.name === name && c.side === seat);
      if (!c) throw Error("Missing historical command " + name);
      if (c.due > game.turn) throw Error("Command has not arrived yet: " + name);
      if (
        game.broken(c) ||
        !game.members(c.id).length ||
        game.plans[side].some((o) => o.c === c.id && o.unit == null)
      )
        continue;
      const target = typeof where === "number" ? game.goals[where].i : game.map.geo.locate(where);
      if (parts) {
        for (const k of parts)
          if (
            game.plans[side].length < game.capacity &&
            !game.plans[side].some((o) => o.unit === c.ids[k]) &&
            game.units[c.ids[k]].i !== -1
          )
            game.plan(side, { c: c.id, unit: c.ids[k], mode, target });
      } else if (game.plans[side].length < game.capacity && !game.plans[side].some((o) => o.c === c.id))
        game.plan(side, { c: c.id, mode, target });
    }
  }

  // Both the walkthrough and the paired audit submit these orders through
  // the same command budget. The response uses public flag ownership.
  function comparisonOrders(g, redirect, respond) {
    const goal = g.goals[3];

    for (const side of [0, 1]) g.historicalOrders(side);
    if (redirect)
      for (const o of [...g.plans[0]]) {
        if (g.corps[o.c].role === "Reille") g.plan(0, { ...o, target: goal.i });
      }
    return respond && respondToLoss(g, goal);
  }
  function respondToLoss(g, goal) {
    const reserve = g.corps.find((c) => c.role === "Wellington");
    if (goal.owner === 0 && g.members(reserve.id).length && !g.broken(reserve)) {
      const existing = g.plans[1].find((o) => o.c === reserve.id);
      const next = existing || reserve.pending || reserve.order;
      if (next.target !== goal.i && (existing || g.plans[1].length < g.capacity)) {
        g.plan(1, { c: reserve.id, mode: "press", target: goal.i });
        return true;
      }
    }
    return false;
  }

  // Frozen two-turn opening. The player and evaluator use identical legal
  // orders, including the five-dispatch capacity and any courier delays.
  const easternPlan = "22422444";
  function opening(g, code) {
    if (code === "historical") return g.historicalOrders(0);
    const french = g.corps.filter((c) => c.side === 0);
    const start = (g.turn - 1) * g.capacity;
    for (const c of french.slice(start, start + g.capacity)) {
      if (!g.broken(c) && g.members(c.id).length)
        g.plan(0, { c: c.id, mode: "press", target: g.goals[Number(code[c.number])].i });
    }
  }
  function trialOrders(g, code, opponent) {
    opening(g, code);
    if (opponent === "staff") g.delegate(1);
    else g.historicalOrders(1);
    return opponent === "response" && respondToLoss(g, g.goals[2]);
  }

  // The policy remembers its own switch. Save it separately from the board
  // so that switching to manual play imposes no extra restrictions.
  function staffTrial(g, policy, opponent, switches, filterFirst = false) {
    for (const side of [0, 1]) {
      const rule = side === 0 ? policy : opponent;
      if (rule === "historical") {
        g.historicalOrders(side);
        continue;
      }
      if (rule === "staff") {
        g.delegate(side);
        continue;
      }
      for (const a of Object.values(g.armies)) {
        if (a.side !== side || !a.committed || a.brokenAt) continue;
        if (
          (rule === "timed" && g.turn >= 40) ||
          ((rule === "protect" || rule === "recover") && ["wavering", "critical"].includes(a.status))
        )
          switches[a.name] ??= g.turn;
      }
      for (const c of g.corps) {
        if (c.side !== side || !switches[c.army] || g.broken(c) || !g.members(c.id).length) continue;
        if (g.plans[side].length === g.capacity) break;
        if (rule === "recover" && g.turn >= switches[c.army] + 6) {
          // After regrouping, try to secure nearby ground with one detached
          // formation per corps. Observe only friendly readiness and flags.
          const us = g.members(c.id);
          if (us.some((u) => u.pending)) continue;
          const busy = us.find((u) => u.order?.mode === "press");
          if (busy && g.goals.some((o) => o.i === busy.order.target && o.owner !== side)) continue;
          if (!us.some((u) => u.order)) {
            const candidates = [];
            for (const u of us) {
              if (!u.supplied || u.disorder || u.morale < 60 || u.fatigue > 40) continue;
              for (const o of g.goals) {
                if (o.owner === side || o.i === g.hq[1 - side]) continue;
                const distance = g.map.dist(u.i, o.i);
                if (distance <= Math.round(525 / g.map.geo.pitch))
                  candidates.push({ distance, unit: u.id, target: o.i });
              }
            }
            const best = candidates.sort((a, b) => a.distance - b.distance)[0];
            if (best) {
              g.plan(side, { c: c.id, unit: best.unit, mode: "press", target: best.target });
              continue;
            }
          }
        }
        if (c.order.mode !== "hold" || c.pending || g.members(c.id).some((u) => u.order || u.pending))
          g.plan(side, { c: c.id, mode: "hold" });
      }
      // Historical comparisons cap proposals before removing armies on Hold.
      // The audit excludes those armies before allocating the remaining slots.
      const skipArmies = filterFirst ? new Set(Object.keys(switches)) : undefined;
      for (const o of g.advise(side, null, g.recovery, { skipArmies })) {
        if (!switches[g.corps[o.c].army] && o.target !== g.hq[1 - side]) g.plan(side, o);
      }
    }
  }

  // Replay observer only. Track individual counters so one arriving and
  // another rallying elsewhere can never be combined into a repulse.
  function guardTrace(map, corps) {
    const ids = corps.find((c) => c.role === "Drouot").ids.slice(-4);
    const reached = new Set();
    const trace = { arrived: null, repulsed: null, blocked: 0 };
    function observe(t, units, brokenAt) {
      if (t < 91 || (brokenAt && brokenAt <= t)) return;
      for (const id of ids) {
        const u = units[id];
        if (u.routed) continue;
        const event = u.setback?.turn === t ? u.setback : null;
        const i = event?.from ?? u.i;
        if (i < 0) continue;
        if (map.disk(i, 1).some((j) => map.tiles[j].crest)) {
          trace.arrived ??= t;
          reached.add(id);
        }
        if (!event || !reached.has(id)) continue;
        if (event.to === event.from) trace.blocked++;
        else trace.repulsed ??= { id, ...event };
      }
    }
    return { observe, trace };
  }
  const api = {
    guardTrace,
    staffTrial,
    trialOrders,
    easternPlan,
    comparisonOrders,
    landmarks,
    spec,
    create,
    build,
    local,
    phases,
    historicalOrders,
  };
  if (typeof module !== "undefined") module.exports = api;
  else root.Waterloo = api;
})(globalThis);
