// The browser and headless experiments run this same deterministic ruleset.
(function (root) {
  "use strict";
  const { Atlas, random, Waterloo } =
    typeof module !== "undefined" ? require("./atlas.js") : root.GrandAtlas;
  const Cohesion = typeof module !== "undefined" ? require("./cohesion.js") : root.Cohesion;
  const Logistics = typeof module === "undefined" ? root.Logistics : require("./logistics.js");
  const { strengthPerPoint: legacyWeight, ...campaignRules } = Cohesion.rules;
  const types = {
    line: { name: "Line", speed: 4, sight: 5, resolve: 5 },
    light: { name: "Light", speed: 5, sight: 7, resolve: 4 },
    horse: { name: "Horse", speed: 7, sight: 6, resolve: 4 },
    guard: { name: "Guard", speed: 4, sight: 5, resolve: 7 },
    staff: { name: "Staff", speed: 4, sight: 5, resolve: 3 },
  };
  const modes = ["march", "press", "screen", "rally", "hold", "reserve", "withdraw"];
  const roman = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"];
  const clamp = (v, a = 0, b = 100) => Math.min(b, Math.max(a, v));
  const formations = [
    "Centre",
    "Left wing",
    "Right wing",
    "Vanguard",
    "Reserve",
    "Household",
    "Western relief",
    "Eastern relief",
  ];
  const active = (u) => u.hp > 0 && u.i >= 0;
  const copy = (x) => JSON.parse(JSON.stringify(x));

  class Campaign {
    constructor({
      site = "waterloo",
      width = 64,
      height = width,
      seed = 1815,
      edition = "campaign",
    } = {}) {
      if (!Number.isSafeInteger(seed) || seed < 0 || seed > 4294967295) throw Error("Invalid seed");
      if (!["campaign", "sustained", "pilot", "control", "strategic", "logistics"].includes(edition))
        throw Error("Unknown edition");
      this.recovery = edition === "campaign";
      this.localRecovery = this.recovery;
      this.pilot = edition === "pilot";
      this.config = { site, width, height, seed, edition };
      this.map = new Atlas(site, width, height, seed, this.pilot);
      this.turn = 1;
      this.score = [0, 0];
      this.done = false;
      this.winner = null;
      this.units = [];
      this.corps = [];
      this.log = [];
      this.memory = [{}, {}];
      this.plans = [[], []];
      this.goals = this.map.goal.map((g, j) => ({
        ...g,
        owner: this.map.geo ? Number(j !== 4) : j < 3 ? -1 : Number(this.map.row(g.i) < height / 2),
      }));
      if (this.recovery || edition === "sustained") {
        this.window = [];
        this.map.spec = {
          ...this.map.spec,
          finalControl: true,
          target: this.goals.reduce((n, o) => n + o.value, 0),
        };
        for (const o of this.goals) if (o.owner >= 0) this.score[o.owner] += o.value;
      } else if (this.map.geo) this.score = [3, 6];
      if (!this.pilot)
        for (const g of this.goals) {
          // Urban areas occupy several blocks. Count presence in the district,
          // not just the counter that happened to arrive at the centre first.
          if (g.name === "Plancenoit" || g.name === "Leipzig") {
            g.radius = Math.max(
              1,
              Math.round((g.name === "Leipzig" ? 330 : 240) / (this.map.geo?.pitch ?? 5600 / width)),
            );
            g.challenge = 0;
          }
        }
      this.hq = this.map.geo
        ? [this.map.geo.sites.Rossomme, this.map.geo.sites["Mont-Saint-Jean"]]
        : [57, 6].map((y) => {
            const i = this.map.place(32, y);
            for (let r = 0; r < this.map.n; r++) {
              const j = this.map.disk(i, r).find((k) => this.map.tiles[k].cost);
              if (j !== undefined) return j;
            }
          });
      this.occ = new Int16Array(this.map.n).fill(-1);
      this.weather = this.map.spec.weather;
      this.build();
      if (this.recovery || (["sustained", "logistics"].includes(edition) && this.map.geo))
        this.commands = Logistics.setup(this);
      this.refresh();
      if (this.window || (["logistics", "strategic"].includes(edition) && this.map.geo)) {
        this.armies = Cohesion.setup(this);
        Cohesion.assess(this, false);
      }
    }
    broken(c) {
      return Boolean(this.armies?.[c.army]?.brokenAt);
    }
    strategy(side) {
      if (!this.armies) return null;
      return {
        armies: Object.values(this.armies).filter((a) => a.side === side || this.done),
        ...(this.window
          ? { victory: Cohesion.progress(this, side), rules: campaignRules }
          : { rules: Cohesion.rules }),
        ...(this.commands
          ? {
              logistics: {
                rules: Logistics.rules,
                commands: this.commands.filter((h) => this.done || h.side === side),
              },
            }
          : {}),
        field: Cohesion.calculate(this)[side].field,
        result: this.result ?? null,
      };
    }
    clock(turn = this.turn) {
      const t = this.map.spec;
      const min = t.hour * 60 + (t.minute || 0) + (turn - 1) * 5;
      return [Math.floor(min / 60), min % 60].map((v) => String(v).padStart(2, "0")).join(":");
    }
    get supplyRange() {
      return Math.ceil(Math.min(this.map.w, this.map.h) * (this.map.geo || this.recovery ? 0.6 : 0.46));
    }
    get capacity() {
      return 5;
    }
    get rain() {
      return this.weather === "Rain";
    }
    team(s) {
      return this.units.filter((u) => u.side === s && active(u));
    }
    members(c) {
      return this.corps[c].ids.map((id) => this.units[id]).filter(active);
    }
    event(text, side = -1) {
      this.log.unshift({ turn: this.turn, text, side });
      this.log.length = Math.min(90, this.log.length);
    }
    build() {
      if (this.map.geo) return Waterloo.build(this);
      const m = this.map;
      const size = Math.min(m.w, m.h);
      const count = size < 32 ? 4 : size < 48 ? 6 : 8;
      const roster =
        size < 32
          ? ["line", "light", "horse", "staff"]
          : ["line", "light", "horse", "line", "guard", "staff"];
      for (const s of [0, 1]) {
        const sign = s ? -1 : 1;
        const origin = [
          [32, 32 + 5 * sign],
          [21, 33 + 7 * sign],
          [43, 30 + 7 * sign],
          [11, 32 + 13 * sign],
          [52, 32 + 14 * sign],
          [32, 32 + 17 * sign],
          [9, 32 + 26 * sign],
          [54, 32 + 26 * sign],
        ];
        for (let j = 0; j < count; j++) {
          const id = this.corps.length;
          const due = j < 6 ? 1 : m.spec.arrivals[s][j - 6];
          const c = {
            side: s,
            id,
            number: j,
            name: roman[j] + " Corps",
            ...(this.window ? { army: m.spec.sides[s], men: roster.length * 1750 } : {}),
            role: formations[j],
            due,
            origin: m.place(...origin[j]),
            ids: [],
            order: { mode: "hold", target: -1 },
            pending: null,
          };
          this.corps.push(c);
          for (const type of roster) {
            c.ids.push(this.units.length);
            this.units.push({
              id: this.units.length,
              c: id,
              type,
              ...(this.window ? { men: 1750 } : {}),
              side: s,
              hp: 100,
              morale: 90,
              fatigue: 0,
              i: -1,
              supplied: true,
              order: null,
              pending: null,
            });
          }
          if (due === 1) this.deploy(c);
        }
      }
      this.event("The field is open. Issue orders or delegate to your staff.");
    }
    deploy(c) {
      const m = this.map,
        sign = c.side ? -1 : 1;
      const offsets = [
        [0, 0],
        [-2, -1],
        [2, -1],
        [-1, 1],
        [1, 1],
        [0, 2],
      ];
      for (let k = 0; k < c.ids.length; k++) {
        const u = this.units[c.ids[k]],
          [dx, dy] = offsets[k] ?? [0, 0];
        const center =
          u.start ??
          m.id(clamp((c.origin % m.w) + dx, 0, m.w - 1), clamp(m.row(c.origin) + sign * dy, 0, m.h - 1));
        for (let r = 0; r < Math.max(m.w, m.h) * 2; r++) {
          const free = m
            .disk(center, r)
            .find(
              (i) =>
                this.occ[i] < 0 &&
                m.tiles[i].cost &&
                (!m.tiles[i].village || (c.ids.length === 1 && i === center)),
            );
          if (free !== undefined) {
            if (this.broken(c)) u.routed = true;
            u.i = free;
            this.occ[free] = u.id;
            break;
          }
        }
      }
      if (c.due > 1) this.event(c.name + " arrived with fresh troops.", c.side);
    }
    supplySources(s) {
      const base = this.commands ? Logistics.base(this.commands[s]) : this.hq[s];
      const sources = base == null ? [] : [base];
      if (this.pilot) sources.push(...this.goals.filter((g) => g.owner === s).map((g) => g.i));
      if (s === 1 && this.map.geo)
        for (const c of this.corps)
          if (c.army === "Prussia" && c.due <= this.turn) sources.push(c.origin);
      return sources;
    }
    refresh(supplyOnly = false, tick = false) {
      const m = this.map;
      if (!supplyOnly) this.sight = [new Uint8Array(m.n), new Uint8Array(m.n)];
      this.lines = [];
      for (const s of [0, 1]) {
        const friends = this.team(s);
        const dist = new Uint16Array(m.n).fill(65535);
        const sources = this.supplySources(s);
        const queue = [];
        for (const i of sources) {
          if (this.occ[i] !== -1 && this.units[this.occ[i]].side !== s) continue;
          queue.push(i);
          dist[i] = 0;
        }
        const range = this.supplyRange;
        for (let k = 0; k < queue.length; k++) {
          const i = queue[k];
          if (dist[i] >= range) continue;
          for (const j of m.ns[i]) {
            if (!m.tiles[j].cost || dist[j] !== 65535) continue;
            if (this.occ[j] !== -1 && this.units[this.occ[j]].side !== s) continue;
            dist[j] = dist[i] + 1;
            queue.push(j);
          }
        }
        this.lines.push(dist);
        for (const u of friends) {
          if (this.commands) Logistics.provision(u, dist[u.i] !== 65535, tick);
          else u.supplied = dist[u.i] !== 65535;
          if (supplyOnly || u.routed) continue;
          const order = u.order || this.corps[u.c].order;
          const r =
            types[u.type].sight +
            (m.tiles[u.i].z > 0.8 ? 2 : 0) +
            (order.mode === "screen" ? 2 : 0) -
            (this.weather === "Mist" ? 3 : this.rain ? 1 : 0) +
            (this.turn === 1 && !m.geo && this.weather !== "Mist" ? 5 : 0);
          const radius = m.geo
            ? Math.max(2, Math.round(((r + 6) * 87.5) / m.geo.pitch))
            : Math.max(2, r);
          for (const j of this.pilot ? m.disk(u.i, radius) : m.visible(u.i, radius))
            this.sight[s][j] = 1;
        }
        if (supplyOnly) continue;
        for (const [id, v] of Object.entries(this.memory[s])) {
          if (this.done || this.turn - v.turn > 4 || this.sight[s][v.i]) delete this.memory[s][id];
        }
        for (const u of this.team(1 - s))
          if (this.sight[s][u.i]) {
            this.memory[s][u.id] = {
              id: u.id,
              i: u.i,
              type: u.type,
              side: u.side,
              hp: u.hp,
              turn: this.turn,
            };
          }
      }
    }
    view(side) {
      if (side !== 0 && side !== 1) throw Error("Invalid seat");
      const m = this.map;
      return copy({
        edition: this.config.edition,
        clock: this.clock(this.turn + Number(this.done)),
        supplyRange: this.supplyRange,
        strategy: this.strategy(side),
        scoring: this.window
          ? "sustained"
          : this.armies
            ? "strategic"
            : m.spec.finalControl
              ? "final"
              : "cumulative",
        modes: this.pilot ? modes.slice(0, 5) : modes,
        turn: this.turn,
        weather: this.weather,
        score: this.score,
        done: this.done,
        winner: this.winner,
        width: m.w,
        height: m.h,
        goals: this.goals.map(({ challenge, ...goal }) => goal),
        hq: this.hq,
        side,
        units: this.team(side),
        contacts: Object.values(this.memory[side]),
        visible: Array.from(this.sight[side]),
        corps: this.corps.filter((c) => c.side === side),
        orders: this.plans[side],
        capacity: this.capacity,
        messages: this.log.filter((e) => e.side < 0 || e.side === side),
      });
    }
    actor(o) {
      return o.unit == null ? this.corps[o.c] : this.units[o.unit];
    }
    validate(side, o) {
      if (this.done) throw Error("The battle has ended");
      if (side !== 0 && side !== 1) throw Error("Invalid seat");
      if (!o || !Number.isInteger(o.c) || !modes.includes(o.mode)) throw Error("Invalid order");
      const c = this.corps[o.c];
      if (!c || c.side !== side || this.broken(c) || !this.members(o.c).length)
        throw Error("Corps unavailable");
      if (o.unit != null && (!c.ids.includes(o.unit) || !active(this.units[o.unit])))
        throw Error("Unit unavailable");
      if (this.pilot && modes.indexOf(o.mode) > 4) throw Error("Unavailable in pilot");
      if (
        o.at != null &&
        (!Number.isInteger(o.at) || o.at < this.turn || o.at > this.map.spec.limit || this.pilot)
      )
        throw Error("Invalid execution turn");
      if (["hold", "rally", "reserve"].includes(o.mode)) return;
      if (!Number.isInteger(o.target) || !this.map.tiles[o.target]?.cost)
        throw Error("Choose a passable hex");
      const u = o.unit == null ? this.members(o.c)[0] : this.units[o.unit];
      if (this.map.field(o.target)[u.i] === 65535) throw Error("No route to that hex");
    }
    friction(o) {
      if (["hold", "rally", "reserve"].includes(o.mode)) return "";
      const us = this.members(o.c);
      if (this.weather === "Mist") return "mist";
      if (!this.pilot) {
        const unit = o.unit == null ? us[0] : this.units[o.unit];
        const source = this.commands
          ? Logistics.courier(this, this.corps[o.c])
          : this.corps[o.c].army === "Prussia"
            ? this.corps[o.c].origin
            : this.hq[unit.side];
        if (source == null) return "command disrupted";
        if (this.map.dist(unit.i, source) > this.supplyRange * 0.75) return "long courier route";
      }
      if (!this.map.geo && !us.some((u) => u.type === "staff")) return "missing staff";
      if (us.every((u) => !u.supplied)) return "no supply";
      return "";
    }
    delay(o) {
      return Number(!!this.friction(o));
    }
    plan(s, o) {
      this.validate(s, o);
      const list = this.plans[s].filter((a) => !(a.c === o.c && (o.unit == null || a.unit === o.unit)));
      if (list.length >= this.capacity)
        throw Error("Order limit reached. Undo an order or end the turn.");
      list.push({
        c: o.c,
        unit: o.unit ?? null,
        mode: o.mode,
        target: ["hold", "rally", "reserve"].includes(o.mode) ? -1 : o.target,
        ...(o.at > this.turn ? { at: o.at } : {}),
      });
      this.plans[s] = list;
    }
    // Rest through the warning band instead of switching right back to Press
    // on the first small recovery. Explicit main efforts can still override.
    restOrder(c, us, resumeArmy = null) {
      const a = this.armies[c.army];
      // Recovery trials may release one wavering army. Critical safety,
      // supply, individual rest and the actual cohesion latch are unchanged.
      if (a.status === "critical" || (a.status === "wavering" && a.name !== resumeArmy)) return "hold";
      const fatigue = us.reduce((n, v) => n + v.fatigue, 0) / us.length;
      if (fatigue >= 65 || (c.order.mode === "rally" && fatigue > 30)) return "rally";
      return null;
    }
    // The delegate uses public objectives, friendly readiness and the orders already written.
    advise(s, focus = null, recover = this.recovery, { resumeArmy, skipArmies, assignment } = {}) {
      if (focus !== null && !this.goals.some((goal) => goal.i === focus))
        throw Error("Unknown objective");
      const cs = this.corps.filter((c) => c.side === s && !this.broken(c) && this.members(c.id).length);
      const orders = [];
      for (const c of cs) {
        if (skipArmies?.has(c.army) || this.plans[s].some((o) => o.c === c.id)) continue;
        const us = this.members(c.id),
          u = us[0],
          g = this.goals;
        if (
          !this.pilot &&
          (c.pending ||
            ["reserve", "withdraw"].includes(c.order.mode) ||
            us.some((v) => v.pending || ["reserve", "withdraw"].includes(v.order?.mode)))
        )
          continue;
        if (
          recover &&
          focus === null &&
          us.some((v) => !v.connected && v.stock <= Logistics.rules.capacity / 2)
        ) {
          const base = Logistics.courier(this, c);
          if (base != null && this.map.field(base)[u.i] !== 65535) {
            if (c.order.target !== base || c.order.mode !== "march")
              orders.unshift({ c: c.id, mode: "march", target: base });
            continue;
          }
        }
        const rest = recover && focus === null && this.restOrder(c, us, resumeArmy);
        if (rest) {
          if (c.order.mode !== rest || us.some((v) => v.order && v.order.mode !== rest))
            orders.unshift({ c: c.id, mode: rest, target: -1 });
          continue;
        }
        const tired = us.reduce((a, b) => a + b.fatigue - b.morale * 0.3, 0) / us.length > 46;
        let goal = g[c.goal ?? [1, 0, 2, 0, 2, 1, 0, 2][c.number]];
        if (c.number >= 3 && !this.map.geo) {
          const pool = g.filter((x) => x.owner !== s);
          if (pool.length)
            goal = pool.sort(
              (a, b) => this.map.dist(u.i, a.i) - a.value * 3 - this.map.dist(u.i, b.i) + b.value * 3,
            )[0];
        }
        if (!this.pilot) {
          // Respond to current reports. Deception can draw attention, stale contacts cannot.
          const reports = Object.values(this.memory[s]).filter((r) => r.turn === this.turn);
          const danger = (p) => reports.filter((r) => this.map.dist(r.i, p.i) <= 4).length;
          if (this.map.geo && c.ids.length > 1 && goal.owner === s && danger(goal) === 0) {
            // Keep a screening force at the assigned location. Shift a spare
            // command only to help another friendly flag under reported pressure.
            const covered =
              recover &&
              this.team(s).some(
                (v) =>
                  v.c !== c.id &&
                  !v.routed &&
                  !v.disorder &&
                  v.supplied &&
                  this.map.dist(v.i, goal.i) <= 2,
              );
            const disputed = g.filter((p) =>
              recover ? covered && p.owner === s && danger(p) > 0 : p.owner !== s || danger(p) > 0,
            );
            if (disputed.length)
              goal = disputed.sort(
                (a, b) =>
                  this.map.dist(u.i, a.i) -
                  a.value * 2 -
                  danger(a) * 2 -
                  this.map.dist(u.i, b.i) +
                  b.value * 2 +
                  danger(b) * 2,
              )[0];
          }
          if (assignment?.corps === c.id) goal = g[assignment.goal];
          if (focus !== null) goal = g.find((p) => p.i === focus);
        }
        const mode =
          this.map.geo && u.i === goal.i && goal.owner === s
            ? "hold"
            : tired
              ? "rally"
              : c.number === 3
                ? "screen"
                : goal.owner === s
                  ? "march"
                  : "press";
        const target = mode === "rally" || mode === "hold" ? -1 : goal.i;
        if ((c.pending || c.order).mode !== mode || (c.pending || c.order).target !== target)
          orders.push({ c: c.id, mode, target });
      }
      return orders.slice(0, this.capacity - this.plans[s].length);
    }
    historicalOrders(side) {
      Waterloo.historicalOrders(this, side);
    }
    delegate(s, focus = null, at = null) {
      for (const o of this.advise(s, focus)) this.plan(s, { ...o, at });
    }
    dispatchPilot() {
      for (const a of [...this.corps, ...this.units])
        if (a.pending) {
          a.order = a.pending;
          a.pending = null;
        }
      for (const o of this.plans.flat()) {
        const a = this.actor(o),
          c = this.corps[o.c],
          lag = this.delay(o);
        if (o.unit == null)
          for (const u of this.members(o.c)) {
            u.order = null;
            u.pending = null;
          }
        const order = { mode: o.mode, target: o.target };
        if (lag) {
          a.pending = order;
          this.event(c.name + " • courier delayed one turn (" + this.friction(o) + ").", c.side);
        } else a.order = order;
      }
      this.plans = [[], []];
    }

    dispatch() {
      if (this.pilot) return this.dispatchPilot();
      const apply = (a, o) => {
        if (a.ids)
          for (const u of this.members(a.id)) {
            u.order = null;
            if (!u.pending || u.pending.issued < o.issued) u.pending = null;
          }
        a.order = { mode: o.mode, target: o.target };
        a.pending = null;
      };
      // A superseding command cancels the old courier. Detachments continue
      // their previous task until the new corps order actually takes effect.
      for (const a of [...this.corps, ...this.units]) {
        if (a.pending && a.pending.at <= this.turn) apply(a, a.pending);
      }
      for (const o of this.plans.flat()) {
        const a = this.actor(o),
          c = this.corps[o.c],
          lag = this.delay(o);
        const order = { ...o, issued: this.turn, at: Math.max(o.at ?? this.turn, this.turn + lag) };
        if (order.at > this.turn) {
          a.pending = order;
          this.event(
            c.name +
              " · " +
              o.mode +
              " due " +
              this.clock(order.at) +
              (lag ? " (" + this.friction(o) + ")" : ""),
            c.side,
          );
        } else apply(a, order);
      }
      this.plans = [[], []];
    }
    relocate(u, i) {
      this.occ[u.i] = -1;
      u.i = i;
      if (i >= 0) this.occ[i] = u.id;
    }
    // Look around a friendly queue. A detour may initially increase the terrain
    // distance. Keep the short route across turns so the next step cannot undo it.
    // Only the moving side's own positions influence the search beyond one hex.
    bypass(u, target, field) {
      const m = this.map;
      if (m.dist(u.i, target) <= 1) return [];
      const own = (i) => this.units[this.occ[i]]?.side === u.side;
      const depth = Math.min(10, Math.max(4, Math.ceil(m.w / 9)));
      const q = [{ i: u.i, steps: [] }],
        seen = new Set([u.i]);
      let best = null;
      for (let k = 0; k < q.length; k++) {
        const { i, steps } = q[k];
        if (steps.length === depth) continue;
        for (const j of m.ns[i]) {
          if (seen.has(j) || !m.tiles[j].cost || own(j)) continue;
          seen.add(j);
          const path = [...steps, j];
          if (field[j] < field[u.i] && (!best || field[j] + path.length < best.cost))
            best = { cost: field[j] + path.length, path };
          q.push({ i: j, steps: path });
        }
      }
      return best?.path || [];
    }
    advance(u) {
      if (u.routed) return Cohesion.retire(this, u);
      if (u.disorder) {
        const rally = (u.order || this.corps[u.c].order).mode === "rally";
        u.morale = clamp(u.morale + (u.supplied ? (rally ? 12 : 6) : 2));
        u.fatigue = clamp(u.fatigue - (rally ? 10 : 4));
        if (u.morale >= 35) delete u.disorder;
        return;
      }
      const m = this.map,
        o = u.order || this.corps[u.c].order;
      const mode = o.mode;
      if (u.detour && (u.detour.target !== o.target || u.detour.mode !== mode)) delete u.detour;
      let budget = types[u.type].speed + (mode === "press" ? 1 : 0) - (u.fatigue >= 65 ? 2 : 0);
      const wet = m.geo && this.weather === "Damp";
      if (wet && u.type === "horse") budget -= 2;
      if (m.geo) budget = Math.max(1, Math.round((budget * 87.5) / m.geo.pitch));
      if (mode === "rally" || mode === "hold" || o.target < 0) {
        const f = mode === "rally" ? 2 : 1;
        u.fatigue = clamp(u.fatigue - (!this.pilot && !u.supplied ? 2 : 9) * f);
        u.morale = clamp(u.morale + (u.supplied ? 5 : 2) * f);
        return;
      }
      const field = m.field(o.target, this.rain);
      let steps = 0;
      while (budget > 0 && field[u.i] > 0) {
        const options = m.ns[u.i].filter(
          (j) => this.occ[j] === -1 && m.tiles[j].cost && field[j] < field[u.i],
        );
        options.sort((a, b) => field[a] + m.price(a, this.rain) - field[b] - m.price(b, this.rain));
        if (mode === "withdraw") {
          const pressure = (i) =>
            m.ns[i].filter((j) => this.occ[j] >= 0 && this.units[this.occ[j]].side !== u.side).length;
          options.sort((a, b) => pressure(a) - pressure(b));
        }
        if (!this.pilot && mode !== "withdraw") {
          if (u.detour) {
            const next = u.detour.steps[0];
            if (this.occ[next] !== -1 || !m.ns[u.i].includes(next)) delete u.detour;
          }
          if (!u.detour && !options.length) {
            const closer = m.ns[u.i].filter((i) => field[i] < field[u.i]);
            if (closer.length && closer.every((i) => this.units[this.occ[i]]?.side === u.side)) {
              const path = this.bypass(u, o.target, field);
              if (path.length && this.occ[path[0]] === -1)
                u.detour = { target: o.target, mode, steps: path };
            }
          }
          if (u.detour) options.unshift(u.detour.steps[0]);
        }
        if (!options.length) break;
        const next = options[0],
          cost = m.price(next, this.rain);
        if (steps && cost > budget) break;
        if (u.detour) {
          u.detour.steps.shift();
          if (!u.detour.steps.length) delete u.detour;
        }
        this.relocate(u, next);
        steps++;
        budget -= cost;
        if (m.ns[u.i].some((j) => this.occ[j] >= 0 && this.units[this.occ[j]].side !== u.side)) break;
      }
      const contact = !this.pilot && m.ns[u.i].some((j) => this.units[this.occ[j]]?.side === 1 - u.side);
      u.fatigue = clamp(
        u.fatigue +
          (steps
            ? (mode === "press" ? 8 : 4) + (wet && !m.tiles[u.i].road ? 3 : 0)
            : contact
              ? mode === "press"
                ? 2
                : 0
              : -5),
      );
    }
    // A fresh formation ordered to an occupied strongpoint can relieve a
    // depleted garrison without leaving a hole for an initiative lottery.
    relieve() {
      for (const goal of this.goals) {
        const i = goal.i,
          u = this.units[this.occ[i]];
        if (
          !u ||
          u.routed ||
          u.disorder ||
          !this.map.tiles[i].strongpoint ||
          !u.supplied ||
          u.side !== goal.owner
        )
          continue;
        const current = u.order || this.corps[u.c].order;
        if (current.mode !== "hold" && current.target !== i) continue;
        if (u.hp > 55 && u.morale > 32) continue;
        const fresh = this.map.ns[i]
          .map((j) => this.units[this.occ[j]])
          .filter(
            (v) =>
              v &&
              v.side === u.side &&
              v.supplied &&
              !v.routed &&
              !v.disorder &&
              v.hp >= 70 &&
              v.morale >= 60 &&
              v.type !== "horse" &&
              (v.order || this.corps[v.c].order).target === i,
          )
          .sort((a, b) => b.hp - a.hp)[0];
        if (!fresh) continue;
        this.occ[u.i] = fresh.id;
        this.occ[fresh.i] = u.id;
        [fresh.i, u.i] = [u.i, fresh.i];
        // When the rear is open, clear the lane so the next relief can pass.
        const back = this.map.field(this.hq[u.side]);
        const space = this.map.ns[u.i]
          .filter(
            (j) =>
              this.occ[j] < 0 &&
              back[j] < back[u.i] &&
              !this.map.ns[j].some((k) => this.units[this.occ[k]]?.side === 1 - u.side),
          )
          .sort((a, b) => back[a] - back[b]);
        if (space.length) this.relocate(u, space[0]);
        u.order = { mode: "rally", target: -1 };
        fresh.order = { mode: "hold", target: -1 };
        this.event(this.corps[fresh.c].role + " relieved the garrison at " + goal.name + ".", u.side);
      }
    }
    protection(u) {
      const tile = this.map.tiles[u.i];
      const stance = (u.order || this.corps[u.c].order).mode;
      const prepared = !this.pilot && stance === "hold" && u.supplied;
      const garden = tile.garden;
      const enclosed = garden != null && u.supplied && this.units[this.occ[garden]]?.side !== 1 - u.side;
      const cover = tile.trees || tile.village || tile.z > 0.8;
      const factor = enclosed ? 0.32 : tile.strongpoint ? 0.55 : tile.walled ? 0.68 : cover ? 0.8 : 1;
      return factor * (prepared ? 0.8 : 1);
    }
    // Decide using the pre-loss neighborhood. A tired push can be
    // checked locally well before a formation is close to disintegration.
    checked(u, hit) {
      if (!hit || u.routed || u.disorder || (u.order || this.corps[u.c].order).mode !== "press")
        return false;
      const strain = Math.min(100, u.fatigue + 4);
      if (strain < 85 || u.morale - hit >= strain) return false;
      let balance = Cohesion.ready(u);
      for (const j of this.map.ns[u.i]) {
        const v = this.units[this.occ[j]];
        if (v) balance += (v.side === u.side ? 1 : -1) * Cohesion.ready(v);
      }
      return balance < 0;
    }
    passive(u) {
      return (
        u.routed ||
        u.disorder ||
        ["hold", "reserve", "rally"].includes((u.order || this.corps[u.c].order).mode)
      );
    }
    contest(rng) {
      const breaks = [];
      const m = this.map,
        losses = new Uint16Array(this.units.length);
      for (const u of this.units.filter(active)) {
        if (u.routed || u.disorder) continue;
        const rivals = m.ns[u.i]
          .map((j) => this.units[this.occ[j]])
          .filter(
            (v) => v && v.side !== u.side && !(this.localRecovery && this.passive(u) && this.passive(v)),
          );
        if (!rivals.length) continue;
        const mode = (u.order || this.corps[u.c].order).mode;
        const power =
          types[u.type].resolve *
          (mode === "press" ? 1.4 : mode === "rally" ? 0.5 : mode === "withdraw" ? 0.35 : 1) *
          (0.45 + u.morale / 180) *
          (1 - u.fatigue / 220) *
          (0.7 + u.hp / 300);
        const v = rivals[Math.floor(rng() * rivals.length)];
        const protection = this.protection(v);
        const weight = u.men ? Math.sqrt(u.men / Math.max(700, v.men)) : 1;
        losses[v.id] += Math.max(1, Math.round(power * (0.48 + rng() * 0.64) * protection * weight));
      }
      const checked = this.localRecovery ? this.units.map((u) => this.checked(u, losses[u.id])) : [];
      for (const u of this.units.filter(active)) {
        const hit = losses[u.id];
        u.hp = clamp(u.hp - hit);
        u.fatigue = clamp(u.fatigue + (hit ? 4 : 0));
        const support =
          !this.pilot &&
          hit &&
          m.ns[u.i].some((i) => {
            const v = this.units[this.occ[i]];
            return v?.side === u.side && !v.routed && !v.disorder;
          });
        u.morale = clamp(
          u.morale - hit * (support ? 1 : 1.25) - (u.supplied ? 0 : 4) - (u.fatigue > 85 ? 2 : 0),
        );
        if (this.armies && !u.routed && (!u.hp || (!u.disorder && (u.morale < 12 || checked[u.id]))))
          breaks.push({ i: u.i, c: this.corps[u.c], men: u.men });
        if (!u.hp) {
          this.relocate(u, -1);
          this.event(this.corps[u.c].name + " • " + types[u.type].name + " dispersed.", u.side);
        } else if (!u.routed && !u.disorder && (u.morale < 12 || checked[u.id])) {
          const from = u.i;
          if (this.armies) u.disorder = true;
          const back = m.field(
            this.localRecovery
              ? (Logistics.courier(this, this.corps[u.c]) ?? this.hq[u.side])
              : this.hq[u.side],
          );
          const free = m.ns[u.i]
            .filter(
              (i) => m.tiles[i].cost && this.occ[i] < 0 && (!this.localRecovery || back[i] < back[u.i]),
            )
            .sort((a, b) => back[a] - back[b]);
          if (free.length) this.relocate(u, free[0]);
          u.order = { mode: "rally", target: -1 };
          u.pending = null;
          if (this.localRecovery)
            u.setback = {
              turn: this.turn,
              from,
              to: u.i,
              reason: checked[u.id] ? "pressure" : "morale",
            };
          u.morale = checked[u.id] ? Math.max(24, u.morale) : 24;
          const message =
            this.localRecovery && u.i === from
              ? " checked in place."
              : checked[u.id]
                ? " fell back under pressure."
                : " fell back to rally.";
          this.event(this.corps[u.c].name + " • " + types[u.type].name + message, u.side);
        }
      }
      if (this.armies) Cohesion.propagate(this, breaks);
    }
    controller(g) {
      const occupant = this.units[this.occ[g.i]];
      if (!g.radius)
        return occupant?.routed || occupant?.disorder ? g.owner : (occupant?.side ?? g.owner);
      const presence = [0, 0];
      for (const i of this.map.disk(g.i, g.radius)) {
        const u = this.units[this.occ[i]];
        if (!u || u.routed || u.disorder) continue;
        const strength = ((u.men ?? 1750) / 1750) * (u.hp / 100) * (0.5 + u.morale / 200);
        presence[u.side] += strength * (i === g.i ? 2 : 1);
      }
      const s = Number(presence[1] > presence[0]);
      if (s === g.owner || presence[s] <= 1.15 * presence[1 - s]) {
        g.challenge = 0;
        return g.owner;
      }
      g.challenge =
        (s ? 1 : -1) * (1 + (Math.sign(g.challenge) === (s ? 1 : -1) ? Math.abs(g.challenge) : 0));
      if (Math.abs(g.challenge) < 2) return g.owner;
      g.challenge = 0;
      return s;
    }
    step() {
      if (this.done) throw Error("The battle has ended");
      const m = this.map,
        rng = random(this.config.seed + this.turn * 77777);
      if (this.armies) for (const a of Object.values(this.armies)) a.shock *= 0.7;
      this.dispatch();
      const queue = this.units
        .filter(active)
        .map((u) => [rng(), u])
        .sort((a, b) => a[0] - b[0]);
      for (const [, u] of queue) this.advance(u);
      if (m.geo) this.relieve();
      this.contest(rng);
      if (this.armies) {
        if (this.commands) Logistics.update(this);
        this.refresh(true, true);
        Cohesion.assess(this, true);
      }
      if (m.spec.finalControl) this.score = [0, 0];
      for (const g of this.goals) {
        const owner = this.controller(g);
        if (owner !== g.owner) {
          g.owner = owner;
          this.event(g.name + " taken by " + m.spec.sides[owner] + ".");
        }
        if (g.owner !== -1) this.score[g.owner] += g.value;
      }
      if (this.window) Cohesion.record(this);
      const out = [0, 1].map(
        (s) => !this.team(s).length && !this.corps.some((c) => c.side === s && c.due > this.turn),
      );
      if (
        out.some(Boolean) ||
        (!m.spec.finalControl && Math.max(...this.score) >= m.spec.target) ||
        this.turn >= m.spec.limit
      ) {
        this.done = true;
        this.winner =
          out[0] !== out[1]
            ? Number(out[0])
            : this.score[0] === this.score[1]
              ? -1
              : Number(this.score[1] > this.score[0]);
        if (this.armies) {
          this.result = Cohesion.verdict(this);
          this.winner = this.result.winner;
        }
        this.event(
          this.winner === -1
            ? "The field ends in a draw."
            : m.spec.sides[this.winner] + " wins the battle.",
        );
      } else {
        this.turn++;
        for (const c of this.corps) if (c.due === this.turn) this.deploy(c);
        const old = this.weather;
        this.weather = m.geo
          ? this.turn <= 30
            ? "Damp"
            : "Fair"
          : m.site === "austerlitz" && this.turn <= 12
            ? "Mist"
            : ["Cloud", "Fair", "Fair", "Rain", "Mist", "Fair"][Math.floor((this.turn - 1) / 12) % 6];
        if (old !== this.weather) this.event("Weather changed to " + this.weather.toLowerCase() + ".");
      }
      this.refresh();
      if (this.armies && !this.done) Cohesion.assess(this, false);
    }
    save() {
      const { config, turn, weather, score, done, winner, units, corps, goals, plans, log, memory } =
        this;
      return copy({
        version: 7,
        window: this.window,
        commands: this.commands,
        armies: this.armies,
        result: this.result,
        config,
        turn,
        weather,
        score,
        done,
        winner,
        units,
        corps,
        goals,
        plans,
        log,
        memory,
      });
    }
    static restore(data) {
      if (![2, 3, 4, 5, 6, 7].includes(data.version)) throw Error("Incompatible save");
      const config = { ...data.config };
      if (data.version === 2) config.edition = "pilot";
      if (data.version === 3 && config.edition !== "pilot") config.edition = "control";
      if (data.version === 4 && config.edition === "campaign") config.edition = "strategic";
      if (data.version === 5 && config.edition === "campaign") config.edition = "logistics";
      if (data.version === 6 && config.edition === "campaign") config.edition = "sustained";
      const g = new Campaign(config);
      if (g.window) {
        const start = g.map.spec.limit - Cohesion.victory.window + 1;
        const count = Math.max(0, data.turn + Number(data.done) - start);
        if (
          !Array.isArray(data.window) ||
          data.window.length !== count ||
          data.window.some(
            (r, j) =>
              r.turn !== start + j ||
              [r.claims, r.secured].some(
                (a) =>
                  !Array.isArray(a) ||
                  a.length !== g.goals.length ||
                  a.some((s) => ![-1, 0, 1].includes(s)),
              ) ||
              r.secured.some((s, k) => s !== -1 && s !== r.claims[k]),
          )
        )
          throw Error("Invalid scoring window");
        g.window = copy(data.window);
      }
      if (g.commands) {
        if (
          data.commands?.length !== 2 ||
          !data.units.every(
            (u) => Number.isInteger(u.stock) && u.stock >= 0 && u.stock <= Logistics.rules.capacity,
          )
        )
          throw Error("Missing logistics state");
        g.commands = copy(data.commands);
      }
      if (g.armies) {
        if (!data.armies) throw Error("Missing army state");
        g.armies = copy(data.armies);
        if (data.result) g.result = copy(data.result);
      }
      if (g.units.length !== data.units.length || g.corps.length !== data.corps.length)
        throw Error("Invalid roster");
      for (const key of [
        "turn",
        "weather",
        "score",
        "done",
        "winner",
        "units",
        "corps",
        "goals",
        "plans",
        "log",
        "memory",
      ])
        g[key] = copy(data[key]);
      g.occ.fill(-1);
      for (const u of g.units.filter(active)) {
        if (!g.map.tiles[u.i]?.cost || g.occ[u.i] !== -1) throw Error("Invalid deployment");
        g.occ[u.i] = u.id;
      }
      g.refresh();
      return g;
    }
  }
  const api = { Campaign, types, modes, roman, active };
  if (typeof module !== "undefined") module.exports = api;
  else root.GrandGame = api;
})(globalThis);
