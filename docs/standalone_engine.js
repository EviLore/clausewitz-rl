/**
 * Standalone client-side 12x12 Clausewitzian Digital Kriegsspiel engine + TacticalBot.
 *
 * Automatically activates in docs/arena.html when no local Python server is running
 * (e.g., on GitHub Pages), enabling zero-install browser play across all 25 Napoleonic
 * battle sites and all 4 Clausewitzian campaigns.
 */
(function (global) {
  'use strict';

  const ROWS = 12, COLS = 12, N_HEX = 144, HOLD = 144;
  const UNIT_CODES = ['INF', 'CAV', 'ART', 'HUS', 'TIR'];
  const PRIORITY = { HUS: 0, ART: 1, TIR: 2, CAV: 3, INF: 4 };
  const GROUND = new Set(['INF', 'CAV', 'TIR']);

  const BASE_STATS = {
    INF: { hp: 12.0, move: 2, attack: 4.4, range: 1, minRange: 1, vision: 2 },
    CAV: { hp: 13.0, move: 3, attack: 6.8, range: 1, minRange: 1, vision: 2 },
    ART: { hp: 7.0, move: 2, attack: 6.0, range: 3, minRange: 2, vision: 1 },
    HUS: { hp: 6.5, move: 4, attack: 3.2, range: 1, minRange: 1, vision: 4 },
    TIR: { hp: 8.5, move: 3, attack: 3.6, range: 2, minRange: 1, vision: 3 },
  };

  // EFFECTIVENESS[attacker][defender]
  const EFF = {
    INF: { INF: 1.0, CAV: 0.9, ART: 1.25, HUS: 0.95, TIR: 1.0 },
    CAV: { INF: 1.15, CAV: 1.0, ART: 1.6, HUS: 1.15, TIR: 1.35 },
    ART: { INF: 1.2, CAV: 1.05, ART: 1.1, HUS: 0.85, TIR: 0.95 },
    HUS: { INF: 0.7, CAV: 0.75, ART: 1.4, HUS: 1.0, TIR: 1.1 },
    TIR: { INF: 1.1, CAV: 0.8, ART: 1.1, HUS: 1.0, TIR: 1.0 },
  };

  const THEATERS = {
    schwerpunkt: {
      key: 'schwerpunkt',
      name: 'Schwerpunkt (1805 Open Maneuver)',
      cover_frac: 0.08, ridge_frac: 0.12, n_supply_nodes: 2, roster: [2, 3, 2, 1, 1],
      cover_defense: 0.65, ridge_defense: 0.78, cavalry_cover_attack_mult: 0.75, cavalry_cover_move_cost: 2,
      square_vs_cavalry_def: 0.45, square_vs_artillery_vuln: 1.45, tirailleur_cover_bonus: 1.25,
      flank_attack_mult: 1.25, pursuit_shaken_mult: 1.45, friction_prob: 0.04, morale_shock_mult: 1.0,
      culmination_dist: 9, supply_range: 11, out_of_supply_attrition: 0.5, out_of_supply_attack_mult: 0.75,
      base_vision_penalty: 0, hussar_vision: 4, hussar_move: 4, artillery_range: 3, artillery_attack: 6.0, max_turns: 30,
    },
    kleinkrieg: {
      key: 'kleinkrieg',
      name: 'Kleinkrieg (Villages & Squares)',
      cover_frac: 0.44, ridge_frac: 0.05, n_supply_nodes: 2, roster: [3, 1, 1, 1, 3],
      cover_defense: 0.45, ridge_defense: 0.78, cavalry_cover_attack_mult: 0.40, cavalry_cover_move_cost: 3,
      square_vs_cavalry_def: 0.35, square_vs_artillery_vuln: 1.45, tirailleur_cover_bonus: 1.45,
      flank_attack_mult: 1.25, pursuit_shaken_mult: 1.45, friction_prob: 0.08, morale_shock_mult: 1.15,
      culmination_dist: 8, supply_range: 10, out_of_supply_attrition: 0.6, out_of_supply_attack_mult: 0.75,
      base_vision_penalty: 0, hussar_vision: 4, hussar_move: 4, artillery_range: 3, artillery_attack: 6.0, max_turns: 32,
    },
    nebel_vedettes: {
      key: 'nebel_vedettes',
      name: 'Nebel & Vedettes (1806 Deep Fog)',
      cover_frac: 0.18, ridge_frac: 0.14, n_supply_nodes: 2, roster: [2, 2, 2, 3, 1],
      cover_defense: 0.65, ridge_defense: 0.78, cavalry_cover_attack_mult: 0.70, cavalry_cover_move_cost: 2,
      square_vs_cavalry_def: 0.45, square_vs_artillery_vuln: 1.45, tirailleur_cover_bonus: 1.25,
      flank_attack_mult: 1.40, pursuit_shaken_mult: 1.60, friction_prob: 0.08, morale_shock_mult: 1.40,
      culmination_dist: 8, supply_range: 10, out_of_supply_attrition: 0.6, out_of_supply_attack_mult: 0.75,
      base_vision_penalty: 1, hussar_vision: 5, hussar_move: 5, artillery_range: 4, artillery_attack: 6.5, max_turns: 30,
    },
    kulminationspunkt: {
      key: 'kulminationspunkt',
      name: 'Kulminationspunkt (1812 Winter)',
      cover_frac: 0.18, ridge_frac: 0.10, n_supply_nodes: 4, roster: [3, 2, 1, 2, 1],
      cover_defense: 0.65, ridge_defense: 0.78, cavalry_cover_attack_mult: 0.70, cavalry_cover_move_cost: 2,
      square_vs_cavalry_def: 0.45, square_vs_artillery_vuln: 1.45, tirailleur_cover_bonus: 1.25,
      flank_attack_mult: 1.25, pursuit_shaken_mult: 1.45, friction_prob: 0.18, morale_shock_mult: 1.50,
      culmination_dist: 4, supply_range: 6, out_of_supply_attrition: 1.6, out_of_supply_attack_mult: 0.45,
      base_vision_penalty: 0, hussar_vision: 4, hussar_move: 4, artillery_range: 3, artillery_attack: 6.0, max_turns: 34,
    },
  };

  const BOARD_SHAPES = [
    { key: 'austerlitz', name: 'Austerlitz (1805 · 12×12 Plateau)', obstacle_kind: 'void' },
    { key: 'somosierra', name: 'Somosierra (1808 · 12×6 Gorge)', obstacle_kind: 'void' },
    { key: 'waterloo', name: 'Waterloo (1815 · 8×12 Ridge Front)', obstacle_kind: 'void' },
    { key: 'borodino', name: 'Borodino (1812 · 10×10 Redoubt)', obstacle_kind: 'void' },
    { key: 'aspern_essling', name: 'Aspern-Essling (1809 · Twin Bridges)', obstacle_kind: 'river' },
    { key: 'berezina', name: 'Berezina (1812 · Central Causeway)', obstacle_kind: 'river' },
    { key: 'friedland', name: 'Friedland (1807 · Alle Hourglass)', obstacle_kind: 'void' },
    { key: 'leipzig', name: 'Leipzig (1813 · Nations Octagon)', obstacle_kind: 'void' },
    { key: 'jena_auerstedt', name: 'Jena-Auerstedt (1806 · Twin Valleys)', obstacle_kind: 'cliff' },
    { key: 'wagram', name: 'Wagram (1809 · Marchfeld Oblique)', obstacle_kind: 'void' },
    { key: 'arcole', name: 'Arcole (1796 · Marsh Causeways)', obstacle_kind: 'river',
      rows: ["#..........#", "#..........#", "#..........#", "##........##", "##..=##=..##", "####====####"] },
    { key: 'rivoli', name: 'Rivoli (1797 · Adige Gorge)', obstacle_kind: 'cliff',
      rows: ["..........##", "..........##", ".........###", ".......^^###", "......^#####", "......^#####"] },
    { key: 'marengo', name: 'Marengo (1800 · Fontanone Plain)', obstacle_kind: 'river',
      rows: ["............", "............", "............", "............", ".###........", "....##..##.."] },
    { key: 'salamanca', name: 'Salamanca (1812 · The Arapiles)', obstacle_kind: 'void',
      rows: ["##........##", "#..........#", "............", "............", "...^^.......", "...^........"] },
    { key: 'lodi', name: 'Lodi (1796 · Adda Bridge)', obstacle_kind: 'river',
      rows: ["............", "............", "............", "............", "............", "#####==#####"] },
    { key: 'pyramids', name: 'Pyramids (1798 · Nile Bank)', obstacle_kind: 'void',
      rows: ["........####", ".........###", ".........###", "..===.....##", "..===......#", "...===.....#"] },
    { key: 'eylau', name: 'Eylau (1807 · Frozen Ponds)', obstacle_kind: 'void',
      rows: ["#..........#", "............", "............", "...^^^^.....", ".===........", "#==........."] },
    { key: 'dresden', name: 'Dresden (1813 · Elbe Districts)', obstacle_kind: 'void',
      rows: ["#..........#", "#...........", "............", "...++..++...", "##.++.......", "###........."] },
    { key: 'ligny', name: 'Ligny (1815 · Village Chain)', obstacle_kind: 'river',
      rows: ["............", "............", "............", ".........++.", "..++...##...", "##..++#....#"] },
    { key: 'corunna', name: 'Corunna (1809 · Elviña Ridge)', obstacle_kind: 'void',
      rows: ["###.......##", "##........##", "#..........#", "#..^^^......", "......^++...", ".......+...."] },
    { key: 'vimeiro', name: 'Vimeiro (1808 · Coastal Heights)', obstacle_kind: 'void',
      rows: ["##..........", "##..........", "###.........", "###^^.......", "##...^^.....", "#......+...."] },
    { key: 'talavera', name: 'Talavera (1809 · Flank Hill)', obstacle_kind: 'void',
      rows: ["############", "#...........", "#...........", "...........#", ".^^........#", ".^^.......##"] },
    { key: 'busaco', name: 'Buçaco (1810 · Long Crest)', obstacle_kind: 'cliff',
      rows: ["##........##", "##........##", "##.........#", "##.^^......#", "#....^^....#", "#......^...#"] },
    { key: 'badajoz', name: 'Badajoz (1812 · Walled City)', obstacle_kind: 'void',
      rows: ["##........##", "#..........#", "............", "..#..++..#..", "..##.==.##..", "....#..#...."] },
    { key: 'quatre_bras', name: 'Quatre Bras (1815 · Crossroads)', obstacle_kind: 'void',
      rows: ["####....####", "###......###", "###......###", "###..==..###", "##...==...##", "============"] },
  ];
  const SHAPE_BY_KEY = Object.fromEntries(BOARD_SHAPES.map((s) => [s.key, s]));

  // Precompute odd-r hex neighbors & exact hex distances
  const NEIGHBORS = Array.from({ length: N_HEX }, (_, i) => {
    const r = Math.floor(i / COLS), c = i % COLS;
    const deltas = (r & 1)
      ? [[-1, 0], [-1, 1], [0, -1], [0, 1], [1, 0], [1, 1]]
      : [[-1, -1], [-1, 0], [0, -1], [0, 1], [1, -1], [1, 0]];
    const out = [];
    for (const [dr, dc] of deltas) {
      const nr = r + dr, nc = c + dc;
      if (nr >= 0 && nr < ROWS && nc >= 0 && nc < COLS) out.push(nr * COLS + nc);
    }
    return out;
  });

  function hexDist(a, b) {
    const ra = Math.floor(a / COLS), ca = a % COLS;
    const rb = Math.floor(b / COLS), cb = b % COLS;
    const xa = ca - Math.floor((ra - (ra & 1)) / 2), za = ra, ya = -xa - za;
    const xb = cb - Math.floor((rb - (rb & 1)) / 2), zb = rb, yb = -xb - zb;
    return Math.max(Math.abs(xa - xb), Math.abs(ya - yb), Math.abs(za - zb));
  }

  function makeRng(seed) {
    let s = (seed >>> 0) || 42;
    return () => {
      s = (s + 0x6D2B79F5) >>> 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function boardShapeMask(shapeKey) {
    const mask = new Array(N_HEX).fill(false);
    for (let h = 0; h < 72; h++) {
      const r = Math.floor(h / COLS), c = h % COLS;
      let ok = true;
      if (shapeKey === 'somosierra') ok = c >= 3 && c <= 8;
      else if (shapeKey === 'waterloo') ok = r >= 2;
      else if (shapeKey === 'borodino') ok = r >= 1 && c >= 1 && c <= 10;
      else if (shapeKey === 'aspern_essling') ok = r !== 5 || c === 2 || c === 3 || c === 8 || c === 9;
      else if (shapeKey === 'berezina') ok = r !== 5 || (c >= 4 && c <= 7);
      else if (shapeKey === 'friedland') ok = r <= 2 ? (c >= 1 && c <= 10) : r <= 4 ? (c >= 2 && c <= 9) : (c >= 3 && c <= 8);
      else if (shapeKey === 'leipzig') ok = (r + c >= 3) && (r + (COLS - 1 - c) >= 3);
      else if (shapeKey === 'jena_auerstedt') ok = !(r >= 4 && (c === 5 || c === 6));
      else if (shapeKey === 'wagram') ok = Math.abs((c - 5.5) + (5 - r) * 0.42) <= 4.35;
      else if (SHAPE_BY_KEY[shapeKey]?.rows) ok = SHAPE_BY_KEY[shapeKey].rows[r][c] !== '#';
      mask[h] = ok;
      mask[143 - h] = ok;
    }
    return mask;
  }

  function previewTerrain(key) {
    const rows = SHAPE_BY_KEY[key]?.rows;
    return boardShapeMask(key).map((open, i) => {
      if (!open) return 4;
      const h = Math.min(i, 143 - i);
      const mark = rows?.[Math.floor(h / COLS)][h % COLS];
      return mark === '^' ? 2 : mark === '+' ? 1 : 0;
    });
  }

  class StandaloneGame {
    constructor(theaterKey, boardShapeKey, p0Id, p1Id, seed) {
      this.doc = THEATERS[theaterKey] || THEATERS.schwerpunkt;
      if (boardShapeKey === 'random' || boardShapeKey === 'random_all') {
        const count = boardShapeKey === 'random' ? 10 : BOARD_SHAPES.length;
        const tmpRng = makeRng(seed || Date.now());
        boardShapeKey = BOARD_SHAPES[Math.floor(tmpRng() * count)].key;
      }
      this.shapeSpec = SHAPE_BY_KEY[boardShapeKey] || SHAPE_BY_KEY.aspern_essling;
      this.seed = seed || Math.floor(Math.random() * 100000);
      this.rng = makeRng(this.seed);
      this.p0_id = p0Id;
      this.p1_id = p1Id;
      this.p0_label = StandaloneArena.labelFor(p0Id);
      this.p1_label = StandaloneArena.labelFor(p1Id);

      this.turn = 1;
      this.current_player = 0;
      this.done = false;
      this.winner = null;
      this.end_reason = null;
      this.hq_contested_by = [null, null];
      this.events = [];
      this.event_seq = 0;
      this.series = [];
      this.n_decisions = 0;
      this.friction_events = 0;

      this._buildMapAndUnits();
      this._recomputeSupply();
      this._recordSeries();
    }

    _buildMapAndUnits() {
      const mask = boardShapeMask(this.shapeSpec.key);
      this.terrain = previewTerrain(this.shapeSpec.key);
      const fixed = new Set();
      const rows = this.shapeSpec.rows;
      if (rows) rows.join('').split('').forEach((mark, h) => {
        if ('^+='.includes(mark)) fixed.add(h);
      });

      // Pick symmetric HQs (top row playable nearest center -> hq1; mirror -> hq0)
      let topRow = 0;
      while (topRow < 6 && !mask.slice(topRow * COLS, (topRow + 1) * COLS).some(Boolean)) topRow++;
      const topPlayable = [];
      for (let c = 0; c < COLS; c++) if (mask[topRow * COLS + c]) topPlayable.push(topRow * COLS + c);
      const hq1 = topPlayable[Math.floor(topPlayable.length / 2)];
      const hq0 = 143 - hq1;
      this.hq = [hq0, hq1];
      this.terrain[hq0] = 3;
      this.terrain[hq1] = 3;

      // Symmetric Supply Magazines
      this.depot_owner = new Array(N_HEX).fill(-1);
      this.depot_owner[hq0] = 0;
      this.depot_owner[hq1] = 1;
      const midCands = [];
      for (let h = 0; h < 72; h++) {
        const r = Math.floor(h / COLS);
        if (mask[h] && !fixed.has(h) && h !== hq1 && r >= topRow + 2 && r <= 5) midCands.push(h);
      }
      const nPairs = Math.max(1, Math.floor(this.doc.n_supply_nodes / 2));
      this.supply_nodes = [];
      const protectedHex = new Set([hq0, hq1, ...fixed]);
      for (let p = 0; p < nPairs && midCands.length; p++) {
        const pick = midCands.splice(Math.floor(this.rng() * midCands.length), 1)[0];
        const mir = 143 - pick;
        this.terrain[pick] = 3;
        this.terrain[mir] = 3;
        this.supply_nodes.push(pick, mir);
        protectedHex.add(pick);
        protectedHex.add(mir);
      }

      // Symmetric Woods & Ridges
      const playableTop = [];
      for (let h = 0; h < 72; h++) if (mask[h] && !protectedHex.has(h)) playableTop.push(h);
      const size = playableTop.length + fixed.size;
      const budget = (type, fraction) => Math.max(0, Math.round(size * fraction)
        - [...fixed].filter(h => this.terrain[h] === type).length);
      const nCover = budget(1, this.doc.cover_frac);
      const nRidge = budget(2, this.doc.ridge_frac);
      const shuffled = playableTop.slice().sort(() => this.rng() - 0.5);
      for (let k = 0; k < nCover && k < shuffled.length; k++) {
        const h = shuffled[k];
        this.terrain[h] = 1;
        this.terrain[143 - h] = 1;
      }
      for (let k = nCover; k < nCover + nRidge && k < shuffled.length; k++) {
        const h = shuffled[k];
        this.terrain[h] = 2;
        this.terrain[143 - h] = 2;
      }

      // Deploy symmetric corps rosters near each HQ
      const deployNear = (hqIdx, isTop) => {
        const cands = [];
        for (let h = 0; h < N_HEX; h++) {
          if (!mask[h] || h === hq0 || h === hq1) continue;
          const r = Math.floor(h / COLS);
          if ((isTop && r <= topRow + 3) || (!isTop && r >= 11 - topRow - 3)) {
            cands.push({ h, d: hexDist(h, hqIdx) + this.rng() * 0.6 });
          }
        }
        cands.sort((a, b) => a.d - b.d);
        return cands.map((x) => x.h);
      };
      const dep0 = deployNear(hq0, false);
      const dep1 = deployNear(hq1, true);

      this.units = [];
      let uid = 0;
      const spawnSide = (owner, spots) => {
        let si = 0;
        UNIT_CODES.forEach((code, idx) => {
          const count = this.doc.roster[idx];
          for (let k = 0; k < count && si < spots.length; k++) {
            const st = this.unitStats(code);
            this.units.push({
              uid: uid++,
              owner,
              type: code,
              pos: spots[si++],
              hp: st.hp,
              max_hp: st.hp,
              morale: 1.0,
              ready: owner === 0,
              entrenched: false,
              square: false,
              in_supply: true,
              alive: true,
            });
          }
        });
      };
      spawnSide(0, dep0);
      spawnSide(1, dep1);
      this.initial_hp = [
        this.units.filter((u) => u.owner === 0).reduce((s, u) => s + u.max_hp, 0),
        this.units.filter((u) => u.owner === 1).reduce((s, u) => s + u.max_hp, 0),
      ];
    }

    unitStats(type) {
      const b = BASE_STATS[type];
      if (type === 'HUS') return { ...b, vision: this.doc.hussar_vision, move: this.doc.hussar_move };
      if (type === 'ART') return { ...b, range: this.doc.artillery_range, attack: this.doc.artillery_attack };
      return { ...b };
    }

    unitAt(h) {
      return this.units.find((u) => u.alive && u.pos === h) || null;
    }

    visionRange(u) {
      const base = this.unitStats(u.type).vision;
      const ridgeBonus = this.terrain[u.pos] === 2 ? 1 : 0;
      const pen = u.type === 'HUS' ? 0 : this.doc.base_vision_penalty;
      return Math.max(1, base + ridgeBonus - pen);
    }

    visibilityMap(player) {
      const vis = new Array(N_HEX).fill(false);
      for (const u of this.units) {
        if (!u.alive || u.owner !== player) continue;
        const vr = this.visionRange(u);
        for (let h = 0; h < N_HEX; h++) {
          if (this.terrain[h] !== 4 && hexDist(u.pos, h) <= vr) vis[h] = true;
        }
      }
      vis[this.hq[player]] = true;
      for (const m of this.supply_nodes) if (this.depot_owner[m] === player) vis[m] = true;
      return vis;
    }

    visibleEnemySet(player) {
      const vis = this.visibilityMap(player);
      const seen = new Set();
      for (const e of this.units) {
        if (!e.alive || e.owner === player) continue;
        if (!vis[e.pos]) continue;
        if (this.terrain[e.pos] === 1) {
          const spotted = this.units.some((f) =>
            f.alive && f.owner === player && hexDist(f.pos, e.pos) <= (f.type === 'HUS' ? 2 : 1)
          );
          if (!spotted) continue;
        }
        seen.add(e.uid);
      }
      return seen;
    }

    _recomputeSupply() {
      this.sup_dist = [new Array(N_HEX).fill(-1), new Array(N_HEX).fill(-1)];
      for (let p = 0; p < 2; p++) {
        const dist = this.sup_dist[p];
        const q = [];
        for (let h = 0; h < N_HEX; h++) {
          if (this.terrain[h] === 3 && this.depot_owner[h] === p) {
            dist[h] = 0;
            q.push(h);
          }
        }
        let head = 0;
        while (head < q.length) {
          const cur = q[head++];
          if (dist[cur] >= this.doc.supply_range) continue;
          for (const nb of NEIGHBORS[cur]) {
            if (this.terrain[nb] === 4 || dist[nb] >= 0) continue;
            const occ = this.unitAt(nb);
            if (occ && occ.owner !== p) continue;
            dist[nb] = dist[cur] + 1;
            q.push(nb);
          }
        }
        for (const u of this.units) if (u.alive && u.owner === p) u.in_supply = dist[u.pos] >= 0;
      }
    }

    frictionProb(u) {
      const d = hexDist(u.pos, this.hq[u.owner]);
      return Math.min(0.45, this.doc.friction_prob + 0.006 * d + (u.morale < 0.3 ? 0.08 : 0));
    }

    activeUnit() {
      const ready = this.units.filter((u) => u.alive && u.owner === this.current_player && u.ready);
      if (!ready.length) return null;
      ready.sort((a, b) => (PRIORITY[a.type] - PRIORITY[b.type]) || (a.uid - b.uid));
      return ready[0];
    }

    isFlanked(target) {
      const adj = NEIGHBORS[target.pos].filter((nb) => {
        const u = this.unitAt(nb);
        return u && u.owner !== target.owner && GROUND.has(u.type);
      });
      return adj.length >= 2;
    }

    expectedDamage(att, def) {
      const st = this.unitStats(att.type);
      let dmg = st.attack * (0.45 + 0.55 * (att.hp / att.max_hp)) * (0.65 + 0.35 * att.morale);
      dmg *= (EFF[att.type][def.type] || 1.0);
      const t = this.terrain[def.pos];
      if (t === 1) dmg *= this.doc.cover_defense;
      else if (t === 2) dmg *= this.doc.ridge_defense;
      else if (t === 3) dmg *= (1 + this.doc.cover_defense) * 0.5;
      if (att.type === 'CAV' && t === 1) dmg *= this.doc.cavalry_cover_attack_mult;
      if (att.type === 'TIR' && this.terrain[att.pos] === 1) dmg *= this.doc.tirailleur_cover_bonus;
      if (def.square) {
        if (att.type === 'CAV' || att.type === 'HUS') dmg *= this.doc.square_vs_cavalry_def;
        else if (att.type === 'ART') dmg *= this.doc.square_vs_artillery_vuln;
      } else if (def.entrenched) dmg *= 0.85;
      if (this.isFlanked(def)) dmg *= this.doc.flank_attack_mult;
      if (def.morale < 0.3 && (att.type === 'CAV' || att.type === 'HUS')) dmg *= this.doc.pursuit_shaken_mult;
      if (!att.in_supply) dmg *= this.doc.out_of_supply_attack_mult;
      const sd = this.sup_dist[att.owner][att.pos];
      if (sd > this.doc.culmination_dist) dmg *= Math.max(0.6, 1 - 0.08 * (sd - this.doc.culmination_dist));
      return Number(Math.max(0.5, dmg).toFixed(2));
    }

    legalMovesAndAttacks(u) {
      if (!u) return { moves: [], attacks: [] };
      const st = this.unitStats(u.type);
      const moves = [];
      const bestCost = new Map([[u.pos, 0]]);
      const pq = [[0, u.pos]];
      while (pq.length) {
        pq.sort((a, b) => a[0] - b[0]);
        const [cost, cur] = pq.shift();
        if (cost > (bestCost.get(cur) ?? 999)) continue;
        for (const nb of NEIGHBORS[cur]) {
          if (this.terrain[nb] === 4 || this.unitAt(nb)) continue;
          let stepCost = 1;
          if (this.terrain[nb] === 2) stepCost = 2;
          else if (this.terrain[nb] === 1 && u.type === 'CAV') stepCost = this.doc.cavalry_cover_move_cost;
          const nc = cost + stepCost;
          if (nc <= st.move && nc < (bestCost.get(nb) ?? 999)) {
            bestCost.set(nb, nc);
            moves.push(nb);
            pq.push([nc, nb]);
          }
        }
      }
      const rangeMax = st.range + (u.type === 'ART' && this.terrain[u.pos] === 2 ? 1 : 0);
      const seenEnemies = this.visibleEnemySet(u.owner);
      const attacks = [];
      for (const e of this.units) {
        if (!e.alive || e.owner === u.owner || !seenEnemies.has(e.uid)) continue;
        const d = hexDist(u.pos, e.pos);
        if (d >= st.minRange && d <= rangeMax) {
          attacks.push({
            hex: e.pos,
            target_uid: e.uid,
            target_type: e.type,
            expected_damage: this.expectedDamage(u, e),
            flanked: this.isFlanked(e),
            target_shaken: e.morale < 0.3,
            target_square: e.square,
            spotted: true,
          });
        }
      }
      return { moves: [...new Set(moves)], attacks };
    }

    scoreOf(p) {
      const hp = this.units.filter((u) => u.alive && u.owner === p).reduce((s, u) => s + u.hp, 0) / Math.max(1, this.initial_hp[p]);
      const alive = this.units.filter((u) => u.alive && u.owner === p);
      const mor = alive.length ? alive.reduce((s, u) => s + u.morale, 0) / alive.length : 0;
      const nodes = this.supply_nodes.length
        ? this.supply_nodes.filter((h) => this.depot_owner[h] === p).length / this.supply_nodes.length
        : 0;
      return 0.5 * hp + 0.2 * mor + 0.3 * nodes;
    }

    _recordSeries() {
      const s0 = this.scoreOf(0), s1 = this.scoreOf(1);
      const last = this.series[this.series.length - 1];
      const pt = { turn: this.turn, score0: Number(s0.toFixed(3)), score1: Number(s1.toFixed(3)), pot0: Number((s0 - s1).toFixed(3)) };
      if (last && last.turn === this.turn) this.series[this.series.length - 1] = pt;
      else this.series.push(pt);
    }

    step(action) {
      if (this.done) return;
      const u = this.activeUnit();
      if (!u) { this._endPlayerPhase(); return; }
      const { moves, attacks } = this.legalMovesAndAttacks(u);
      this.n_decisions++;

      if (action === HOLD) {
        const before = u.morale;
        u.morale = Math.min(1.0, u.morale + (u.in_supply ? 0.16 : 0.08));
        u.entrenched = true;
        u.square = u.type === 'INF';
        u.ready = false;
        this.events.push({ type: 'hold', turn: this.turn, player: u.owner, unit: u.uid, square: u.square, rallied: Number((u.morale - before).toFixed(2)) });
      } else if (attacks.some((a) => a.hex === action)) {
        const target = this.unitAt(action);
        const dmg = this.expectedDamage(u, target);
        const morHit = Math.min(0.45, (dmg / target.max_hp) * 0.42 * this.doc.morale_shock_mult);
        target.hp = Number(Math.max(0, target.hp - dmg).toFixed(1));
        target.morale = Math.max(0.05, target.morale - morHit);
        let killed = false;
        if (target.hp <= 0) { target.alive = false; killed = true; }
        else if (hexDist(u.pos, target.pos) === 1 && GROUND.has(target.type)) {
          const ret = Number((this.expectedDamage(target, u) * 0.4).toFixed(1));
          u.hp = Number(Math.max(0, u.hp - ret).toFixed(1));
          if (u.hp <= 0) u.alive = false;
        }
        u.entrenched = false; u.square = false; u.ready = false;
        this.events.push({ type: 'attack', turn: this.turn, player: u.owner, unit: u.uid, from: u.pos, to: action, damage: dmg, morale_hit: morHit, killed });
      } else if (moves.includes(action)) {
        const from = u.pos;
        const fric = this.rng() < this.frictionProb(u);
        u.entrenched = false; u.square = false; u.ready = false;
        if (fric) {
          this.friction_events++;
          this.events.push({ type: 'move', turn: this.turn, player: u.owner, unit: u.uid, from, to: from, friction: true });
        } else {
          u.pos = action;
          if (this.terrain[action] === 3 && action !== this.hq[0] && action !== this.hq[1] && this.depot_owner[action] !== u.owner) {
            this.depot_owner[action] = u.owner;
            for (const e of this.units) if (e.alive && e.owner !== u.owner) e.morale = Math.max(0.05, e.morale - 0.06);
          }
          this.events.push({ type: 'move', turn: this.turn, player: u.owner, unit: u.uid, from, to: action, friction: false });
        }
      } else {
        u.ready = false;
      }

      this.event_seq++;
      if (this.events.length > 160) this.events.shift();
      this._recomputeSupply();
      this._checkVictory();
      if (!this.done && !this.activeUnit()) this._endPlayerPhase();
      this._recordSeries();
    }

    _endPlayerPhase() {
      const other = 1 - this.current_player;
      // Check HQ hold victory on start of next phase
      const occOtherHq = this.unitAt(this.hq[other]);
      if (occOtherHq && occOtherHq.owner === this.current_player) {
        if (this.hq_contested_by[other] === this.current_player) {
          this.done = true; this.winner = this.current_player; this.end_reason = 'hq_captured'; return;
        }
        this.hq_contested_by[other] = this.current_player;
      } else {
        this.hq_contested_by[other] = null;
      }

      this.current_player = other;
      if (this.current_player === 0) {
        this.turn++;
        for (const u of this.units) {
          if (u.alive && !u.in_supply) {
            u.hp = Number(Math.max(0, u.hp - this.doc.out_of_supply_attrition).toFixed(1));
            u.morale = Math.max(0.05, u.morale - 0.08);
            if (u.hp <= 0) u.alive = false;
          }
        }
      }
      for (const u of this.units) if (u.alive && u.owner === this.current_player) u.ready = true;
      this._checkVictory();
    }

    _checkVictory() {
      const a0 = this.units.some((u) => u.alive && u.owner === 0);
      const a1 = this.units.some((u) => u.alive && u.owner === 1);
      if (!a0 && !a1) { this.done = true; this.winner = null; this.end_reason = 'mutual_destruction'; }
      else if (!a1) { this.done = true; this.winner = 0; this.end_reason = 'annihilation'; }
      else if (!a0) { this.done = true; this.winner = 1; this.end_reason = 'annihilation'; }
      else if (this.turn > this.doc.max_turns) {
        const s0 = this.scoreOf(0), s1 = this.scoreOf(1);
        this.done = true;
        this.winner = Math.abs(s0 - s1) < 0.01 ? null : (s0 > s1 ? 0 : 1);
        this.end_reason = 'turn_limit';
      }
    }

    tacticalBotAct() {
      const u = this.activeUnit();
      if (!u) return HOLD;
      const { moves, attacks } = this.legalMovesAndAttacks(u);
      const enemy = 1 - u.owner;
      const enemyHq = this.hq[enemy];
      const ownHq = this.hq[u.owner];
      let bestAct = HOLD, bestScore = -0.1;
      if (u.morale < 0.3 && u.in_supply) bestScore += 2.2;
      if (u.type === 'INF') {
        const cavNear = this.units.some((e) => e.alive && e.owner === enemy && e.type === 'CAV' && hexDist(u.pos, e.pos) <= 3);
        if (cavNear) bestScore += 2.0;
      }
      for (const a of attacks) {
        const t = this.unitAt(a.hex);
        let sc = a.expected_damage * (t.type === 'ART' ? 1.35 : 1.0);
        if (a.expected_damage >= t.hp * 0.92) sc += 5.5;
        if (t.pos === ownHq) sc += 12.0;
        if (a.target_shaken && (u.type === 'CAV' || u.type === 'HUS')) sc += 2.0;
        if (a.target_square && (u.type === 'ART' || u.type === 'TIR')) sc += 2.0;
        sc += (this.rng() - 0.5) * 0.25;
        if (sc > bestScore) { bestScore = sc; bestAct = a.hex; }
      }
      const unowned = this.supply_nodes.filter((h) => this.depot_owner[h] !== u.owner);
      for (const h of moves) {
        let sc = 0;
        if (h === enemyHq) sc += 6.5;
        if (unowned.includes(h)) sc += 3.6;
        const targetHex = unowned.length && hexDist(u.pos, unowned[0]) < hexDist(u.pos, enemyHq) ? unowned[0] : enemyHq;
        sc += 0.55 * (hexDist(u.pos, targetHex) - hexDist(h, targetHex));
        if (u.type === 'ART' && this.terrain[h] === 2) sc += 1.6;
        if ((u.type === 'INF' || u.type === 'TIR') && this.terrain[h] === 1) sc += 1.2;
        if (u.type === 'CAV' && this.terrain[h] === 1 && this.doc.cavalry_cover_attack_mult < 0.65) sc -= 1.8;
        if (this.sup_dist[u.owner][h] < 0 && u.type !== 'HUS') sc -= 1.4;
        sc += (this.rng() - 0.5) * 0.25;
        if (sc > bestScore) { bestScore = sc; bestAct = h; }
      }
      return bestAct;
    }

    randomBotAct() {
      const u = this.activeUnit();
      if (!u) return HOLD;
      const { moves, attacks } = this.legalMovesAndAttacks(u);
      const legal = [...moves, ...attacks.map((a) => a.hex), HOLD];
      return legal[Math.floor(this.rng() * legal.length)];
    }

    stepAI(steps = 1) {
      for (let s = 0; s < steps && !this.done; s++) {
        const curId = this.current_player === 0 ? this.p0_id : this.p1_id;
        if (curId === 'human') break;
        const act = curId === 'random' ? this.randomBotAct() : this.tacticalBotAct();
        this.step(act);
      }
    }

    serialize() {
      const active = this.activeUnit();
      const curId = this.current_player === 0 ? this.p0_id : this.p1_id;
      const awaiting_human = !this.done && curId === 'human' && active !== null;
      const { moves, attacks } = awaiting_human ? this.legalMovesAndAttacks(active) : { moves: [], attacks: [] };
      const vis0 = this.visibilityMap(0), vis1 = this.visibilityMap(1);
      const hp0 = this.units.filter((u) => u.alive && u.owner === 0).reduce((s, u) => s + u.hp, 0) / Math.max(1, this.initial_hp[0]);
      const hp1 = this.units.filter((u) => u.alive && u.owner === 1).reduce((s, u) => s + u.hp, 0) / Math.max(1, this.initial_hp[1]);
      const a0 = this.units.filter((u) => u.alive && u.owner === 0);
      const a1 = this.units.filter((u) => u.alive && u.owner === 1);
      const morale0 = a0.length ? a0.reduce((s, u) => s + u.morale, 0) / a0.length : 0;
      const morale1 = a1.length ? a1.reduce((s, u) => s + u.morale, 0) / a1.length : 0;
      const nodes0 = this.supply_nodes.length ? this.supply_nodes.filter((h) => this.depot_owner[h] === 0).length / this.supply_nodes.length : 0;
      const nodes1 = this.supply_nodes.length ? this.supply_nodes.filter((h) => this.depot_owner[h] === 1).length / this.supply_nodes.length : 0;
      const s0 = this.scoreOf(0), s1 = this.scoreOf(1);
      return {
        theater: this.doc.key,
        name: this.doc.name,
        board_shape: this.shapeSpec.key,
        board_shape_name: this.shapeSpec.name,
        obstacle_kind: this.shapeSpec.obstacle_kind,
        turn: this.turn,
        max_turns: this.doc.max_turns,
        current_player: this.current_player,
        done: this.done,
        winner: this.winner,
        end_reason: this.end_reason,
        p0_label: this.p0_label,
        p1_label: this.p1_label,
        awaiting_human,
        active_uid: active ? active.uid : null,
        active_pos: active ? active.pos : null,
        active_friction: active ? this.frictionProb(active) : 0,
        hold_action: HOLD,
        legal_moves: moves,
        legal_attacks: attacks,
        hq: this.hq,
        hq_contested_by: this.hq_contested_by,
        terrain: this.terrain,
        depot_owner: this.depot_owner,
        vis0, vis1,
        sup0: this.sup_dist[0].map((d) => d >= 0),
        sup1: this.sup_dist[1].map((d) => d >= 0),
        sup_dist0: this.sup_dist[0],
        sup_dist1: this.sup_dist[1],
        culmination_dist: this.doc.culmination_dist,
        doctrine_params: this.doc,
        hp0, hp1, morale0, morale1, nodes0, nodes1,
        units: this.units.map((u) => {
          const st = this.unitStats(u.type);
          return {
            ...u,
            shaken: u.morale < 0.3,
            attack: st.attack,
            attack_range: st.range,
            move: st.move,
            vision: this.visionRange(u),
            friction_prob: this.frictionProb(u),
            culmination_mult: this.sup_dist[u.owner][u.pos] > this.doc.culmination_dist ? 0.84 : 1.0,
          };
        }),
        events: this.events,
        event_seq: this.event_seq,
        latest_staff: [],
        research: {
          score0: s0, score1: s1, potential0: s0 - s1,
          n_decisions: this.n_decisions, friction_events: this.friction_events,
          vis_pct0: vis0.filter(Boolean).length / N_HEX,
          vis_pct1: vis1.filter(Boolean).length / N_HEX,
          series: this.series,
          policy_telemetry: [],
          staff_history: [],
        },
      };
    }
  }

  const STATIC_RESEARCH = {
    elo_leaderboard: {
      total_games: 444,
      leaderboard: [
        { label: 'Qwen3-4B GRPO (Base-KL)', kind: 'llm', elo: 1209.5, win_rate: 0.864, wins: 38, draws: 0, losses: 6 },
        { label: 'Qwen3.5-4B Vision VLM', kind: 'vlm', elo: 1010.3, win_rate: 0.659, wins: 29, draws: 0, losses: 15 },
        { label: 'TacticalBot', kind: 'heuristic', elo: 1000.0, win_rate: 0.675, wins: 54, draws: 0, losses: 26 },
        { label: 'Champion PPO (FiLM+Replay+League)', kind: 'checkpoint', elo: 980.3, win_rate: 0.65, wins: 52, draws: 0, losses: 28 },
        { label: 'CBP / S&P PPO', kind: 'checkpoint', elo: 937.4, win_rate: 0.594, wins: 47, draws: 1, losses: 32 },
        { label: 'Replay PPO', kind: 'checkpoint', elo: 881.5, win_rate: 0.519, wins: 41, draws: 1, losses: 38 },
        { label: 'Naive PPO', kind: 'checkpoint', elo: 867.5, win_rate: 0.5, wins: 40, draws: 0, losses: 40 },
        { label: 'Doctrine-FiLM PPO', kind: 'checkpoint', elo: 858.2, win_rate: 0.488, wins: 39, draws: 0, losses: 41 },
        { label: 'Doctrine-FiLM PPO (10-Sites)', kind: 'checkpoint', elo: 839.3, win_rate: 0.462, wins: 37, draws: 0, losses: 43 },
        { label: 'EWC + KL PPO', kind: 'checkpoint', elo: 810.4, win_rate: 0.425, wins: 34, draws: 0, losses: 46 },
        { label: 'Doctrine-FiLM PPO (League)', kind: 'checkpoint', elo: 790.5, win_rate: 0.4, wins: 32, draws: 0, losses: 48 },
        { label: 'RandomBot', kind: 'heuristic', elo: -345.5, win_rate: 0.0, wins: 0, draws: 0, losses: 80 },
      ],
    },
    neural_cl: {
      methods: [
        { label: 'Replay PPO', n_seeds: 3, final_wr: 0.496, final_wr_std: 0.075, forgetting: 0.05, bwt: 0.111 },
        { label: 'Doctrine-FiLM PPO', n_seeds: 3, final_wr: 0.479, final_wr_std: 0.091, forgetting: 0.078, bwt: 0.05 },
        { label: 'CBP / S&P PPO', n_seeds: 3, final_wr: 0.429, final_wr_std: 0.024, forgetting: 0.072, bwt: 0.105 },
        { label: 'Naive PPO', n_seeds: 3, final_wr: 0.396, final_wr_std: 0.072, forgetting: 0.072, bwt: 0.067 },
        { label: 'EWC + KL PPO', n_seeds: 3, final_wr: 0.342, final_wr_std: 0.041, forgetting: 0.1, bwt: -0.05 },
      ],
    },
    vlm_cl: [
      { mode: 'vision', zero_shot_wr: 0.5625, final_wr: 0.25, forgetting: 0.25, bwt: 0.0 },
      { mode: 'text', zero_shot_wr: 0.3125, final_wr: 0.375, forgetting: 0.0, bwt: 0.167 },
    ],
  };

  const games = new Map();
  let nextId = 1;

  const StandaloneArena = {
    boardShapeMask, previewTerrain,
    AGENTS: [
      { id: 'human', label: '👤 Human Commander', kind: 'human' },
      { id: 'tactical', label: '🧭 TacticalBot (Browser JS)', kind: 'heuristic' },
      { id: 'random', label: '🎲 RandomBot', kind: 'heuristic' },
    ],
    labelFor(id) {
      return (this.AGENTS.find((a) => a.id === id) || { label: id }).label;
    },
    getMeta() {
      return {
        theaters: Object.values(THEATERS).map((t) => ({ key: t.key, name: t.name })),
        board_shapes: BOARD_SHAPES,
        agents: this.AGENTS,
        standalone: true,
      };
    },
    getResearch() {
      return STATIC_RESEARCH;
    },
    createGame(payload) {
      const id = `local-${nextId++}`;
      const g = new StandaloneGame(payload.theater || 'schwerpunkt', payload.board_shape || 'aspern_essling', payload.p0_agent || 'human', payload.p1_agent || 'tactical', payload.seed);
      games.set(id, g);
      return { game_id: id, state: g.serialize() };
    },
    humanAction(id, action) {
      const g = games.get(id);
      if (!g) throw new Error('Game not found');
      g.step(action);
      return g.serialize();
    },
    stepAI(id, steps = 1) {
      const g = games.get(id);
      if (!g) throw new Error('Game not found');
      g.stepAI(steps);
      return g.serialize();
    },
  };

  global.StandaloneArena = StandaloneArena;
})(window);
