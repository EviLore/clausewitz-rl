// Shared tabletop art for the live game and the archive. All illustrations are
// drawn in a local coordinate system with a 40-unit hex radius.
const BoardArt = (() => {
  const palettes = {
    parchment: {
      paper: ['#f4ecd7', '#d4dfbe', '#e3d4b3', '#ecd4a0'],
      line: '#a99571', edge: '#947b55', ink: '#645234', fog: '#36322b69',
      grass: '#907b4955', tree: '#315c47', needles: '#649564', clearing: '#849966',
      rock: '#a2855e', scree: '#755838', face: '#f8edcf', cliff: '#beaa87',
      water: '#78acc6', ripple: '#d8f5f7', deep: '#407e9f', shore: '#dce4ce',
      supply: ['#116d9f18', '#b62d4018'], flags: ['#155f96', '#ad2740', '#9b551b'],
      rim: ['#186699', '#ad304a'], mist: '#fffcf066',
    },
    dark: {
      paper: ['#192939', '#193b39', '#383543', '#4b3820'],
      line: '#425467', edge: '#070d15', ink: '#dfc394', fog: '#03081580',
      grass: '#afc2bb35', tree: '#102d27', needles: '#63a68c', clearing: '#286458',
      rock: '#595569', scree: '#29293c', face: '#aaa3ad', cliff: '#61596c',
      water: '#16425f', ripple: '#7dcae5', deep: '#0b2941', shore: '#387191',
      supply: ['#3da7ff19', '#fa41601c'], flags: ['#66bcfb', '#ff8794', '#e4a555'],
      rim: ['#70baf0', '#f68b95'], mist: '#ffffff12',
    },
  };

  // Reuse the same pen strokes on every tile and at every pixel density.
  const paths = new Map();
  function paint(c, d, fill, stroke, width = 1) {
    if (!paths.has(d)) paths.set(d, new Path2D(d));
    const shape = paths.get(d);
    if (fill) { c.fillStyle = fill; c.fill(shape); }
    if (stroke) { c.strokeStyle = stroke; c.lineWidth = width; c.stroke(shape); }
  }

  function tint(c, path, color) {
    c.fillStyle = color;
    c.fill(path);
  }

  const hex = new Path2D('M0-40 34.64-20V20L0 40-34.64 20V-20Z');
  const bevel = new Path2D('M-33 18V-19L0-38 33-19');
  const fir = 'M0-30-7-15-4-16-10-7-6-8-13 1Q0 6 13 1L6-8 10-7 4-16 7-15Z';

  function woodland(c, p, seed) {
    paint(c, 'M-28 7Q-35-1-18-9T23-10Q36 2 24 13T-7 19Q-28 18-28 7Z', p.clearing);
    const village = seed % 3 === 0;
    const trees = [[-15,-3,.78], [1,-4,.88], [17,2,.78], [-18,12,.76], [-3,16,1.05]];
    if (!village) trees.push([15,16,.76]);
    for (const [x,y,k] of trees) {
      c.save();
      c.translate(x + (seed % 5) - 2, y);
      c.scale(k, k);
      paint(c, 'M-5 5 12-3 20 0 5 7Z', '#121b1d45');
      c.fillStyle = '#57432e';
      c.fillRect(-1.6, -4, 3.2, 11);
      paint(c, fir, p.tree, p.tree, 1.5);
      paint(c, 'M0-29-7-15-3-17-10-7-5-9-12 1-2-1 1-6-2-5 1-14-2-12Z', p.needles);
      paint(c, 'M-6-15-1-18M-9-6-3-9M-11 1-5-1', null, '#f8ffce69', 1.25);
      c.restore();
    }
    if (village) {
      paint(c, 'M6 19 17 10 31 14 22 22Z', '#26302355');
      paint(c, 'M7 18V7L13 1 25 6V17L18 20Z', '#fff1c7', '#6c5330', 1.1);
      paint(c, 'M18 10 25 6V17L18 20Z', '#bfa27a');
      paint(c, 'M4 9 12-1 20-2 28 7 18 10 12 3Z', '#b24d32', '#743f2e');
      paint(c, 'M11 18V12H14V19M20 12H23V15H20Z', '#573e2b');
    }
  }

  function ridge(c, p, seed) {
    if (seed & 1) c.scale(-1, 1);
    paint(c, 'M-30 10Q-24 20-10 19T14 16L30 12 13 4 0 4Z', '#45301d28');
    paint(c, 'M-31 12-22 1-17-9-11-5 0-23 8-11 12-7 18-12 30 11 20 10 9 13-9 11-20 14Z', p.face, p.scree, 1.3);
    paint(c, 'M0-22 9-10 12-6 18-11 30 11 18 7 10 13-1 9 4 7-4 3 2 1-2-4 2-8-1-12Z', p.rock);
    paint(c, 'M-17-8-12-4-23 8-17-2ZM18-10 27 9 19 4 15 0Z', p.rock);
    paint(c, 'M-18 8-11-5M-11 7-3-6M-5 9-2 5M4-9 12 3M5-4 13 7M6 2 10 9M16-5 22 4M-26 17Q-16 22-2 18T24 16', null, p.scree, 1.25);
    paint(c, 'M-9 23Q0 20 11 21M-30 14-23 13M18 19 23 18', null, p.rock, 1.3);
  }

  function river(c, p, seed, north) {
    c.save();
    c.clip(hex);
    if (!north) c.scale(1, -1);
    paint(c, 'M-36-7Q-16-18 4-11T36-7V44H-36Z', p.deep);
    paint(c, 'M-36-5Q-16-15 4-9T36-5V44H-36Z', p.water);
    paint(c, 'M-35-21 0-41 35-21 35-14Q20-16 8-26T-15-26L-35-12Z', p.shore);
    paint(c, 'M-35-11Q-21-17-10-25T12-21Q23-14 35-12', null, p.ripple, 1.3);
    c.translate(0, seed % 6 - 3);
    paint(c, 'M-32 9Q-11 0 6 5T33 9M-17 22Q-11 16 3 20T22 22', null, p.deep, 1.1);
    paint(c, 'M-27 9Q-13 4-3 6M-14 13-5 12M6 9Q13 12 26 12M-9 23Q0 20 11 24', null, p.ripple, 1.4);
    c.restore();
  }

  function bridge(c) {
    // Follow the stagger between the two river rows so the decks join.
    c.save();
    c.clip(hex);
    c.rotate(Math.PI / 6);
    c.scale(1, 1.12);
    paint(c, 'M-15-28H22V31H-15Z', '#07141f59');
    c.fillStyle = '#543727';
    c.fillRect(-16, -32, 32, 64);
    for (let k = -5; k <= 5; k++) {
      c.fillStyle = k % 2 ? '#bd8750' : '#d5a86e';
      c.fillRect(-13, k * 5.6 - 2.4, 26, 4.6);
    }
    for (const x of [-16, 14]) {
      c.fillStyle = '#f5d69b';
      c.fillRect(x, -31, 1.7, 62);
      for (const y of [-29, 0, 29]) {
        c.fillStyle = '#492f22';
        c.fillRect(x - 2, y - 3, 6, 6);
        c.fillStyle = '#deb577';
        c.fillRect(x - 1, y - 2, 3, 3);
      }
    }
    c.restore();
  }

  function landscape(c, p, terrain, i, obstacle, crossing, size, north) {
    const seed = (i * 2654435761) >>> 0;
    const water = crossing || (terrain === 4 && obstacle === 'river');
    tint(c, hex, water ? p.water : terrain === 4 ? p.cliff : p.paper[terrain]);
    if (water) {
      river(c, p, seed, north);
      if (crossing) bridge(c);
    } else if (terrain === 4) {
      paint(c, 'M-29 5-17-14-6-7 6-21 24-10 30-14 27 5 9 19-4 14-13 23-29 15Z', p.scree);
      paint(c, 'M-29 5-17-14-6-7 6-21 24-10 30-14 18 0 7-6-7 8-16 1Z', p.face);
      paint(c, 'M-23 6-22 13M-17 4-14 17M-6 10-5 14M3 1 5 13M11-1 12 10M20 2 20 7', null, p.rock, 2.4);
    } else if (terrain === 1) {
      woodland(c, p, seed);
    } else if (terrain === 2) {
      ridge(c, p, seed);
    } else if (terrain === 0 && size > 18 && seed % 3 !== 0) {
      // Broken clusters of grass, stable across turns and replays.
      c.save();
      c.translate(seed % 35 - 17, (seed >>> 8) % 29 - 14);
      paint(c, 'M-8 3H-3M-5 2-8-2M-3 1-2-4M1 2 4-1M3 4H9M9 0 11-2', null, p.grass, 1.25);
      c.restore();
    }
    c.strokeStyle = water ? p.deep : p.line;
    c.lineWidth = Math.max(.85, 25 / size);
    c.stroke(hex);
    if (!water) {
      c.strokeStyle = p.mist;
      c.lineWidth = 1.3;
      c.stroke(bevel);
    }
  }

  function drawMap(c, board, frame, geometry, options) {
    const {size, ox, oy, gridW} = geometry;
    const {theme, fogMode, showCoords, showSupply, cols, crossing} = options;
    const p = palettes[theme];
    c.save();
    if (!options.preview) {
      c.fillStyle = p.ink;
      c.font = 'bold 10px Menlo, monospace';
      c.textAlign = 'center';
      const labels = [size < 13 ? 'WEST' : 'WEST FLANK', size < 20 ? 'CENTER' : 'CENTER · SCHWERPUNKT', size < 13 ? 'EAST' : 'EAST FLANK'];
      const top = oy - size - 10;
      labels.forEach((label, j) => {
        const mid = ox + gridW * (j + .5) / 3;
        c.fillText(label, mid, top);
        const gap = c.measureText(label).width / 2 + 8;
        const end = gridW / 6 - 9;
        if (end > gap) {
          c.fillStyle = p.line;
          c.fillRect(mid - end, top - 4, end - gap, 1);
          c.fillRect(mid + gap, top - 4, end - gap, 1);
          c.fillStyle = p.ink;
        }
      });
    }

    const tiles = [];
    for (let i = 0; i < board.terrain.length; i++) {
      const t = board.terrain[i];
      if (t === 4 && board.obstacle_kind === 'void') continue;
      const [x,y] = hexCenter(i, size, ox, oy);
      tiles.push({i, x, y, t});
    }
    c.lineJoin = 'round';
    c.lineCap = 'round';
    // Draw the complete board edge first so no tile casts a shadow onto its neighbor.
    for (const [dx, dy, color] of [[2, 10, '#100b0730'], [0, 6, p.edge], [0, 0, p.line]]) {
      for (const {x, y} of tiles) {
        c.save();
        c.translate(x + dx, y + Math.min(dy, size * .25));
        c.scale(size / 40, size / 40);
        tint(c, hex, color);
        c.restore();
      }
    }
    for (const {i, x, y, t} of tiles) {
      c.save();
      c.translate(x, y);
      c.scale(size / 40, size / 40);
      landscape(c, p, t, i, board.obstacle_kind, crossing?.(i), size, i < board.terrain.length / 2);
      if (showSupply && t !== 4 && Boolean(frame.sup0[i]) !== Boolean(frame.sup1[i])) {
        tint(c, hex, p.supply[frame.sup0[i] ? 0 : 1]);
      }
      if ((fogMode === 'blue' && !frame.vis0[i]) || (fogMode === 'red' && !frame.vis1[i])) {
        tint(c, hex, p.fog);
      }
      c.restore();
      if (showCoords) {
        c.font = `600 ${Math.min(10, size * .32)}px Menlo, monospace`;
        c.fillStyle = p.ink;
        c.fillText(`${Math.floor(i / cols)},${i % cols}`, x, y - size * .54);
      }
    }
    c.restore();
  }

  function drawObjective(c, x, y, size, theme, owner, hq, occupied, contested = false) {
    const p = palettes[theme];
    const color = p.flags[owner] || p.flags[2];
    c.save();
    c.translate(x, y);
    c.scale(size / 40, size / 40);
    c.lineJoin = 'round';
    c.save();
    c.scale(.9, .9);
    c.strokeStyle = contested ? '#ff5836' : color;
    c.lineWidth = contested ? 5 : hq ? 3 : 2;
    c.stroke(hex);
    c.restore();
    if (!occupied) {
      if (hq) {
        // Fortified gate and swallowtail standard with an inset star.
        paint(c, 'M-23 10-10 3H23L28 12 5 19-16 16Z', '#25190644');
        paint(c, 'M-14-27V6', null, '#483528', 3);
        paint(c, 'M-12-25Q-5-29 5-25T26-23L18-14 25-6Q17-3 5-7T-12-7Z', color, p.paper[0], 1.5);
        paint(c, 'M1-24 3-19 9-19 4-15 6-10 1-13-4-10-2-15-7-19-1-19Z', theme === 'dark' ? '#222d3c' : '#fff5cd');
        paint(c, 'M-22 13V-4H-17V0H-12V-4H-7V4H7V-4H12V0H17V-4H22V13Z', '#f6e9c6', '#624c36', 1.7);
        paint(c, 'M-17 5H-13V10H-17ZM13 5H17V10H13ZM-4 14V10A4 4 0 0 1 4 10V14Z', '#634f3d');
      } else {
        paint(c, 'M-27 8 4-3 28 6 23 12-10 14Z', '#25190644');
        paint(c, 'M-25 5-13-16H-4L8 5Z', '#f7edce', '#705333', 1.4);
        paint(c, 'M-16 5-13-9-9 5Z', '#63452d');
        paint(c, 'M-11 11 4-14H14L27 8 17 12Z', '#fff5d8', '#705333', 1.6);
        paint(c, 'M4-14H14L27 8 17 12Z', '#c69a60');
        paint(c, 'M-2 11 4-7 9 12Z', '#694c2e');
        paint(c, 'M4-15V-25L18-21 4-18Z', color, color, 1.6);
      }
      if (size >= 20) {
        c.font = 'bold 11px Menlo, monospace';
        c.fillStyle = color;
        c.textAlign = 'center';
        c.fillText(hq ? 'HQ' : 'MAG', 0, 26);
      }
    }
    c.restore();
  }

  function unitIconSVG(type, px = 22) {
    const paths = {
      INF: `<path d="M5 19L19 5M19 5L16.5 4.2M19 5L19.8 7.5M5 19L3.5 20.5" stroke="currentColor" stroke-width="2" stroke-linecap="round"/><path d="M19 19L5 5M5 5L7.5 4.2M5 5L4.2 7.5M19 19L20.5 20.5" stroke="currentColor" stroke-width="2" stroke-linecap="round"/><circle cx="12" cy="12" r="1.5" fill="currentColor"/>`,
      CAV: `<path d="M6.5 20h11v-2.2c-1.8-.8-2.4-2.4-2.2-4.6.2-1.8 1.5-2.6 2.8-2.7l.7-1.6-2.4-2.2c.2-1.2-.2-2.2-1.2-2.7l-1.4 1.5c-2.6-.2-5.4 1.5-6.6 4.4-1.2 2.8-.7 6.3-.7 10.1z" fill="currentColor"/><circle cx="13.5" cy="7.8" r="0.9" fill="var(--hud-bg)"/>`,
      ART: `<path d="M3.5 14.5l12.2-5.8 1.6 3.1-11.5 4.8-2.3-2.1z" fill="currentColor"/><path d="M4 17.5l6.5-2.2" stroke="currentColor" stroke-width="2.1" stroke-linecap="round"/><circle cx="13.2" cy="15.4" r="3.8" fill="none" stroke="currentColor" stroke-width="1.9"/><circle cx="13.2" cy="15.4" r="1.1" fill="currentColor"/><path d="M13.2 11.6v7.6M9.4 15.4h7.6" stroke="currentColor" stroke-width="1.1"/>`,
      HUS: `<path d="M2.5 12c2.5-4.3 5.8-6.4 9.5-6.4s7 2.1 9.5 6.4c-2.5 4.3-5.8 6.4-9.5 6.4s-7-2.1-9.5-6.4z" fill="none" stroke="currentColor" stroke-width="1.9"/><circle cx="12" cy="12" r="2.7" fill="currentColor"/><path d="M12 2.5v2M12 19.5v2" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>`,
      TIR: `<circle cx="12" cy="12" r="6.2" fill="none" stroke="currentColor" stroke-width="1.9"/><circle cx="12" cy="12" r="1.8" fill="currentColor"/><path d="M12 2.5v4.2M12 17.3v4.2M2.5 12h4.2M17.3 12h4.2" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"/>`,
    };
    return `<svg viewBox="0 0 24 24" width="${px}" height="${px}" style="display:block;flex-shrink:0">${paths[type] || ''}</svg>`;
  }

  function drawUnitIcon(c, type, cx, cy, r, col) {
    c.save();
    c.translate(cx, cy);
    c.strokeStyle = col;
    c.fillStyle = col;
    c.lineCap = 'round';
    c.lineJoin = 'round';
    if (type === 'INF') {
      // Crossed bayonet muskets
      c.lineWidth = Math.max(1.4, r * 0.24);
      c.beginPath();
      c.moveTo(-r * 0.85, r * 0.72); c.lineTo(r * 0.85, -r * 0.78);
      c.moveTo(r * 0.85, r * 0.72); c.lineTo(-r * 0.85, -r * 0.78);
      c.stroke();
      // Butt-stock weights at bottom & gleaming bayonet tips at top
      c.lineWidth = Math.max(1.9, r * 0.34);
      c.beginPath();
      c.moveTo(-r * 0.92, r * 0.78); c.lineTo(-r * 0.56, r * 0.46);
      c.moveTo(r * 0.92, r * 0.78); c.lineTo(r * 0.56, r * 0.46);
      c.stroke();
      c.beginPath();
      c.moveTo(r * 0.88, -r * 0.80); c.lineTo(r * 0.58, -r * 0.80); c.lineTo(r * 0.86, -r * 0.50); c.closePath();
      c.moveTo(-r * 0.88, -r * 0.80); c.lineTo(-r * 0.58, -r * 0.80); c.lineTo(-r * 0.86, -r * 0.50); c.closePath();
      c.fill();
    } else if (type === 'CAV') {
      // Heavy warhorse / knight silhouette facing right
      c.beginPath();
      c.moveTo(-r * 0.75, r * 0.82);
      c.lineTo(r * 0.72, r * 0.82);
      c.lineTo(r * 0.72, r * 0.52);
      c.quadraticCurveTo(r * 0.24, r * 0.36, r * 0.26, -r * 0.02);
      c.lineTo(r * 0.82, -r * 0.04);
      c.lineTo(r * 0.94, -r * 0.28);
      c.lineTo(r * 0.48, -r * 0.62);
      c.lineTo(r * 0.34, -r * 0.92);
      c.lineTo(r * 0.06, -r * 0.68);
      c.quadraticCurveTo(-r * 0.58, -r * 0.62, -r * 0.78, -r * 0.05);
      c.quadraticCurveTo(-r * 0.88, r * 0.38, -r * 0.75, r * 0.82);
      c.closePath();
      c.fill();
    } else if (type === 'ART') {
      // Napoleonic field cannon barrel + carriage trail + spoked wheel
      c.beginPath();
      c.moveTo(-r * 0.92, r * 0.14);
      c.lineTo(r * 0.72, -r * 0.66);
      c.lineTo(r * 0.90, -r * 0.26);
      c.lineTo(-r * 0.68, r * 0.38);
      c.closePath();
      c.fill();
      // Carriage trail
      c.lineWidth = Math.max(1.5, r * 0.25);
      c.beginPath();
      c.moveTo(-r * 0.92, r * 0.70); c.lineTo(-r * 0.10, r * 0.32);
      c.stroke();
      // Spoked wheel
      const wx = r * 0.24, wy = r * 0.34, wr = r * 0.48;
      c.lineWidth = Math.max(1.4, r * 0.22);
      c.beginPath(); c.arc(wx, wy, wr, 0, Math.PI * 2); c.stroke();
      c.lineWidth = Math.max(0.9, r * 0.13);
      c.beginPath();
      c.moveTo(wx - wr, wy); c.lineTo(wx + wr, wy);
      c.moveTo(wx, wy - wr); c.lineTo(wx, wy + wr);
      c.stroke();
      c.beginPath(); c.arc(wx, wy, wr * 0.26, 0, Math.PI * 2); c.fill();
    } else if (type === 'HUS') {
      // Hussar vedette scouting eye (reconnaissance / Fog-of-War spotter)
      c.lineWidth = Math.max(1.4, r * 0.24);
      c.beginPath();
      c.moveTo(-r * 0.95, 0);
      c.quadraticCurveTo(0, -r * 0.88, r * 0.95, 0);
      c.quadraticCurveTo(0, r * 0.88, -r * 0.95, 0);
      c.closePath();
      c.stroke();
      c.beginPath(); c.arc(0, 0, r * 0.34, 0, Math.PI * 2); c.fill();
    } else if (type === 'TIR') {
      // Tirailleur sharpshooter crosshair reticle
      c.lineWidth = Math.max(1.3, r * 0.22);
      c.beginPath(); c.arc(0, 0, r * 0.58, 0, Math.PI * 2); c.stroke();
      c.beginPath();
      c.moveTo(0, -r * 0.95); c.lineTo(0, -r * 0.36);
      c.moveTo(0, r * 0.36); c.lineTo(0, r * 0.95);
      c.moveTo(-r * 0.95, 0); c.lineTo(-r * 0.36, 0);
      c.moveTo(r * 0.36, 0); c.lineTo(r * 0.95, 0);
      c.stroke();
      c.beginPath(); c.arc(0, 0, r * 0.20, 0, Math.PI * 2); c.fill();
    }
    c.restore();
  }

  function drawUnit(ctx, x, y, size, unit, theme, isActive = false, ready = false) {
    const isBlue = unit.owner === 0;
    const primary = palettes[theme].rim[unit.owner];
    const baseCol = isBlue ? '#092e4a' : '#5a1521';
    const compact = size < 20;
    ctx.save();
    // Scale the fixed-width strokes, text and status bars with small counters.
    if (size < 24) {
      ctx.translate(x, y);
      ctx.scale(size / 24, size / 24);
      x = y = 0;
      size = 24;
    }
    const w = size * 1.24, h = size * 0.96;

    if (isActive) {
      ctx.beginPath();
      ctx.arc(x, y, size * .84, 0, Math.PI * 2);
      ctx.fillStyle = '#ffc44855';
      ctx.fill();
      ctx.lineWidth = size * .15;
      ctx.strokeStyle = '#633f17';
      ctx.stroke();
      ctx.lineWidth = size * .095;
      ctx.strokeStyle = '#ffcc51';
      ctx.stroke();
      ctx.fillStyle = '#fff3c9';
      ctx.beginPath();
      ctx.moveTo(x - size * .2, y - size * .9);
      ctx.lineTo(x + size * .2, y - size * .9);
      ctx.lineTo(x, y - size * .61);
      ctx.closePath();
      ctx.fill();
      ctx.lineWidth = 1;
      ctx.strokeStyle = '#723f12';
      ctx.stroke();
    }

    const traceShape = (dy = 0) => {
      if (unit.type === 'HUS') {
        ctx.beginPath();
        ctx.moveTo(x, y + dy - h * 0.68);
        ctx.lineTo(x + w * 0.60, y + dy);
        ctx.lineTo(x, y + dy + h * 0.62);
        ctx.lineTo(x - w * 0.60, y + dy);
        ctx.closePath();
      } else if (unit.type === 'TIR') {
        ctx.beginPath();
        ctx.moveTo(x - w / 2, y + dy - h * 0.30);
        ctx.lineTo(x, y + dy - h * 0.62);
        ctx.lineTo(x + w / 2, y + dy - h * 0.30);
        ctx.lineTo(x + w / 2, y + dy + h / 2);
        ctx.lineTo(x - w / 2, y + dy + h / 2);
        ctx.closePath();
      } else {
        ctx.beginPath();
        ctx.roundRect(x - w / 2, y + dy - h / 2, w, h, 3.8);
      }
    };

    // Counter edge and offset shadow.
    traceShape(5.2);
    ctx.fillStyle = 'rgba(0, 0, 0, 0.28)';
    ctx.fill();
    traceShape(3.2);
    ctx.fillStyle = baseCol;
    ctx.fill();

    // Top enamel face
    traceShape(0);
    const enamel = ctx.createLinearGradient(x, y - h / 2, x, y + h / 2);
    enamel.addColorStop(0, isBlue ? '#3185b6' : '#cf4756');
    enamel.addColorStop(.52, isBlue ? '#105787' : '#a81f3e');
    enamel.addColorStop(1, baseCol);
    ctx.fillStyle = enamel;
    ctx.fill();

    // Subtle dark nameplate band at bottom of rectangular/shield counters for high-contrast code
    if (!compact && unit.type !== 'HUS') {
      ctx.fillStyle = 'rgba(0, 0, 0, 0.28)';
      ctx.fillRect(x - w / 2 + 1.5, y + h * 0.08, w - 3, h * 0.40);
    }

    // Crisp rim
    ctx.lineWidth = unit.square ? 2.4 : 1.7;
    if (unit.shaken) ctx.setLineDash([3, 2]);
    ctx.strokeStyle = unit.square ? '#34d399' : unit.shaken ? '#fbbf24' : unit.in_supply ? primary : '#f59e0b';
    ctx.stroke();
    ctx.setLineDash([]);

    // Glossy top highlight edge
    if (unit.type !== 'HUS' && unit.type !== 'TIR') {
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.24)';
      ctx.lineWidth = 0.9;
      ctx.beginPath();
      ctx.moveTo(x - w / 2 + 3, y - h / 2 + 1.6);
      ctx.lineTo(x + w / 2 - 3, y - h / 2 + 1.6);
      ctx.stroke();
    }

    // Infantry Square 4-wall hollow emblem
    if (unit.square) {
      ctx.strokeStyle = 'rgba(52, 211, 153, 0.88)';
      ctx.lineWidth = 1.25;
      ctx.strokeRect(x - w / 2 + 2.8, y - h / 2 + 2.8, w - 5.6, h - 5.6);
    }

    // On narrow boards a larger silhouette is clearer than a five-pixel label.
    const scout = unit.type === 'HUS';
    const iconY = compact ? y : y - h * (scout ? .14 : .17);
    const iconR = size * (compact ? .35 : scout ? .22 : .25);
    drawUnitIcon(ctx, unit.type, x, iconY, iconR, '#fffaf1');
    if (!compact) {
      ctx.fillStyle = '#fffaf1';
      ctx.font = `bold ${Math.max(7.5, size * .27)}px Menlo, monospace`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(unit.type, x, y + h * (scout ? .22 : .29));
    }

    // Dual HP & Morale bars tucked under extruded base
    const bw = w * 0.92;
    const hpFrac = Math.max(0, Math.min(1, unit.hp / unit.max_hp));
    const mFrac = Math.max(0, Math.min(1, unit.morale));
    const barY = y + (unit.type === 'HUS' ? h * 0.64 : h / 2) + 4.0;
    ctx.fillStyle = 'rgba(0, 0, 0, 0.86)';
    ctx.fillRect(x - bw / 2, barY, bw, 5.4);
    ctx.fillStyle = hpFrac > 0.5 ? '#10b981' : hpFrac > 0.25 ? '#f59e0b' : '#ef4444';
    ctx.fillRect(x - bw / 2, barY, bw * hpFrac, 2.3);
    ctx.fillStyle = unit.shaken ? '#ef4444' : '#fbbf24';
    ctx.fillRect(x - bw / 2, barY + 2.9, bw * mFrac, 2.1);

    // Ready-to-act dot (top-left)
    if (ready) {
      ctx.fillStyle = '#fef08a';
      ctx.beginPath(); ctx.arc(x - w / 2 + 3.2, y - h / 2 + 3.2, 2.4, 0, Math.PI * 2); ctx.fill();
    }
    // Out-of-supply amber pip (top-right)
    if (!unit.in_supply) {
      ctx.fillStyle = '#f59e0b';
      ctx.beginPath(); ctx.arc(x + w / 2 - 3.2, y - h / 2 + 3.2, 2.6, 0, Math.PI * 2); ctx.fill();
    }
    ctx.restore();
  }

  function drawKey(canvas, symbol, theme) {
    canvas.width = canvas.height = 56;
    const c = canvas.getContext('2d');
    if (symbol === 'hq' || symbol === 'supply') {
      drawObjective(c, 28, 28, 31, theme, symbol === 'hq' ? 0 : -1, symbol === 'hq', false);
      return;
    }
    c.translate(28, 28);
    c.scale(.66, .66);
    landscape(c, palettes[theme], Number(symbol), 1, null, false, 28);
  }

  return { drawMap, drawObjective, drawUnit, drawKey, unitIconSVG };
})();

function hexCenter(idx, size, ox, oy) {
  const r = Math.floor(idx / COLS), c = idx % COLS;
  return [ox + size * Math.sqrt(3) * (c + 0.5 * (r & 1)), oy + size * 1.5 * r];
}

function isBridgeHex(i, board) {
  const t = board.terrain[i];
  if (t === 3 || t === 4 || board.obstacle_kind !== 'river') return false;
  // Both river sites reserve the two middle rows for water and crossings.
  const r = Math.floor(i / COLS);
  return r === 5 || r === 6;
}

// Shared policy overlay for decision review and side-by-side evaluation.
const PolicyMap = (() => {
  function percent(p) {
    if (p == null) return '—';
    if (p < .01) return '<1%';
    if (p > .99 && p < 1) return '>99%';
    return Math.round(p * 100) + '%';
  }

  // Fit all destinations together. Keep their positions stable when isolating a row.
  function geometry(w, h, origin, actions, fullMap) {
    const whole = fitBoard(w, h, ROWS, COLS);
    if (fullMap || origin == null) return whole;
    const points = [origin, ...actions.filter(a => a.kind !== 'hold').map(a => a.action)]
      .map(i => hexCenter(i, 1, 0, 0));
    const xs = points.map(p => p[0]), ys = points.map(p => p[1]);
    const left = Math.min(...xs), right = Math.max(...xs);
    const top = Math.min(...ys), bottom = Math.max(...ys);
    const size = Math.min(68, w / Math.max(10, right - left + 3.8), h / Math.max(7, bottom - top + 3.8));
    const ox = (w - (left + right) * size) / 2;
    const oy = (h - (top + bottom) * size) / 2;
    // At a board edge slide the crop back over the terrain while keeping labels in view.
    const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
    return {size,
      ox: clamp(ox, Math.min(w - size * 21, w - (right + 1.4) * size), Math.max(size, (1.4 - left) * size)),
      oy: clamp(oy, Math.min(h - size * 17.5, h - (bottom + 1.55) * size), Math.max(size, (1.55 - top) * size))};
  }

  function draw(map, board, policy, {theme, fullMap, view = 'omni', actions, frameActions = actions}) {
    const w = map.clientWidth, h = map.clientHeight;
    const scale = Math.min(3, Math.max(2, window.devicePixelRatio));
    map.width = w * scale;
    map.height = h * scale;
    const c = map.getContext('2d');
    c.scale(scale, scale);
    const g = geometry(w, h, board.active_pos, frameActions, fullMap);
    const xy = i => hexCenter(i, g.size, g.ox, g.oy);
    BoardArt.drawMap(c, board, board, g, {theme, fogMode: view, preview: true,
      crossing: i => isBridgeHex(i, board)});
    const units = board.units.filter(u => view === 'omni' || u.owner === policy.player ||
      (view === 'blue' ? board.vis0 : board.vis1)[u.pos]);
    board.terrain.forEach((t, i) => {
      if (t === 3) BoardArt.drawObjective(c, ...xy(i), g.size, theme, board.depot_owner[i],
        board.hq.includes(i), units.some(u => u.pos === i));
    });
    for (const u of units) BoardArt.drawUnit(c, ...xy(u.pos), g.size, u, theme, u.pos === board.active_pos);
    if (actions.length) drawOrders(c, g.size, xy, board.active_pos, actions, policy.chosen);
  }

  function drawOrders(c, size, xy, origin, actions, chosen) {
    const [x, y] = xy(origin);
    const ink = '#10273c';
    const gold = '#ffc655', cyan = '#89e8ff';
    c.lineCap = c.lineJoin = 'round';
    // Render the chosen stroke last, then label every endpoint above all strokes.
    const labels = [];
    for (const a of actions.sort((a,b) => Number(a.action === chosen) - Number(b.action === chosen))) {
      const picked = a.action === chosen, hold = a.kind === 'hold';
      const color = picked ? gold : cyan;
      const [tx, ty] = hold ? [x,y] : xy(a.action);
      const width = Math.max(2, size * (.055 + .14 * (a.prob || 0)));
      const angle = Math.atan2(ty - y, tx - x);
      const distance = Math.hypot(tx - x, ty - y);
      const tip = distance - size * (a.kind === 'attack' ? .59 : .32);
      const head = Math.min(size * .34, 14);
      c.save();
      c.translate(x,y);
      c.rotate(angle);
      const path = new Path2D();
      if (hold) {
        path.arc(0, 0, size * .84, -.8 * Math.PI, .82 * Math.PI);
      } else {
        path.moveTo(size * .71, 0);
        path.lineTo(tip - head * .5, 0);
      }
      c.lineWidth = width + 3;
      c.strokeStyle = ink;
      c.stroke(path);
      c.lineWidth = width;
      c.strokeStyle = color;
      if (!picked) c.setLineDash([size * .15, size * .14]);
      c.stroke(path);
      c.setLineDash([]);
      if (hold) {
        c.rotate(Math.PI * .82);
        c.translate(size * .84, 0);
        c.rotate(Math.PI / 2);
      } else c.translate(tip, 0);
      c.beginPath();
      c.moveTo(0, 0);
      c.lineTo(-head, -head * .62);
      c.lineTo(-head, head * .62);
      c.closePath();
      c.lineWidth = 2;
      c.strokeStyle = ink;
      c.stroke();
      c.fillStyle = color;
      c.fill();
      c.restore();
      const offset = a.kind === 'attack' || hold ? size * .87 : 0;
      labels.push({tx, ty: ty + offset, color, picked, text: percent(a.prob)});
    }
    const compact = size < 19;
    const font = compact ? 9 : Math.min(16, Math.max(10, size * .34));
    c.font = 'bold ' + font + 'px Menlo, monospace';
    c.textAlign = 'center';
    c.textBaseline = 'middle';
    // On a phone in full-map mode two adjacent labels can be wider than their hexes.
    const placed = [];
    const rightEdge = c.canvas.clientWidth, bottomEdge = c.canvas.clientHeight;
    for (const {tx, ty, color, picked, text} of labels.reverse()) {
      const w = c.measureText(text).width + (compact ? 5 : 10), h = font + (compact ? 5 : 8);
      const x = Math.max(w / 2 + 1, Math.min(rightEdge - w / 2 - 1, tx));
      let y = Math.min(bottomEdge - h / 2 - 1, ty);
      const overlaps = cy => placed.some(r => Math.abs(cy - r.y) < h + 2 && Math.abs(x - r.x) < (w + r.w) / 2 + 2);
      for (const offset of [0, -1, 1, -2, 2, -3, 3]) {
        const cy = y + offset * (h + 2);
        if (cy > h / 2 && cy < bottomEdge - h / 2 && !overlaps(cy)) {
          y = cy;
          break;
        }
      }
      placed.push({x,y,w});
      c.beginPath();
      c.roundRect(x - w / 2, y - h / 2, w, h, 5);
      c.lineWidth = 1.6;
      c.strokeStyle = picked ? ink : color;
      c.fillStyle = picked ? color : ink;
      c.fill();
      c.stroke();
      c.fillStyle = picked ? ink : color;
      c.fillText(text, x, y + .5);
    }
  }

  return {draw, percent};
})();
