// A policy belongs to the position BEFORE its action. Keep these frames separate
// from the live renderer, which animates the result and advances to the next unit.
const PolicyView = (() => {
  const el = id => document.getElementById('policy-' + id);
  const dialog = el('dialog');
  const button = document.getElementById('btn-policy');
  const map = el('map');
  const history = [];
  let demo, frames, index, selected, fullMap;

  function visible(policy) {
    return fogMode === 'omni' || fogMode === (policy.player === 0 ? 'blue' : 'red');
  }

  function sync() {
    const available = history.some(f => visible(f.policy));
    button.disabled = false;
    button.querySelector('span').textContent = available ? 'Inspect AI' : 'Policy demo';
    button.title = available ? 'Review neural decisions in this match (P)' : 'Explore a recorded PPO match (P)';
  }

  function record(before, after) {
    const policy = after.research?.policy_telemetry?.[before.current_player];
    // Per-side telemetry persists through bot turns. Only capture a fresh single step.
    if (!policy || after.steps_executed !== 1 || before.game_id !== after.game_id ||
        policy.turn !== before.turn || policy.player !== before.current_player ||
        (policy.origin != null && policy.origin !== before.active_pos) ||
        (policy.decision != null && policy.decision !== before.research.n_decisions + 1)) return;

    const {terrain, hq, obstacle_kind, board_shape_name, active_pos, depot_owner, vis0, vis1, units} = before;
    const board = {terrain, hq, obstacle_kind, board_shape_name, active_pos, depot_owner, vis0, vis1,
      units: units.filter(u => u.alive)};
    const label = cleanLabel(before[policy.player ? 'p1_label' : 'p0_label']);
    history.push({board, policy, label, series: before.research.series});
    if (history.length > 128) history.shift();
    sync();
  }

  async function open() {
    if (dialog.open || !state) return;
    frames = history.filter(f => visible(f.policy));
    fullMap = false;
    index = -1;
    dialog.showModal();
    if (frames.length) {
      show(frames.length - 1);
      return;
    }
    // The browser bots have no neural network. Never substitute heuristic weights.
    el('source').textContent = 'Loading recorded decisions…';
    dialog.setAttribute('aria-busy', 'true');
    try {
      if (!demo) {
        const response = await fetch('./data/policy.json');
        if (!response.ok) throw new Error('Could not load the recorded policy.');
        demo = await response.json();
      }
      if (!dialog.open || frames.length) return;
      frames = demo;
      show(0);
    } catch (error) {
      dialog.close();
      showError(error.message);
    } finally {
      dialog.removeAttribute('aria-busy');
    }
  }

  function actionsFor(policy, board) {
    const actions = [...policy.top_actions];
    if (!actions.some(a => a.action === policy.chosen)) {
      const action = policy.chosen;
      const kind = action === 144 ? 'hold' : board.units.some(u => u.pos === action) ? 'attack' : 'move';
      actions.push({action, kind, prob: policy.chosen_prob});
    }
    return actions;
  }

  function percent(p) {
    if (p == null) return '—';
    if (p < .01) return '<1%';
    if (p > .99 && p < 1) return '>99%';
    return Math.round(p * 100) + '%';
  }

  function show(next) {
    if (!frames?.[next]) return;
    index = next;
    selected = null;
    const {board, policy, label, series} = frames[index];
    const actions = actionsFor(policy, board);
    const source = label ? 'Current match · ' + label : 'Recorded demo · Champion PPO';
    el('source').textContent = source;
    el('title').textContent = board.board_shape_name.split(' (')[0] + ' · Turn ' + policy.turn;
    const side = policy.player === 0 ? 'Blue' : 'Red';
    el('unit').style.color = 'var(--' + side.toLowerCase() + ')';
    el('unit').textContent = side + ' · ' + policy.unit + ' · ' + coordinates(board.active_pos);
    el('name').textContent = UNIT_INFO[policy.unit.split('#')[0]]?.title || policy.unit;
    el('value').textContent = (policy.value > 0 ? '+' : '') + policy.value.toFixed(3);
    el('entropy').textContent = policy.entropy.toFixed(3);
    el('chart').innerHTML = renderTrajectorySVG(series);
    el('prev').disabled = index === 0;
    el('next').disabled = index === frames.length - 1;
    el('slider').max = frames.length - 1;
    el('slider').value = index;
    el('slider').disabled = frames.length === 1;
    el('index').textContent = (index + 1) + ' / ' + frames.length;
    el('actions').replaceChildren(...actions.map(a => {
      const row = document.createElement('button');
      const chosen = a.action === policy.chosen;
      row.className = 'policy-order' + (chosen ? ' chosen' : '');
      row.dataset.action = a.action;
      row.setAttribute('aria-pressed', 'false');
      row.innerHTML = '<span></span>' + (chosen ? '<small>Chosen</small>' : '') +
        '<strong></strong><div class="meter-track"><div class="meter-fill"></div></div>';
      row.firstElementChild.textContent = a.kind === 'hold' ? 'Hold position' :
        (a.kind === 'move' ? 'Move ' : 'Attack ') + coordinates(a.action);
      row.querySelector('strong').textContent = percent(a.prob);
      row.querySelector('.meter-fill').style.width = 100 * (a.prob ?? 0) + '%';
      return row;
    }));
    map.setAttribute('aria-label', side + ' policy before ' + policy.unit + ' acts at ' + coordinates(board.active_pos));
    render();
  }

  function coordinates(i) {
    return '(' + Math.floor(i / COLS) + ', ' + i % COLS + ')';
  }

  // Fit all destinations together. Keep their positions stable when isolating a row.
  function geometry(w, h, origin, actions) {
    const whole = fitBoard(w, h, ROWS, COLS);
    if (fullMap) return whole;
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

  function render() {
    if (!dialog.open || !frames?.[index]) return;
    const {board, policy, label} = frames[index];
    const actions = actionsFor(policy, board);
    const w = map.clientWidth, h = map.clientHeight;
    const scale = Math.min(3, Math.max(2, window.devicePixelRatio));
    map.width = w * scale;
    map.height = h * scale;
    const c = map.getContext('2d');
    c.scale(scale, scale);
    const g = geometry(w, h, board.active_pos, actions);
    const xy = i => hexCenter(i, g.size, g.ox, g.oy);
    const view = label ? fogMode : 'omni';
    BoardArt.drawMap(c, board, board, g, {theme, fogMode: view, preview: true,
      crossing: i => isBridgeHex(i, board)});
    const units = board.units.filter(u => view === 'omni' || u.owner === policy.player ||
      (view === 'blue' ? board.vis0 : board.vis1)[u.pos]);
    board.terrain.forEach((t, i) => {
      if (t === 3) BoardArt.drawObjective(c, ...xy(i), g.size, theme, board.depot_owner[i],
        board.hq.includes(i), units.some(u => u.pos === i));
    });
    for (const u of units) BoardArt.drawUnit(c, ...xy(u.pos), g.size, u, theme, u.pos === board.active_pos);
    const shown = actions.filter(a => selected == null || a.action === selected);
    drawOrders(c, g.size, xy, board.active_pos, shown, policy.chosen);
    el('zoom').textContent = fullMap ? 'Focus unit' : 'Full map';
    el('zoom').setAttribute('aria-pressed', String(fullMap));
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
    const rightEdge = map.clientWidth, bottomEdge = map.clientHeight;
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

  el('actions').addEventListener('click', e => {
    const row = e.target.closest('button');
    if (!row) return;
    const action = Number(row.dataset.action);
    selected = selected === action ? null : action;
    for (const item of el('actions').children) {
      item.setAttribute('aria-pressed', String(+item.dataset.action === selected));
    }
    render();
  });
  el('prev').onclick = () => show(index - 1);
  el('next').onclick = () => show(index + 1);
  el('slider').oninput = e => show(Number(e.target.value));
  el('zoom').onclick = () => { fullMap = !fullMap; render(); };
  el('close').onclick = () => dialog.close();
  dialog.addEventListener('keydown', e => {
    if (e.target === el('slider')) return;
    if (e.key === 'ArrowLeft') show(index - 1);
    if (e.key === 'ArrowRight') show(index + 1);
  });
  new ResizeObserver(render).observe(map);
  button.onclick = open;
  return {open, sync, visible, record, reset() { history.length = 0; frames = null; }};
})();
