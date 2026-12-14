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
      row.querySelector('strong').textContent = PolicyMap.percent(a.prob);
      row.querySelector('.meter-fill').style.width = 100 * (a.prob ?? 0) + '%';
      return row;
    }));
    map.setAttribute('aria-label', side + ' policy before ' + policy.unit + ' acts at ' + coordinates(board.active_pos));
    render();
  }

  function coordinates(i) {
    return '(' + Math.floor(i / COLS) + ', ' + i % COLS + ')';
  }

  function render() {
    if (!dialog.open || !frames?.[index]) return;
    const {board, policy, label} = frames[index];
    const actions = actionsFor(policy, board);
    PolicyMap.draw(map, board, policy, {
      theme, fullMap, view: label ? fogMode : 'omni', frameActions: actions,
      actions: actions.filter(a => selected == null || a.action === selected),
    });
    el('zoom').textContent = fullMap ? 'Focus unit' : 'Full map';
    el('zoom').setAttribute('aria-pressed', String(fullMap));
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
