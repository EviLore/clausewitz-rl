const ROWS = 12, COLS = 12;
const $ = id => document.getElementById(id);
const sides = [0, 1];
const panels = sides.map(i => {
  const panel = $('board-template').content.firstElementChild.cloneNode(true);
  panel.querySelector('.badge').textContent = 'AB'[i];
  document.querySelector('.boards').append(panel);
  return panel;
});
let data, meta, tick = 0, locked = true, source = 0, timer;
let fullMap = false, arrows = true, focus = null;
const query = new URLSearchParams(location.search);
const frozen = query.has('game') ? {game: query.get('game'), decision: Number(query.get('decision'))} : null;

function frame(side) {
  if (data.frozen) return data.frozen;
  const run = data.runs[locked ? source : side];
  return run[Math.min(tick, run.length - 1)];
}

function choices(side) {
  const f = frame(side), policy = f.policies[side];
  if (!policy) return [];
  return f.actions.map((action,i) => ({
    action, prob: policy.prob[i],
    kind: action === 144 ? 'hold' : f.units.some(u => u.pos === action) ? 'attack' : 'move',
  })).sort((a,b) => b.prob - a.prob);
}

function describe(a) {
  if (a.kind === 'hold') return 'Hold';
  return (a.kind === 'attack' ? 'Attack ' : 'Move ') + '(' + Math.floor(a.action / COLS) + ',' + a.action % COLS + ')';
}

function draw() {
  if (!data) return;
  const opts = sides.map(i => choices(i).filter(a => a.prob >= .005).slice(0,3));
  for (const i of sides) {
    const f = frame(i), policy = f.policies[i];
    const canvas = panels[i].querySelector('canvas');
    const chosen = choices(i).find(a => a.action === policy?.chosen);
    canvas.setAttribute('aria-label', data.labels[i] + ' · ' + (chosen ? f.unit + ' · ' + describe(chosen) : 'Final position'));
    const isolated = focus && (locked || focus.side === i);
    const actions = isolated ? choices(i).filter(a => a.action === focus.action) : opts[i];
    const frameActions = locked ? opts.flat() : opts[i];
    PolicyMap.draw(canvas, {
      terrain: data.terrain, obstacle_kind: data.obstacle_kind, hq: data.hq,
      active_pos: f.origin, units: f.units, depot_owner: f.depots,
    }, policy, {
      theme: document.documentElement.dataset.theme, fullMap,
      actions: arrows ? actions : [], frameActions: isolated ? frameActions.concat(actions) : frameActions,
    });
  }
}

function row(i, a) {
  const button = document.createElement('button');
  button.className = 'order' + (a.action === frame(i).policies[i].chosen ? ' gold' : '');
  button.dataset.side = i;
  button.dataset.action = a.action;
  button.innerHTML = '<span></span><strong></strong><i><b></b></i>';
  button.querySelector('span').textContent = describe(a);
  button.querySelector('strong').textContent = PolicyMap.percent(a.prob);
  button.querySelector('b').style.width = a.prob * 100 + '%';
  button.title = (a.prob * 100).toFixed(3) + '% · Select to isolate this order';
  return button;
}

function highlight() {
  for (const b of document.querySelectorAll('.order')) {
    b.setAttribute('aria-pressed', String(!!focus && (locked || focus.side === +b.dataset.side) && focus.action === +b.dataset.action));
  }
  $('arrows').setAttribute('aria-pressed', String(arrows));
  draw();
}

function renderSide(i) {
  const panel = panels[i], f = frame(i), p = f.policies[i];
  const name = panel.querySelector('h2');
  name.textContent = name.title = data.labels[i];
  const actor = (f.side === 0 ? 'Blue' : 'Red') + ' · ' + f.unit;
  panel.querySelector('.actor').textContent = 'T' + f.turn + ' · ' + (p ? actor : 'Final');
  const stats = panel.querySelector('.stats');
  const orders = panel.querySelector('.orders');
  if (!p) {
    stats.textContent = 'Final Blue score ' + f.score.toFixed(3);
    orders.innerHTML = '<strong class="result"></strong>';
    const result = f.winner === 0 ? 'Blue wins' : f.winner === 1 ? 'Red wins' : 'Draw';
    orders.firstChild.textContent = result + ' · ' + f.reason.replaceAll('_',' ');
    return;
  }
  const ranked = choices(i);
  const best = ranked.find(a => a.action === p.chosen);
  stats.innerHTML = '<span>' + describe(best) + ' · ' + PolicyMap.percent(best.prob) +
    '</span><span>V(s) <strong>' + p.value.toFixed(3) + '</strong></span><span>H(π) <strong>' + p.entropy.toFixed(3) + '</strong></span>';
  orders.replaceChildren(...ranked.slice(0, 3).map(a => row(i, a)));
}

function distribution() {
  if ($('distribution').hidden) return;
  // Use the same order on both sides only if every row refers to the same action.
  const ranks = sides.map(choices);
  if (locked && ranks[0].length) {
    const weight = new Map();
    for (const a of ranks.flat()) weight.set(a.action, Math.max(weight.get(a.action) || 0, a.prob));
    ranks.forEach(r => r.sort((a,b) => weight.get(b.action) - weight.get(a.action) || a.action - b.action));
  }
  $('distribution').replaceChildren(...ranks.map((rank,i) => {
    const list = document.createElement('div');
    const title = document.createElement('b');
    title.textContent = data.labels[i] + ' · ' + rank.length + ' legal orders';
    list.append(title, ...rank.map(a => row(i,a)));
    return list;
  }));
}

function traces() {
  const n = Math.max(...data.runs.map(r => r.length));
  const series = [
    ['Score', f => f.score], ['Morale', f => f.morale], ['Supply', f => f.supply],
    ['Entropy', (f,i) => f.policies[i]?.entropy],
  ];
  const x = k => 4 + 252 * k / (n - 1);
  $('traces').querySelector('.charts').replaceChildren(...series.map(([title,read],m) => {
    const values = data.runs.map((run,i) => run.map(f => read(f,i)).filter(v => v != null));
    const max = m === 3 ? Math.max(1, Math.ceil(Math.max(...values.flat()))) : 1;
    const y = v => 70 - 65 * v / max;
    const chart = document.createElement('div');
    chart.className = 'chart';
    const lines = values.map((v,i) => {
      const points = v.map((t,k) => x(k) + ',' + y(t)).join(' ');
      const color = 'var(--' + 'ab'[i] + ')';
      const point = tick < v.length ? '<circle cx="' + x(tick) + '" cy="' + y(v[tick]) +
        '" r="3" stroke="var(--hud-bg)" fill="' + color + '"/>' : '';
      return '<polyline points="' + points + '" stroke="' + color + '" fill="none" stroke-width="2" stroke-linejoin="round"' +
        (i ? ' stroke-dasharray="5 3"' : '') + '/>' + point;
    });
    chart.innerHTML = '<div class="chart-head"><span>' + title + '</span><b></b><b></b></div>' +
      '<svg viewBox="0 0 260 76" preserveAspectRatio="none" aria-hidden="true"><path d="M4 5H256 M4 37H256 M4 70H256" stroke="var(--border)"/>' +
      lines.join('') + '<path stroke="var(--brass)" d="M' + x(tick) + ' 0v76"/></svg>';
    chart.querySelectorAll('b').forEach((el,i) => {
      const value = values[i][Math.min(tick, data.runs[i].length - 1)];
      el.textContent = 'AB'[i] + ' ' + (value == null ? '—' : m === 1 || m === 2 ? Math.round(100 * value) + '%' : value.toFixed(2));
    });
    chart.title = title + ' · 0 to ' + max + ' · Solid A, dashed B';
    chart.querySelector('svg').onclick = e => {
      const rect = e.currentTarget.getBoundingClientRect();
      const k = Math.round(((e.clientX - rect.left) / rect.width * 260 - 4) / 252 * (n - 1));
      // A late point can fall beyond the last decision of the selected reference.
      if (locked && k >= data.runs[source].length - 1) locked = false;
      seek(k);
    };
    return chart;
  }));
}

function render() {
  focus = null;
  const fixed = !!data.frozen;
  $('same').setAttribute('aria-pressed', String(locked));
  $('paired').setAttribute('aria-pressed', String(!locked));
  $('source').hidden = !locked || fixed;
  document.querySelectorAll('[data-run]').forEach(b => b.setAttribute('aria-pressed',String(+b.dataset.run === source)));
  if (!fixed) {
    const last = locked ? data.runs[source].length - 2 : Math.max(...data.runs.map(r => r.length - 1));
    tick = Math.min(last, Math.max(0, tick));
    $('slider').max = last;
    $('slider').value = tick;
    $('step').textContent = tick === last && !locked ? 'Final' : (tick + 1) + ' / ' + (locked ? last + 1 : last);
    $('prev').disabled = !tick;
    $('next').disabled = tick === last;
    $('split').disabled = data.split == null;
    $('split').textContent = data.split == null ? 'Same choices' : 'First split · ' + (data.split + 1);
    $('marker').hidden = data.split == null;
    $('marker').style.left = 'calc(8px + (100% - 16px) * ' + data.split / Math.max(1,last) + ')';
    traces();
  }
  if (locked) {
    const f = frame(0);
    const [a,b] = f.policies;
    const gap = a.prob.reduce((sum,p,i) => sum + Math.abs(p-b.prob[i]),0) * .5;
    $('agreement').textContent = (a.chosen === b.chosen ? 'Same order' : 'Different orders') +
      ' · ' + (gap*100).toFixed(1) + '% probability gap';
    $('context').textContent = fixed ? 'Both policies evaluated the frozen position.' :
      'Both see ' + 'AB'[source] + '’s position. Charts follow the independent runs.';
  } else {
    $('agreement').textContent = data.split == null || tick < data.split ? 'Same orders' :
      tick === data.split ? 'First different order' : 'Independent runs';
    $('context').textContent = 'Aligned by Blue decision number. Turns can differ.';
  }
  sides.forEach(renderSide);
  distribution();
  highlight();
}

function stop() {
  clearInterval(timer);
  timer = null;
  $('play').textContent = 'Play';
}

function seek(k) {
  stop();
  tick = k;
  render();
}

$('play').onclick = () => {
  if (timer) return stop();
  if ($('next').disabled) seek(0);
  $('play').textContent = 'Pause';
  timer = setInterval(() => {
    tick++;
    render();
    if ($('next').disabled) stop();
  }, 1150);
};
$('prev').onclick = () => seek(tick - 1);
$('next').onclick = () => seek(tick + 1);
$('split').onclick = () => seek(data.split);
$('slider').oninput = e => seek(+e.target.value);
$('paired').onclick = () => { locked = false; seek(tick); };
$('same').onclick = () => { locked = true; seek(tick); };
$('source').onclick = e => {
  if (e.target.dataset.run != null) { source = +e.target.dataset.run; seek(tick); }
};
$('arrows').onclick = () => { arrows = !arrows; focus = null; highlight(); };
$('zoom').onclick = () => {
  fullMap = !fullMap;
  $('zoom').setAttribute('aria-pressed', String(fullMap));
  draw();
};
$('all').onclick = () => {
  stop();
  $('distribution').hidden = !$('distribution').hidden;
  $('all').textContent = $('distribution').hidden ? 'All actions' : 'Top actions';
  $('all').setAttribute('aria-expanded', String(!$('distribution').hidden));
  distribution();
  focus = null;
  highlight();
};
$('experiment').onclick = e => {
  const order = e.target.closest('.order');
  if (!order) return;
  stop();
  const action = +order.dataset.action, side = +order.dataset.side;
  focus = order.getAttribute('aria-pressed') === 'true' ? null : {action,side};
  arrows = true;
  highlight();
};
document.addEventListener('keydown', e => {
  if (!data || data.frozen || $('setup').open || e.target.closest('input,select,button,summary')) return;
  if (e.key === 'ArrowRight') seek(tick + 1);
  if (e.key === 'ArrowLeft') seek(tick - 1);
  if (e.code === 'Space') { e.preventDefault(); $('play').click(); }
});
new ResizeObserver(draw).observe(panels[0].querySelector('.map'));
bindTheme(draw);

async function load(preset, options) {
  stop();
  $('message').hidden = false;
  $('message').textContent = options ? 'Evaluating checkpoints…' : 'Loading recorded decisions…';
  $('custom').disabled = $('preset').disabled = true;
  $('experiment').inert = true;
  try {
    const response = options
      ? await fetch('/api/compare', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(options)})
      : await fetch('./data/compare-' + preset + '.json');
    if (!response.ok) throw new Error((await response.json().catch(() => ({}))).error || 'Comparison unavailable.');
    const result = await response.json();
    if (options) {
      result.labels = [options.a, options.b].map(id => checkpointName(meta.agents.find(a => a.id === id)));
      if (!$('custom-name')) $('preset').add(new Option('Local checkpoints', 'custom'));
      $('preset').querySelector('[value="custom"]').id = 'custom-name';
    } else $('custom-name')?.remove();
    data = result;
    source = 0;
    locked = true;
    tick = data.split ?? 0;
    const fixed = !!data.frozen;
    $('scenario').textContent = [data.site.split(' (')[0], data.theater.split(' (')[0],
      fixed ? 'Frozen arena position' : 'Seed ' + data.seed + ' · ' + (options ? 'Local run' : 'Recorded pair')].join(' · ');
    $('preset').hidden = fixed;
    $('preset').value = preset;
    $('custom').textContent = fixed ? 'Change checkpoints' : 'New comparison';
    $('method').textContent = (preset === 'stages'
      ? 'These are stages one and four from one small Naive PPO training run (seed 42, 32 channels, one transformer layer, six updates per theater). '
      : options ? 'Local checkpoints: ' + data.labels.join(' and ') + '. ' : 'Both checkpoints use training seed 42. ') +
      'Each model picks its highest-probability legal action from the acting side’s observation. The map shows the umpire view.';
    document.querySelector('.timeline').hidden = $('traces').hidden = $('explainer').hidden = fixed;
    document.querySelector('.segment').hidden = fixed;
    $('experiment').hidden = false;
    $('message').hidden = true;
    render();
  } catch (err) {
    $('message').textContent = err.message;
    if (!data) $('scenario').textContent = 'Comparison unavailable';
    $('preset').value = $('preset').dataset.loaded || 'replay';
  } finally {
    $('experiment').inert = false;
    $('preset').dataset.loaded = $('preset').value;
    $('custom').disabled = $('preset').disabled = false;
  }
}

function checkpointName(agent) {
  return agent.id.includes('_stage') ? agent.id.slice(5) : agent.label.replace(/^[^a-zA-Z0-9]+/, '');
}

$('preset').onchange = () => load($('preset').value);
$('custom').onclick = () => { stop(); $('setup').showModal(); };
$('cancel').onclick = () => $('setup').close();
$('setup').querySelector('form').onsubmit = e => {
  e.preventDefault();
  $('setup').close();
  load('custom', {a:$('left').value, b:$('right').value, site:$('site').value,
    theater:$('theater').value, seed:$('seed').valueAsNumber, ...frozen});
};

async function init() {
  if (!frozen) load('replay');
  try {
    const response = await fetch('/api/meta');
    if (!response.ok) throw new Error('A local server is required for frozen positions.');
    meta = await response.json();
    const models = meta.agents.filter(a => a.kind === 'checkpoint');
    if (models.length < 2) throw new Error('Install two checkpoints to compare a frozen position.');
    for (const id of ['left','right']) {
      $(id).replaceChildren(...models.map(m => new Option(checkpointName(m), m.id)));
    }
    const a = models.find(m => m.id === 'ckpt:replay_ppo_seed42') || models[0];
    const b = models.find(m => m.id === 'ckpt:champion_ppo_seed42' && m !== a) || models.find(m => m !== a);
    $('left').value = a.id;
    $('right').value = b.id;
    $('site').replaceChildren(...meta.board_shapes.map(s => new Option(s.name, s.key)));
    $('site').value = 'aspern_essling';
    $('theater').replaceChildren(...meta.theaters.map(t => new Option(t.name,t.key)));
    $('custom').hidden = false;
    $('setup').querySelector('fieldset').hidden = !!frozen;
    if (frozen) await load('custom', {a:a.id, b:b.id, ...frozen});
  } catch (err) {
    if (frozen) {
      $('message').textContent = err.message;
      $('message').hidden = false;
      $('scenario').textContent = 'Frozen position unavailable';
    }
  }
}
init();
