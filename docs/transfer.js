'use strict';
const $ = id => document.getElementById(id);
const pct = v => (v * 100).toFixed(1) + '%';
const pts = v => (v > 0 ? '+' : '') + (100 * v).toFixed(2);
const labels = { original: 'Original', goals: 'Goals', pattern: 'Pattern', guided: 'Guided', champion: 'Champion' };
const methods = {
  original: 'Original learned from game returns with replay. Terrain type is shown by color.',
  goals: 'Goals adds blue and red corner marks for both public headquarters.',
  pattern: 'Pattern adds dots to visible cover and sometimes exchanges the two terrain colors during training.',
  guided: 'Guided also learned from Champion’s probabilities for every legal move. It plays independently here.',
};
const meta = StandaloneArena.getMeta();
let panel, site, swapped = false;
const drawIds = {board: 0, frame: 0};
function options(id, items) {
  const el = $(id), prior = el.value;
  el.replaceChildren(...items.map(([key, title]) => new Option(title, key)));
  if (items.some(([key]) => String(key) === prior)) el.value = prior;
}
options('campaign', meta.theaters.map((t,i) => [t.key, ['Open maneuver','Villages','Deep fog','Winter'][i]]));
function footprint(key) {
  const fill = ['#c0d1c8','#548268','#96705b'];
  const cells = StandaloneArena.previewTerrain(key).map((t,h) => t === 4 ? '' :
    `<path transform="translate(${6 + 10*(h%12) + 5*(Math.floor(h/12)%2)} ${6 + 9*Math.floor(h/12)})" d="M0 -5.7L4.8 -2.8V2.8L0 5.7L-4.8 2.8V-2.8Z" fill="${fill[t]}"/>`);
  return '<svg viewBox="0 0 128 112" aria-hidden="true">'+cells.join('')+'</svg>';
}
function showPanel(split, requested) {
  panel = split;
  const fresh = panel === 'new', stats = transfer.summary[panel], sites = Object.keys(stats.sites);
  site = sites.includes(requested) ? requested : sites[0];
  for (const name of ['new','familiar']) $(name).setAttribute('aria-pressed', name === panel);
  $('explain').textContent = (fresh ? 'These layouts were held out of training.' : 'These familiar layouts have fresh seeds.') +
    ' Each tile shows Guided’s three-move score across ' + (fresh ? 16 : 8) + ' starts. Select a tile to inspect one.';
  $('maps').replaceChildren();
  for (const key of sites) {
    const b = document.createElement('button');
    const name = meta.board_shapes.find(s => s.key === key).name.split(' (')[0];
    b.className = 'tile';
    b.dataset.key = key;
    b.innerHTML = footprint(key)+'<span>'+name+'<small>'+pct(stats.sites[key].guided)+'</small></span>';
    b.onclick = () => { site = key; chooseMap(); };
    $('maps').append(b);
  }
  const names = Object.keys(stats.scores).filter(a => a !== 'champion');
  options('arm',names.map(a => [a,labels[a]]));
  if (!requested || !$('arm').value) $('arm').value = 'guided';
  $('swap').hidden = !fresh;
  $('heading').textContent = fresh ? 'How well did the policy transfer?' : 'How well did it play on familiar layouts?';
  $('scope').textContent = (fresh ? '120 new maps' : '40 new maps on the original ten layouts') +
    ' × both seats. Every start counts toward game score. The first-move comparisons use the '+
    stats.eligible+' starts where a decision was possible. Agreement means choosing Champion’s highest-scoring move.';
  $('table').innerHTML = [...names,'champion'].map(a => {
    const [score,lo,hi] = stats.scores[a], m = stats.metrics[a];
    return `<tr class="${a === 'guided' ? 'mark' : ''}"><td>${labels[a]}</td><td>${pct(score)}</td><td>${pct(lo)} – ${pct(hi)}</td><td>${a !== 'champion' && fresh ? m.switched : '—'}</td><td>${m.agreement}</td></tr>`;
  }).join('');
  $('diff').textContent = ['original','champion'].map(a => {
    const [mean,lo,hi] = stats.differences[a];
    return `Guided minus ${labels[a]} was ${pts(mean)} percentage points (95% interval ${pts(lo)} to ${pts(hi)}).`;
  }).join(' ');
  chooseMap();
}
function chooseMap() {
  for (const b of $('maps').children) b.setAttribute('aria-pressed', b.dataset.key === site);
  const title = meta.board_shapes.find(s => s.key === site).name;
  $('title').textContent = title;
  $('play').href = 'arena.html?site='+site;
  const info = transfer.history[site];
  $('history').textContent = info ? info[0]+' This is a symmetric game layout. ' : 'One of the original ten training layouts.';
  if (info) {
    const a = document.createElement('a');
    a.href = info[1]; a.textContent = 'Historical source ↗'; $('history').append(a);
  }
  chooseSeed();
}
function chooseSeed() {
  const entries = transfer.records.filter(r => r.site === site && r.campaign === $('campaign').value && !r.side);
  options('seed', entries.map(r => [r.seed,r.seed]));
  swapped = false;
  inspect();
}
function draw(rec, model, pick, target = 'board') {
  const id = ++drawIds[target];
  const img = new Image(), c = $(target).getContext('2d');
  c.clearRect(0,0,384,384);
  img.onload = () => {
    if (id !== drawIds[target]) return;
    c.drawImage(img,0,0);
    if (target === "board" && swapped) {
      const image = c.getImageData(0,0,384,384), d = image.data;
      for (let i=0; i<d.length; i+=4) {
        if (d[i]===230 && d[i+1]===227 && d[i+2]===220) d.set([183,207,181],i);
        else if (d[i]===183 && d[i+1]===207 && d[i+2]===181) d.set([230,227,220],i);
      }
      c.putImageData(image,0,0);
    }
    const h = rec.cells[pick], x = h%12*32, y = Math.floor(h/12)*32;
    c.strokeStyle='black'; c.lineWidth=4; c.strokeRect(x+2,y+2,28,28);
    c.strokeStyle='white'; c.lineWidth=2; c.strokeRect(x+2,y+2,28,28);
  };
  img.src = 'data:image/png;base64,'+(rec.image || rec.images[model === 'guided' ? 'pattern' : model]);
}
function coordinate(rec,i) {
  const h=rec.cells[i], coord=String.fromCharCode(65+h%12)+(Math.floor(h/12)+1);
  return i===rec.cells.length-1 ? 'Hold ('+coord+')' : coord;
}
function bar(value) {
  return `<span class="bar" style="--p:${pct(value)}">${value<.001 && value>0?'&lt;0.1%':pct(value)}</span>`;
}
function replayWin(n) {
  const frames=transfer.win, frame=frames[n-1];
  $('step').value=n;
  $('back').disabled=n===1;
  $('forward').disabled=$('last').disabled=n===frames.length;
  $('number').textContent='Decision '+n+' / '+frames.length+' · Turn '+frame.turn;
  $('winPick').textContent='Guided chose '+coordinate(frame,frame.index);
  $('options').innerHTML=frame.cells.map((_,i)=>i).sort((a,b)=>frame.probs[b]-frame.probs[a])
    .map(i=>`<tr class="${i===frame.index?'mark':''}"><td>${coordinate(frame,i)}</td><td>${bar(frame.probs[i])}</td></tr>`).join('');
  $('options').parentElement.parentElement.scrollTop=0;
  draw(frame,'guided',frame.index,'frame');
}
$('step').max=transfer.win.length;
$('step').oninput=()=>replayWin(+$('step').value);
$('back').onclick=()=>replayWin(+$('step').value-1);
$('forward').onclick=()=>replayWin(+$('step').value+1);
$('last').onclick=()=>replayWin(transfer.win.length);
replayWin(1);

function inspect() {
  const rec = transfer.records.find(r => r.seed === +$('seed').value && r.side === +$('side').value);
  const arm = $('arm').value;
  $('permalink').href = '?seed='+rec.seed+'&side='+rec.side+'&arm='+arm+'&swap='+Number(swapped)+'#position';
  $('swap').setAttribute('aria-pressed',swapped);
  $('swap').textContent = swapped ? 'Restore fills' : 'Swap fills';
  $('swap').disabled = !rec.players;
  $('method').textContent = methods[arm];
  $('choices').hidden = !rec.players;
  $('early').hidden = !!rec.players;
  $('outcomes').innerHTML = Object.entries(rec.outcomes).map(([name,games]) => {
    const outcomes = games.map(v => v===1?'Win':v===0?'Loss':'Draw').join(' · ');
    return `<tr class="${name===arm?'mark':''}"><td>${labels[name]}</td><td>${outcomes}</td><td>${pct(games.reduce((a,b)=>a+b)/games.length)}</td></tr>`;
  }).join('');
  $('paired').hidden = !rec.pair;
  if (rec.pair) $('paired').textContent = 'Separate one-move test · We forced either Champion’s top pick or Guided’s standard pick, then returned control to Champion. Over 16 matched games each, those moves earned '+rec.pair[0]+' and '+rec.pair[1]+' points respectively.';
  $('actual').hidden = !rec.rollouts;
  if (!rec.players) return;
  const describe=i=>coordinate(rec,i);
  const choices=rec.players[arm], row=choices[+swapped];
  draw(rec,arm,row.index);
  $('count').textContent = rec.cells.length+' legal moves · '+(swapped?'Swapped fills':'Standard fills');
  $('pick').textContent = labels[arm]+' chose '+describe(row.index);
  $('ranking').innerHTML = rec.cells.map((_,i)=>i).sort((i,j)=>row.probs[j]-row.probs[i]).map(i =>
    `<tr class="${i===row.index?'mark':''}"><td>${describe(i)}</td><td>${bar(row.probs[i])}</td><td>${bar(rec.teacher[i])}</td>${rec.rollouts ? "<td>"+(32*rec.rollouts[i])+"</td>" : ""}</tr>`).join('');
  $('ranking').parentElement.parentElement.scrollTop=0;
  $('change').textContent = !choices[1] ? 'We only tested the color swap on unseen layouts.' :
    !swapped ? 'Predict what will happen if you exchange the open and cover colors. Then try “Swap fills”.' :
    choices[0].index===row.index ? 'The top choice stayed the same. Compare the probabilities to see if its preference shifted.' :
    'The pick changed from '+describe(choices[0].index)+' to '+describe(row.index)+'. The game position and legal moves are identical.';
}
$('campaign').onchange=chooseSeed;
for (const name of ['side','arm','seed']) $(name).onchange=inspect;
$('swap').onclick=()=>{ swapped=!swapped; inspect(); };
for (const name of ['new','familiar']) $(name).onclick=()=>showPanel(name);
const quiz = Array.from($('quiz').querySelectorAll('button'));
quiz.forEach((b,i)=>b.onclick=()=>{
  quiz.forEach(el=>el.setAttribute('aria-pressed',el===b));
  $('feedback').textContent = [
    'Look at the game scores separately. A model could pick the same weak move in both images.',
    'Exactly. A color intervention isolates one kind of sensitivity. It takes game results to judge the quality of the moves.',
    'A model could ignore every piece and always pick the first legal square. That would also be stable under this swap.'
  ][i];
});
const params = new URLSearchParams(location.search);
const start = transfer.records.find(r => r.seed === +params.get('seed') && r.side === +params.get('side'));
if (start) {
  $('side').value = start.side;
  $('campaign').value = start.campaign;
  showPanel(start.split, start.site);
  $('seed').value = start.seed;
  $('arm').value = Object.hasOwn(start.players || {}, params.get('arm')) ? params.get('arm') : 'guided';
  swapped = !!start.players && start.split === 'new' && params.get('swap') === '1';
  inspect();
} else {
  showPanel('new');
}
