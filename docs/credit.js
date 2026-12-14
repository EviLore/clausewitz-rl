'use strict';
const {report, cases, stages, examples, games} = credit;
const {scores, cross, calibration, memory, arena} = report;
const el = id => document.getElementById(id);
const pct = x => (100*x).toFixed(1)+'%';
const pp = x => (x>0?'+':'')+(100*x).toFixed(1);
const range = ([v,lo,hi]) => pp(v)+' points (95% interval '+pp(lo)+' to '+pp(hi)+')';
const mean = xs => xs.reduce((a,b)=>a+b,0)/xs.length;
function cell(row,i) {
  const h=row.cells[i];
  return (i===row.hold?'Hold · ':'')+String.fromCharCode(65+h%12)+(1+Math.floor(h/12));
}
function options(key,rows,name,refresh) {
  el(key).replaceChildren(...rows.map((r,k)=>new Option(name(r,k),k)));
  el(key).onchange=refresh;
}
function next(key,rows,test) {
  const select=el(key);
  for(let j=1;j<=rows.length;j++) {
    const k=(select.selectedIndex+j)%rows.length;
    if(test(rows[k])) { select.selectedIndex=k; select.onchange(); return; }
  }
}
function pill(score,name='') {
  const result=['Loss','Draw','Win'][score*2];
  return `<span class="pill ${result.toLowerCase()}">${name} ${result}</span>`;
}
const loading={};
function draw(id,r,i) {
  const img=new Image(), canvas=el(id), c=canvas.getContext('2d');
  loading[id]=img;
  img.onload=()=>{
    if(loading[id]!==img)return;
    c.drawImage(img,0,0);
    const h=r.cells[i],x=h%12*32,y=Math.floor(h/12)*32;
    for(const [width,color] of [[6,'#142832'],[3,'#ffda74']]){
      c.lineWidth=width;
      c.strokeStyle=color;
      c.strokeRect(x+3,y+3,26,26);
    }
  };
  img.src='data:image/png;base64,'+r.image;
}
function pickButtons(table,fn) {
  el(table).querySelectorAll('button').forEach((b,i)=>b.onclick=()=>fn(i));
}

const names=['Guided','Combined'], followers=['Champion','Combined'];
const branches=['guided_then_champion','combined_then_champion','guided_then_combined','stage6'];
let selected=0, aggregate=false;
const current=()=>cases[el('position').selectedIndex];
const different=r=>r.picks[0]!==r.picks[1];
function highlight(index) {
  selected=index;
  const row=current(), col=index%2, i=row.picks[col], follower=followers[Math.floor(index/2)];
  el('cross').querySelectorAll('button').forEach((b,j)=>b.setAttribute('aria-pressed',j===index));
  draw('board',row,i);
  el('boardNote').textContent=names[col]+' chose '+cell(row,i)+'. '+follower+' played next. Coordinates start at A1 in the top left.';
  const values=aggregate?scores[branches[index]]:row.outcomes[index];
  el('outcomes').innerHTML=aggregate?
    `<p>${names[col]} then ${follower} · 95% interval ${pct(values[1])} to ${pct(values[2])}</p>`:
    values.map(x=>pill(x)).join('')+(values.length===1?' Ended early.':'');
}
function showCross(){
  const row=current(), values=aggregate?branches.map(n=>scores[n][0]):row.outcomes.map(mean);
  const [a,b,c,d]=values;
  el('all').setAttribute('aria-pressed',aggregate);
  el('all').textContent=aggregate?'Back to position':'Average all 32';
  el('boardWrap').hidden=aggregate;
  el('aggregate').hidden=!aggregate;
  ['pickG','pickC'].forEach((id,j)=>el(id).innerHTML=names[j]+(aggregate?'':'<br>'+cell(row,row.picks[j])));
  el('cross').tBodies[0].innerHTML=followers.map((name,j)=>
    `<tr><th>${name}</th>${names.map((n,i)=>`<td><button aria-label="${n} then ${name}, ${pct(values[2*j+i])}">${pct(values[2*j+i])}</button></td>`).join('')}</tr>`).join('');
  pickButtons('cross',highlight);
  highlight(selected);
  el('gap').textContent=pp(b-a)+' / '+pp(d-c)+' pts';
  el('followResult').textContent='Averaging both first moves, switching the follow-up from Champion to Combined changed scores by '+range(cross.follow)+'.';
  const explain='Combined’s advantage over Guided is '+pp(b-a)+' points with Champion following and '+pp(d-c)+' with Combined following. ';
  el('explain').textContent=aggregate?explain+'The difference is '+range(cross.interaction)+'. '+cross.same+' of 32 starts had the same first move.':
    different(row)?explain+'The change in advantage is '+pp((d-c)-(b-a))+' points here. Compare with the average across all 32 starts.':
    'Both chose the same move. The columns must match. Any difference between rows comes from who played next.';
}
function inspectValue(i){
  const r=current();
  draw('valueBoard',r,i);
  el('valueNote').textContent=r.site+' · Seat '+r.seat+' · '+cell(r,i)+' earned '+pct(r.observed[i])+' with an immediate handoff.';
  el('forecast').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',Number(b.value)===i));
}
function forecast(){
  const row=current(), mode=el('mode').selectedIndex, i=row.picks[[1,2,3][mode]];
  const order=[i,...row.cells.map((_,j)=>j).filter(j=>j!==i)];
  el('choice').textContent='This setting picks '+cell(row,i)+'. The original pick was '+cell(row,row.picks[1])+'.';
  const table=el('forecast');
  table.tBodies[0].innerHTML=order.map(j=>
    `<tr class="${i===j?'active':''}"><td><button value="${j}">${cell(row,j)}</button></td><td>${pct(row.raw[j])}</td><td>${pct(row.calibrated[j])}</td><td>${pct(row.observed[j])}</td></tr>`).join('');
  table.parentElement.scrollTop=0;
  pickButtons('forecast',j=>inspectValue(order[j]));
  inspectValue(i);
  const {mse,changes,gains}=calibration;
  const arm=['stage6','calibrated','disabled'][mode];
  el('forecastResult').textContent=`Across ${calibration.count} moves, mean squared error went from ${mse.raw[0].toFixed(3)} to ${mse.calibrated[0].toFixed(3)} after correction. Always predicting 50% gave ${mse.constant[0].toFixed(3)}. This setting scored ${pct(scores[arm][0])} over ten decisions. `+
    (mode?`It changed ${changes[arm]} of 32 first moves and shifted the ten-decision score by ${range(gains[arm])}.`:'Try changing the value bonus.');
}
function showPosition(){
  aggregate=false;
  showCross();
  forecast();
  const row=current();
  el('drawTitle').textContent=row.site+' · Seat '+row.seat;
  el('draws').tBodies[0].innerHTML=[row.outcomes.map(mean),...row.repeats].map(([a,b,c,d],j)=>
    `<tr><th>${j?'Repeat '+j:'Original'}</th><td>${pct(a)}</td><td>${pct(b)}</td><td>${pct(c)}</td><td>${pct(d)}</td><td>${pp((d-c)-(b-a))} pts</td></tr>`).join('');
}
options('position',cases,(r,k)=>`${k+1} · ${stages[Math.floor(k/8)]} · ${r.site} · Seat ${r.seat}`,showPosition);
// Start with the first strict reversal. The aggregate includes every position.
el('position').selectedIndex=Math.max(0,cases.findIndex(r=>{
  const [a,b,c,d]=r.outcomes.map(mean);
  return b>a && d<c;
}));
el('next').onclick=()=>next('position',cases,different);
el('all').onclick=()=>{aggregate=!aggregate;showCross();};
el('mode').onchange=forecast;
showPosition();

const repeats=[cross,...report.repeats.by_draw,report.repeats.fresh,report.repeats.pooled];
function sensitivity(){
  const r=repeats[el('repeat').selectedIndex];
  el('sensitivity').textContent='Combined’s first move earned '+pp(r.champion_gap[0])+' points relative to Guided when Champion followed, and '+pp(r.combined_gap[0])+' when Combined followed. The interaction is '+range(r.interaction)+'.';
}
options('repeat',['Original','Repeat 1','Repeat 2','Repeat 3','Three fresh draws','All four draws'],x=>x,sensitivity);
sensitivity();

const checkpoints=['Guided',...stages];
const snapshots=['guided',...stages.map((_,i)=>'stage'+(i+1))];
function memoryCell(index){
  const i=Math.floor(index/4),j=index%4,m=memory.matrix;
  el('memoryGrid').querySelectorAll('button').forEach((b,k)=>b.setAttribute('aria-pressed',k===index));
  el('memoryNote').textContent=`${stages[j]} scored ${pct(m[i][j])} ${i?'after '+checkpoints[i]:'with Guided'}. It scored ${pct(m[j+1][j])} immediately after its own stage and ${pct(m[6][j])} at the end. Later change was ${pp(m[6][j]-m[j+1][j])} points. Across all 32 starts, this checkpoint earned ${pct(calibration.one[snapshots[i]][0])} after one pick and ${pct(scores[snapshots[i]][0])} after ten.`;
}
el('memoryGrid').innerHTML='<thead><tr><th>Trained through</th>'+stages.slice(0,4).map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+
  memory.matrix.map((row,i)=>`<tr><th>${checkpoints[i]}</th>${row.map((v,j)=>`<td><button aria-label="${checkpoints[i]}, ${stages[j]} ${pct(v)}" style="--shade:hsl(163 40% ${98-42*v}%)">${pct(v)}</button></td>`).join('')}</tr>`).join('')+'</tbody>';
pickButtons('memoryGrid',memoryCell);
memoryCell(4);
el('memoryResult').textContent='Across campaigns, the final change from immediately after each campaign’s stage was '+range(memory.final_own)+'. The change from Guided was '+range(memory.final_parent)+'. Each column uses eight starts.';

const changed=r=>r.returns[0].some((v,i)=>v!==r.returns[1][i]);
function showExample(){
  const r=examples[el('example').selectedIndex], [a,b]=r.returns;
  const adv=r.returns.map(xs=>xs.map(x=>Math.max(0,x-mean(xs))));
  const den=adv.map(xs=>Math.max(1,xs.reduce((s,x)=>s+x,0)));
  const w=adv.map((xs,j)=>xs.map(v=>v/den[j]));
  el('weights').tBodies[0].innerHTML=r.ids.map((i,k)=>
    `<tr><td><button>${cell(r,i)}</button></td><td>${pct(a[k])}</td><td>${w[0][k].toFixed(3)}</td><td>${pct(b[k])}</td><td>${w[1][k].toFixed(3)}</td></tr>`).join('');
  function inspect(k){
    draw('trainBoard',r,r.ids[k]);
    el('weights').querySelectorAll('button').forEach((button,j)=>button.setAttribute('aria-pressed',j===k));
    el('trainNote').textContent=r.site+' · Seat '+r.seat+' · '+cell(r,r.ids[k])+' · Up to '+r.depth+' follow-up '+(r.depth===1?'decision':'decisions');
    el('math').textContent='With Qwen following, this move earned '+pct(b[k])+' against a board mean of '+pct(mean(b))+'. Its positive advantage is '+adv[1][k].toFixed(3)+'. Dividing by '+den[1].toFixed(3)+' gives a weight of '+w[1][k].toFixed(3)+'.';
  }
  pickButtons('weights',inspect);
  const diffs=a.map((_,k)=>Math.abs(w[0][k]-w[1][k]));
  inspect(diffs.indexOf(Math.max(...diffs)));
  const wave=report.training.find(t=>t.depth===r.depth);
  el('trainResult').textContent=`In this wave, ${wave.changed} of ${wave.candidates} candidate rewards changed. On ${wave.disjoint} of ${wave.boards} boards, the two methods had no top-scoring move in common. The boards also change between waves, so depth alone cannot explain differences across waves.`;
}
options('example',examples,(r,k)=>`${k+1} · Depth ${r.depth} · ${r.site} · Seat ${r.seat}`,showExample);
el('example').selectedIndex=Math.max(0,examples.findIndex(changed));
el('swap').onclick=()=>next('example',examples,changed);
showExample();

const players={champion:'Champion',guided:'Guided',champion_target:'Champion targets',qwen_target:'Qwen targets'};
el('gamesTable').tBodies[0].innerHTML=Object.entries(players).map(([key,title])=>{
  const {wdl,score}=arena.players[key];
  return `<tr><td>${title}</td><td>${wdl.join(' / ')}</td><td>${pct(score[0])}</td><td>${pct(score[1])} – ${pct(score[2])}</td></tr>`;
}).join('');
el('gameResult').textContent='Training on Qwen follow-ups changed the score by '+range(arena.primary)+' compared with Champion follow-ups. Qwen targets did better on '+arena.better+' starts and worse on '+arena.worse+'.';
function showGame(){
  el('gameDetail').innerHTML=Object.entries(players).map(([key,name])=>pill(arena.players[key].values[el('game').selectedIndex],name)).join('');
}
options('game',games,(r,k)=>`${stages[Math.floor(k/4)]} · ${r.site} · Seat ${r.seat}`,showGame);
showGame();
const answers=['Both moves lost equally. Their relative ranking stayed the same.','Correct. The follow-up cost 20 points on average, and the advantage of one move over the other changed by zero.','To test forgetting, replay the same positions with earlier checkpoints.'];
pickButtons('quiz',k=>{
  el('answer').textContent=answers[k];
  el('quiz').querySelectorAll('button').forEach((b,i)=>b.setAttribute('aria-pressed',i===k));
});
