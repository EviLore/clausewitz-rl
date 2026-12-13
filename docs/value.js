'use strict';
const el = id => document.getElementById(id);
const pct = x => (100*x).toFixed(1)+'%';
const points = x => (x>0?'+':'')+(x*100).toFixed(2);
const mean = nums => nums.reduce((a,b)=>a+b,0)/nums.length;
const nameOf = {guided:'Starting policy',champion:'Champion',sequential:'Sequential',replay:'Hard replay',anchor:'KL anchor',combined:'Combined'};
const descriptions = {
  sequential:'Repeat current examples. No earlier boards return after a stage ends.',
  replay:'Repeat the four earlier examples with the largest confidence-weighted gaps. These are the moves Qwen preferred strongly despite better sampled alternatives.',
  anchor:'Add a KL penalty when the new move probabilities diverge from the starting policy on a training board. Repeat current examples.',
  combined:'Revisit hard examples and also penalize changes to the starting move probabilities. The penalty trades flexibility for stability.'
};
const {arms,stages,summary}=study;
const {probes,arena}=summary;
const armOptions=arms.map(a=>[a,nameOf[a]]);
function fill(key,values,selected) {
  el(key).replaceChildren(...values.map(([v,label])=>new Option(label,v)));
  if (values.some(([v])=>String(v)===String(selected))) el(key).value=selected;
}
const cell=(r,i)=>{
  const h=r.cells[i];
  return (i===r.cells.length-1?'Hold · ':'')+String.fromCharCode(65+h%12)+(1+Math.floor(h/12));
};
const bar=v=>`<span class="num" style="--w:${pct(v)}">${v>0 && v<.001?'&lt;0.1%':pct(v)}</span>`;
const orders={};
function draw(id,r,i) {
  const img=new Image(),canvas=el(id),c=canvas.getContext('2d');
  orders[id]=img;
  c.clearRect(0,0,384,384);
  img.onload=()=>{
    if(orders[id]!==img)return;
    c.drawImage(img,0,0);
    const h=r.cells[i],x=h%12*32,y=Math.floor(h/12)*32;
    for(const [width,color] of [[5,'black'],[2,'white']]){
      c.lineWidth=width;c.strokeStyle=color;c.strokeRect(x+3,y+3,26,26);
    }
  };
  img.src='data:image/png;base64,'+r.image;
  canvas.setAttribute('aria-label','Board with '+cell(r,i)+' outlined');
}

let rec, selected, revealed=false;
fill('method',armOptions,'combined');
fill('stage',stages.map((v,i)=>[i,(i+1)+' · '+v]),1);
function examples() {
  const choices=study.examples[el('method').value].filter(r=>Math.floor(r.k/8)===+el('stage').value);
  fill('example',choices.map(r=>[r.k,r.site.split(' (')[0]+' · '+r.seed]),el('example').value);
  loadChoice();
}
function loadChoice() {
  rec=study.examples[el('method').value].find(r=>r.k===+el('example').value);
  selected=rec.pick;revealed=false;
  el('context').textContent=rec.site+' · '+rec.rollin+' prior Qwen move'+(rec.rollin===1?'':'s')+' · '+rec.cells.length+' legal options · '+rec.ids.length+' simulated';
  el('moves').parentElement.parentElement.scrollTop=0;
  listMoves();
}
function listMoves() {
  el('reveal').textContent=revealed?'Hide game scores':'Reveal game scores';
  el('moves').innerHTML=rec.probs.map((_,i)=>i).sort((a,b)=>rec.probs[b]-rec.probs[a]).map(i=>{
    const j=rec.ids.indexOf(i);
    const score=j<0?'—':revealed?pct(mean(rec.outcomes[j])):'?';
    return `<tr><td><button data-index="${i}" aria-pressed="false">${cell(rec,i)}</button></td><td>${bar(rec.probs[i])}</td><td>${pct(rec.values[i])}</td><td>${score}</td></tr>`;
  }).join('');
  for(const b of el('moves').querySelectorAll('button'))b.onclick=()=>{selected=+b.dataset.index;inspect();};
  inspect();
}
function inspect() {
  for(const b of el('moves').querySelectorAll('button')){
    const active=+b.dataset.index===selected;
    b.setAttribute('aria-pressed',active);
    b.closest('tr').classList.toggle('active',active);
  }
  draw('board',rec,selected);
  el('choice').textContent='Qwen picked '+cell(rec,rec.pick);
  const j=rec.ids.indexOf(selected),trial=rec.outcomes[j];
  el('detail').hidden=!revealed||!trial;
  if(!trial){
    el('branch').textContent='We scored '+cell(rec,selected)+' with Qwen but did not simulate it. A dash means an unknown return. Try a move marked with a question mark or score.';
    return;
  }
  el('branch').textContent=cell(rec,selected)+' · Qwen predicted '+pct(rec.values[selected])+
    (revealed?' and earned '+pct(mean(trial))+' over '+trial.length+' continuations.':' for this move. Predict the result, then reveal the recorded endings.');
  if(!revealed)return;
  el('dots').innerHTML=trial.map(t=>t===1?'<b>W</b>':t===.5?'<b class="draw">D</b>':'<b class="loss">L</b>').join('');
  el('trial').textContent='The first three games screened each candidate. '+
    (trial.length===3?'This option received no extra games.':'This option received five more games as a leader or a close, uncertain alternative.')+
    ' Draws earn half a point. Small samples can exaggerate the apparent advantage of the leader.';
  const best=Math.max(...rec.outcomes.map(mean)),picked=mean(rec.outcomes[0]);
  const times=summary.training[el('method').value].replay.filter(k=>k===rec.k).length;
  el('memoryRule').textContent='Replay priority = preference for the chosen move × observed gap. Here that gives '+
    pct(rec.probs[rec.pick])+' × ('+pct(best)+' − '+pct(picked)+') = '+rec.priority.toFixed(3)+
    '. This example returned '+times+' time'+(times===1?'':'s')+' in later stages.';
}
el('stage').onchange=el('method').onchange=examples;
el('example').onchange=loadChoice;
el('reveal').onclick=()=>{revealed=!revealed;listMoves();};
examples();
el('example').value='12';loadChoice();

let row=6,col=0,prior=false;
fill('compare',armOptions,'combined');
function matrix(){
  const arm=el('compare').value,rows=[probes.base,...probes.runs[arm].rows];
  el('description').textContent=descriptions[arm];
  el('matrix').innerHTML='<thead><tr><th>After stage</th>'+stages.map(s=>'<th>'+s+'</th>').join('')+'</tr></thead><tbody>'+
    rows.map((r,i)=>'<tr><th>'+(i?stages[i-1]:'Start')+'</th>'+r.scores.map((x,j)=>{
      const diff=x-probes.base.scores[j],bg=diff===0?'#f5f6f2':diff>0?'#d7eee4':'#fae3d1';
      return `<td><button style="--cell:${bg}" data-row="${i}" data-col="${j}" aria-pressed="${i===row&&j===col}">${pct(x)}</button></td>`;
    }).join('')+'</tr>').join('')+'</tbody>';
  for(const b of el('matrix').querySelectorAll('button'))b.onclick=()=>{
    row=+b.dataset.row;col=+b.dataset.col;matrix();
    el('matrix').querySelector('[aria-pressed="true"]').focus({preventScroll:true});
  };
  const diff=rows[row].scores[col]-probes.base.scores[col];
  el('delta').textContent=(row?'After '+stages[row-1]:'At the start')+', the '+stages[col]+' test scored '+pct(rows[row].scores[col])+
    ' ('+points(diff)+' percentage points from the start). '+(!row?'This row is the frozen Guided reference.':row<col+1?'The model has yet to revisit this stage.':row===col+1?'This is the first test immediately after this stage.':'The model has trained on other stages since this one.');
  const choices=study.boards.map((r,k)=>r&&Math.floor(k/8)===col?[k,'Seed '+r.seed]:null).filter(Boolean);
  const different=choices.find(([k])=>pick(k)!==study.snapshots.guided[0][k]);
  fill('probe',choices,different?different[0]:choices[0][0]);
  prior=false;showProbe();
}
function pick(k){return row?study.snapshots[el('compare').value][row-1][k]:study.snapshots.guided[0][k];}
function showProbe(){
  const k=+el('probe').value,r=study.boards[k],a=study.snapshots.guided[0][k],b=pick(k),i=prior?a:b;
  el('before').setAttribute('aria-pressed',prior);
  el('after').setAttribute('aria-pressed',!prior);
  draw('probeBoard',r,i);
  el('probeTitle').textContent=cell(r,a)+' → '+cell(r,b);
  el('probeText').textContent='The original pick earned '+pct(mean(r.results[a]))+'. The selected checkpoint earned '+pct(mean(r.results[b]))+'. Four continuations per option give a noisy estimate.';
  el('probeCaption').textContent='Showing '+cell(r,i)+'. Endings were simulated once per legal move and kept separate from every training update.';
  el('probeRows').innerHTML=r.cells.map((_,j)=>j).sort((u,v)=>Number(v===i)-Number(u===i)).map(j=>
    `<tr class="${j===i?'active':''}"><td>${cell(r,j)}</td><td>${r.results[j].map(x=>x===1?'W':x===0?'L':'D').join(' · ')}</td><td>${pct(mean(r.results[j]))}</td></tr>`).join('');
  el('probeRows').parentElement.parentElement.scrollTop=0;
}
el('probe').onchange=showProbe;el('compare').onchange=matrix;
el('before').onclick=()=>{prior=true;showProbe();};
el('after').onclick=()=>{prior=false;showProbe();};
matrix();
el('methods').innerHTML=arms.map(a=>{
  const run=probes.runs[a];
  return `<tr><td>${nameOf[a]}</td><td>${points(run.learning)}</td><td>${points(run.forgetting)}</td><td>${points(run.forward)}</td><td>${pct(run.final)}</td></tr>`;
}).join('');
el('result').querySelector('tbody').innerHTML=['champion','guided','combined'].map(a=>{
  const run=arena.players[a],[score,lo,hi]=run.interval;
  return `<tr><td>${nameOf[a]}</td>${run.wdl.map(n=>'<td>'+n+'</td>').join('')}<td>${pct(score)}</td><td>${pct(lo)} – ${pct(hi)}</td></tr>`;
}).join('');
const [gain,low,high]=arena.differences.guided;
el('conclusion').textContent='Combined minus the starting policy was '+points(gain)+' points (95% interval '+points(low)+' to '+points(high)+'). '+
  (arena.superior?'Combined cleared both criteria for outperforming Champion.':'The evidence does not establish that Combined beats Champion.');
const quiz=Array.from(el('quiz').querySelectorAll('button'));
quiz.forEach((b,i)=>b.onclick=()=>{
  quiz.forEach(choice=>choice.setAttribute('aria-pressed',choice===b));
  el('feedback').textContent=[
    'Confidence describes the existing preference. Identical returns do not tell us which option deserves more weight.',
    'Correct. A losing sample still teaches the value output to expect a lower score. It cannot distinguish the sampled moves by reward.',
    'You would lose a useful signal about the position’s low estimated value under this continuation player.'
  ][i];
});

function scaleValue(){
  const weight=+el('weight').value;
  let changes=0,total=0;
  for(const [k,r] of study.boards.entries()){
    if(!r)continue;
    const original=study.snapshots.combined[stages.length-1][k];
    const scores=r.logits.map((x,i)=>x+(weight-2)*(r.values[i]-.5));
    const alternative=scores.indexOf(Math.max(...scores));
    if(alternative!==original)changes++;
    total+=mean(r.results[alternative])-mean(r.results[original]);
  }
  el('scale').textContent=weight.toFixed(1);
  const gain=total/study.boards.length;
  el('sliderResult').textContent='Score '+pct(probes.runs.combined.final+gain)+' · '+changes+' of '+probes.eligible+' picks changed compared with the deployed model ('+points(gain)+' points).';
}
el('weight').oninput=scaleValue;
scaleValue();

fill('pair',study.differences.map((_,k)=>[k,study.maps[Math.floor(k/2)%4]+' · '+stages[Math.floor(k/8)]+' · '+(k%2?'North':'South')]),0);
let latest=true,showEnd=false;
function disagreement(){
  const k=+el('pair').value,r=study.differences[k];
  el('fork').hidden=!r;
  el('oldPick').disabled=el('newPick').disabled=!r;
  el('oldPick').setAttribute('aria-pressed',!latest);
  el('newPick').setAttribute('aria-pressed',latest);
  el('endings').textContent=showEnd?'Hide endings':'Reveal endings';
  const outcome=a=>({1:'win',0:'loss',0.5:'draw'})[arena.players[a].scores[k]];
  el('endText').hidden=!showEnd && !!r;
  el('endText').textContent=(!r?'Both models made identical moves. ':'')+(showEnd?'Guided · '+outcome('guided')+'     /     Combined · '+outcome('combined'):'');
  if(!r)return;
  const pick=latest?r.pick:r.prior;
  draw('forkBoard',r,pick);
  el('forkTitle').textContent=cell(r,r.prior)+' → '+cell(r,r.pick);
  el('forkCaption').textContent='Turn '+r.turn+' · Decision '+r.n+' · '+(latest?'Combined':'Guided')+' selected '+cell(r,pick);
  el('forkRows').innerHTML=r.cells.map((_,i)=>i).sort((a,b)=>Math.max(r.probs[b],r.original[b])-Math.max(r.probs[a],r.original[a])).map(i=>
    `<tr class="${i===pick?'active':''}"><td>${cell(r,i)}</td><td>${bar(r.original[i])}</td><td>${bar(r.probs[i])}</td></tr>`).join('');
  el('forkRows').parentElement.parentElement.scrollTop=0;
}
el('pair').onchange=()=>{showEnd=false;disagreement();};
el('oldPick').onclick=()=>{latest=false;disagreement();};
el('newPick').onclick=()=>{latest=true;disagreement();};
el('endings').onclick=()=>{showEnd=!showEnd;disagreement();};
disagreement();

function handoff(i){
  const depth=summary.handoffs[i];
  Array.from(el('handoffs').children).forEach((b,j)=>b.setAttribute('aria-pressed',j===i));
  el('depth').innerHTML=['champion','guided','combined'].map(a=>`<tr><td>${nameOf[a]}</td><td>${bar(depth.scores[a][0])}</td></tr>`).join('');
  const [diff,lo,hi]=depth.contrast;
  el('depthNote').textContent='Combined minus Guided at this hand-off was '+points(diff)+' points. The paired 95% interval runs from '+points(lo)+' to '+points(hi)+'.';
}
summary.handoffs.forEach(({horizon},i)=>{
  const b=document.createElement('button');
  b.textContent=horizon+(horizon===1?' move':' moves');
  b.onclick=()=>handoff(i);
  el('handoffs').append(b);
});
handoff(0);
