import {rounds} from './assets/game-data.js';
const $=x=>document.getElementById(x);
const choices={stop:'Stop',switch:'Switch to fast SE',slow:'Scan longer with BSE'};
const keys=Object.keys(choices);
const pct=x=>x.toFixed(1)+'%';
const f=x=>(Math.abs(x)<.05?0:x).toFixed(1);
const signed=x=>(x>.049?'+':'')+f(x);
const cost=(r,a)=>a==='stop'?0:r.views[a].dwell;
const err=(r,a)=>Math.abs(r.views[a].pct-r.truth);
const score=(r,a)=>err(r,'stop')-err(r,a)-.5*cost(r,a);
const mean=xs=>xs.reduce((a,b)=>a+b,0)/xs.length;
const best=(r,fn)=>keys.reduce((a,b)=>fn(r,b)>fn(r,a)?b:a);
const specimen={AsCast:'As cast',Q980_0h_WC:'980 °C, water-quenched',Q980_9h_AC:'980 °C for 9 h, air-cooled'};
let n=0, bets=[], compare='stop', overlay=null, pointer=null;
const img=(id,file)=>{const el=$(id);if(file)el.src='./assets/'+file;else el.removeAttribute('src');};
const selected=()=>rounds[n];
function row(label,value,highlight=false){
 const line=document.createElement('div'),a=document.createElement('span'),b=document.createElement('b');
 line.className='line'+(highlight?' chosen':'');a.textContent=label;b.textContent=value;line.append(a,b);return line;
}
function wipe(){
 const v=Number($('wipe').value);
 $('frame').style.setProperty('--split',v+'%');
 $('wipe').setAttribute('aria-valuetext',v+'% initial scan, '+(100-v)+'% second scan');
}
function slide(e){
 const rect=$('wipe').getBoundingClientRect();
 if(rect.width)$('wipe').value=Math.round(100*Math.max(0,Math.min(1,(e.clientX-rect.left)/rect.width)));
 wipe();
}
$('wipe').addEventListener('input',wipe);
$('wipe').addEventListener('pointerdown',e=>{if(e.button!==0||pointer!==null)return;e.preventDefault();$('wipe').focus({preventScroll:true});pointer=e.pointerId;$('wipe').setPointerCapture(pointer);slide(e);});
$('wipe').addEventListener('pointermove',e=>{if(pointer===e.pointerId)slide(e);});
$('wipe').addEventListener('pointerup',e=>{if(pointer===e.pointerId){slide(e);pointer=null;}});
for(const name of ['pointercancel','lostpointercapture'])$('wipe').addEventListener(name,e=>{if(pointer===e.pointerId)pointer=null;});
function picture(){
 const r=selected(), a=r.views.stop, b=r.views[compare], hasSecond=compare!=='stop';
 for(const id of ['nextImg','divider','wipe'])$(id).hidden=!hasSecond;
 $('frame').classList.toggle('split',hasSecond);
 if(hasSecond)img('nextImg',b.file);
 $('caption').textContent=hasSecond?'#'+a.id+' fast BSE (left) · #'+b.id+' '+(compare==='switch'?'fast SE':'slow BSE')+' (right)':'#'+a.id+' · Fast BSE · 10 kV';
 $('overlay').hidden=!overlay;
 if(overlay) img('overlay',overlay==='mask'?r.mask:r.disagreement);
 for(const id of ['mask','xor'])$(id).setAttribute('aria-pressed',String(overlay===id));
 $('overlayNote').textContent=overlay==='mask'?'Pink: annotated eutectic carbide.':overlay==='xor'?'Gold: fast BSE and fast SE threshold masks disagree on '+pct(r.disagreementPct)+' of the crop. Disagreement is not proof of error.':hasSecond?'Drag the divider to compare the two recorded scans.':'Select another scan below to compare it without changing your score.';
}
function openRound(){
 const r=selected(), width=r.width>45?20:5;
 compare='stop';overlay=null;$('wipe').value=50;wipe();img('baseImg',r.views.stop.file);
 $('game').hidden=false;$('finish').hidden=true;$('reveal').hidden=true;$('bet').hidden=false;
 $('round').textContent='FIELD '+(n+1)+' / '+rounds.length;
 $('total').textContent='TOTAL '+signed(bets.reduce((s,b,i)=>s+score(rounds[i],b),0));
 $('field').textContent=specimen[r.specimen]+' · '+r.kind+' · '+r.etch;
 $('scale').textContent=width+' µm';$('scale').style.setProperty('--bar',100*width/r.width+'cqw');
 $('estimate').textContent=pct(r.views.stop.pct);
 $('choices').replaceChildren(...keys.map(k=>{
  const b=document.createElement('button'),left=document.createElement('strong'),right=document.createElement('span');
  b.className='choice';b.type='button';left.textContent=choices[k];right.textContent='+'+cost(r,k).toFixed(k==='stop'?0:1)+' µs/px';b.append(left,right);
  b.onclick=()=>reveal(k);return b;
 }));
 picture();
}
function reveal(action){
 if(bets.length!==n)return;
 bets.push(action);compare=action;
 const r=selected(), s=score(r,action), winner=best(r,score);
 $('bet').hidden=true;$('reveal').hidden=false;
 $('resultTitle').textContent=choices[action]+' · '+signed(s)+' points';
 $('result').textContent='Annotation: '+pct(r.truth)+' carbide. Estimate: '+pct(r.views[action].pct)+' ('+f(err(r,action))+' pp off). Best after seeing the answer: '+choices[winner]+'.';
 $('total').textContent='TOTAL '+signed(bets.reduce((sum,b,i)=>sum+score(rounds[i],b),0));
 $('outcomes').replaceChildren(...keys.map(k=>{
  const l=row(choices[k]+' · '+pct(r.views[k].pct),signed(score(r,k))+' pts',k===action);
  const b=document.createElement('button');b.type='button';b.textContent=k==='stop'?'View initial':'Compare';b.setAttribute('aria-label','View '+choices[k]);
  b.style.fontSize='.76rem';b.style.padding='3px 6px';b.onclick=()=>{compare=k;picture();};
  l.append(b);return l;
 }));
 $('next').textContent=n===rounds.length-1?'See final scores':'Next field';
 picture();$('resultTitle').focus({preventScroll:true});
}
for(const id of ['mask','xor'])$(id).onclick=()=>{overlay=overlay===id?null:id;picture();};
function heldOut(r){
 const train=rounds.filter(x=>x.specimen!==r.specimen);
 return best(null,(_,k)=>mean(train.map(x=>score(x,k))));
}
function finish(){
 $('game').hidden=true;$('finish').hidden=false;
 $('finishText').textContent='You played all '+bets.length+' fields. Each score below is the mean per field. The hindsight option has seen the reference masks and is only an upper bound.';
 const policies=[['Your decisions',(_,i)=>bets[i]],['Always stop',()=> 'stop'],['Always fast SE',()=> 'switch'],['Always slow BSE',()=> 'slow'],['Held-out specimen policy',heldOut],['Best possible in hindsight',r=>best(r,score)]];
 $('leader').replaceChildren(...policies.map(([name,policy],idx)=>row(name,signed(mean(rounds.map((r,i)=>score(r,policy(r,i)))))+' pts/field',idx===0)));
 $('finishHeading').focus();
}
$('next').onclick=()=>{if(n+1===rounds.length)finish();else{n++;openRound();$('choices').firstElementChild.focus();}};
$('restart').onclick=()=>{n=0;bets=[];openRound();$('choices').firstElementChild.focus();};
openRound();
