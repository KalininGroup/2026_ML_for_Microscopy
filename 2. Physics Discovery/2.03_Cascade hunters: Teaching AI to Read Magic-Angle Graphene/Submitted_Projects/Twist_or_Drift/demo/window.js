(()=>{
'use strict';
const $=id=>document.getElementById(id);
const samples=JSON.parse($('windowSamples').textContent);
const pairLead=$('lead').textContent;
const cropLead='A crop of a tunnelling map can suggest a different twist angle. Move the window, try three controls and see which fits change even when the graphene stays still.';
const state={row:0,nominal:true,gate:-32,key:'',drag:0};
const labels={
 qmc:'The reference comes from a different solver. Fitting it with IPT can make the angle depend on the part of the spectrum we can see.',
 ipt104:'This 1.04° spectrum is in the candidate library. The fit recovers the angle in every one of the 196 crops.',
 ipt106:'This 1.06° spectrum is also in the library. It is the second control for the same crop test.',
 ipt105:'This direct 1.05° calculation sits halfway between two library angles. Neither of the two neighboring spectra is an exact match.'
};
function switchView(usePair){
  $('pairStudy').hidden=!usePair;
  $('windowStudy').hidden=usePair;
  $('showPairs').setAttribute('aria-pressed',String(usePair));
  $('showWindow').setAttribute('aria-pressed',String(!usePair));
  $('lead').textContent=usePair?pairLead:cropLead;
  if(!usePair)draw();
}
$('showPairs').addEventListener('click',()=>switchView(true));
$('showWindow').addEventListener('click',()=>switchView(false));
const theta=x=>x.toFixed(2)+'°';
const params=x=>'ε '+x[1]+'   ·   w₀/w₁ '+x[2].toFixed(1);
const volt=x=>x<0?'−'+(-x):String(x);
const pos=()=>state.row*49+state.gate+32;
const width=()=>40-10*state.row;
function cropImage(){
  const v=$('allPixels'),board=$('cutCanvas'),w=width(),start=80-w*2,n=4*w+1;
  if(!v.naturalWidth||!v.complete||v.getAttribute('src')!==samples[state.key].image)return;
  board.width=n;board.height=17;
  const c=board.getContext('2d');
  c.imageSmoothingEnabled=false;
  c.drawImage(v,start,16-state.gate,n,17,0,0,n,17);
}
function missed(angle,full){
  return state.nominal ? Math.abs(Math.round(100*angle)-state.angle)>2 : angle!==full;
}
function grid(outcomes){
  if($('windowStudy').hidden)return;
  const c=$('outcomes'),rect=c.getBoundingClientRect();
  const dpi=Math.min(3,window.devicePixelRatio||1);
  c.width=Math.floor(rect.width*dpi);c.height=Math.floor(rect.height*dpi);
  if(!c.width||!c.height)return;
  const pen=c.getContext('2d'),css=getComputedStyle(document.documentElement);
  const same=css.getPropertyValue('--teal').trim(),diff=css.getPropertyValue('--orange').trim();
  const h=c.height/4,w=c.width/49;
  outcomes.values.forEach((v,i)=>{
    const x=i%49,y=Math.floor(i/49);
    const left=Math.round(w*x),top=Math.round(h*y);
    const gap=Math.max(1,Math.floor(Math.min(3*dpi,w*.18)));
    const tw=Math.max(1,Math.round((x+1)*w)-left-gap),th=Math.round((y+1)*h)-top-4*dpi;
    pen.fillStyle=missed(v[0],outcomes.full[0])?diff:same;
    pen.fillRect(left,top+2*dpi,tw,th);
    if(i===pos()){
      pen.fillStyle=css.getPropertyValue('--paper').trim();
      pen.fillRect(left,top+th*.31,tw,th*.4);
      pen.fillStyle=css.getPropertyValue('--ink').trim();
      pen.fillRect(left,top+th*.43,tw,th*.18);
    }
  });
  c.setAttribute('aria-label',$('allHead').textContent+' '+$('moved').textContent+'. Choose a window via the bias buttons and the gate slider.');
}
function draw(){
  const source=$('sourceMap').value,arm=$('instrument').value;
  const key=$('support').value+'_'+source;
  const bundle=samples[key],a=bundle[arm],v=a.values[pos()];
  if(state.key!==key){
    state.key=key;
    $('allPixels').src=bundle.image;
  }
  const b=width(),n=4*b+1;
  const s=$('selectedPixels').style;
  s.left=((80-b*2)*100/161)+'%';s.width=n*100/161+'%';
  s.top=(16-state.gate)*100/65+'%';s.height=17*100/65+'%';
  const g=volt(state.gate)+' to '+volt(state.gate+16)+' V';
  $('gateLabel').textContent=g;
  $('leftEdge').value=state.gate;
  $('leftEdge').setAttribute('aria-valuetext',g);
  $('cropDims').textContent=n+' × 17 pixels';
  $('cutCanvas').setAttribute('aria-label','Magnified crop at gate '+g+' and bias ±'+b+' mV');
  for(const btn of $('limitGroup').querySelectorAll('button')){
    btn.setAttribute('aria-pressed',String(Number(btn.dataset.index)===state.row));
  }
  $('surveyTheta').textContent=theta(a.full[0]);$('cropTheta').textContent=theta(v[0]);
  $('fullParams').textContent=params(a.full);$('cropParams').textContent=params(v);
  const d=v[0]-a.full[0];
  $('windowStudy').dataset.shift=d===0?'no':'yes';
  $('delta').textContent=d===0?'Same fitted angle as the full map':(d>0?'+':'−')+theta(Math.abs(d))+' relative to the full map';
  $('sourceText').textContent=labels[source];
  state.angle=({qmc:105,ipt104:104,ipt105:105,ipt106:106})[source];
  const nBad=a.values.filter(w=>missed(w[0],a.full[0])).length;
  $('moved').textContent=nBad+' of 196 crops';
  $('moved').style.color=nBad?'var(--orange)':'var(--teal)';
  $('allHead').textContent=state.nominal?'Which crops miss the nominal angle?':'Which crops change the fitted angle?';
  $('vsNominal').setAttribute('aria-pressed',String(state.nominal));
  $('vsFull').setAttribute('aria-pressed',String(!state.nominal));
  $('nominalText').textContent=state.nominal?'Tolerance ±0.02° around '+theta(state.angle/100)+(source==='qmc'?' (assumed for CT-QMC)':''):'Count any change from '+theta(a.full[0]);
  $('okLabel').textContent=state.nominal?'Within tolerance':'Same fitted angle';
  $('badLabel').textContent=state.nominal?'Outside tolerance':'Different angle';
  const extra=$('harderTest');
  extra.hidden=state.key!=='native_'+source || arm!=='profiled' || !state.nominal;
  extra.textContent=source==='qmc'?'As a separate check, 15 of 16 non-overlapping tiles missed the nominal CT-QMC angle. None missed on the three IPT controls. Each tile uses 40 bias samples and 16 gate samples.':'A separate check on the three IPT controls recorded zero misses in 16 non-overlapping tiles per control.';
  cropImage();grid(a);
}
$('vsNominal').addEventListener('click',()=>{state.nominal=true;draw()});
$('vsFull').addEventListener('click',()=>{state.nominal=false;draw()});
$('allPixels').addEventListener('load',cropImage);
for(const control of ['sourceMap','instrument','support'])$(control).addEventListener('change',draw);
$('leftEdge').addEventListener('input',e=>{state.gate=Number(e.target.value);draw()});
$('limitGroup').addEventListener('click',e=>{
  const btn=e.target.closest('button');
  if(btn){state.row=Number(btn.dataset.index);draw()}
});
$('resetEdge').addEventListener('click',()=>{
  state.gate=-32;state.row=0;state.nominal=true;
  $('sourceMap').value='qmc';$('support').value='native';$('instrument').value='profiled';draw();
});
function bindDrag(el,choose){
  function apply(e,start){
    const b=el.getBoundingClientRect();
    choose(Math.min(1,Math.max(0,(e.clientX-b.left)/b.width)),Math.min(1,Math.max(0,(e.clientY-b.top)/b.height)),start);draw();
  }
  el.addEventListener('pointerdown',e=>{if(!e.isPrimary||e.button!==0)return;el.setPointerCapture(e.pointerId);apply(e,true)});
  el.addEventListener('pointermove',e=>{if(el.hasPointerCapture(e.pointerId))apply(e,false)});
  el.addEventListener('pointerup',e=>{if(el.hasPointerCapture(e.pointerId))el.releasePointerCapture(e.pointerId)});
}
bindDrag($('dragView'),(x,y,start)=>{
 const g=32.5-y*65;
 if(start)state.drag=g>=state.gate-.5&&g<=state.gate+16.5?g-state.gate:8;
 state.gate=Math.min(16,Math.max(-32,Math.round(g-state.drag)));
});
bindDrag($('outcomes'),(x,y)=>{
 state.row=Math.min(3,Math.floor(y*4));state.gate=-32+Math.min(48,Math.floor(x*49));
});
window.addEventListener('resize',()=>{if(!$('windowStudy').hidden)draw()});
window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change',draw);
switchView(location.hash==='#pairs');
})();
