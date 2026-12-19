(()=>{
'use strict';
const $=id=>document.getElementById(id);
const db=JSON.parse($('detectorData').textContent);
const names={frozen:'Original · LMF',mixed:'Both fields',only:'Specialist · HF2'};
const plot=$('decisionPlot'), slider=$('alertCut');
const ix=k=>51+k*3.6,iy=n=>217-196*(n/100000);
const pct=n=>(n/1000).toFixed(1)+'%';
function refresh(){
  const rows=db[$('testField').value][$('elseMoves').value];
  const active=$('showNetwork').value;
  const t=Number(slider.value),j=t+60;
  const cut=(t/10).toFixed(1).replace('-','−');
  $('cutReadout').textContent=cut;
  slider.setAttribute('aria-valuetext',cut);
  const s=[];
  for(const n of [0,25000,50000,75000,100000]){
    s.push('<line x1="51" x2="483" y1="'+iy(n)+'" y2="'+iy(n)+'" class="guide"/><text x="44" y="'+(iy(n)+5)+'" text-anchor="end">'+n/1000+'%</text>');
  }
  for(const k of [0,20,40,60,80,100,120])s.push('<text x="'+ix(k)+'" y="242" text-anchor="middle">'+(k/10-6).toFixed(0).replace('-','−')+'</text>');
  s.push('<line class="live" x1="'+ix(j)+'" x2="'+ix(j)+'" y1="13" y2="224"/>');
  const q=rows[active].rates;
  for(const k of [1,0]){
    const color=k?'var(--teal)':'var(--orange)';
    const coords=q[k].map((v,i)=>ix(i)+','+iy(v)).join(' ');
    s.push('<polyline fill="none" stroke="'+color+'" stroke-width="3.7" stroke-linejoin="round" '+(k?'':'stroke-dasharray="7 5"')+' points="'+coords+'"/>');
    s.push('<circle cx="'+ix(j)+'" cy="'+iy(q[k][j])+'" r="'+(k?7:5)+'" stroke="var(--paper)" stroke-width="2.1" fill="'+color+'"/>');
  }
  plot.innerHTML=s.join('');
  plot.setAttribute('aria-label',names[active]+', cutoff '+cut+', detection '+pct(q[1][j])+', false alarms '+pct(q[0][j]));
  $('detectorList').innerHTML=Object.keys(names).map(k=>{
    const row=rows[k];
    const d=row.rates[1][j],f=row.rates[0][j];
    const bar=(n,txt,cls)=>'<div class="detectorValue '+cls+'"><span>'+txt+'</span><b><i style="width:'+(n/1000)+'%"></i></b><strong>'+pct(n)+'</strong></div>';
    return '<div role="listitem" class="detector'+(k===active?' highlight':'')+'"><div class="detectorTitle"><span>'+names[k]+'</span><span>AUC '+row.auc.toFixed(3)+'</span></div>'+bar(d,'Detection','true')+bar(f,'False alarms','false')+'</div>';
  }).join('');
  $('alertReadout').textContent='At '+cut+', the selected detector misses '+pct(100000-q[1][j])+' of the simulated angle changes. It also signals a change on '+pct(q[0][j])+' of pairs with no angle change. These are averages over 12 material families.';
}
for(const k of ['testField','elseMoves','showNetwork'])$(k).addEventListener('change',refresh);
slider.addEventListener('input',refresh);
$('cutDefault').addEventListener('click',()=>{slider.value='0';refresh()});
function move(e){
  const bb=plot.getBoundingClientRect();
  const x=(e.clientX-bb.left)*504/bb.width;
  slider.value=String(Math.round((x-51)/3.6)-60);
  refresh();
}
plot.addEventListener('pointerdown',e=>{if(e.button!==0||!e.isPrimary)return;plot.setPointerCapture(e.pointerId);move(e)});
plot.addEventListener('pointermove',e=>{if(plot.hasPointerCapture(e.pointerId))move(e)});
plot.addEventListener('pointerup',e=>{if(plot.hasPointerCapture(e.pointerId))plot.releasePointerCapture(e.pointerId)});
function show(){
  for(const id of ['showWindow','showPairs','showAlerts']){
    $(id).setAttribute('aria-pressed',String(id==='showAlerts'));
    $($(id).getAttribute('aria-controls')).hidden=id!=='showAlerts';
  }
  $('lead').textContent='A model that detects small angle changes can also report them when only the other parameters move. Test three detectors on the same simulated measurements and see the trade-off at each cutoff.';
  refresh();
}
$('showAlerts').addEventListener('click',show);
for(const id of ['showWindow','showPairs'])$(id).addEventListener('click',()=>{$('alertStudy').hidden=true;$('showAlerts').setAttribute('aria-pressed','false')});
if(location.hash==='#alarms')show();else refresh();
})();
