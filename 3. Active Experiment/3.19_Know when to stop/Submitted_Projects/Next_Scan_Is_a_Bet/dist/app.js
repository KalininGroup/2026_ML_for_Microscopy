import {fields} from './assets/manifest.js';
const $=s=>document.getElementById(s);
const names={AsCast:'As cast',Q980_0h_WC:'Water quenched',Q980_9h_AC:'Air cooled after 9 h'};
const modeLabels={detector:'Detector',voltage:'Beam energy',dwell:'Dwell',current:'Beam current',lines:'Skipped lines'};
const defs={detector:['BSE','SE'],voltage:[5,10,20],dwell:['fast','slow'],current:[.5,1,1.375,2,3],lines:[1,2,4,8]};
const explanation={
 detector:'BSE and SE are two recorded electron signals from the same field. Watch the same carbide boundary change contrast.',
 voltage:'10 kV has both detectors and both dwell times. The added 5 and 20 kV records are fast BSE only, on 11 fields.',
 dwell:'Fast and slow switch between actual recorded scans, not simulated blur.',
 current:'Only 1.375 nA was recorded here. Other currents add or attenuate an illustrative noise residual; they do not reproduce beam physics.',
 lines:'This drops rows from a recorded scan and linearly interpolates the gaps. It shows what missing data can do, not measured scan speed.'
};
const nominal=1.375,defaultState=()=>({detector:'SE',voltage:10,dwell:'fast',current:nominal,lines:1});
const baseRef=()=>({...defaultState(),detector:'BSE'});
let live=defaultState(),ref=baseRef(),mode='detector',field=fields.find(x=>x.id==='AsCast_Detail_Nital')??fields[0],masked=false;
let meshAngle=()=>{};
const cache=new Map(), baseCache=new Map(), versions=new Map(), latest=new Map();
const display=(m,v)=>{
 if(m==='voltage')return v+' kV';
 if(m==='current')return v+' nA';
 if(m==='dwell')return v==='fast'?'Fast':'Slow';
 if(m==='lines')return v===1?'All rows':'1 in '+v;
 return v;
};
const key=s=>s.voltage+':'+s.detector.toLowerCase()+'_'+(s.dwell==='fast'?'low':'high');
const entry=s=>field.views[key(s)];
function splitmix(x){x=(x^61)^(x>>>16);x=Math.imul(x,9);x=x^(x>>>4);x=Math.imul(x,0x27d4eb2d);return ((x^(x>>>15))>>>0)/4294967296}
function load(name){if(!cache.has(name))cache.set(name,new Promise((ok,no)=>{const i=new Image();i.onload=()=>ok(i);i.onerror=no;i.src='./assets/'+name}));return cache.get(name)}
function pixels(i,k){if(!baseCache.has(k)){const c=document.createElement('canvas');c.width=i.width;c.height=i.height;const g=c.getContext('2d',{willReadFrequently:true});g.drawImage(i,0,0);baseCache.set(k,g.getImageData(0,0,c.width,c.height))}return baseCache.get(k)}
function model(i,s,e,ctx){
 if(s.lines===1&&s.current===nominal){ctx.drawImage(i,0,0);return;}
 const im=pixels(i,e.file),d=im.data,w=im.width,h=im.height,o=ctx.createImageData(w,h), t=o.data,n=s.lines;
 const gain=Math.sqrt(nominal/s.current), seed=e.id*8191;
 for(let y=0;y<h;y++){const a=Math.floor(y/n)*n,b=Math.min(h-1,a+n),f=(y-a)/n;
  for(let x=0;x<w;x++){const p=4*(y*w+x),k=4*(a*w+x),l=4*(b*w+x);
    const v=d[k]*(1-f)+d[l]*f;
    // Keep the scene geometry fixed. Analogue current response is an explicitly illustrative residual.
    let ambient=(d[4*(a*w+Math.max(0,x-1))]+d[4*(a*w+Math.min(w-1,x+1))])/2;
    let delta=(v-ambient)*Math.min(0,gain-1)*.65+Math.max(0,gain-1)*(splitmix(seed+y*w+x)-.5)*46;
    t[p]=t[p+1]=t[p+2]=v+delta;t[p+3]=255;
  }}
 ctx.putImageData(o,0,0)
}
let compareMode='wipe', wipePointer=null;
const failed=new Map();
const wipeSlider=$('wipeSlider'), wipeStage=$('wipeStage');
const drawKey=s=>JSON.stringify([field.id,s,masked]);
function wipePosition(){
 const x=Number(wipeSlider.value);
 wipeStage.style.setProperty('--split',x+'%');
 wipeSlider.setAttribute('aria-valuetext',x+'% reference, '+(100-x)+'% live');
}
function updateComparison(){
 const available=Boolean(entry(ref)&&entry(live));
 const failedPair=failed.get('ref')===drawKey(ref)||failed.get('live')===drawKey(live);
 const wantWipe=compareMode==='wipe'&&available&&!failedPair;
 $('wipePanel').hidden=!wantWipe;
 $('scanPair').classList.toggle('metadata-only',wantWipe);
 $('showWipe').setAttribute('aria-pressed',String(compareMode==='wipe'));
 $('showPair').setAttribute('aria-pressed',String(compareMode==='pair'));
 $('wipeHelp').textContent=compareMode==='pair'?'Two full scans shown separately.':!available?'Wipe needs two recorded source scans.':failedPair?'Wipe unavailable: a scan failed to load.':'Drag the divider. A is the reference; B is live.';
 const ready=wantWipe&&latest.get('ref')===drawKey(ref)&&latest.get('live')===drawKey(live);
 wipeStage.setAttribute('aria-busy',String(wantWipe&&!ready));
 const um=field.width>45?20:5, scale=$('wipeScale');
 scale.textContent=um+' µm';scale.style.setProperty('--bar',um/field.width*100+'cqw');
}
function setWipeFromPointer(e){
 const r=wipeSlider.getBoundingClientRect();
 if(r.width>0)wipeSlider.value=Math.round(Math.max(0,Math.min(1,(e.clientX-r.left)/r.width))*100);
 wipePosition();
}
wipeSlider.addEventListener('input',wipePosition);
wipeSlider.addEventListener('pointerdown',e=>{
 if(e.button!==0||wipePointer!==null)return;
 e.preventDefault();wipeSlider.focus({preventScroll:true});
 wipePointer=e.pointerId;wipeSlider.setPointerCapture(e.pointerId);setWipeFromPointer(e);
});
wipeSlider.addEventListener('pointermove',e=>{if(e.pointerId===wipePointer)setWipeFromPointer(e);});
wipeSlider.addEventListener('pointerup',e=>{if(e.pointerId===wipePointer){setWipeFromPointer(e);wipePointer=null;}});
for(const evt of ['pointercancel','lostpointercapture'])wipeSlider.addEventListener(evt,e=>{if(e.pointerId===wipePointer)wipePointer=null;});
$('showWipe').onclick=()=>{compareMode='wipe';updateComparison();};
$('showPair').onclick=()=>{compareMode='pair';updateComparison();updateScale('ref');updateScale('live');};
wipePosition();
function updateScale(id){
 const scale=$(id+'Scale'), el=$(id==='ref'?'reference':'live'), w=Math.min(el.clientWidth,el.clientHeight);
 const um=field.width>45?20:5;
 scale.textContent=um+' µm';scale.style.setProperty('--bar',um/field.width*w+'px')
 scale.style.setProperty('--inset',((el.clientWidth-w)/2)+'px');
}
async function draw(id,s){
 const e=entry(s), token=(versions.get(id)||0)+1;versions.set(id,token);
 const el=$(id==='ref'?'reference':'live'),info=$(id+'Info'),tag=$(id+'Tag'),scale=$(id+'Scale');
 const sim=s.current!==nominal||s.lines!==1;
 tag.textContent=e?(sim?'SIMULATED':'RECORDED'):'NOT RECORDED';
 tag.className='tag '+(e?(sim?'sim':''):'missing');
 scale.hidden=!e;
 if(id==='live'){
  $('unavailable').hidden=!!e;
  const fb=field.views[s.voltage+':bse_low'];
  $('missingHint').textContent=fb?'This voltage is available here as fast BSE.':'Try 10 kV or choose another field.';
  $('matched').textContent=fb?'Use fast BSE':'Return to 10 kV';
  $('pin').disabled=!e;
 }
 if(!e){info.textContent=s.voltage+' kV · '+s.detector+' · '+display('dwell',s.dwell)+' · no image';return;}
 info.textContent=s.voltage+' kV · '+s.detector+' · '+e.dwell+' µs/px · #'+e.id+(sim?' · transformed':'');
 const signature=drawKey(s);
 if(latest.get(id)===signature)return;
 try{
  const img=await load(e.file);
  const mask=masked?await load(field.mask):null;
  if(versions.get(id)!==token)return;
  el.width=img.width;el.height=img.height;
  const ctx=el.getContext('2d');
  model(img,s,e,ctx);
  if(mask)ctx.drawImage(mask,0,0,el.width,el.height);
  const target=$(id==='ref'?'wipeRef':'wipeLive');
  target.width=el.width;target.height=el.height;target.getContext('2d').drawImage(el,0,0);
  failed.delete(id);latest.set(id,signature);updateScale(id);updateComparison();
 }catch(_){if(versions.get(id)===token){info.textContent='Image could not be loaded.';tag.textContent='LOAD ERROR';failed.set(id,signature);updateComparison();}}
}
function controls(){
 const values=defs[mode],i=values.indexOf(live[mode]);
 $('banks').replaceChildren(...Object.keys(defs).map(k=>{
   const b=document.createElement('button'); b.type='button';b.setAttribute('aria-pressed',String(k===mode));
   const a=document.createElement('span');a.textContent=modeLabels[k];const v=document.createElement('b');v.textContent=display(k,live[k]);
   b.append(a,v);b.onclick=()=>{mode=k;controls();};return b;
 }));
 $('notches').replaceChildren(...values.map((v,j)=>{
   const b=document.createElement('button');b.type='button';b.textContent=display(mode,v);b.setAttribute('aria-pressed',String(j===i));
   b.onclick=()=>setIndex(j);return b;
 }));
 const dial=$('dial'), angle=-125+250*i/(values.length-1);
 dial.setAttribute('aria-label',modeLabels[mode]);dial.setAttribute('aria-valuemax',values.length-1);
 dial.setAttribute('aria-valuenow',i);dial.setAttribute('aria-valuetext',display(mode,live[mode]));
 dial.style.setProperty('--theta',angle+'deg'); meshAngle(angle);
 $('dialread').textContent=display(mode,live[mode]);$('explain').textContent=explanation[mode];
 const e=entry(live);
 $('dose').textContent=e?Math.round(live.current*1e-9*e.dwell*1e-6/1.602176634e-19).toLocaleString()+' incident e⁻ / visited pixel (nominal)'+(live.lines>1?' · '+Math.round(100/live.lines)+'% rows kept':''):'No recorded scan at these settings.';
}
function update(){controls();draw('ref',ref);draw('live',live);updateComparison();updateScale('ref');updateScale('live');}
function setIndex(i){i=Math.max(0,Math.min(defs[mode].length-1,i));if(live[mode]===defs[mode][i])return;live={...live,[mode]:defs[mode][i]};update();}
for(const r of fields){const o=document.createElement('option');o.value=r.id;o.textContent=names[r.specimen]+' · '+r.kind.toLowerCase()+' · '+r.etch;$('field').append(o)}
$('field').value=field.id;$('field').onchange=e=>{field=fields.find(x=>x.id===e.target.value);ref=baseRef();update();};
$('mask').onclick=()=>{masked=!masked;$('mask').setAttribute('aria-pressed',String(masked));update()};
$('pin').onclick=()=>{if(entry(live)){ref={...live};update();}};
$('reset').onclick=()=>{live=defaultState();ref=baseRef();mode='detector';masked=false;wipeSlider.value=50;wipePosition();$('mask').setAttribute('aria-pressed','false');update();};
$('matched').onclick=()=>{live=field.views[live.voltage+':bse_low']?{...live,detector:'BSE',dwell:'fast'}:{...live,voltage:10};update();};
const dial=$('dial');let drag=null;
dial.addEventListener('keydown',e=>{
 const i=defs[mode].indexOf(live[mode]);const k=e.key;
 if(['ArrowUp','ArrowRight','ArrowDown','ArrowLeft','Home','End'].includes(k)){
  e.preventDefault();setIndex(k==='Home'?0:k==='End'?defs[mode].length-1:i+(['ArrowUp','ArrowRight'].includes(k)?1:-1));
 }
});
const angleOf=(x,y)=>{const r=dial.getBoundingClientRect();return Math.atan2(x-r.x-r.width/2,r.y+r.height/2-y)*180/Math.PI};
dial.addEventListener('pointerdown',e=>{
 if(e.button!==0)return;
 e.preventDefault();dial.focus();dial.setPointerCapture(e.pointerId);
 drag={id:e.pointerId,x:e.clientX,y:e.clientY,at:angleOf(e.clientX,e.clientY),total:0,i:defs[mode].indexOf(live[mode]),moving:false};
});
dial.addEventListener('pointermove',e=>{
 if(!drag||e.pointerId!==drag.id)return;
 if(!drag.moving&&Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<4)return;
 drag.moving=true;const a=angleOf(e.clientX,e.clientY);
 drag.total+=((a-drag.at+540)%360)-180;drag.at=a;
 const slide=(e.clientX-drag.x)*1.6-(e.clientY-drag.y)*1.6;
 const delta=Math.abs(drag.total)>12?drag.total:slide;
 setIndex(Math.round(drag.i+delta/(145/(defs[mode].length-1))));
});
dial.addEventListener('pointerup',e=>{
 if(drag&&!drag.moving){
  const a=angleOf(e.clientX,e.clientY);
  setIndex(Math.round((Math.max(-125,Math.min(125,a))+125)/250*(defs[mode].length-1)));
 }
 drag=null;
});
dial.addEventListener('pointercancel',()=>{drag=null});
window.addEventListener('resize',()=>{updateScale('ref');updateScale('live')});
update();
import('./dial.js').then(async ({mountDial})=>{meshAngle=await mountDial($('dial-gl'));controls();}).catch(err=>{console.warn("Dial renderer failed",err);});
