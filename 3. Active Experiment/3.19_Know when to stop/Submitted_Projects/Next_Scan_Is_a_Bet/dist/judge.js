import {rounds} from './assets/review-data.js';
const el=id=>document.getElementById(id);
const selectors=[['AsCast_Detail_Nital','Start here: better area, worse mask'],['Q980_0h_WC_Detail_Vilella','The reverse: worse area, better mask'],['Q980_9h_AC_Overview_Nital','Longer scan backfires']];
const names={stop:'Keep fast BSE',switch:'Fast SE',slow:'Longer BSE'};
const fmt=x=>x.toFixed(1);
const sgn=x=>(x>0.049?'+':'')+fmt(Math.abs(x)<.05?0:x);
const ids=new Map(selectors);
const ordered=[...selectors.map(([id])=>rounds.find(r=>r.id===id)),...rounds.filter(r=>!ids.has(r.id))];
for(const r of ordered)el('case').add(new Option(ids.get(r.id)||r.specimen.replace(/_/g,' ')+' · '+r.kind+' / '+r.etch,r.id));
let alt='switch', metric='area', pressed=false, pointer=null;
const set=(id,state)=>el(id).setAttribute('aria-pressed',String(state));
function divider(){
 const v=Number(el('wipe').value);
 el('frame').style.setProperty('--split',v+'%');
 el('wipe').setAttribute('aria-valuetext',`${v}% fast BSE and ${100-v}% alternative`);
}
const drag=e=>{const bounds=el('wipe').getBoundingClientRect();el('wipe').value=100*(e.clientX-bounds.left)/bounds.width;divider();};
el('wipe').oninput=divider;
el('wipe').onpointerdown=e=>{if(e.button!==0)return;e.preventDefault();el('wipe').focus({preventScroll:true});pointer=e.pointerId;el('wipe').setPointerCapture(pointer);drag(e);};
el('wipe').onpointermove=e=>{if(e.pointerId===pointer)drag(e);};
el('wipe').onpointerup=e=>{if(e.pointerId===pointer){drag(e);pointer=null;}};
el('wipe').onlostpointercapture=()=>{pointer=null;};
const asset=(id,file)=>{const node=el(id),path='assets/'+file;if(node.getAttribute('src')!==path)node.setAttribute('src',path);};
function render(){
 const r=rounds.find(x=>x.id===el('case').value), init=r.views.stop, next=r.views[alt], price=Number(el('price').value);
 const err=v=>Math.abs(v.pct-r.truth);
 const value=v=>metric==='area'?err(init)-err(v):v.iou-init.iou;
 const score=k=>k==='stop'?0:value(r.views[k])-price*r.views[k].dwell;
 const keys=Object.keys(names);
 const best=keys.reduce((a,b)=>score(b)>score(a)?b:a);
 const areaBetter=err(next)<err(init), maskBetter=next.iou>init.iou;
 const verdict=areaBetter!==maskBetter?'The two metrics disagree.':'The two metrics agree on this comparison.';
 const b=document.createElement('strong');b.textContent=verdict;
 el('reading').replaceChildren(b,document.createTextNode(' Area error: '+fmt(err(init))+' → '+fmt(err(next))+' pp. Mask overlap: '+fmt(init.iou)+' → '+fmt(next.iou)+'%.'));
 el('price-label').textContent='Dwell penalty: '+fmt(price)+' score points per extra µs/pixel';
 el('scores').replaceChildren(...keys.map(k=>{const div=document.createElement('div'), a=document.createElement('span'), b=document.createElement('b');div.className='line'+(best===k?' chosen':'');a.textContent=names[k]+(best===k?' · best in hindsight':'');b.textContent=sgn(score(k))+' pts';div.append(a,b);return div;}));
 asset('baseImg',init.file);asset('nextImg',next.file);if(pressed)asset('overlay',r.mask);el('overlay').hidden=!pressed;
 el('caption').textContent=`#${init.id} BSE left · #${next.id} ${names[alt]} right`;
 el('field').textContent='Annotated carbide: '+fmt(r.truth)+'%';
 const width=r.width>45?20:5;el('scale').textContent=width+' µm';el('scale').style.setProperty('--bar',100*width/r.width+'cqw');
 for(const [id,yes] of [['se',alt==='switch'],['slow',alt==='slow'],['mask',pressed],['area',metric==='area'],['iou',metric==='iou']])set(id,yes);
}
el('case').onchange=()=>{el('wipe').value=50;divider();render();};
el('price').oninput=render;
el('se').onclick=()=>{alt='switch';render();};el('slow').onclick=()=>{alt='slow';render();};
el('mask').onclick=()=>{pressed=!pressed;render();};
el('area').onclick=()=>{metric='area';render();};el('iou').onclick=()=>{metric='iou';render();};
divider();render();
