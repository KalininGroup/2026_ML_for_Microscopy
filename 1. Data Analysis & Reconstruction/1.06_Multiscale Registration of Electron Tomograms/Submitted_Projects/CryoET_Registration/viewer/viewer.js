'use strict';
const $=id=>document.getElementById(id), all=s=>Array.from(document.querySelectorAll(s)),
  M=1122, H=552, K=1.1/4, C=275.5, ZC=33.5, ids=Object.keys(window.thumbs).sort(),
  modes={pair:translate("Medium crop"),color:translate("Cyan mid · Red high"),blend:translate("Blended view"),blink:translate("Alternating views")},
  clamp=(v,a,b)=>Math.min(b,Math.max(a,v)), f=(x,d=2)=>Number(x.toFixed(d)),
  planes=['map','roi','high'], slabs=[[1,1],[3,11],[7,25],[19,68]],
  schema='G04_L15.iter30.manual.v1', canvas=(p,kind='im')=>$(p).querySelector('.'+kind),
  ctx=(p,kind='im')=>canvas(p,kind).getContext('2d'), hints=window.hints||{},
  canv=n=>{const a=document.createElement('canvas');a.width=a.height=n;return a};
const storageKey=schema+'.local';
let state={ts:'002',drafts:{},rows:[],slab:2,enhance:false,link:true,contrast:100};
let localOK=true,toastTimer,storeTimer;
function storageFail(){localOK=false;$('storage').textContent=translate("Storage unavailable. Export JSON before closing.");$('storage').classList.add('warm')}
try{let t=JSON.parse(localStorage.getItem(storageKey));if(t&&ids.includes(t.ts)&&Array.isArray(t.rows)&&t.drafts)Object.assign(state,t)}catch{storageFail()}
function persist(){clearTimeout(storeTimer);if(localOK)try{localStorage.setItem(storageKey,JSON.stringify(state))}catch{storageFail()}}
function storeSoon(){clearTimeout(storeTimer);storeTimer=setTimeout(persist,250)}
window.addEventListener('pagehide',persist);
function toast(msg){
 clearTimeout(toastTimer);const node=$('toast');node.textContent=msg;node.hidden=false;
 if($('log').open)$('log').append(node);else document.body.append(node);
 toastTimer=setTimeout(()=>node.hidden=true,2700)
}
function posFromHint(a){
 return {x:a?.x??560.5,y:a?.y??560.5,h:34,m:a?clamp(a.z+K*(34-ZC),0,149):75,deg:a?.angle??0}
}
let ts,s,historyByTS={},mode='pair',blink=false,space=false,anchor=null,hover=null,drag=null,loaded=false;
let cam={x:C,y:C,z:1},indexes=[1,1.5,2,3,4,6,8];
function pose(){return {x:s.x,y:s.y,h:s.h,m:s.m,deg:s.deg}}
function rotation(){const a=s.deg*Math.PI/180;return [Math.cos(a),Math.sin(a)]}
function atMid(x,y){
 const [c,q]=rotation();return {x:s.x+K*((x-C)*c-(y-C)*q),y:s.y+K*((x-C)*q+(y-C)*c)}
}
function atHigh(x,y){
 const [c,q]=rotation();return {x:C+((x-s.x)*c+(y-s.y)*q)/K,y:C+((y-s.y)*c-(x-s.x)*q)/K}
}
function matrix(r){
 const a=r.deg*Math.PI/180,b=K*Math.cos(a),c=K*Math.sin(a);
 return [[K,0,0,r.m-K*r.h],[0,b,c,r.y-(b+c)*C],[0,-c,b,r.x-(b-c)*C],[0,0,0,1]];
}
function bounds(q,n,max){
 const z=clamp(Math.round(q),0,max-1);
 const start=z-(n>>1);
 return [Math.max(0,start),Math.min(max-1,start+n-1)]
}
function ranges(){const [m,h]=slabs[state.slab];return [bounds(s.m,m,150),bounds(s.h,h,68)]}
function remember(){
 let q=historyByTS[ts] ??= [];const p=pose();
 if(JSON.stringify(p)!==JSON.stringify(q.at(-1)))q.push(p);
 if(q.length>100)q.shift();
}
function undo(){const old=historyByTS[ts]?.pop();if(old){Object.assign(s,old);anchor=null;refresh()}}
function update(t){Object.assign(s,t);s.deg=clamp(s.deg,-180,180);s.x=clamp(s.x,0,1121);s.y=clamp(s.y,0,1121);s.m=clamp(s.m,0,149);s.h=clamp(Math.round(s.h),0,67);refresh()}
function goHigh(v){const h=clamp(Math.round(v),0,67),m=state.link?s.m+(h-s.h)*K:s.m;
 if(m<0||m>149){toast(translate("Medium depth limit reached. Unlink depths to browse the high field independently."));$('hiZ').value=s.h;return}update({h,m})}
function setView(id,custom=null){
 if(!ids.includes(id))return;
 ts=state.ts=id;anchor=null;drag=null;hover=null;cam={x:C,y:C,z:1};
 s=state.drafts[id]??=posFromHint(hints[id]?.[0]);
 if(custom){remember();Object.assign(s,custom)}
 $('ts').textContent=id;$('notes').value=s.note||'';$('hints').replaceChildren();
 (hints[id]||[]).forEach((a,i)=>{
  const b=document.createElement('button');b.textContent=translate("Hint ")+(i+1)+(a.weak?' *':'');
  b.title=translate("Unverified centre · ")+[a.x,a.y,a.z].join(', ')+' · '+a.angle+'°'+(a.weak?translate(" · weak hint"):'');
  b.onclick=()=>{remember();anchor=null;cam={x:C,y:C,z:1};update(posFromHint(a))};$('hints').append(b)
 });
 if(!$('hints').children.length)$('hints').textContent=translate("Free placement");
 $('draft').textContent=hints[id]?.[0]?.weak?translate("* Weak hint · check manually"):translate("Unverified hint");
 refreshMarks();refresh()
}
function refreshMarks(){
 const marked=new Set(state.rows.map(r=>r.ts));$('count').textContent=marked.size+' / 14';
 for(const el of all('.shot')){el.classList.toggle('mark',marked.has(el.dataset.id));el.classList.toggle('active',el.dataset.id===ts);el.setAttribute('aria-pressed',String(el.dataset.id===ts))}
 $('restore').disabled=!marked.has(ts)
}
function matchHint(){return (hints[ts]||[]).findIndex(a=>Math.abs(a.x-s.x)<.001&&Math.abs(a.y-s.y)<.001&&Math.abs((a.angle||0)-s.deg)<.001&&Math.abs(a.z-(s.m-K*(s.h-ZC)))<.002)}
function message(){
 let m='';
 if(!loaded)m=translate("Loading tomogram slices…");
 else if(anchor)m=translate("Click the same landmark in the crop or on the map. Press Esc to cancel.");
 else if($('showAll').checked)m=translate("Click a box to select a field. Dashed boxes show other drafts across depths. Asterisks mark weak hints.");
 else if(mode==='color')m=translate("Compare cyan medium contours against red high contours, then check neighbouring slices.");
 else if(mode==='blink')m=translate("Watch for movement as the centre panel alternates between the two views.");
 else if(ts==='002'&&matchHint()>=0)m=translate("Start at the dark patch below. Compare the small circle and diagonal line at upper left. Click a landmark on the right, then in the crop.");
 else if(ts==='001'&&matchHint()>=0)m=translate("Compare the arc on the right, the small circle above left and the bundle below left at several depths.");
 else if(hints[ts]?.[matchHint()]?.weak)m=translate("This hint is weak. Check the position and depth or choose a different location on the map.");
 else m=translate("Select a map position, then click the same landmark in the high view and crop. Both span ")+f(607.2/cam.z,1)+translate(" nm.");
 const edge=[[-.5,-.5],[H-.5,-.5],[-.5,H-.5],[H-.5,H-.5]].map(a=>atMid(...a)).some(p=>p.x<-.5||p.x>M-.5||p.y<-.5||p.y>M-.5);
 $('message').textContent=(edge?translate("The box extends beyond the map. "):'')+m;$('message').classList.toggle('warn',!!anchor||edge)
}
function controls(){
 for(const [id,v] of Object.entries({midZ:Math.round(s.m),midNum:f(s.m,3),hiZ:s.h,hiNum:s.h,x:f(s.x,3),y:f(s.y,3),angle:clamp(s.deg,-15,15),deg:f(s.deg,3),slab:state.slab,contrast:state.contrast})){
  if(document.activeElement!==$(id)||$(id).type!=='number')$(id).value=v
 }
 $('angle').title=translate("Slider range ±15°. Enter up to ±180° in the number box.");
 $('enhance').checked=state.enhance;$('link').checked=state.link;
 $('cancelPoint').hidden=!anchor;$('undo').disabled=!historyByTS[ts]?.length;
 $('zoom').textContent=cam.z+'×';$('minus').disabled=cam.z<=1;$('plus').disabled=cam.z>=8;
 $('alpha').hidden=mode!=='blend';
 $('roiTitle').textContent=space?translate("High preview"):modes[mode];$('roiInfo').textContent=mode==='blink'?(blink?translate("High ")+ts:translate("Medium 014")):mode==='blend'?translate("High ")+$('alpha').value+'%':translate("Drag to adjust");
 for(const b of all('[data-mode]'))b.classList.toggle('sel',b.dataset.mode===mode);
 [...$('hints').children].forEach((b,i)=>b.classList.toggle('current',i===matchHint()));
 $('save').disabled=!loaded;
 message()
}
// Display-only arrays are loaded from adjacent classic scripts so this also works via file://.
const cache=new Map(),pending=new Map();
async function unpack(key,str) {
 const mid=key.includes('_'), side=mid?M:H, pixels=side*side, n=pixels*(mid?10:68);
 if(!window.DecompressionStream)throw Error(translate("This browser needs DecompressionStream support."));
 let packed;
 if(Uint8Array.fromBase64) packed=Uint8Array.fromBase64(str);
 else {
  const raw=atob(str);
  packed=new Uint8Array(raw.length);
  for(let i=0;i<raw.length;i++)packed[i]=raw.charCodeAt(i);
 }
 const stream=new Blob([packed]).stream().pipeThrough(new DecompressionStream('deflate'));
 const bytes=new Uint8Array(await new Response(stream).arrayBuffer());
 if(bytes.length!==n)throw Error(translate("Unexpected voxel count for ")+key);
 // Undo the Y and Z differences modulo 256, resetting both at each chunk boundary.
 for(let start=0;start<n;start+=pixels) {
  for(let i=start+side;i<start+pixels;i++)bytes[i]+=bytes[i-side];
 }
 for(let i=pixels;i<n;i++)bytes[i]+=bytes[i-pixels];
 return bytes;
}
window.viewerData=(key,str)=>{
 const script=document.currentScript;
 if(script?.dataset.key===key)script.decoded=unpack(key,str);
};
function getData(key){
 if(cache.has(key)){const v=cache.get(key);cache.delete(key);cache.set(key,v);return Promise.resolve(v)}
 if(pending.has(key))return pending.get(key);
 const el=document.createElement('script');
 el.dataset.key=key;
 el.src='data/TS'+key+'.js';
 const p=new Promise((ok,fail)=>{
  el.onload=()=>el.decoded?ok(el.decoded):fail(Error(translate("Invalid preview data for ")+key));
  el.onerror=()=>fail(Error(translate("Cannot open ")+el.src));
 }).then(bytes=>{
  cache.set(key,bytes);
  while(cache.size>10)cache.delete(cache.keys().next().value);
  return bytes;
 }).finally(()=>{pending.delete(key);el.remove()});
 pending.set(key,p);document.body.append(el);return p
}
async function projection(id,range,enhance){
 const [lo,hi]=range, mid=id==='014',N=mid?M:H,n=N*N,first=mid?Math.floor(lo/10):0,last=mid?Math.floor(hi/10):0;
 const arr=await Promise.all(Array.from({length:last-first+1},(_,i)=>getData(mid?'014_'+String(i+first).padStart(2,'0'):id)));
 let a=new Float32Array(n);
 for(let z=lo;z<=hi;z++){
  let buf=arr[mid?Math.floor(z/10)-first:0],off=(mid?z%10:z)*n;
  for(let i=0;i<n;i++)a[i]+=buf[off+i]
 }
 const inv=1/(hi-lo+1);for(let i=0;i<n;i++)a[i]*=inv;
 if(enhance){
  if(!mid)a=blur(a,N,2);
  const low=blur(a,N,mid?7:26);for(let i=0;i<n;i++)a[i]-=low[i]
 }
 return a
}
function blur(src,N,r){
 const tmp=new Float32Array(N*N),out=new Float32Array(N*N);
 for(let d=0;d<2;d++){
  const s=d?tmp:src,t=d?out:tmp;
  for(let y=0;y<N;y++){
   const off=y*N;let sum=0;
   for(let x=0;x<r;x++)sum+=s[off+x];
   for(let x=0;x<N;x++){
    if(x+r<N)sum+=s[off+x+r];if(x>r)sum-=s[off+x-r-1];
    t[x*N+y]=sum/(Math.min(N-1,x+r)-Math.max(0,x-r)+1)
   }
  }
 }
 return out
}
function gray(src,N,contrast,target){
 const c=target.getContext('2d'),im=c.createImageData(N,N),buf=im.data,
  hist=new Uint32Array(4096);
 let n=0;
 for(let i=0;i<src.length;i++){const x=src[i];if(!Number.isFinite(x))continue;hist[clamp(Math.round(x*8)+2048,0,4095)]++;n++}
 function pct(p){let j=0,sum=0;while(j<4095&&(sum+=hist[j])<n*p)j++;return (j-2048)/8}
 const a=pct(.008),b=pct(.992),mid=(a+b)/2,k=2.55*contrast/Math.max(1,b-a);
 for(let i=0,j=0;i<src.length;i++,j+=4){
  let v=127.5+(src[i]-mid)*k;
  if(Number.isFinite(v)){buf[j]=buf[j+1]=buf[j+2]=v;buf[j+3]=255}
  else {buf[j]=19;buf[j+1]=25;buf[j+2]=30;buf[j+3]=255}
 }
 c.putImageData(im,0,0)
}
let mp=null,hp=null,mkey='',hkey='',version=0,frame=0,dirty=true;
const highRaw=canv(H),roiRaw=canv(H),roiScreen=canv(H),cropBuf=new Float32Array(H*H);
function refresh(){
 version++;
 if(ranges()[0].join()+'/'+state.enhance!==mkey||ts+'/'+ranges()[1].join()+'/'+state.enhance!==hkey)loaded=false;
 controls();storeSoon();
 if(!frame)frame=requestAnimationFrame(()=>{frame=0;render()})
}
async function render(){
 const ticket=++version, [mr,hr]=ranges(), mk=mr.join()+'/'+state.enhance,hk=ts+'/'+hr.join()+'/'+state.enhance;
 try{
  if(mk!==mkey||hk!==hkey){
   loaded=false;controls();
   const [a,b]=await Promise.all([mk===mkey?mp:projection('014',mr,state.enhance),hk===hkey?hp:projection(ts,hr,state.enhance)]);
   if(ticket!==version)return;
   dirty=true;mp=a;hp=b;mkey=mk;hkey=hk;
  }
  loaded=true;controls();
  if(dirty){gray(mp,M,state.contrast,canvas('map'));gray(hp,H,state.contrast,highRaw);dirty=false}
  const fmt=([a,b])=>'Z '+a+(a!==b?'–'+b:'');
  for(const p of planes)$(p).querySelector('.tag').textContent=fmt(p==='high'?hr:mr);
  drawCrop();renderHud()
 }catch(e){
  if(ticket!==version)return;
  loaded=false;controls();$('message').textContent=translate("Check the data folder beside index.html. ")+e.message;$('message').classList.add('warn');
  for(const p of planes)for(const a of ['im','hud'])ctx(p,a).clearRect(0,0,M,M)
 }
}
// The middle panel samples a rotated 607.2 nm square, using pixel-centre coordinates.
function drawCrop(){
 const [c,q]=rotation(),u=K*c,v=K*q;
 for(let y=0,j=0;y<H;y++){
  let x0=s.x-u*C-v*(y-C),y0=s.y-v*C+u*(y-C);
  for(let x=0;x<H;x++,j++,x0+=u,y0+=v){
   if(x0<0||y0<0||x0>M-1||y0>M-1){cropBuf[j]=NaN;continue}
   const i=Math.min(M-2,x0|0),k=Math.min(M-2,y0|0),a=x0-i,b=y0-k,o=k*M+i;
   cropBuf[j]=(mp[o]*(1-a)+mp[o+1]*a)*(1-b)+(mp[o+M]*(1-a)+mp[o+M+1]*a)*b
  }
 }
 gray(cropBuf,H,state.contrast,roiRaw);drawZoom()
}
function drawZoom(){
 let len=H/cam.z;
 for(const [src,target] of [[roiRaw,roiScreen],[highRaw,canvas('high')]]){
  const g=target.getContext('2d');g.imageSmoothingEnabled=true;g.drawImage(src,cam.x+.5-len/2,cam.y+.5-len/2,len,len,0,0,H,H)
 }
 const sc=cam.z>=4?25:cam.z>=2?50:100;
 for(const p of planes){
  let el=$(p).querySelector('.scale');el.style.width=(p==='map'?1000/4488:sc*cam.z/607.2)*100+'%';
  if(p!=='map')el.firstChild.textContent=sc+' nm'
 }
 composite()
}
function composite(){
 if(!loaded)return;
 const g=ctx('roi'),a=canvas('high');
 g.drawImage(roiScreen,0,0);
 if(space||mode==='blink'&&blink){g.drawImage(a,0,0)}
 else if(mode==='blend'){g.globalAlpha=Number($('alpha').value)/100;g.drawImage(a,0,0);g.globalAlpha=1}
 else if(mode==='color'){
  const im=g.getImageData(0,0,H,H),b=ctx('high').getImageData(0,0,H,H).data;
  for(let i=0;i<b.length;i+=4)im.data[i]=b[i];
  g.putImageData(im,0,0)
 }
 const tags=planes.map(p=>$(p).querySelector('.tag'));
 tags[1].textContent=(space||mode==='blink'&&blink?tags[2]:tags[0]).textContent
}
function overviewPositions(){
 return ids.map(id=>({id,weak:!!hints[id]?.[0]?.weak,...(state.drafts[id]||posFromHint(hints[id]?.[0]))}));
}
function overviewHit(a){
 const positions=overviewPositions().map(p=>{
  const x=a.x-p.x,y=a.y-p.y,b=p.deg*Math.PI/180,c=Math.cos(b),t=Math.sin(b);
  return {id:p.id,d:Math.hypot(x,y),inside:Math.max(Math.abs(x*c+y*t),Math.abs(y*c-x*t))<=H*K/2}
 });
 return positions.filter(p=>p.inside).sort((a,b)=>a.d-b.d)[0]?.id;
}
function renderHud(){
 const pt=hover?hover.p==='map'?atHigh(hover.x,hover.y):{x:hover.x,y:hover.y}:null;
 const toScreen=(a,p)=>{
  if(p==='map'){let b=atMid(a.x,a.y);return {x:b.x+.5,y:b.y+.5}}
  return {x:(a.x-cam.x)*cam.z+H/2,y:(a.y-cam.y)*cam.z+H/2}
 };
 for(const p of planes){
  const g=ctx(p,'hud'),r=p==='map'?M:H,sw=r/$(p).clientWidth;
  g.clearRect(0,0,r,r);
  g.save();g.shadowColor='#050b0f';g.shadowBlur=sw*2;
  if(p==='map'){
   if($('showAll').checked){
    for(const v of overviewPositions()){
     g.save();g.translate(v.x+.5,v.y+.5);const size=H*K;
     g.strokeStyle=v.weak?'#ffbe7e':'white';g.lineWidth=1.3*sw;
     if(v.id!==ts){
      g.save();g.rotate(v.deg*Math.PI/180);g.setLineDash([5*sw,3*sw]);
      g.strokeRect(-size/2,-size/2,size,size);g.restore()
     }
     g.shadowBlur=0;g.fillStyle=v.id===ts?'#76f7e2':'#101820e0';
     g.fillRect(-15*sw,-8*sw,30*sw,16*sw);g.fillStyle=v.id===ts?'#132220':g.strokeStyle;
     g.textAlign='center';g.textBaseline='middle';g.font='bold '+(11*sw)+'px Consolas, monospace';
     g.fillText(v.id+(v.weak?'*':''),0,0);g.restore()
    }
   }
   g.save();g.translate(s.x+.5,s.y+.5);g.rotate(s.deg*Math.PI/180);
   const t=H*K/2;
   g.beginPath();g.rect(-t,-t,t*2,t*2);g.strokeStyle='#43ffe0';g.lineWidth=2*sw;g.stroke();
   g.beginPath();g.moveTo(-t*.27,-t);g.lineTo(t*.27,-t);g.strokeStyle='#ffb762';g.lineWidth=3.5*sw;g.stroke();
   if(cam.z>1){
    g.strokeStyle='#fff';g.setLineDash([3*sw,2*sw]);g.lineWidth=sw;
    g.strokeRect((cam.x-C)*K-t/cam.z,(cam.y-C)*K-t/cam.z,2*t/cam.z,2*t/cam.z)
   }
   g.restore()
  }
  for(const [point,ink,n] of [[pt,'#88ffe8',7],[anchor,'#ffb256',11]]){
   if(!point)continue;
   const {x,y}=toScreen(point,p),t=n*sw;
   g.beginPath();g.moveTo(x-t,y);g.lineTo(x-2*sw,y);g.moveTo(x+2*sw,y);g.lineTo(x+t,y);
   g.moveTo(x,y-t);g.lineTo(x,y-2*sw);g.moveTo(x,y+2*sw);g.lineTo(x,y+t);
   if(point===anchor){g.moveTo(x+t*.73,y);g.arc(x,y,t*.73,0,2*Math.PI)}
   g.strokeStyle=ink;g.lineWidth=1.5*sw;g.stroke()
  }
  g.restore()
 }
 if(pt){
  const m=atMid(pt.x,pt.y),fmt=p=>f(p.x,1)+', '+f(p.y,1);
  $('hover').textContent='M ('+fmt(m)+')'+(pt.x>=0&&pt.y>=0&&pt.x<H&&pt.y<H?'  ↔  H ('+fmt(pt)+')':'')
 }else $('hover').textContent=''
}
function localPoint(p,e){
 let r=$(p).getBoundingClientRect(),u=(e.clientX-r.left)/r.width-.5,v=(e.clientY-r.top)/r.height-.5;
 return {p,u,v,x:p==='map'?u*M+560.5:cam.x+u*H/cam.z,y:p==='map'?v*M+560.5:cam.y+v*H/cam.z}
}
function setCam(x,y,z){
 const t=H*.5/z;cam={x:clamp(x,t-.5,H-t-.5),y:clamp(y,t-.5,H-t-.5),z};
 controls();if(loaded){drawZoom();renderHud()}
}
function zoom(delta,pt=null){
 const z=indexes[clamp(indexes.indexOf(cam.z)+delta,0,indexes.length-1)];
 setCam(pt?pt.x-pt.u*H/z:cam.x,pt?pt.y-pt.v*H/z:cam.y,z)
}
function onUp(p,e){
 if(!drag||drag.p!==p)return;
 const d=drag,a=localPoint(p,e);drag=null;
 if(d.moved||e.type==='pointercancel')return;
 if(p==='high'){
  anchor={x:a.x,y:a.y};mode='pair';space=false;composite()
 }else if(anchor){
  const dest=p==='map'?a:atMid(a.x,a.y),src=atMid(anchor.x,anchor.y);
  remember();anchor=null;update({x:s.x+dest.x-src.x,y:s.y+dest.y-src.y});toast(translate("Landmarks aligned. Adjust the position if needed."))
 }else if(p==='map'){
  const target=$('showAll').checked&&overviewHit(a);
  if(target){$('showAll').checked=false;setView(target)}
  else if(!$('showAll').checked){remember();update({x:a.x,y:a.y})}
 }
 controls();renderHud()
}
for(const p of planes){
 const el=$(p);
 el.onpointerdown=e=>{
  if(!loaded||e.button!==0||!e.isPrimary)return;
  document.activeElement?.blur();el.setPointerCapture(e.pointerId);
  drag={...localPoint(p,e),sx:s.x,sy:s.y,cx:cam.x,cy:cam.y,pan:e.shiftKey||p==='high',moved:false}
 };
 el.onpointermove=e=>{
  const a=hover=localPoint(p,e);
  if(drag?.p===p){
   const d=drag,dx=a.u-d.u,dy=a.v-d.v;
   if(!d.moved&&Math.hypot(dx,dy)*el.clientWidth>3){d.moved=true;if(p==='map'||!d.pan)remember()}
   if(d.moved&&!(p==='map'&&$('showAll').checked)){
    if(p==='map'){
     const t=atHigh(d.x-d.sx+s.x,d.y-d.sy+s.y),inside=t.x>=-.5&&t.x<=H-.5&&t.y>=-.5&&t.y<=H-.5;
     update({x:inside?d.sx+dx*M:a.x,y:inside?d.sy+dy*M:a.y})
    }else if(d.pan)setCam(d.cx-dx*H/cam.z,d.cy-dy*H/cam.z,cam.z);
    else{
     const [c,q]=rotation(),k=K*H/cam.z;
     update({x:d.sx-k*(c*dx-q*dy),y:d.sy-k*(q*dx+c*dy)})
    }
   }
  }
  renderHud()
 };
 el.onpointerup=e=>onUp(p,e);el.onpointercancel=e=>onUp(p,e);
 el.onpointerleave=()=>{hover=null;renderHud()};
 if(p!=='map')el.addEventListener('wheel',e=>{e.preventDefault();zoom(e.deltaY>0?-1:1,localPoint(p,e))},{passive:false})
}
function setMode(name){mode=name;space=false;blink=false;controls();composite()}
for(const el of all('[data-mode]'))el.onclick=()=>setMode(el.dataset.mode);
setInterval(()=>{if(mode==='blink'&&!space&&!document.hidden&&!document.querySelector('dialog[open]')){blink=!blink;controls();composite()}},680);
$('alpha').oninput=()=>{controls();composite()};
$('minus').onclick=()=>zoom(-1);$('plus').onclick=()=>zoom(1);$('zoom').onclick=()=>setCam(C,C,1);
$('reset').onclick=()=>{remember();anchor=null;cam={x:C,y:C,z:1};update({x:560.5,y:560.5,deg:0})};
$('undo').onclick=undo;$('cancelPoint').onclick=()=>{anchor=null;controls();renderHud()};
$('slab').onchange=e=>{state.slab=Number(e.target.value);refresh()};
$('enhance').onchange=e=>{state.enhance=e.target.checked;refresh()};
$('showAll').onchange=()=>{controls();renderHud()};
$('link').onchange=e=>{state.link=e.target.checked;persist()};
$('contrast').oninput=e=>{state.contrast=Number(e.target.value);dirty=true;refresh()};
$('notes').oninput=e=>{s.note=e.target.value;storeSoon()};
const handlers={midZ:m=>update({m}),hiZ:goHigh,angle:deg=>update({deg}),midNum:m=>update({m}),hiNum:goHigh,x:x=>update({x}),y:y=>update({y}),deg:deg=>update({deg})};
for(const [id,fn] of Object.entries(handlers)){
 const e=$(id);
 if(e.type==='range'){
  e.onpointerdown=remember;e.onkeydown=ev=>{if(!ev.repeat)remember()};e.oninput=()=>fn(Number(e.value))
 }else{
  e.onchange=()=>{if(e.value!==''&&Number.isFinite(e.valueAsNumber)){remember();fn(e.valueAsNumber)}};
  e.onblur=()=>{setTimeout(controls,0)};
  e.onkeydown=ev=>{if(ev.key==='Enter'){ev.preventDefault();e.blur()}}
 }
}
window.addEventListener('keydown',e=>{
 if(document.querySelector('dialog[open]')||e.ctrlKey||e.metaKey)return;
 if(e.key==='Escape'){anchor=null;controls();renderHud();return}
 const t=e.target;
 if(t.matches('select,textarea,input[type=number],input[type=text]')){
  if(t.id==='notes'&&e.key==='Enter'){e.preventDefault();saveRecord()}
  return
 }
 if(t.matches('input[type=range]')&&e.key.startsWith('Arrow'))return;
 if(e.key==='?'&&!e.repeat){$('guide').showModal();return}
 if(e.code==='Space'){
  if(t.matches('button,input[type=checkbox]'))return;
  e.preventDefault();space=true;controls();composite();return
 }
 if(e.key==='Enter'&&!e.repeat&&!t.matches('button')){e.preventDefault();saveRecord();return}
 const k=e.key.toLowerCase(),step=e.shiftKey?5:e.altKey ? .1 : 1;
 let changes={arrowleft:()=>update({x:s.x-step}),arrowright:()=>update({x:s.x+step}),arrowup:()=>update({y:s.y-step}),arrowdown:()=>update({y:s.y+step}),
  a:()=>update({deg:s.deg-.1*step}),d:()=>update({deg:s.deg+.1*step}),w:()=>update({m:s.m-1}),s:()=>update({m:s.m+1}),q:()=>goHigh(s.h-1),e:()=>goHigh(s.h+1)};
 if(Object.hasOwn(changes,k)){e.preventDefault();if(!e.repeat)remember();changes[k]()}
});
function releaseSpace(){if(space){space=false;controls();composite()}}
window.addEventListener('keyup',e=>{if(e.code==='Space')releaseSpace()});window.addEventListener('blur',releaseSpace);
window.addEventListener('resize',()=>{if(loaded)renderHud()});
document.addEventListener('pointerup',e=>{if(e.target.matches('button,button *,input[type=range],input[type=checkbox],select'))setTimeout(()=>{if(document.activeElement?.matches('button,input[type=range],input[type=checkbox],select'))document.activeElement.blur()},0)});
function saveRecord(){
 if(!loaded||$('save').disabled)return;
 const a={ts,...pose(),note:$('notes').value.trim(),time:new Date().toISOString(),slab:state.slab,enhance:state.enhance,
  contrast:state.contrast,unmodified_hint:matchHint()>=0};
 state.rows.push(a);s.note='';$('notes').value='';persist();refreshMarks();
 toast(translate("Saved TS ")+ts+translate(" · ")+state.rows.length+translate(" total")+(localOK?'':translate(". Export now.")))
}
function restore(r){
 if(!r)return;
 if($('log').open)$('log').close();
 state.slab=r.slab;state.enhance=r.enhance;state.contrast=r.contrast;
 setView(r.ts,{x:r.x,y:r.y,h:r.h,m:r.m,deg:r.deg,note:r.note})
}
$('save').onclick=saveRecord;
$('restore').onclick=()=>restore(state.rows.findLast(r=>r.ts===ts));
function showRecords(){
 $('records').replaceChildren();
 $('csv').disabled=$('json').disabled=!state.rows.length;
 if(!state.rows.length){$('records').textContent=translate("No records yet. Save a position in the viewer before exporting.");return}
 const table=document.createElement('table'),tr=table.insertRow();
 for(const v of [translate("Field"),translate("Medium X, Y"),translate("Mid Z"),translate("High Z"),translate("Angle"),translate("Note"),translate("Actions")]){
  const th=document.createElement('th');th.textContent=v;tr.append(th)
 }
 for(const r of [...state.rows].reverse()){
  const tr=table.insertRow();
  for(const t of [r.ts,f(r.x)+', '+f(r.y),f(r.m,3),r.h,f(r.deg)+'°',(r.unmodified_hint?translate("Original hint · "):'')+r.note])tr.insertCell().textContent=t;
  const td=tr.insertCell();
  for(const [t,fn] of [[translate("Restore"),()=>restore(r)],[translate("Delete"),()=>{if(confirm(translate("Remove this record for TS ")+r.ts+translate("?"))){state.rows.splice(state.rows.indexOf(r),1);persist();refreshMarks();showRecords()}}]]){
   const b=document.createElement('button');b.textContent=t;b.onclick=fn;td.append(b)
  }
 }
 $('records').append(table)
}
$('openLog').onclick=$('export').onclick=()=>{showRecords();$('log').showModal()};
$('help').onclick=()=>$('guide').showModal();
for(const b of all('button[data-close]'))b.onclick=()=>b.closest('dialog').close();
function download(value,ext){
 const blob=new Blob([value],{type:ext==='json'?'application/json;charset=utf-8':'text/csv;charset=utf-8'}),
  link=document.createElement('a'),url=URL.createObjectURL(blob);
 link.href=url;link.download='G04_L15_manual_'+new Date().toISOString().slice(0,19).replace(/\D/g,'')+'.'+ext;
 document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),8000)
}
function enriched(r){
 return {...r,T_zyx:matrix(r),center_z:r.m+K*(ZC-r.h),
  mid_range:bounds(r.m,slabs[r.slab][0],150),high_range:bounds(r.h,slabs[r.slab][1],68)}
}
$('json').onclick=()=>download(JSON.stringify({schema,reference:'014',series:'G04_L15',version:'IsoNet corrected_iter30',
 description:'Manual candidates only. T_zyx @ [zH,yH,xH,1] = [zM,yM,xM,1]. Voxel centers start at zero. (275.5,275.5,h) in high maps to (x,y,m) in medium. deg clockwise in screen XY. No out-of-plane tilt.',
 voxel_nm:{high:1.1,medium:4},rows:state.rows.map(enriched)},null,2),'json');
$('csv').onclick=()=>{
 const rows=[['high_ts','medium_ts','x_mid','y_mid','z_mid','z_high','angle_clockwise_deg','high_center_z_in_mid','mid_z_range','high_z_range','unmodified_hint','note','time_utc',...Array.from({length:16},(_,i)=>'T_zyx_'+Math.floor(i/4)+i%4)]];
 for(const v of state.rows){const r=enriched(v);rows.push(['TS '+r.ts,'TS 014',r.x,r.y,r.m,r.h,r.deg,r.center_z,r.mid_range.join('..'),r.high_range.join('..'),r.unmodified_hint,/^[\s]*[=+@-]/.test(r.note)?"'"+r.note:r.note,r.time,...r.T_zyx.flat()])}
 download('\ufeff'+rows.map(row=>row.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(',')).join('\r\n'),'csv')
};
function parseRecord(v){
 const inRange=(v,a,b)=>Number.isFinite(v)&&v>=a&&v<=b;
 if(!(ids.includes(v.ts)&&inRange(v.x,0,1121)&&inRange(v.y,0,1121)&&inRange(v.m,0,149)&&inRange(v.h,0,67)&&Number.isInteger(v.h)&&inRange(v.deg,-180,180)&&Number.isInteger(v.slab)&&slabs[v.slab]&&inRange(v.contrast,35,220)&&typeof v.note==='string'&&typeof v.time==='string'&&Number.isFinite(Date.parse(v.time))))throw Error(translate("Invalid record"));
 const {ts,x,y,h,m,deg,slab,contrast}=v;
 return {ts,x,y,h,m,deg,note:v.note.slice(0,120),time:new Date(v.time).toISOString(),slab,enhance:!!v.enhance,contrast,unmodified_hint:!!v.unmodified_hint}
}
$('load').onclick=()=>$('file').click();
$('file').onchange=async e=>{
 const file=e.target.files[0];if(!file)return;
 try{
  const data=JSON.parse(await file.text());
  if(data.schema!==schema||!Array.isArray(data.rows)||data.reference!=='014')throw Error(translate("Choose a JSON file exported by this viewer."));
  const newRows=data.rows.map(parseRecord),keys=new Set(state.rows.map(r=>JSON.stringify(r)));let added=0;
  for(const r of newRows){const k=JSON.stringify(r);if(!keys.has(k)){keys.add(k);state.rows.push(r);added++}}
  refreshMarks();persist();showRecords();toast(translate("Imported ")+added+translate(" records"))
 }catch(e){toast(translate("Import failed. ")+e.message)}
 finally{$('file').value=''}
};
for(const id of ids){
 const button=document.createElement('button'),img=document.createElement('img'),span=document.createElement('span');
 button.className='shot';button.dataset.id=id;button.title=translate("High TS ")+id+(hints[id]?.[0]?.weak?translate(" · weak hint"):'');
 img.src=window.thumbs[id];img.alt='';img.draggable=false;span.textContent=id;
 button.append(img,span);button.onclick=()=>setView(id);$('film').append(button)
}
$('hintInfo').textContent=translate("The initial hints use 3D normalized cross-correlation on an 8 nm preview grid and a local check over 7 × 145 × 145 voxels at 4 nm. For weak fields 006 and 008, an ImageShift fit from the other 12 fields narrowed the search. In fields 002, 005 and 008 the centre reached the search limit Z = 3. Overlap may be partial. Hints are unverified and differ from the refined transforms in the report.");
setView(state.ts);
