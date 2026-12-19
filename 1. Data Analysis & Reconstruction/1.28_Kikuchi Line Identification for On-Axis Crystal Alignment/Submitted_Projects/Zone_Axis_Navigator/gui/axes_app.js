// ===== All zone axes: the model of Kikuchi_GaAs_all_zone_axes.ipynb in the interface =====
// The engine is gui/orient.js. Reading a pattern (about 2 s) runs in a worker, so the page stays responsive;
// the tilt plan, the bands, the orientation view and the digital twin run here.
ORI.setModel(AXES);
let MODEL=store.get('model')==='110'?'110':'axes';
const AX={fam:null,run:0,series:null};   // series: the zone axis every tilt-series row is measured against                                   // fam: preferred target family (null: the nearest reachable axis)
const ALPHA_ERR=.03;                                         // α readout error added to every ± (the notebook's value without a calibration series)
const axm=()=>({dir:S.arot,gain:S.asc,alim:S.alim,blim:S.blim});
const sameAx=(a,b)=>!!a&&!!b&&a[0]===b[0]&&a[1]===b[1]&&a[2]===b[2];
const zname=a=>ORI.name(a),zshort=a=>ORI.name(a).replace(/ /g,''),zfam=a=>ORI.familyName(a);
const PFAM=[[1,1,1],[2,2,0],[0,0,4],[1,1,3],[2,2,4]],PCOL=['#4aa3ff','#ffd23c','#46d39a','#c79bff','#ff8a3d'],pname=f=>'{'+f.join('')+'}';
const hkl=v=>'('+v.map(x=>x<0?'−'+(-x):x).join(' ')+')';

// ---------- the worker: orient.js runs a second time there ----------
const AXW=(()=>{let w=null,seq=0;const wait=new Map();
 const local=(H,ww,hh,c,o)=>new Promise(res=>setTimeout(()=>res(ORI.read(H,ww,hh,c,o)),0));
 try{if(typeof ORI_SRC!=='string'||typeof Worker==='undefined')throw Error('no worker');
  const src=ORI_SRC+'\nself.onmessage=e=>{const m=e.data;try{if(m.cmd==="model"){ORI.setModel(m.D);ORI.setScale(m.K,m.R);return}if(m.cmd==="scale"){ORI.setScale(m.K,m.R);return}'+
   'if(m.cmd==="warm"){ORI.dictionary();postMessage({id:m.id,r:1});return}const r=ORI.read(m.H,m.w,m.h,m.c,m.o);'+
   'postMessage({id:m.id,r:{G:r.G,score:r.score,lead:r.lead,others:r.others,method:r.method,accepted:r.accepted,variants:r.variants,cnn:r.cnn&&{beam:r.cnn.beam,prob:r.cnn.prob,top:r.cnn.top}}})}'+
   'catch(err){postMessage({id:m.id,err:String(err&&err.message||err)})}}';
  w=new Worker(URL.createObjectURL(new Blob([src],{type:'text/javascript'})));
  w.onmessage=e=>{const p=wait.get(e.data.id);if(!p)return;wait.delete(e.data.id);if(e.data.err)p.no(Error(e.data.err));else p.ok(e.data.r)};
  w.onerror=e=>{if(e.preventDefault)e.preventDefault();w=null;for(const p of wait.values())p.no(Error('worker stopped'));wait.clear()};
  w.postMessage({cmd:'model',D:AXES,K:ORI.K,R:ORI.R})}catch(e){w=null}
 const call=m=>new Promise((ok,no)=>{const id=++seq;wait.set(id,{ok,no});w.postMessage({...m,id})});
 return{get worker(){return!!w},scale(K,R){if(w)w.postMessage({cmd:'scale',K,R})},
  warm(){return w?call({cmd:'warm'}).catch(()=>{}):Promise.resolve()},
  async read(H,ww,hh,c,o){if(w){try{return await call({cmd:'read',H,w:ww,h:hh,c,o})}catch(e){if(w)throw e}}return local(H,ww,hh,c,o)}}})();
function scaleOri(){const k=S.scale*ORI.LAMBDA;if(Math.abs(k-ORI.K)>1e-12||S.probe!==ORI.R){ORI.setScale(k,S.probe);AXW.scale(k,S.probe)}}
scaleOri();

// ---------- analysis ----------
async function analyseAxes(img,flat,meta,o={}){const c=[N/2,N/2],h=flat||ORI.clean(img,N,N,c),sh=img?ORI.shadow(img,N,N,c):false;meta=meta||{};
 const r=await AXW.read(h,N,N,c,{guess:o.guess||null,uncertainty:o.uncertainty!==false});
 const q={axes:true,...r,sh,ok:r.accepted&&!sh,ncc:r.score},known=isFinite(meta.alpha)&&isFinite(meta.beta);
 q.stage0=known?[meta.alpha,meta.beta]:[0,0];q.stageKnown=known;q.plans=ORI.plan(q.G,q.stage0[0],q.stage0[1],axm());pickTarget(q,o.keep);
 return{img,h,q,meta,model:'axes'}}
const analyseAny=(img,flat,meta)=>MODEL==='axes'?analyseAxes(img,flat,meta):Promise.resolve(analyse(img,flat,meta));
// Tilt series: every row is measured against the same physical zone axis. Crystal indices can differ by a symmetry
// operation from pattern to pattern, so the axis is followed by its family and by where it sits on the stage.
function seriesAxis(r){if(!r||!r.q||!r.q.axes||!r.q.ok)return r;const q={...r.q},S0=AX.series;let keep=null;
 if(S0){const L=q.plans.filter(p=>ORI.famKey(p.axis)===S0.fam);if(L.length)keep=L.reduce((b,p)=>Math.hypot(p.alpha-S0.a,p.beta-S0.b)<Math.hypot(b.alpha-S0.a,b.beta-S0.b)?p:b).axis}
 pickTarget(q,keep);if(!S0)AX.series={fam:ORI.famKey(q.t.axis),a:q.t.alpha,b:q.t.beta};return{...r,q}}
function pickTarget(q,keep){let t=keep&&q.plans.find(p=>sameAx(p.axis,keep));
 if(!t&&AX.fam)t=q.plans.find(p=>ORI.famKey(p.axis)===AX.fam&&p.reachable)||q.plans.find(p=>ORI.famKey(p.axis)===AX.fam);
 t=t||q.plans.find(p=>p.reachable)||q.plans[0];
 q.near=q.plans[0];q.t=t;q.mis=t.angle;q.st={a:t.da,b:t.db};q.reach=t.reachable;q.anyReach=q.plans.some(p=>p.reachable);
 const p=ORI.pole(q.G,t.axis);q.dx=p?p.x:NaN;q.dy=p?p.y:NaN;q.ea=q.eb=q.er=q.est=undefined;
 if(q.variants&&q.variants.length){const each=q.variants.map(v=>{const L=ORI.plan(v,q.stage0[0],q.stage0[1],axm(),t.axis);return L.find(x=>sameAx(x.axis,t.axis))||L[0]});
  q.ea=Math.hypot(ORI.spread(each.map(x=>x.alpha)),ALPHA_ERR);q.eb=Math.hypot(ORI.spread(each.map(x=>x.beta)),ALPHA_ERR);q.er=Math.hypot(q.ea,q.eb);
  const off=q.variants.map(v=>{const M=ORI.mm(v,ORI.tr(q.G));return[M[0][2]/D2R,M[1][2]/D2R]});q.est=Math.hypot(ORI.spread(off.map(o=>o[0])),ORI.spread(off.map(o=>o[1])))}
 return q}
function cnnInfo(q){const c=q&&q.cnn;if(!c)return null;let best=null;for(const S_ of ORI.ROTATIONS){const d=ORI.mv(S_,c.beam),a=Math.acos(Math.min(1,ORI.dot(d,q.G[2])))/D2R;if(!best||a<best.a)best={a,d}}return{...best,prob:c.prob}}
function verdictAxes(q){if(q.ok)return q.mis<TARGET?{t:'Aligned',c:'var(--ok)',k:'aligned'}:q.reach?{t:'Alignable',c:'var(--acc)',k:'ok'}:{t:'Out of reach',c:'var(--bad)',k:'reach'};
 return q.sh?{t:'HAADF shadow',c:'var(--bad)',k:'shadow'}:{t:'No trusted answer',c:'var(--bad)',k:'weak'}}
function reasonAxes(q){if(q.sh)return'The HAADF detector covers the bands. Retract it and record a new pattern.';
 if(q.score>.45&&q.lead<=1.08)return`Two different orientations fit almost equally well (lead ${q.lead.toFixed(2)}×). Tilt about 1° in any direction and record again.`;
 return`The bands are too weak to match the simulation (score ${q.score.toFixed(2)}; trusted above 0.6, or above 0.45 with a clear lead). Use a thicker area or a longer exposure.`}
function alignText(q){const t=q.t,n=q.near,lim=`±${S.alim}° / ±${S.blim}°`;
 if(!q.ok)return reasonAxes(q);if(q.mis<TARGET)return`Aligned: ${zname(t.axis)} ${zfam(t.axis)} is on the beam.`;
 let s=q.reach?`Alignable. `:q.anyReach?`The chosen axis is out of reach. `:`Not alignable within the holder limits (${lim}). `;
 s+=sameAx(t.axis,n.axis)?`Nearest zone axis ${zname(n.axis)} ${zfam(n.axis)}, ${fa(n.angle)} away.`:`Target ${zname(t.axis)} ${zfam(t.axis)}, ${fa(t.angle)} away; the nearest is ${zname(n.axis)}, ${fa(n.angle)} away${n.reachable?'':' but out of reach'}.`;
 if(!q.stageKnown)s+=' The stage reading is unknown, so reach assumes α = β = 0.';return s}
function setTargetAxis(axis){const q=cur&&cur.q;if(!q||!q.axes||!q.ok)return false;AX.fam=ORI.famKey(axis);pickTarget(q,axis);if(mode==='P'&&P&&P.axes){P.fam=AX.fam;P.expect=null;syncPracticeTarget()}trail=[];show();if(mode==='O')renderOrient();return true}
function targetByName(txt){const q=cur&&cur.q;if(!q||!q.axes||!q.ok)return null;const d=(String(txt).match(/-?\d/g)||[]).map(Number);if(d.length!==3)return null;
 const exact=q.plans.find(p=>p.axis[0]===d[0]&&p.axis[1]===d[1]&&p.axis[2]===d[2]);if(exact&&/[\[(]/.test(txt))return exact;
 const fam=d.map(Math.abs).sort((a,b)=>a-b).join(','),L=q.plans.filter(p=>ORI.famKey(p.axis)===fam);return L.find(p=>p.reachable)||L[0]||null}

// ---------- result panel ----------
const meterTxt=(lo,hi,ld)=>{const m=$('mb').parentElement;m.querySelectorAll('s')[0].style.left=lo*100+'%';m.querySelectorAll('s')[1].style.left=hi*100+'%';m.nextElementSibling.textContent=`Trusted above ${hi}, or above ${lo} with a clear lead (${ld}×)`};
function labels110(){$('lMis').textContent='From [110]';$('lPhi').textContent='Camera rotation';$('lNet').textContent='Network';$('zoneBox').hidden=true;$('res').querySelector('.lbl').textContent='Tilt to apply';meterTxt(.35,.5,1.15)}
function showAxes(){const q=cur.q,vd=verdictAxes(q),ok=q.ok,done=ok&&q.mis<TARGET,v=ok?advice():null,tn=ok?zshort(q.t.axis):'';
 $('res').classList.toggle('bad',!ok||!q.reach);$('st').textContent=vd.t;$('st').style.setProperty('--c',vd.c);$('pill').textContent=vd.t+(ok?' · '+fa(q.mis)+' from '+tn:'');$('pill').style.setProperty('--c',vd.c);
 $('src').textContent=cur.meta.name||'';$('res').querySelector('.lbl').textContent=ok?'Tilt to '+zname(q.t.axis)+' '+zfam(q.t.axis):'Tilt to apply';
 $('oa').textContent=ok?done?'0°':f1(v.a):'–';$('ob').textContent=ok?done?'0°':f1(v.b):'–';
 $('ea').textContent=ok&&!done&&q.ea?'± '+q.ea.toFixed(2)+'°':'';$('eb').textContent=ok&&!done&&q.eb?'± '+q.eb.toFixed(2)+'°':'';$('prov').hidden=!ok||done||(mode==='P'&&P&&P.learned);
 $('say').textContent=mode==='P'&&ok&&!done&&P&&!P.learned&&Math.abs(q.st.b)>.5?alignText(q)+' Start with a small β test move.':alignText(q);
 $('ms').textContent=q.score.toFixed(2);$('mb').style.width=Math.max(0,Math.min(100,q.score*100))+'%';meterTxt(.45,.6,1.08);
 $('lMis').textContent=ok?'From '+tn:'From zone axis';$('kMis').textContent=ok?fa(q.mis):'–';$('kLead').textContent=isFinite(q.lead)?q.lead.toFixed(2)+'×':'– (tracking)';
 $('lPhi').textContent='Found by';$('kPhi').textContent=q.method;$('kJack').textContent=q.est!==undefined?'± '+q.est.toFixed(3)+'°':'–';
 const ci=cnnInfo(q);$('lNet').textContent='Network';$('kNet').innerHTML=ci?`<span>class ${ci.a.toFixed(1)}° off</span> <span>p ${ci.prob.toFixed(2)}</span>`:'–';
 $('bandlist').innerHTML=ok?PFAM.map((f,i)=>`<span><i class="sw" style="background:${PCOL[i]}"></i>${pname(f)}</span>`).join(''):'<span class="note">No bands identified on this pattern.</span>';
 zoneBox();compass();draw();chips()}
function zoneBox(){const q=cur.q,ok=q.ok;$('zoneBox').hidden=!ok;if(!ok)return;
 const L=q.plans.filter(p=>p.reachable||p.angle<8).slice(0,40);if(!L.includes(q.t))L.unshift(q.t);
 $('zSel').innerHTML=L.map(p=>`<option value="${q.plans.indexOf(p)}"${p===q.t?' selected':''}>${zname(p.axis)} ${zfam(p.axis)} · ${p.angle.toFixed(1)}°${p.reachable?'':' · out of reach'}</option>`).join('');
 const others=q.plans.filter(p=>p.reachable&&p!==q.t).slice(0,6);
 $('zList').innerHTML=others.length?others.map(p=>`<button type="button" data-k="${q.plans.indexOf(p)}" title="Stage α ${fs(p.alpha,1)}°, β ${fs(p.beta,1)}°">${zshort(p.axis)} <span>${p.angle.toFixed(1)}°</span></button>`).join(''):'<span class="note">None within the holder limits.</span>'}
$('zSel').onchange=e=>{const p=cur&&cur.q.plans[+e.target.value];if(p)setTargetAxis(p.axis)};
$('zList').onclick=e=>{const b=e.target.closest('button[data-k]');const p=b&&cur&&cur.q.plans[+b.dataset.k];if(p)setTargetAxis(p.axis)};

// ---------- drawing on the pattern ----------
function arrowTo(x,m,a,b,label,W){const A=Math.atan2(b-m,a-m),r=m-64,e=[m+r*Math.cos(A),m+r*Math.sin(A)];x.save();x.translate(...e);x.rotate(A);x.fillStyle='#ff4f00';x.strokeStyle='#000';x.lineWidth=3;x.beginPath();x.moveTo(36,0);x.lineTo(-18,-24);x.lineTo(-18,24);x.closePath();x.stroke();x.fill();x.restore();
 x.font='600 24px Geist,system-ui,sans-serif';const tw=x.measureText(label).width,lx=Math.min(W-tw-16,Math.max(16,e[0]-Math.cos(A)*70-tw/2)),ly=Math.min(W-16,Math.max(40,e[1]-Math.sin(A)*70+8));x.fillStyle='#000c';x.fillRect(lx-6,ly-24,tw+12,32);x.fillStyle='#ff4f00';x.fillText(label,lx,ly)}
// Other zone axes: a red dot for each pole inside the view; for the nearest ones beyond it, a red tick at the edge
// pointing towards the pole, with its name and distance from the beam.
const POLE_EDGE={max:25,n:6,gap:16};                         // up to 25° from the beam, at most 6 ticks, at least 16° apart around the edge
function drawPoles(x,q,W,m,s,at,inside){const out=[],tgt=ORI.pole(q.G,q.t.axis),tin=tgt&&inside(...at(tgt.px),0);
 const tA=tgt&&!tin?Math.atan2(tgt.px[1],tgt.px[0]):null;                        // direction of the target's own edge arrow, if any
 // places labels must not cover: the status pill (top left) and the target's cross and label
 const busy=[],cv=$('cv'),cr=cv.getBoundingClientRect(),pr=$('pill').getBoundingClientRect();
 if(cr.width&&pr.width&&!$('pill').hidden){const k=W/cr.width;busy.push([(pr.left-cr.left)*k-6,(pr.top-cr.top)*k-6,(pr.right-cr.left)*k+6,(pr.bottom-cr.top)*k+6])}
 if(tin){const[a,b]=at(tgt.px);busy.push([a-70,b-62,a+70,b+34])}
 const hit=r=>busy.some(o=>r[0]<o[2]&&r[2]>o[0]&&r[1]<o[3]&&r[3]>o[1]);
 x.font='600 21px Geist,system-ui,sans-serif';
 for(const z of ORI.ZONES){if(sameAx(z,q.t.axis))continue;const v=ORI.mv(q.G,ORI.unit(z)),d=Math.acos(Math.max(-1,Math.min(1,v[2])))/D2R;if(d>POLE_EDGE.max)continue;
  const p=v[2]>0?[v[0]/v[2]/ORI.K,v[1]/v[2]/ORI.K]:null,xy=p&&at(p);
  if(xy&&inside(...xy,8)){const[a,b]=xy;x.fillStyle='#ff5a4d';x.strokeStyle='#000';x.lineWidth=3;x.beginPath();x.arc(a,b,7,0,7);x.stroke();x.fill();
   if(V.labels){const t=zshort(z),tw=x.measureText(t).width,ly=b>60?b-16:b+34;x.fillStyle='#000b';x.fillRect(a-tw/2-5,ly-21,tw+10,27);x.fillStyle='#ff8a80';x.fillText(t,a-tw/2,ly);busy.push([a-tw/2-5,ly-21,a+tw/2+5,ly+6])}}
  else out.push({z,d,A:Math.atan2(v[1],v[0])})}
 out.sort((a,b)=>a.d-b.d);const used=tA===null?[]:[tA],sep=(a,b)=>{const t=Math.abs(a-b)%(2*Math.PI);return Math.min(t,2*Math.PI-t)/D2R};let k=0;
 for(const o of out){if(k>=POLE_EDGE.n)break;if(used.some(u=>sep(u,o.A)<POLE_EDGE.gap))continue;
  const c=Math.cos(o.A),sn=Math.sin(o.A),h=m-14,t=Math.min(h/Math.max(Math.abs(c),1e-9),h/Math.max(Math.abs(sn),1e-9));let ex=m+c*t,ey=m+sn*t;
  if(hit([ex-12,ey-12,ex+12,ey+12])){const o2=busy.find(r=>ex+12>r[0]&&ex-12<r[2]&&ey+12>r[1]&&ey-12<r[3]);if(Math.abs(sn)>=Math.abs(c))ey=sn<0?o2[3]+14:o2[1]-14;else ex=c<0?o2[2]+14:o2[0]-14}   // tick under the pill: just beside it
  used.push(o.A);k++;
  x.save();x.translate(ex,ey);x.rotate(o.A);x.fillStyle='#ff5a4d';x.strokeStyle='#000';x.lineWidth=3;x.beginPath();x.moveTo(8,0);x.lineTo(-12,-11);x.lineTo(-12,11);x.closePath();x.stroke();x.fill();x.restore();
  if(!V.labels)continue;const lab=`${zshort(o.z)} ${Math.round(o.d)}°`,tw=x.measureText(lab).width,horiz=Math.abs(sn)>=Math.abs(c);   // top/bottom edge: slide sideways; left/right: slide up and down
  let best=null;for(const sh of[0,36,-36,72,-72,108,-108]){const lx=Math.min(W-tw-12,Math.max(12,ex-c*44-tw/2+(horiz?sh:0))),ly=Math.min(W-14,Math.max(30,ey-sn*40+8+(horiz?0:sh))),r=[lx-5,ly-21,lx+tw+5,ly+6];if(!hit(r)){best=[lx,ly,r];break}if(!best)best=[lx,ly,r]}
  x.fillStyle='#000b';x.fillRect(best[0]-5,best[1]-21,tw+10,27);x.fillStyle='#ff8a80';x.fillText(lab,best[0],best[1]);busy.push(best[2])}}
function drawAxesOver(x,c,s,m){const q=cur.q,K=ORI.K,W=c.width,at=p=>[m+p[0]*s,m+p[1]*s],inside=(a,b,pad)=>a>pad&&b>pad&&a<W-pad&&b<W-pad,tpx=(dx,dy)=>[m+Math.tan(dx*D2R)/K*s,m+Math.tan(dy*D2R)/K*s];
 if(q.ok&&V.bands){const seen={};x.lineWidth=2.5;x.font='600 24px Geist,system-ui,sans-serif';
  for(const b of ORI.bands(q.G,170)){const n=b.normal,ux=n[0]/b.side,uy=n[1]/b.side,dx=-uy,dy=ux,col=PCOL[b.fi];x.strokeStyle=col;
   for(const e of[-1,1]){const d=(-n[2]/b.side+e*b.half*D2R)/K*s,fx=m+d*ux,fy=m+d*uy;x.beginPath();x.moveTo(fx-2e3*dx,fy-2e3*dy);x.lineTo(fx+2e3*dx,fy+2e3*dy);x.stroke()}
   if(!V.labels||seen[b.fi])continue;const d0=-n[2]/b.side/K*s,cx=m+d0*ux,cy=m+d0*uy;let best=null;
   for(const e of[-1,1]){let L=-1;for(let r=0;r<1400;r+=10){const a=cx+e*r*dx,z=cy+e*r*dy;if(a>55&&a<W-75&&z>110&&z<W-50)L=r}if(L>=0&&(!best||L>best[0]))best=[L,cx+e*L*dx,cy+e*L*dy]}
   if(best){seen[b.fi]=1;const lab=pname(PFAM[b.fi]),tw=x.measureText(lab).width;x.fillStyle='#000c';x.fillRect(best[1]-tw/2-7,best[2]-17,tw+14,34);x.fillStyle=col;x.fillText(lab,best[1]-tw/2,best[2]+8)}}}
 if(q.ok&&V.poles)drawPoles(x,q,W,m,s,at,inside);
 if(mode==='P'&&trail.length>1){x.strokeStyle='#ffffffb0';x.lineWidth=3;x.setLineDash([8,8]);x.beginPath();trail.forEach((p,i)=>x[i?'lineTo':'moveTo'](...tpx(...p)));x.stroke();x.setLineDash([]);for(const p of trail.slice(0,-1)){const[a,b]=tpx(...p);x.fillStyle='#ffffffb0';x.beginPath();x.arc(a,b,5,0,7);x.fill()}}
 if(mode==='P'&&P&&P.axes&&$('reveal').checked&&q.ok){const tp=truePole(q);if(tp){const[a,b]=at(tp.px);x.strokeStyle='#fff';x.lineWidth=3;x.beginPath();x.moveTo(a,b-16);x.lineTo(a+16,b);x.lineTo(a,b+16);x.lineTo(a-16,b);x.closePath();x.stroke()}}
 const ci=V.net&&q.ok?cnnInfo(q):null;if(ci){const v=ORI.mv(q.G,ci.d);if(v[2]>.5){const[a,b]=at([v[0]/v[2]/K,v[1]/v[2]/K]),r=Math.max(16,Math.tan(1.25*D2R)/K*s);if(inside(a,b,-r)){x.setLineDash([7,6]);for(const[w,col]of[[6,'#000a'],[3,'#c79bff']]){x.lineWidth=w;x.strokeStyle=col;x.beginPath();x.arc(a,b,r,0,7);x.stroke()}x.setLineDash([]);x.fillStyle='#c79bff';x.beginPath();x.arc(a,b,5,0,7);x.fill()}}}
 cross(x,m,m,'#2fe0f2',24);
 if(q.ok){const p=ORI.pole(q.G,q.t.axis),[a,b]=p?at(p.px):[NaN,NaN];
  if(p&&inside(a,b,0)){if(q.er){const r=Math.max(14,Math.tan(2*q.er*D2R)/K*s);x.strokeStyle='#ff4f00';x.lineWidth=2;x.beginPath();x.arc(a,b,r,0,7);x.stroke()}cross(x,a,b,'#ff4f00',26);
   if(V.labels){x.font='700 24px Geist,system-ui,sans-serif';const t=zshort(q.t.axis),tw=x.measureText(t).width,ly=b>70?b-34:b+56;x.fillStyle='#000c';x.fillRect(a-tw/2-7,ly-24,tw+14,32);x.fillStyle='#ff4f00';x.fillText(t,a-tw/2,ly)}}
  else{const[a2,b2]=p?[a,b]:tpx(q.dx,q.dy);arrowTo(x,m,a2,b2,zshort(q.t.axis)+' '+fa(q.mis),W)}}}

// ---------- orientation view ----------
const VW={el:68,az:25,al:0,be:0,run:0,U:null,dn:null,cryst:0};
const ACOL={Ga:'#2a78d6',As:'#eb6834',Al:'#1baf7a'};
const CRYS=(()=>{let cache=null;return()=>{if(cache)return cache;const make=(nm,x,seed)=>{let st=seed>>>0;const rnd=()=>{st=st+0x6D2B79F5>>>0;let t=st;t=Math.imul(t^t>>>15,t|1);t^=t+Math.imul(t^t>>>7,t|61);return((t^t>>>14)>>>0)/4294967296};
  const n=4,fcc=[[0,0,0],[0,.5,.5],[.5,0,.5],[.5,.5,0]],P_=[],E=[];for(const sub of[0,.25])for(let i=0;i<=n;i++)for(let j=0;j<=n;j++)for(let k=0;k<=n;k++)for(const f of fcc){const v=[i+f[0]+sub,j+f[1]+sub,k+f[2]+sub];if(v.every(t=>t<=n+1e-6)){P_.push(v);E.push(sub?'As':'Ga')}}
  const a=(ORI.LATTICE*10+.0078*x)/10,xyz=P_.map(v=>v.map(t=>(t-n/2)*a));if(x>0){const ga=E.map((e,i)=>e==='Ga'?i:-1).filter(i=>i>=0);for(let k=ga.length-1;k>0;k--){const r=Math.floor(rnd()*(k+1));[ga[k],ga[r]]=[ga[r],ga[k]]}ga.slice(0,Math.round(x*ga.length)).forEach(i=>E[i]='Al')}
  const bonds=[];for(let i=0;i<xyz.length;i++)for(let j=i+1;j<xyz.length;j++){const d=Math.hypot(xyz[i][0]-xyz[j][0],xyz[i][1]-xyz[j][1],xyz[i][2]-xyz[j][2]);if(d<.25)bonds.push([i,j])}
  return{name:nm,xyz,el:E,bonds,half:n*a/2}};
 cache=[make('GaAs',0,4),make('Al₀.₃Ga₀.₇As',.3,4)];return cache}})();
const BALL={};for(const[k,v]of Object.entries(ACOL)){const b=document.createElement('canvas');b.width=b.height=64;const g=b.getContext('2d'),r=g.createRadialGradient(24,22,3,32,32,31);r.addColorStop(0,'#fff');r.addColorStop(.25,v);r.addColorStop(1,'#0b0f12');g.fillStyle=r;g.beginPath();g.arc(32,32,30,0,7);g.fill();BALL[k]=b}
const vStage=(a,b)=>ORI.mm(ORI.stage(a,b,axm()),VW.U);
function vDraw(){const c=$('oView'),x=c.getContext('2d'),Wd=c.width,q=cur&&cur.q;x.fillStyle='#10161b';x.fillRect(0,0,Wd,Wd);if(!q||!q.axes||!q.ok||!VW.U)return 0;
 const rot=ORI.rotation,Vm=ORI.mm(rot([1,0,0],-VW.el),rot([0,0,1],VW.az)),G=vStage(VW.al,VW.be),Rm=ORI.mm(Vm,G),A=CRYS()[VW.cryst],per=.10*Math.min(1,VW.el/40),Sc=Wd/4.5,
  pr=v=>{const f=Sc/(1+per*v[2]);return[Wd/2+v[0]*f,Wd/2+v[1]*f,v[2],f]},P_=A.xyz.map(v=>pr(ORI.mv(Rm,v))),items=P_.map((p,i)=>[p[2],0,i]);
 for(const b of A.bonds)items.push([(P_[b[0]][2]+P_[b[1]][2])/2+.01,1,b]);
 const line=(u,k,w,arrow)=>{const n=24;for(let i=0;i<n;i++){const a=-2.1+4.2*i/n,b=a+4.2/n;items.push([ORI.mv(Vm,u)[2]*(a+b)/2,2,[u.map(v=>v*a),u.map(v=>v*b),k,w,arrow&&i===n-1]])}};
 const uz=ORI.mv(G,ORI.unit(q.t.axis));line(uz,'#ff5a4d',5,false);line([0,0,1],'#2fe0f2',7,true);items.sort((a,b)=>b[0]-a[0]);
 for(const[,t,d]of items){if(t===0){const p=P_[d],r=.085*p[3];x.globalAlpha=1;x.drawImage(BALL[A.el[d]],p[0]-r,p[1]-r,2*r,2*r)}
  else if(t===1){const a=P_[d[0]],b=P_[d[1]];x.strokeStyle='#8fa0ab';x.globalAlpha=.55;x.lineWidth=2.5;x.beginPath();x.moveTo(a[0],a[1]);x.lineTo(b[0],b[1]);x.stroke()}
  else{const a=pr(ORI.mv(Vm,d[0])),b=pr(ORI.mv(Vm,d[1]));x.globalAlpha=1;x.strokeStyle=x.fillStyle=d[2];x.lineWidth=d[3];x.lineCap='round';x.beginPath();x.moveTo(a[0],a[1]);x.lineTo(b[0],b[1]);x.stroke();
   const L=Math.hypot(b[0]-a[0],b[1]-a[1]);if(d[4]&&L>3){x.save();x.translate(b[0],b[1]);x.rotate(Math.atan2(b[1]-a[1],b[0]-a[0]));x.beginPath();x.moveTo(20,0);x.lineTo(-10,-13);x.lineTo(-10,13);x.fill();x.restore()}}}
 x.globalAlpha=1;const h=A.half,e=[[h,-h,-h],[-h,h,-h],[-h,-h,h]],o=pr(ORI.mv(Rm,[-h,-h,-h]));x.font='600 24px Geist,system-ui,sans-serif';
 e.forEach((v,i)=>{const b=pr(ORI.mv(Rm,v)),qq=pr(ORI.mv(Rm,v.map((s_,j)=>j===i?s_+.22:s_)));x.strokeStyle=x.fillStyle='#fff';x.lineWidth=2;x.beginPath();x.moveTo(o[0],o[1]);x.lineTo(b[0],b[1]);x.stroke();x.fillText(['[100]','[010]','[001]'][i],qq[0]-28,qq[1]+8)});
 return Math.acos(Math.min(1,uz[2]))/D2R}
const vSay=t=>$('oCap').textContent=t;
function vShow(){const a=vDraw(),q=cur&&cur.q;if(!q||!q.ok)return;vSay(a<.05?zname(q.t.axis)+' is on the beam. The atom columns line up.':`The beam is ${a.toFixed(1)}° away from ${zname(q.t.axis)}.`)}
function vReset(){VW.run++;const q=cur.q;VW.al=q.stage0[0];VW.be=q.stage0[1]}
const ease=t=>t<0?0:t>1?1:t*t*(3-2*t),still=()=>matchMedia('(prefers-reduced-motion:reduce)').matches;
function vFly(){const q=cur&&cur.q;if(!q||!q.ok)return;vReset();const id=VW.run,a0=VW.al,b0=VW.be,T=q.t,far=T.angle>8?5:3.5;
 if(still()){VW.el=VW.az=0;VW.al=T.alpha;VW.be=T.beta;vShow();return}const t0=performance.now();
 (function f(now){if(id!==VW.run)return;const t=(now-t0)/1e3;
  if(t<3){VW.el=68;VW.az=-50+25*t;VW.al=a0;VW.be=b0;vSay('The crystal in the measured orientation.')}
  else if(t<6.5){const k=ease((t-3)/3);VW.el=68*(1-k);VW.az=25*(1-k);vSay('Turning to look along the electron beam.')}
  else if(t<8){VW.el=VW.az=0;vSay(`Along the beam now: ${T.angle.toFixed(1)}° away from ${zname(T.axis)}.`)}
  else{const k=ease((t-8)/far);VW.al=a0+(T.alpha-a0)*k;VW.be=b0+(T.beta-b0)*k;vSay(`Tilting: α ${VW.al.toFixed(1)}°, β ${VW.be.toFixed(1)}°.`)}
  vDraw();if(t<8+far)requestAnimationFrame(f);else vShow()})(t0)}
$('oFly').onclick=vFly;$('oAlong').onclick=()=>{if(!VW.U)return;vReset();VW.el=VW.az=0;vShow()};$('oSide').onclick=()=>{if(!VW.U)return;vReset();VW.el=68;VW.az=25;vShow()};
$('oCryst').innerHTML=['GaAs','Al₀.₃Ga₀.₇As (30% Al, assumed)'].map((n,i)=>`<option value="${i}">${n}</option>`).join('');$('oCryst').onchange=e=>{VW.cryst=+e.target.value;$('oKey').innerHTML=okey();vShow()};
const okey=()=>Object.entries(ACOL).filter(([k])=>k!=='Al'||VW.cryst===1).map(([k,v])=>`<i class="sw" style="background:${v}"></i>${k}`).join(' ');
$('oTarget').onchange=e=>{const p=cur&&cur.q.plans[+e.target.value];if(p){setTargetAxis(p.axis);vReset();vShow()}};
{const c=$('oView');c.onpointerdown=e=>{VW.run++;VW.dn=[e.clientX,e.clientY,VW.el,VW.az];c.setPointerCapture(e.pointerId)};c.onpointermove=e=>{if(VW.dn){VW.el=Math.max(-90,Math.min(90,VW.dn[2]+(VW.dn[1]-e.clientY)*.4));VW.az=VW.dn[3]+(VW.dn[0]-e.clientX)*.4;vShow()}};c.onpointerup=()=>VW.dn=null}
$('oBack').onclick=()=>tab('A');

let IPFIMG=null;
function ipf(){const c=$('oIpf'),x=c.getContext('2d'),Wd=c.width,Hd=c.height,pad=36,w=Wd-2*pad,h=Hd-2*pad-10,X=v=>pad+v/.42*w,Y=v=>Hd-pad-v/.37*h,q=cur&&cur.q;x.clearRect(0,0,Wd,Hd);
 if(!IPFIMG){IPFIMG=x.createImageData(Wd,Hd);for(let j=0;j<Hd;j++)for(let i=0;i<Wd;i++){const u=(i-pad)/w*.42,v=(Hd-pad-j)/h*.37,r2=u*u+v*v,D=[2*u/(1+r2),2*v/(1+r2),(1-r2)/(1+r2)];
  if(u<0||v<0||!(D[2]>=D[0]&&D[0]>=D[1]))continue;const col=ORI.ipfColor(D),k=4*(j*Wd+i);IPFIMG.data[k]=col[0]*255;IPFIMG.data[k+1]=col[1]*255;IPFIMG.data[k+2]=col[2]*255;IPFIMG.data[k+3]=255}}
 x.putImageData(IPFIMG,0,0);x.font='600 15px Geist,system-ui,sans-serif';x.fillStyle=getComputedStyle(document.body).color;
 for(const[t,u,v,al]of[['[001]',0,-.02,'left'],['[101]',.414,-.02,'center'],['[111]',.366,.375,'center']]){x.textAlign=al;x.fillText(t,X(u),Y(v)+(v<0?16:-6))}x.textAlign='left';
 const pt=(d,big)=>{const s=d.map(Math.abs).sort((a,b)=>b-a);const u=s[1]/(1+s[0]),v=s[2]/(1+s[0]);x.lineWidth=big?3:1.5;x.strokeStyle='#000';x.fillStyle=big?'transparent':'#000';x.beginPath();x.arc(X(u),Y(v),big?9:4,0,7);big?x.stroke():x.fill();if(big){x.strokeStyle='#fff';x.lineWidth=1.5;x.beginPath();x.arc(X(u),Y(v),11,0,7);x.stroke()}};
 for(const r of SER)if(r.res&&r.res.q.axes&&r.res.q.ok)pt(r.res.q.G[2],false);if(q&&q.axes&&q.ok)pt(q.G[2],true)}
function omap(){const g=$('oMap'),q=cur.q,W=g.clientWidth||420,H=Math.round(W*.86),pad=34,al=S.alim,bl=S.blim,sc=Math.min((W-2*pad)/(2*al),(H-2*pad)/(2*bl)),X=a=>W/2+a*sc,Y=b=>H/2-b*sc;g.setAttribute('viewBox',`0 0 ${W} ${H}`);g.style.height=H+'px';
 let h=`<rect x="${X(-al)}" y="${Y(bl)}" width="${2*al*sc}" height="${2*bl*sc}" fill="var(--well)" stroke="var(--line)"/>`;
 for(let v=-30;v<=30;v+=10){if(Math.abs(v)<=al)h+=`<line x1="${X(v)}" x2="${X(v)}" y1="${Y(bl)}" y2="${Y(-bl)}" stroke="var(--line)" stroke-width=".6"/><text x="${X(v)}" y="${H-10}" text-anchor="middle" font-size="11" fill="var(--soft)">${v}</text>`;if(Math.abs(v)<=bl)h+=`<line x1="${X(-al)}" x2="${X(al)}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)" stroke-width=".6"/><text x="${pad-6}" y="${Y(v)+4}" text-anchor="end" font-size="11" fill="var(--soft)">${v}</text>`}
 h+=`<text x="${W-pad}" y="${H-10}" text-anchor="end" font-size="12" fill="var(--soft)">α (°)</text><text x="${pad-26}" y="${pad-12}" font-size="12" fill="var(--soft)">β (°)</text>`;
 const R=q.plans.filter(p=>p.reachable);
 h+=R.map(p=>{const col=ORI.ipfColor(p.axis).map(v=>Math.round(v*255)),k=q.plans.indexOf(p),tg=p===q.t,low=p.axis.reduce((t,v)=>t+Math.abs(v),0)<5;
  return`<g class="pt" data-k="${k}" tabindex="0" role="button" aria-label="${zname(p.axis)}, stage α ${p.alpha.toFixed(1)}°, β ${p.beta.toFixed(1)}°"><circle cx="${X(p.alpha)}" cy="${Y(p.beta)}" r="${tg?10:low?8:6}" fill="rgb(${col})" stroke="${tg?'var(--acc)':'var(--ink)'}" stroke-width="${tg?3:1}"/><text x="${X(p.alpha)}" y="${Y(p.beta)-12}" text-anchor="middle" font-size="11" fill="var(--ink)">${zshort(p.axis)}</text></g>`}).join('');
 const s0=q.stage0;h+=`<path d="M${X(s0[0])-7} ${Y(s0[1])-7}l14 14M${X(s0[0])-7} ${Y(s0[1])+7}l14 -14" stroke="var(--ink)" stroke-width="2.5"/>`;g.innerHTML=h;
 $('oMapNote').textContent=`${R.length} zone axes within the holder limits of ±${al}° / ±${bl}° (assumed: set them in Instrument settings). × marks the ${q.stageKnown?'recorded stage position':'stage at α = β = 0 (no stage reading)'}. Click an axis to make it the target.`}
$('oMap').onclick=e=>{const g=e.target.closest('[data-k]');const p=g&&cur.q.plans[+g.dataset.k];if(p){setTargetAxis(p.axis);vReset();vShow()}};
$('oMap').onkeydown=e=>{if(e.key==='Enter'||e.key===' '){const g=e.target.closest('[data-k]');if(g){e.preventDefault();g.dispatchEvent(new MouseEvent('click',{bubbles:true}))}}};
function renderOrient(){const q=cur&&cur.q,ok=!!(q&&q.axes&&q.ok);$('oGrid').hidden=!ok;$('oEmpty').hidden=ok;
 if(!ok){$('oEmpty').innerHTML=MODEL!=='axes'?'The orientation view needs the all-zone-axes model. <button id="oUse" class="go">Use all zone axes</button>':!q?'Open a pattern or pick an example first.':q.axes?esc('This pattern has no trusted orientation. '+reasonAxes(q)):'Analysing…';
  if($('oUse'))$('oUse').onclick=()=>setModel('axes');return}
 const e=ORI.euler(q.G),d=q.G[2],t=q.t;VW.U=ORI.mm(ORI.tr(ORI.stage(q.stage0[0],q.stage0[1],axm())),q.G);
 $('oNums').innerHTML=`<dt>Euler angles φ₁ Φ φ₂</dt><dd>${e.map(v=>v.toFixed(2)+'°').join('  ')}</dd><dt>Crystal direction on the beam</dt><dd>[${d.map(v=>v.toFixed(3)).join(' ')}]</dd>`+
  `<dt>Nearest zone axis</dt><dd>${zname(q.near.axis)} ${zfam(q.near.axis)}, ${q.near.angle.toFixed(2)}°</dd><dt>Target</dt><dd>${zname(t.axis)}: α ${f1(t.da)} β ${f1(t.db)}</dd>`+
  `<dt>Target at stage</dt><dd>α ${fs(t.alpha,1)}°, β ${fs(t.beta,1)}°${t.reachable?'':' (out of reach)'}</dd><dt>Match, found by</dt><dd>${q.score.toFixed(2)}, ${esc(q.method)}</dd>`;
 const L=q.plans.filter(p=>p.reachable||p.angle<8).slice(0,40);if(!L.includes(t))L.unshift(t);
 $('oTarget').innerHTML=L.map(p=>`<option value="${q.plans.indexOf(p)}"${p===t?' selected':''}>${zname(p.axis)} ${zfam(p.axis)}, ${p.angle.toFixed(1)}° away${p.reachable?'':' (out of reach)'}</option>`).join('');
 $('oKey').innerHTML=okey();
 $('oList').innerHTML='<thead><tr><th>Zone axis</th><th>Family</th><th class="n">Away</th><th class="n">Stage α</th><th class="n">Stage β</th></tr></thead><tbody>'+q.plans.filter(p=>p.reachable).map(p=>`<tr data-k="${q.plans.indexOf(p)}" class="${p===t?'on':''}" tabindex="0"><td>${zname(p.axis)}</td><td>${zfam(p.axis)}</td><td class="n">${p.angle.toFixed(1)}°</td><td class="n">${fs(p.alpha,1)}°</td><td class="n">${fs(p.beta,1)}°</td></tr>`).join('')+'</tbody>';
 $('oBands').innerHTML='<thead><tr><th>Plane</th><th class="n">From the beam</th><th class="n">Half-width</th></tr></thead><tbody>'+ORI.bands(q.G,125).slice(0,16).map(b=>`<tr><td><i class="sw" style="background:${PCOL[b.fi]}"></i>${hkl(b.plane)} <span class="note">${pname(b.family)}</span></td><td class="n">${b.distance.toFixed(2)}°</td><td class="n">${b.half.toFixed(2)}°</td></tr>`).join('')+'</tbody>';
 ipf();omap();vReset();VW.el=68;VW.az=25;vShow()}
$('oList').onclick=e=>{const r=e.target.closest('tr[data-k]');const p=r&&cur.q.plans[+r.dataset.k];if(p){setTargetAxis(p.axis);vReset();vShow()}};
$('oList').onkeydown=e=>{if(e.key==='Enter'){const r=e.target.closest('tr[data-k]');if(r)r.click()}};
new ResizeObserver(()=>{if(mode==='O'&&cur&&cur.q.axes&&cur.q.ok)omap()}).observe($('oMap'));

// ---------- digital twin for the practice view (section 15) ----------
const trueG=()=>ORI.mm(ORI.stage(P.tru[0],P.tru[1],axm()),P.crystal);
function trueDist(){const G=trueG();return Math.min(...ORI.family(P.fam.split(',').map(Number)).map(z=>Math.acos(Math.min(1,ORI.dot(ORI.unit(z),G[2])))/D2R))}
function truePole(q){const G=trueG();let best=null;for(const z of ORI.family(q.t.axis.map(Math.abs))){const p=ORI.pole(G,z);if(!p)continue;const d=Math.hypot(p.x-q.dx,p.y-q.dy);if(!best||d<best[0])best=[d,p]}return best&&best[1]}
function pTargets(){const sel=$('pTarget'),v=sel.value;sel.innerHTML='<option value="auto">Nearest reachable</option>'+ORI.FAMILIES.map(f=>`<option value="${[...f].sort((a,b)=>a-b).join(',')}">&lt;${f.join('')}&gt;</option>`).join('');if(v)sel.value=v;if(!sel.value)sel.value='auto'}
function syncPracticeTarget(){if(P&&P.axes)$('pTarget').value=P.fam}
async function freshAxes(){autoRun=false;const M=axm(),near=$('pSample').value!=='any',gr=gaussR;let crystal,fam;const want=$('pTarget').value;
 for(let k=0;k<200;k++){if(near)crystal=ORI.mm(ORI.rotation([gr(),gr(),0],1+7*Math.random()),ORI.orientation([1,1,0],360*Math.random()));else crystal=ORI.orientation([gr(),gr(),gr()],360*Math.random());
  const pl=ORI.plan(crystal,0,0,M),fams=[...new Set(pl.filter(p=>p.reachable&&p.angle>(near?.5:4)).map(p=>ORI.famKey(p.axis)))];if(!fams.length)continue;
  fam=want!=='auto'&&fams.includes(want)?want:near&&fams.includes('0,1,1')?'0,1,1':want==='auto'?ORI.famKey(pl.find(p=>p.reachable&&p.angle>(near?.5:4)).axis):fams[Math.floor(Math.random()*fams.length)];break}
 P={axes:true,crystal,fam,tru:[0,0],rd:[0,0],last:[0,0],n:0,hist:[],gain:1,learned:false,expect:null};trail=[];$('pTarget').value=want==='auto'?'auto':fam;
 say(`A new ${near?'sample near [110]':'randomly oriented sample'} is loaded. Target: the nearest reachable ${ORI.familyName(fam.split(',').map(Number))} axis. Move the stage with the pad or the arrow keys, or ask me for the suggested move.`);await shootAxes(null)}
async function shootAxes(guess){busy(true);await frame();const img=ORI.flucam(trueG(),N,N,[N/2,N/2],gaussR),r=await analyseAxes(img,null,{name:'Simulated sample',sim:true,alpha:P.rd[0],beta:P.rd[1]},{guess,uncertainty:false});
 cur=r;const q=cur.q;if(q.ok){const opts=q.plans.filter(p=>ORI.famKey(p.axis)===P.fam);let t=null;
  if(P.expect&&opts.length)t=opts.reduce((b,p)=>{const d=Math.hypot(p.da-P.expect[0],p.db-P.expect[1]);return!b||d<b[0]?[d,p]:b},null)[1];else t=opts.find(p=>p.reachable)||opts[0];
  if(t)pickTarget(q,t.axis)}
 busy(false);if(q.ok)trail.push([q.dx,q.dy]);P.hist.push({n:P.n,t:trueDist(),m:q.ok?q.mis:null});show();conv();$('moves').textContent=`Moves: ${P.n}`;$('help').disabled=!q.ok||q.mis<TARGET}
async function stepAxes(a,b,was,fault){const M=axm(),lim=[M.alim,M.blim];P.expect=was.ok?[was.st.a-a,was.st.b-b*P.gain]:null;
 if(was.ok)P.ref={G:was.G,a:0,b:0};if(P.ref){P.ref.a+=a;P.ref.b+=b*P.gain}   // moves since the last trusted pattern give the tracking guess
 const guess=P.ref?ORI.mm(ORI.stage(P.ref.a,P.ref.b,M),P.ref.G):null;
 [a,b].forEach((d,k)=>{const tg=Math.max(-lim[k],Math.min(lim[k],P.rd[k]+d));d=tg-P.rd[k];if(Math.abs(d)<1e-9)return;P.rd[k]=tg;const sg=Math.sign(d),lost=P.last[k]&&sg!==P.last[k]?.1:0;P.last[k]=sg;P.tru[k]+=sg*Math.max(Math.abs(d)-lost,0)*(k?fault:1)+.05*gaussR()});
 P.n++;await shootAxes(guess)}

// ---------- report ----------
function axesReport(){const q=cur.q,t=q.t,r6=v=>isFinite(v)?+(+v).toFixed(4):null,e=ORI.euler(q.G);
 return{app:'Zone Axis Navigator',model:'all zone axes (Kikuchi_GaAs_all_zone_axes.ipynb)',created:stamp(),pattern:cur.meta.name||null,recorded_tilt:{alpha:cur.meta.alpha??null,beta:cur.meta.beta??null},settings:{...S},
  result:{trusted:q.ok,status:verdictAxes(q).t,reason:q.ok?null:reasonAxes(q),haadf_shadow:q.sh,match_score:r6(q.score),lead:isFinite(q.lead)?r6(q.lead):null,found_by:q.method,
   orientation:q.ok?{euler_bunge_deg:e.map(r6),crystal_direction_on_beam:q.G[2].map(r6),matrix_camera_from_crystal:q.G.map(r=>r.map(r6))}:null,
   fit_repeatability_deg:q.est!==undefined?r6(q.est):null,
   nearest_zone_axis:q.ok?{axis:q.near.axis,family:zfam(q.near.axis),distance_deg:r6(q.near.angle),reachable:q.near.reachable}:null,
   target_zone_axis:q.ok?{axis:t.axis,family:zfam(t.axis),distance_deg:r6(t.angle),reachable:t.reachable,tilt_to_apply_deg:{alpha:r6(t.da),alpha_uncertainty:q.ea!==undefined?r6(q.ea):null,beta:r6(t.db),beta_uncertainty:q.eb!==undefined?r6(q.eb):null,beta_provisional:true},stage_at_axis_deg:{alpha:r6(t.alpha),beta:r6(t.beta)}}:null,
   zone_axes_within_reach:q.ok?q.plans.filter(p=>p.reachable).map(p=>({axis:p.axis,family:zfam(p.axis),distance_deg:r6(p.angle),stage_alpha_deg:r6(p.alpha),stage_beta_deg:r6(p.beta)})):[],
   neural_network:q.cnn?{class_beam_direction:q.cnn.beam.map(r6),probability:r6(q.cnn.prob),distance_from_fit_deg:r6(cnnInfo(q).a)}:null,
   stage_reading_known:q.stageKnown,holder_limits_assumed_deg:{alpha:S.alim,beta:S.blim}}}}

// ---------- model switch ----------
function showModel(){$('mdAxes').setAttribute('aria-pressed',MODEL==='axes');$('md110').setAttribute('aria-pressed',MODEL==='110');$('app').dataset.model=MODEL;
 $('sub').textContent=MODEL==='axes'?'GaAs and AlGaAs, all zone axes, 300 kV':'GaAs and AlGaAs near [110], 300 kV';$('sZh').textContent=MODEL==='axes'?'Zone axis':'From [110]';
 $('tPoles').hidden=MODEL!=='axes';$('dFind').disabled=MODEL==='axes';$('dFind').title=MODEL==='axes'?'Not needed: the all-zone-axes model finds the full orientation, rotation included':''}
async function setModel(m){m=m==='110'?'110':'axes';if(m===MODEL){showModel();return m}MODEL=m;store.set('model',m);showModel();trail=[];
 if(mode==='P'){await fresh()}else if(mode==='A'||mode==='O'){if(!cur||cur.meta.ex!==undefined||cur.meta.sim)await example(cur&&cur.meta.ex!==undefined?cur.meta.ex:ex,true);else if(!cur.meta.sim){busy(true);await frame();const tk=++AX.run,r=await analyseAny(cur.img,cur.img?null:cur.h,cur.meta);if(tk===AX.run)cur=r;busy(false);show()}if(mode==='O')renderOrient()}
 chips();return m}
$('mdAxes').onclick=()=>setModel('axes');$('md110').onclick=()=>setModel('110');
pTargets();$('pSample').onchange=()=>{if(mode==='P')fresh()};$('pTarget').onchange=()=>{if(mode!=='P'||!P||!P.axes)return;const v=$('pTarget').value;if(v==='auto'||!cur||!cur.q.ok){fresh();return}
 const L=cur.q.plans.filter(p=>ORI.famKey(p.axis)===v),t=L.find(p=>p.reachable)||L[0];if(!t){say('This family is not in the list for this sample.');return}P.fam=v;P.expect=null;pickTarget(cur.q,t.axis);trail=[];P.hist.push({n:P.n,t:trueDist(),m:cur.q.mis});show();conv()};
showModel();
if(MODEL==='axes')AXW.warm();
