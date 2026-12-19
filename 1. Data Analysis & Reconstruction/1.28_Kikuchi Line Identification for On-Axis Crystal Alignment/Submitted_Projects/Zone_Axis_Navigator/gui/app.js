// ===== Zone Axis Navigator: application =====
const $=id=>document.getElementById(id);
const dec=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
const N=ENG.N,D2R=Math.PI/180,TARGET=.15;
ENG.setMaster(Float32Array.from(dec(DATA.master),v=>v/255*8-4),DATA.size,DATA.half);

// ---------- settings ----------
const DEF={scale:.3846,probe:30.2,phi:171.7,arot:10.4,asc:.961,...(typeof SOURCES!=='undefined'?SOURCES.instrument:{}),tmax:8,alim:30,blim:30};   // instrument defaults come from gui/sources.json
const LAB={scale:'Camera scale (nm⁻¹ per pixel)',probe:'Beam disc radius (pixels)',phi:'Camera rotation (°)',arot:'α direction in the image (°)',asc:'α scale (measured / stage)',tmax:'Search range (°), [110] model',alim:'α holder limit (°, assumed)',blim:'β holder limit (°, assumed)'};
const store={get(k){try{return JSON.parse(localStorage.getItem('kas.'+k))}catch(e){return null}},set(k,v){try{localStorage.setItem('kas.'+k,JSON.stringify(v))}catch(e){}}};
const S={...DEF,...(store.get('settings')||{})};S.tmax=Math.min(S.tmax,DATA.tmax);
const opt=()=>({K:S.scale*ENG.LAM,R:S.probe,phi:S.phi,tmax:S.tmax});
const SYS=t=>.01+.013*t;                                   // systematic error model, from the benchmark in the manual
const BCOL={'{111}':'#4aa3ff','{220}':'#ffd23c','{004}':'#46d39a','{113}':'#c79bff'};
const PLANES={'{111}':'(11̄1), (11̄1̄)','{220}':'(22̄0)','{004}':'(004)','{113}':'(11̄3), (11̄3̄)'};
const FAM=[...new Map(ENG.BANDS.map(b=>[b.n,b])).values()];

// ---------- formatting ----------
const mn=v=>v<0?'−':'+';
const f1=v=>Math.abs(v)<.05?'0°':mn(v)+Math.abs(v).toFixed(Math.abs(v)<.95?2:1)+'°';
const fa=v=>Math.abs(v).toFixed(Math.abs(v)<.95?2:1)+'°';
const fx=(v,d=2)=>isFinite(v)?(v<0?'−':'')+Math.abs(v).toFixed(d):'–';
const fs=(v,d=2)=>isFinite(v)?mn(v)+Math.abs(v).toFixed(d):'–';
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const wait=ms=>new Promise(r=>setTimeout(r,ms));
const frame=()=>new Promise(r=>{let d=0;const go=()=>{if(!d){d=1;setTimeout(r,0)}};requestAnimationFrame(go);setTimeout(go,60)}); // let the busy badge paint; the timer covers hidden tabs
const stamp=()=>{const d=new Date(),p=n=>String(n).padStart(2,'0');return`${d.getFullYear()}-${p(d.getMonth()+1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`};
const gaussR=()=>{let u=0;while(!u)u=Math.random();return Math.sqrt(-2*Math.log(u))*Math.cos(6.2832*Math.random())};
function download(name,text,type){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([text],{type}));a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),2000)}

// ---------- camera frame <-> stage ----------
const axes=()=>{const a=S.arot*D2R;return{u:[Math.sin(a),Math.cos(a)],v:[Math.cos(a),-Math.sin(a)]}};
const toStage=q=>{const{u,v}=axes();return{a:-(q.dx*u[0]+q.dy*u[1])/S.asc,b:-(q.dx*v[0]+q.dy*v[1])}};
const toCam=(a,b)=>{const r=S.arot*D2R;a*=S.asc;return[a*Math.sin(r)+b*Math.cos(r),a*Math.cos(r)-b*Math.sin(r)]};

// ---------- analysis ----------
function jack(h,q,o){                                       // jackknife over six 60° sectors of the fitted ring
 const p=ENG.pix(2,2*o.R,4*o.R,o.K),ns=6,est=[],sec=p.x.map((x,i)=>Math.min(ns-1,((Math.atan2(p.y[i],x)+Math.PI)/(2*Math.PI)*ns)|0));
 for(let s=0;s<ns;s++){const k=[];for(let i=0;i<p.L;i++)if(sec[i]!==s)k.push(i);
  const sub={x:k.map(i=>p.x[i]),y:k.map(i=>p.y[i]),g:k.map(i=>p.g[i]),n:p.n,c:new Float32Array(p.n),st:p.st,L:k.length,K:p.K};for(const g of sub.g)sub.c[g]++;
  const E=ENG.take(sub,h),B=new Float32Array(sub.L);est.push(ENG.nm(x=>-ENG.ncc(sub,E,x[0],x[1],x[2],B),[q.dx,q.dy,q.phi],[.15,.15,.5])[1])}
 const m=[0,1].map(j=>est.reduce((t,e)=>t+e[j],0)/ns);return[0,1].map(j=>Math.sqrt((ns-1)/ns*est.reduce((t,e)=>t+(e[j]-m[j])**2,0)))}
function finish(q){q.mis=Math.hypot(q.dx,q.dy);q.st=toStage(q);if(q.jk){const{u,v}=axes(),sy=SYS(q.mis),j=q.jk;q.ea=Math.hypot(j[0]*u[0],j[1]*u[1],sy)/S.asc;q.eb=Math.hypot(j[0]*v[0],j[1]*v[1],sy);q.er=Math.hypot(j[0],j[1],sy)}return q}
let METHOD=store.get('method')==='net'?'net':'full';          // full: dictionary search over all tilts; net: the network's guess, then a local fit
const netUnsure=n=>!n||Math.hypot(n.sx,n.sy)>.5;
function netRun(h){try{return CNN.run(h,S.probe)}catch(e){return null}}
function analyse(img,flat,meta){const o=opt(),h=flat||ENG.flatten(img),sh=img?ENG.shadow(img,S.probe):false,net=netRun(h);let q=null;
 if(METHOD==='net'&&!netUnsure(net)){const l=ENG.index(h,{...o,near:[net.dx,net.dy],width:1.6,tmax:Math.max(o.tmax,9.5)});if(l.ncc>.5){q=l;q.via='net'}}
 if(!q){q=ENG.index(h,o);q.via=METHOD==='net'?'full-fallback':'full'}
 q.net=net;q.sh=sh;q.ok=(q.ncc>.5||q.ncc>.35&&q.lead>1.15)&&!sh;if(q.ok)q.jk=jack(h,q,o);return{img,h,q:finish(q),meta:meta||{}}}
const netGap=q=>q.net?Math.hypot(q.net.dx-q.dx,q.net.dy-q.dy):NaN;
function netText(q){const n=q.net;if(!n)return'–';const sg=Math.hypot(n.sx,n.sy);if(sg>.5)return`unsure, ± ${sg.toFixed(1)}°`;if(!q.ok)return`pole ${fa(Math.hypot(n.dx,n.dy))}, ± ${sg.toFixed(2)}°`;return`${netGap(q).toFixed(2)}° off, ± ${sg.toFixed(2)}°`}
const leadText=q=>isFinite(q.lead)?q.lead.toFixed(2)+'×':'– (local fit)';
function verdict(q){if(!q)return{t:'No pattern',c:'#888'};if(q.axes)return verdictAxes(q);if(q.ok)return q.mis<TARGET?{t:'Aligned',c:'var(--ok)',k:'aligned'}:{t:'Pole found',c:'var(--acc)',k:'ok'};return q.sh?{t:'HAADF shadow',c:'var(--bad)',k:'shadow'}:{t:'No trusted answer',c:'var(--bad)',k:'weak'}}
function reason(q){if(q.axes)return reasonAxes(q);if(q.sh)return'The HAADF detector covers the bands. Retract it and record a new pattern.';
 if(q.ncc>.35&&q.lead<=1.15)return`Two different tilts fit almost equally well (lead ${q.lead.toFixed(2)}×). Tilt about 1° in any direction and record again.`;
 if(Math.hypot(q.dx,q.dy)>S.tmax-.6){const n=q.net,far=n&&!netUnsure(n)&&Math.hypot(n.dx,n.dy)>S.tmax-1;return`The best match lies at the edge of the ±${S.tmax}° search range, so the pole is probably farther away. Tilt towards where the strongest bands meet.`+(far&&METHOD!=='net'?` The neural network puts the pole ${fa(Math.hypot(n.dx,n.dy))} away; the search method "network first" can fit it up to 9.5°.`:'')}
 return`The bands are too weak to match the simulation (score ${q.ncc.toFixed(2)}, limit 0.35). Use a thicker area or a longer exposure.`}

// ---------- state ----------
let mode='A',cur=null,ex=0,P=null,step=.5,autoRun=false,trail=[];
const V={bands:true,labels:true,rings:true,clean:true,net:true,poles:true};
const EXC={};
const busy=on=>{$('busy').hidden=!on};

// ---------- drawing ----------
function cross(x,a,b,col,l){x.lineCap='round';for(const[w,c]of[[10,'#000a'],[5,col]]){x.lineWidth=w;x.strokeStyle=c;x.beginPath();x.moveTo(a-l,b);x.lineTo(a+l,b);x.moveTo(a,b-l);x.lineTo(a,b+l);x.stroke()}}
function draw(){const c=$('cv'),x=c.getContext('2d'),W=240,o=(N-W)/2;x.fillStyle='#000';x.fillRect(0,0,c.width,c.height);if(!cur)return;
 const t=document.createElement('canvas');t.width=t.height=W;const g=t.getContext('2d'),d=g.createImageData(W,W),raw=!V.clean&&cur.img;let lo=0,hi=1;if(raw){lo=Math.log(60);hi=Math.log(ENG.pct(cur.img,.998)+60)}
 for(let y=0;y<W;y++)for(let i=0;i<W;i++){const k=(y+o)*N+i+o,v=raw?(Math.log(cur.img[k]+60)-lo)/(hi-lo)*255:(cur.h[k]+2)/4*255,p=4*(y*W+i);d.data[p]=d.data[p+1]=d.data[p+2]=v;d.data[p+3]=255}
 g.putImageData(d,0,0);const s=c.width/W;x.imageSmoothingQuality='high';x.drawImage(t,0,0,c.width,c.width);
 const q=cur.q,K=opt().K,m=c.width/2+s*.5,px=(a,b)=>[m+Math.tan(a*D2R)/K*s,m+Math.tan(b*D2R)/K*s];
 if(V.rings){x.font='500 20px Geist,system-ui,sans-serif';x.lineWidth=1.5;
  for(let k=1;k<=6;k++){const r=Math.tan(k*D2R)/K*s;if(r>c.width*.75)break;x.strokeStyle='#ffffff2e';x.beginPath();x.arc(m,m,r,0,7);x.stroke();const a=-Math.PI*.75,lx=m+r*Math.cos(a),ly=m+r*Math.sin(a);if(lx>20&&ly>50){x.fillStyle='#ffffffa0';x.fillText(k+'°',lx+4,ly-4)}}
  x.setLineDash([10,10]);x.strokeStyle='#ffffff55';for(const r of[2*S.probe*s,4*S.probe*s]){x.beginPath();x.arc(m,m,r,0,7);x.stroke()}x.setLineDash([])}
 if(q.axes){drawAxesOver(x,c,s,m);return}
 if(q.ok&&V.bands){const[X,Y]=px(q.dx,q.dy),C=Math.cos(q.phi*D2R),Z=Math.sin(q.phi*D2R),seen={};x.lineWidth=2.5;x.font='600 24px Geist,system-ui,sans-serif';
  for(const b of ENG.BANDS){const nx=b.x*C-b.y*Z,ny=b.x*Z+b.y*C,w=b.w/K*s;x.strokeStyle=BCOL[b.n];for(const e of[-1,1]){x.beginPath();x.moveTo(X+e*w*nx-2e3*ny,Y+e*w*ny+2e3*nx);x.lineTo(X+e*w*nx+2e3*ny,Y+e*w*ny-2e3*nx);x.stroke()}
   if(!V.labels||seen[b.n])continue;let best=null;for(const e of[-1,1]){let L=0;for(let r=60;r<1400;r+=10){const a=X-e*r*ny,z=Y+e*r*nx;if(a>55&&a<c.width-75&&z>110&&z<c.width-50)L=r}if(!best||L>best[0])best=[L,X-e*L*ny,Y+e*L*nx]}
   if(best[0]>100){seen[b.n]=1;const tw=x.measureText(b.n).width;x.fillStyle='#000c';x.fillRect(best[1]-tw/2-7,best[2]-17,tw+14,34);x.fillStyle=BCOL[b.n];x.fillText(b.n,best[1]-tw/2,best[2]+8)}}}
 if(mode==='P'&&trail.length>1){x.strokeStyle='#ffffffb0';x.lineWidth=3;x.setLineDash([8,8]);x.beginPath();trail.forEach((p,i)=>x[i?'lineTo':'moveTo'](...px(...p)));x.stroke();x.setLineDash([]);for(const p of trail.slice(0,-1)){const[a,b]=px(...p);x.fillStyle='#ffffffb0';x.beginPath();x.arc(a,b,5,0,7);x.fill()}}
 if(mode==='P'&&P&&$('reveal').checked){const[a,b]=px(...toCam(P.a,P.b));x.strokeStyle='#fff';x.lineWidth=3;x.beginPath();x.moveTo(a,b-16);x.lineTo(a+16,b);x.lineTo(a,b+16);x.lineTo(a-16,b);x.closePath();x.stroke()}
 if(V.net&&q.net&&!netUnsure(q.net)){const n=q.net,[a,b]=px(n.dx,n.dy),r=Math.max(16,Math.min(c.width*.4,Math.tan(2*Math.hypot(n.sx,n.sy)*D2R)/K*s));if(a>-r&&b>-r&&a<c.width+r&&b<c.width+r){x.setLineDash([7,6]);for(const[w,col]of[[6,'#000a'],[3,'#c79bff']]){x.lineWidth=w;x.strokeStyle=col;x.beginPath();x.arc(a,b,r,0,7);x.stroke()}x.setLineDash([]);x.fillStyle='#c79bff';x.beginPath();x.arc(a,b,5,0,7);x.fill()}}
 cross(x,m,m,'#2fe0f2',24);
 if(q.ok){const[a,b]=px(q.dx,q.dy);if(a>0&&b>0&&a<c.width&&b<c.width){if(q.er){const r=Math.max(14,Math.tan(2*q.er*D2R)/K*s);x.strokeStyle='#ff4f00';x.lineWidth=2;x.beginPath();x.arc(a,b,r,0,7);x.stroke()}cross(x,a,b,'#ff4f00',26)}
  else{const A=Math.atan2(b-m,a-m),r=m-64,e=[m+r*Math.cos(A),m+r*Math.sin(A)];x.save();x.translate(...e);x.rotate(A);x.fillStyle='#ff4f00';x.strokeStyle='#000';x.lineWidth=3;x.beginPath();x.moveTo(36,0);x.lineTo(-18,-24);x.lineTo(-18,24);x.closePath();x.stroke();x.fill();x.restore();
   const tx=fa(q.mis);x.font='600 24px Geist,system-ui,sans-serif';const tw=x.measureText(tx).width,lx=Math.min(c.width-tw-16,Math.max(16,e[0]-Math.cos(A)*70-tw/2)),ly=Math.min(c.width-16,Math.max(40,e[1]-Math.sin(A)*70+8));x.fillStyle='#000c';x.fillRect(lx-6,ly-24,tw+12,32);x.fillStyle='#ff4f00';x.fillText(tx,lx,ly)}}}

function compass(){const g=$('compass'),q=cur&&cur.q;if(!q||!q.ok){g.innerHTML=`<circle cx="110" cy="110" r="90" fill="none" stroke="var(--line)"/><text x="110" y="115" text-anchor="middle" fill="var(--soft)" font-size="14">no pole</text>`;return}
 const v=mode==='P'?advice():q.st,pa=-q.st.a,pb=-q.st.b,dist=Math.hypot(pa,pb),Rm=[.5,1,2,4,8,16].find(r=>r>=dist*1.15)||16,k=90/Rm,X=110+pa*k,Y=110-pb*k,rings=[Rm/4,Rm/2,Rm];
 let h=rings.map(r=>`<circle cx="110" cy="110" r="${r*k}" fill="none" stroke="var(--line)"/><text x="${110+r*k*.71+3}" y="${110-r*k*.71-3}" fill="var(--soft)" font-size="11">${r}°</text>`).join('');
 h+=`<line x1="14" y1="110" x2="206" y2="110" stroke="var(--line)"/><line x1="110" y1="14" x2="110" y2="206" stroke="var(--line)"/><text x="210" y="106" text-anchor="end" fill="var(--soft)" font-size="12">α+</text><text x="114" y="22" fill="var(--soft)" font-size="12">β+</text>`;
 h+=`<circle cx="110" cy="110" r="${Math.max(2.5,TARGET*k)}" fill="var(--ok)" opacity=".35"/>`;
 if(q.ea)h+=`<ellipse cx="${X}" cy="${Y}" rx="${Math.max(3,q.ea*k*2)}" ry="${Math.max(3,q.eb*k*2)}" fill="#ff4f0033" stroke="#ff4f00"/>`;
 if(dist>=TARGET){const L=Math.hypot(X-110,Y-110),ux=(110-X)/L,uy=(110-Y)/L,ex=110-ux*6,ey=110-uy*6;h+=`<line x1="${X+ux*8}" y1="${Y+uy*8}" x2="${ex}" y2="${ey}" stroke="var(--ink)" stroke-width="2.5"/><path d="M${ex+ux*2} ${ey+uy*2} L${ex-ux*11-uy*6} ${ey-uy*11+ux*6} L${ex-ux*11+uy*6} ${ey-uy*11-ux*6}Z" fill="var(--ink)"/>`}
 h+=`<circle cx="${X}" cy="${Y}" r="6" fill="#ff4f00" stroke="var(--panel)" stroke-width="2"/><circle cx="110" cy="110" r="3" fill="#2fe0f2" stroke="var(--ink)"/>`;g.innerHTML=h}

// ---------- result panel ----------
function advice(){const st=cur.q.st;if(mode!=='P'||!P)return{a:st.a,b:st.b};let a=Math.abs(st.a)<.05?0:st.a,b=Math.abs(st.b)<.05?0:st.b/P.gain;if(!P.learned&&Math.abs(b)>.5)b=Math.sign(b)*.5;return{a,b}}
function show(){const q=cur&&cur.q;if(!q)return;if(mode==='O'){renderOrient();chips();return}if(q.axes)return showAxes();labels110();const vd=verdict(q),ok=q.ok,done=ok&&q.mis<TARGET,v=ok?advice():null;
 $('res').classList.toggle('bad',!ok);$('st').textContent=vd.t;$('st').style.setProperty('--c',vd.c);$('pill').textContent=vd.t+(ok?' · '+fa(q.mis)+' from [110]':'');$('pill').style.setProperty('--c',vd.c);
 $('src').textContent=cur.meta.name||'';
 $('oa').textContent=ok?done?'0°':f1(v.a):'–';$('ob').textContent=ok?done?'0°':f1(v.b):'–';
 $('ea').textContent=ok&&!done&&q.ea?'± '+q.ea.toFixed(2)+'°':'';$('eb').textContent=ok&&!done&&q.eb?'± '+q.eb.toFixed(2)+'°':'';$('prov').hidden=!ok||done||(mode==='P'&&P&&P.learned);
 $('say').textContent=done?'Aligned. The [110] pole is on the beam.':ok?(mode==='P'&&P&&!P.learned&&Math.abs(q.st.b)>.5?`The pole is ${fa(q.mis)} from the beam. Start with a small β test move.`:`The pole is ${fa(q.mis)} from the beam.`):reason(q);
 $('ms').textContent=q.ncc.toFixed(2);$('mb').style.width=Math.max(0,Math.min(100,q.ncc*100))+'%';
 $('kMis').textContent=ok?fa(q.mis):'–';$('kLead').textContent=leadText(q);$('kNet').innerHTML=netText(q).split(', ').map(t=>`<span>${esc(t)}</span>`).join(' ');$('kPhi').textContent=q.phi.toFixed(1)+'°';$('kJack').textContent=q.jk?'± '+Math.hypot(...q.jk).toFixed(3)+'°':'–';
 $('bandlist').innerHTML=ok?FAM.map(b=>`<span><i class="sw" style="background:${BCOL[b.n]}"></i>${b.n} ${(2*b.w*1e3).toFixed(1)} mrad</span>`).join(''):'<span class="note">No bands identified on this pattern.</span>';
 compass();draw();chips()}

// ---------- examples ----------
const EXN=['α −0.77 β +2.88','α −0.82 β +3.29','α +1.34 β +2.02','α −5.18 β +3.29','α −7.91 β +3.29','Aligned','HAADF shadow'];
const exTilt=d=>{const m=d.t.match(/α\s*([−+-]?[\d.]+)°?,\s*β\s*([−+-]?[\d.]+)/),n=s=>parseFloat(s.replace('−','-'));return m?[n(m[1]),n(m[2])]:[NaN,NaN]};
const unq=(s,log)=>Float32Array.from(dec(s),v=>log?40*(Math.exp(v/255*DATA.lmax)-1):v/255*4-2);
function exAnalyse(i){const k=MODEL+i;if(!EXC[k]){const d=DATA.ex[i],a=unq(d.d,d.raw),[al,be]=exTilt(d),meta={name:'Example '+(i+1)+' · '+(EXN[i]||''),alpha:al,beta:be,ex:i};EXC[k]=d.raw?analyseAny(a,null,meta):analyseAny(null,a,meta);EXC[k].catch(()=>delete EXC[k])}return EXC[k]}
async function example(i,quiet){i=Math.max(0,Math.min(DATA.ex.length-1,i));if(mode!=='A'&&mode!=='O')await tab('A',true);ex=i;const tk=++AX.run;busy(true);await frame();const r=await exAnalyse(i);if(tk!==AX.run)return;cur=r.q.axes?{...r,q:pickTarget({...r.q})}:r;busy(false);
 [...$('strip').children].forEach((b,k)=>b.setAttribute('aria-pressed',k===i));const d=DATA.ex[i];$('cap').textContent=d.t+(d.raw?'':' Only the cleaned image is stored for this one.');$('tClean').disabled=!d.raw;show();if(!quiet)summary()}
$('strip').innerHTML=DATA.ex.map((d,i)=>`<button data-i="${i}" aria-label="${esc(d.t)}"><canvas width="80" height="80"></canvas><span>${esc(EXN[i]||'Example '+(i+1))}</span></button>`).join('');
[...$('strip').children].forEach((b,i)=>{const d=DATA.ex[i],a=unq(d.d,d.raw),x=b.firstChild.getContext('2d'),m=x.createImageData(80,80),h=ENG.pct(a,.995);for(let k=0;k<6400;k++){const X=40+3*(k%80),Y=40+3*(k/80|0),v=d.raw?Math.log(a[Y*N+X]+60)/Math.log(h+60)*340-120:(a[Y*N+X]+2)*64;m.data[4*k]=m.data[4*k+1]=m.data[4*k+2]=v;m.data[4*k+3]=255}x.putImageData(m,0,0);b.onclick=()=>example(i)});

// ---------- your own files ----------
function nameTilt(fn){const n=fn.replace(/\.[^.]+$/,'').replace(/^[0-9a-f]{8}-/i,'').toLowerCase().replace(/_/g,' '),m=n.match(/flucam\s*(?:ccd)?\s*([+-]?\d{2,3})\s*([+-]?\d{2,3})(?!\d)/);return m?[+m[1]/100,+m[2]/100]:[NaN,NaN]}
async function readImage(f){const b=await f.arrayBuffer();let w,h,a;
 if(/\.tiff?$/i.test(f.name)){const t=ENG.tiff(b);w=t.w;h=t.h;a=t.a}else{const im=await createImageBitmap(new Blob([b])),c=document.createElement('canvas');w=c.width=im.width;h=c.height=im.height;const x=c.getContext('2d');x.drawImage(im,0,0);const d=x.getImageData(0,0,w,h).data;a=Float32Array.from({length:w*h},(_,i)=>d[4*i]*200)}
 h=Math.min(w,h);a=a.subarray(0,w*h);if(w<240||h<240)throw Error('the image is smaller than 240 pixels');const c=ENG.beam(a,w,h,S.probe,true),s=5e4/ENG.pct(a,.9995);return ENG.crop(a,w,h,c).map(v=>v*s)}
async function openFile(f){if(mode!=='A'&&mode!=='O')await tab('A',true);const tk=++AX.run;busy(true);await frame();
 try{const img=await readImage(f),[al,be]=nameTilt(f.name),r=await analyseAny(img,null,{name:f.name,alpha:al,beta:be});if(tk!==AX.run)return;cur=r;[...$('strip').children].forEach(b=>b.setAttribute('aria-pressed',false));$('cap').textContent=f.name+'. The file stays on your computer.';$('tClean').disabled=false;show();summary()}
 catch(e){say('This file could not be read: '+e.message+'. Use an uncompressed TIFF, a PNG or a JPEG.')}busy(false)}
const openPicker=()=>$('file').click();
$('bOpen').onclick=openPicker;$('file').onchange=e=>{if(e.target.files[0])openFile(e.target.files[0]);e.target.value=''};
for(const t of['dragover','dragleave','drop'])$('view').addEventListener(t,e=>{e.preventDefault();$('view').classList.toggle('drop',t==='dragover');if(t==='drop'&&e.dataTransfer.files[0])openFile(e.dataTransfer.files[0])});

// ---------- view toggles ----------
const TG={bands:'tBands',labels:'tLabels',rings:'tRings',clean:'tClean',net:'tNet',poles:'tPoles'};
function setView(k,on){V[k]=on===undefined?!V[k]:on;$(TG[k]).setAttribute('aria-pressed',V[k]);draw()}
for(const k in TG)$(TG[k]).onclick=()=>setView(k);

// ---------- export ----------
function resultText(){const q=cur&&cur.q;if(!q)return'';if(!q.ok)return`${cur.meta.name||'Pattern'}: no trusted answer. ${reason(q)}`;
 if(q.axes){const t=q.t,e=ORI.euler(q.G);return`${cur.meta.name||'Pattern'}: ${alignText(q)} Tilt to ${zname(t.axis)}: α ${f1(t.da)}${q.ea?' ± '+q.ea.toFixed(2)+'°':''}, β ${f1(t.db)}${q.eb?' ± '+q.eb.toFixed(2)+'°':''} (β provisional). Match ${q.score.toFixed(2)}, ${q.method}. Euler angles ${e.map(v=>v.toFixed(2)).join(', ')}°.`}
 return`${cur.meta.name||'Pattern'}: pole ${fa(q.mis)} from [110]. Tilt α ${f1(q.st.a)} ± ${q.ea.toFixed(2)}°, β ${f1(q.st.b)} ± ${q.eb.toFixed(2)}° (β provisional). Match ${q.ncc.toFixed(2)}, lead ${leadText(q)}.${q.net&&!netUnsure(q.net)?` Neural network: ${netGap(q).toFixed(2)}° from the fit.`:''}`}
async function copyResult(){const t=resultText();try{await navigator.clipboard.writeText(t);return true}catch(e){return false}}
function saveReport(){const q=cur.q;if(q.axes){download('kikuchi_report.json',JSON.stringify(axesReport(),null,2),'application/json');return}const r={app:'Zone Axis Navigator',created:stamp(),pattern:cur.meta.name||null,recorded_tilt:{alpha:cur.meta.alpha??null,beta:cur.meta.beta??null},settings:{...S},
 result:{trusted:q.ok,aligned:q.ok&&q.mis<TARGET,reason:q.ok?null:reason(q),pole_camera_deg:{x:+q.dx.toFixed(4),y:+q.dy.toFixed(4)},distance_from_110_deg:+q.mis.toFixed(4),
 tilt_to_apply_deg:q.ok?{alpha:+q.st.a.toFixed(3),alpha_uncertainty:+q.ea.toFixed(3),beta:+q.st.b.toFixed(3),beta_uncertainty:+q.eb.toFixed(3),beta_provisional:true}:null,
 match_score:+q.ncc.toFixed(4),lead:+q.lead.toFixed(3),camera_rotation_deg:+q.phi.toFixed(2),fit_repeatability_deg:q.jk?q.jk.map(v=>+v.toFixed(4)):null,haadf_shadow:q.sh,search:q.via==='net'?'network guess, then local fit':'full dictionary search',
 neural_network:q.net?{pole_camera_deg:{x:+q.net.dx.toFixed(4),y:+q.net.dy.toFixed(4)},sigma_deg:{x:+q.net.sx.toFixed(4),y:+q.net.sy.toFixed(4)},distance_from_fit_deg:isFinite(netGap(q))?+netGap(q).toFixed(4):null}:null}};
 download('kikuchi_report.json',JSON.stringify(r,null,2),'application/json')}
$('bCopy').onclick=async()=>{const ok=await copyResult();$('bCopy').textContent=ok?'Copied':'Copy failed';setTimeout(()=>$('bCopy').textContent='Copy result',1400)};
$('bReport').onclick=saveReport;

// ---------- practice microscope ----------
async function shoot(){if(P&&P.axes)return shootAxes(null);busy(true);await frame();const[x,y]=toCam(P.a,P.b);cur=analyse(ENG.simulate(x,y,opt(),6,gaussR),null,{name:'Simulated sample',sim:true});busy(false);
 if(cur.q.ok)trail.push([cur.q.dx,cur.q.dy]);P.hist.push({n:P.n,t:Math.hypot(x,y),m:cur.q.ok?cur.q.mis:null});
 show();conv();$('moves').textContent=`Moves: ${P.n}`;$('help').disabled=!cur.q.ok||cur.q.mis<TARGET}
async function fresh(){if(MODEL==='axes')return freshAxes();autoRun=false;const r=1.8+3.2*Math.random(),t=6.2832*Math.random();P={a:r*Math.cos(t),b:r*Math.sin(t),gain:1,learned:false,n:0,hist:[]};trail=[];
 say('A new sample is loaded and it is tilted. Move the stage with the pad or the arrow keys, or ask me for the suggested move.');await shoot()}
async function move(a,b){if(!P||!cur)return;const was=cur.q,w=was.ok?-was.st.b:null,fault=+$('fault').value;
 if(P.axes)await stepAxes(a,b,was,fault);else{if(a)P.a+=a+.03*gaussR();if(b)P.b+=b*fault+.03*gaussR();P.n++;P.a=Math.max(-12,Math.min(12,P.a));P.b=Math.max(-12,Math.min(12,P.b));await shoot()}const q=cur.q;
 if(!q.ok){say(P.axes?'The pattern could not be read after this move. Move back the way you came.':'The pole is out of reach. Move back the way you came.');return}
 if(w!==null&&b&&Math.abs(b)>=(P.learned?.25:.08)){const g=(-q.st.b-w)/b;if(g>.2&&g<8){if(!P.learned||Math.abs(g-P.gain)>.5)say(Math.abs(g-1)<.25?'β moves as expected.':`β moved ${g.toFixed(1)} times as far as requested. I will correct for that.`);P.gain=g;P.learned=true;show()}}
 if(q.mis<TARGET){const best=store.get('best');const nb=!best||P.n<best;if(nb)store.set('best',P.n);$('best').textContent=(nb?P.n:best)+' moves';say(`Aligned after ${P.n} ${P.n===1?'move':'moves'}.${nb?' That is your best so far.':''}`)}else say(`The pole is now ${fa(q.mis)} away.`)}
async function suggested(){if(!cur||!cur.q.ok||cur.q.mis<TARGET)return false;const v=advice();say(`Tilt α ${f1(v.a)}, β ${f1(v.b)}.`,{me:true});await move(v.a,v.b);return true}
async function autoAlign(){if(autoRun){autoRun=false;return}if(mode!=='P')await tab('P');autoRun=true;$('auto').textContent='Stop';say('Auto-align: I measure, tilt, and measure again until the pole is within 0.15°.');
 let retry=0;for(let k=0;k<12&&autoRun;k++){if(!cur.q.ok){if(!(P&&P.axes)||cur.q.sh||retry>=3)break;retry++;say('No trusted answer from this pattern, so I tilt α by 1° and record again.');await move(retry%2?1:-2,0);await wait(500);continue}if(cur.q.mis<TARGET)break;await suggested();await wait(500)}
 if(autoRun&&cur.q.ok&&cur.q.mis>=TARGET)say('I stopped after 12 moves without reaching 0.15°.');autoRun=false;$('auto').textContent='Auto-align'}
function conv(){const g=$('conv'),W=g.clientWidth||320,H=150,L=40,R=10,T=10,B=26;if(!P){g.innerHTML='';return}const n=Math.max(6,P.n),lg=v=>Math.log10(Math.max(.02,v)),y0=lg(.02),y1=lg(10),X=i=>L+(W-L-R)*i/n,Y=v=>T+(H-T-B)*(1-(lg(v)-y0)/(y1-y0));
 let h=[.05,.15,1,5].map(v=>`<line x1="${L}" x2="${W-R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)" ${v===TARGET?'stroke-dasharray="5 4" stroke-width="1.5"':''}/><text x="${L-6}" y="${Y(v)+4}" text-anchor="end" font-size="11" fill="var(--soft)">${v}°</text>`).join('');
 h+=`<text x="${W-R}" y="${Y(TARGET)-5}" text-anchor="end" font-size="11" fill="var(--soft)">target</text><text x="${L}" y="${H-6}" font-size="11" fill="var(--soft)">moves</text>`;
 for(let i=0;i<=n;i++)h+=`<text x="${X(i)}" y="${H-6}" text-anchor="middle" font-size="11" fill="var(--soft)">${i?i:''}</text>`;
 const pts=P.hist.filter(p=>p.m!==null),line=(a,k)=>a.length?`<polyline fill="none" points="${a.map(p=>X(p.n)+','+Y(p[k])).join(' ')}" `:'';
 if($('reveal').checked)h+=line(P.hist,'t')+`stroke="var(--soft)" stroke-width="1.5" stroke-dasharray="3 3"/>`;
 h+=line(pts,'m')+`stroke="#ff4f00" stroke-width="2.5"/>`+pts.map(p=>`<circle cx="${X(p.n)}" cy="${Y(p.m)}" r="4" fill="#ff4f00"/>`).join('');g.innerHTML=h}
new ResizeObserver(conv).observe($('conv'));
$('help').onclick=suggested;$('auto').onclick=autoAlign;$('new').onclick=fresh;$('fault').onchange=fresh;$('reveal').onchange=()=>{draw();conv()};
$('pad').onclick=e=>{const d=e.target.dataset;if(d.a)move(d.a*step,0);if(d.b)move(0,d.b*step)};
const STEPS=[.1,.5,1,3];function setStep(v){step=STEPS.reduce((a,b)=>Math.abs(b-v)<Math.abs(a-v)?b:a);[...$('steps').children].forEach(b=>b.setAttribute('aria-pressed',+b.dataset.s===step))}
$('steps').innerHTML=STEPS.map(v=>`<button data-s="${v}" aria-pressed="${v===step}">${v}°</button>`).join('');$('steps').onclick=e=>{if(e.target.dataset.s)setStep(+e.target.dataset.s)};
$('best').textContent=store.get('best')?store.get('best')+' moves':'–';
document.addEventListener('keydown',e=>{if(e.target.closest('input,select,textarea,dialog'))return;if(e.key==='/'){e.preventDefault();$('q').focus();return}
 if(mode!=='P'||e.altKey||e.ctrlKey||e.metaKey)return;const k={ArrowRight:[1,0],ArrowLeft:[-1,0],ArrowUp:[0,1],ArrowDown:[0,-1]}[e.key];if(k){e.preventDefault();move(k[0]*step,k[1]*step)}});

// ---------- tilt series ----------
const SER=[];let CAL=null;
async function addSeries(list){const n=list.length;for(let k=0;k<n;k++){const it=list[k];$('sProg').textContent=`Analysing ${k+1} of ${n}: ${it.name}`;await frame();
  try{SER.push({name:it.name,alpha:it.alpha,beta:it.beta,res:seriesAxis(await it.run())})}catch(e){SER.push({name:it.name,alpha:it.alpha,beta:it.beta,err:e.message})}renderSeries()}
 $('sProg').textContent=n?`${n} ${n===1?'pattern':'patterns'} analysed.`:'';CAL=calibrate();renderSeries();return n}
const seriesExamples=()=>addSeries(DATA.ex.map((d,i)=>{const[al,be]=exTilt(d);return{name:'Example '+(i+1)+(isFinite(al)?'':' · '+(EXN[i]||'')),alpha:al,beta:be,run:async()=>exAnalyse(i)}}));
const seriesFiles=fl=>addSeries([...fl].map(f=>{const[al,be]=nameTilt(f.name);return{name:f.name,alpha:al,beta:be,run:async()=>analyseAny(await readImage(f),null,{name:f.name,alpha:al,beta:be})}}));
function linefit(P){const n=P.length,ma=P.reduce((t,p)=>t+p.a,0)/n,mx=P.reduce((t,p)=>t+p.x,0)/n,my=P.reduce((t,p)=>t+p.y,0)/n,va=P.reduce((t,p)=>t+(p.a-ma)**2,0),d=[P.reduce((t,p)=>t+(p.a-ma)*(p.x-mx),0)/va,P.reduce((t,p)=>t+(p.a-ma)*(p.y-my),0)/va];return{d,c:[mx-d[0]*ma,my-d[1]*ma]}}
function calibrate(){const g=[],seen=new Set();for(const r of SER){if(!r.res||!r.res.q.ok||!isFinite(r.alpha)||!isFinite(r.beta))continue;const k=r.alpha+','+r.beta;if(!seen.has(k)){seen.add(k);g.push(r)}}
 if(!g.length)return{ok:false,why:'Calibration needs accepted patterns with the stage tilt in their file names.'};
 let best=null;for(const r0 of g){const grp=g.filter(r=>Math.abs(r.beta-r0.beta)<.03),al=grp.map(r=>r.alpha),ptp=Math.max(...al)-Math.min(...al);if(!best||grp.length>best.grp.length||grp.length===best.grp.length&&ptp>best.ptp)best={grp,ptp,b:r0.beta}}
 if(best.grp.length<4||best.ptp<=2)return{ok:false,why:`Calibration needs at least 4 accepted patterns at one β that span more than 2° in α. The largest group so far has ${best.grp.length} at β ${fs(best.b)}°, spanning ${best.ptp.toFixed(2)}° in α.`};
 const pts=best.grp.map(r=>({a:r.alpha,x:r.res.q.dx,y:r.res.q.dy})),f=linefit(pts),L=Math.hypot(...f.d),u=f.d.map(v=>v/L),err=pts.map((p,i)=>{const o=linefit(pts.filter((_,j)=>j!==i)),dd=o.d[0]**2+o.d[1]**2;return((p.x-o.c[0])*o.d[0]+(p.y-o.c[1])*o.d[1])/dd-p.a});
 return{ok:true,n:pts.length,b0:best.b,pts,f,L,arot:Math.atan2(u[0],u[1])/D2R,loo:Math.sqrt(err.reduce((t,e)=>t+e*e,0)/err.length),worst:Math.max(...err.map(Math.abs)),a0:-(f.d[0]*f.c[0]+f.d[1]*f.c[1])/(f.d[0]**2+f.d[1]**2)}}
function renderSeries(){const tb=$('sTab').tBodies[0];$('sEmpty').hidden=SER.length>0;
 tb.innerHTML=SER.map((r,i)=>{const q=r.res&&r.res.q,ok=q&&q.ok;return`<tr data-i="${i}"><td>${esc(r.name)}</td><td class="n">${fs(r.alpha)}</td><td class="n">${fs(r.beta)}</td><td class="n">${ok?(q.axes?zshort(q.t.axis)+' ':'')+q.mis.toFixed(2)+'°':'–'}</td><td class="n">${q?q.ncc.toFixed(2):'–'}</td><td class="n">${ok?fs(q.st.a)+'°':'–'}</td><td class="n">${ok?fs(q.st.b)+'°':'–'}</td><td>${r.err?`<span class="badc">${esc(r.err)}</span>`:ok?'<span class="okc">accepted</span>':`<span class="badc">${q.sh?'HAADF shadow':'rejected'}</span>`}</td></tr>`}).join('');
 splot();const c=CAL;$('sCal').innerHTML=!SER.length?'':!c?'':!c.ok?`<p class="note" style="margin-top:12px">${esc(c.why)}</p>`:
 `<h3 style="margin-top:16px">α calibration from ${c.n} patterns at β ${fs(c.b0)}°</h3><dl class="calres"><dt>α direction</dt><dd>${c.arot.toFixed(1)}° (now ${S.arot}°)</dd><dt>α scale</dt><dd>${c.L.toFixed(3)} (now ${S.asc})</dd><dt>Leave-one-out α error</dt><dd>RMS ${c.loo.toFixed(2)}°, worst ${c.worst.toFixed(2)}°</dd><dt>Zone axis at this β</dt><dd>α ${fs(c.a0)}°</dd></dl><div class="row"><button id="sApply" class="go">Apply calibration</button></div>`;
 if($('sApply'))$('sApply').onclick=applyCal}
function applyCal(){if(!CAL||!CAL.ok)return false;S.arot=+CAL.arot.toFixed(2);S.asc=+CAL.L.toFixed(4);saveSettings();say(`Calibration applied: α direction ${S.arot}°, α scale ${S.asc}.`);return true}
function splot(){const g=$('sPlot'),W=g.clientWidth||400,H=W,acc=SER.filter(r=>r.res),ext=Math.max(3,...acc.map(r=>Math.max(Math.abs(r.res.q.dx),Math.abs(r.res.q.dy))*1.2)),k=(W/2-24)/ext,X=v=>W/2+v*k,Y=v=>H/2+v*k;
 let h=`<rect width="${W}" height="${H}" rx="10" fill="#000"/>`;for(let r=1;r<=ext;r+=ext>6?2:1)h+=`<circle cx="${W/2}" cy="${H/2}" r="${r*k}" fill="none" stroke="#ffffff22"/><text x="${W/2+r*k*.71+3}" y="${H/2-r*k*.71-3}" fill="#ffffff80" font-size="11">${r}°</text>`;
 h+=`<path d="M${W/2-14} ${H/2}h28M${W/2} ${H/2-14}v28" stroke="#2fe0f2" stroke-width="3"/>`;
 if(CAL&&CAL.ok){const as=CAL.pts.map(p=>p.a),lo=Math.min(...as,CAL.a0)-1,hi=Math.max(...as,CAL.a0)+1,p=a=>[X(CAL.f.c[0]+CAL.f.d[0]*a),Y(CAL.f.c[1]+CAL.f.d[1]*a)];h+=`<line x1="${p(lo)[0]}" y1="${p(lo)[1]}" x2="${p(hi)[0]}" y2="${p(hi)[1]}" stroke="#ff4f00" stroke-width="2" stroke-dasharray="6 5"/>`}
 h+=acc.map(r=>{const q=r.res.q,x=X(q.dx),y=Y(q.dy);return q.ok?`<circle cx="${x}" cy="${y}" r="6" fill="#ff4f00" stroke="#000" stroke-width="1.5"/>`+(isFinite(r.alpha)?`<text x="${x+9}" y="${y+4}" font-size="11" fill="#fff">α ${fs(r.alpha)}</text>`:''):`<circle cx="${x}" cy="${y}" r="6" fill="none" stroke="#ff6b5e" stroke-width="2"/>`}).join('');
 h+=`<text x="10" y="${H-10}" font-size="11" fill="#ffffff90">camera frame · cyan = beam · hollow = rejected</text>`;g.innerHTML=h}
new ResizeObserver(splot).observe($('sPlot'));
function seriesCsv(){const head='file,alpha_recorded,beta_recorded,pole_x_deg,pole_y_deg,distance_deg,match,lead,accepted,reason,tilt_alpha,tilt_alpha_unc,tilt_beta,tilt_beta_unc,zone_alpha_predicted,network_x_deg,network_y_deg,network_sigma_deg,model,zone_axis';
 const q_=v=>'"'+String(v).replace(/"/g,'""')+'"',n=(v,d=4)=>isFinite(v)?(+v).toFixed(d):'';
 const rows=SER.map(r=>{const q=r.res&&r.res.q;if(!q)return[q_(r.name),n(r.alpha,2),n(r.beta,2),'','','','','','false',q_(r.err||''),'','','','','','','','','',''].join(',');
  return[q_(r.name),n(r.alpha,2),n(r.beta,2),n(q.dx),n(q.dy),n(q.mis),n(q.ncc),n(q.lead,3),q.ok,q_(q.ok?'':reason(q)),q.ok?n(q.st.a):'',q.ok?n(q.ea):'',q.ok?n(q.st.b):'',q.ok?n(q.eb):'',q.ok&&isFinite(r.alpha)?n(r.alpha+q.st.a):'',q.net?n(q.net.dx):'',q.net?n(q.net.dy):'',q.net?n(Math.hypot(q.net.sx,q.net.sy)):'',q.axes?'all zone axes':'[110]',q.axes&&q.ok?q_(zshort(q.t.axis)):''].join(',')});
 download('kikuchi_tilt_series.csv',[head,...rows].join('\n'),'text/csv')}
$('sAdd').onclick=()=>$('sFile').click();$('sFile').onchange=e=>{if(e.target.files.length)seriesFiles(e.target.files);e.target.value=''};
$('sEx').onclick=seriesExamples;$('sCsv').onclick=()=>SER.length&&seriesCsv();$('sClr').onclick=()=>{SER.length=0;AX.series=null;CAL=null;$('sProg').textContent='';renderSeries()};
$('sTab').onclick=async e=>{const tr=e.target.closest('tr[data-i]');if(!tr)return;const r=SER[+tr.dataset.i];if(!r||!r.res)return;await tab('A',true);cur=r.res;[...$('strip').children].forEach(b=>b.setAttribute('aria-pressed',false));$('cap').textContent=r.name;$('tClean').disabled=!cur.img;show();summary()};

// ---------- settings ----------
$('set').innerHTML=Object.keys(DEF).map(k=>`<label for="s_${k}">${LAB[k]}</label><input id="s_${k}" type="number" step="any">`).join('');
const fillSet=()=>{for(const k in DEF)$('s_'+k).value=S[k];$('sMethod').value=METHOD};
function saveSettings(){S.tmax=Math.min(S.tmax,DATA.tmax);store.set('settings',S);for(const k in EXC)delete EXC[k];scaleOri();fillSet();redo();CAL=SER.length?calibrate():null}
async function redo(){if(!cur)return;if(mode==='P'&&P){if(P.axes)await fresh();else await shoot();return}const tk=++AX.run;busy(true);await frame();const r=cur.meta.ex!==undefined?await exAnalyse(cur.meta.ex):await analyseAny(cur.img,cur.img?null:cur.h,cur.meta);if(tk!==AX.run)return;cur=r;busy(false);show()}
function setSetting(k,v){if(!(k in DEF)||!isFinite(v)||(v<=0&&k!=='arot'))return false;S[k]=v;saveSettings();return true}
function setMethod(m){METHOD=m==='net'?'net':'full';store.set('method',METHOD);saveSettings()}
function resetSettings(){Object.assign(S,DEF);METHOD='full';store.set('method',METHOD);saveSettings()}
async function findRotation(){if(!cur||MODEL==='axes')return null;$('dFind').disabled=true;busy(true);await frame();const q=ENG.index(cur.h,{...opt(),findRot:true});busy(false);$('dFind').disabled=false;
 if(q.ncc>.35&&q.lead>1.15){S.phi=+(((q.phi%180)+180)%180).toFixed(1);saveSettings();return S.phi}return null}
$('bSet').onclick=()=>{fillSet();$('dlg').showModal()};
// light and dark theme: the switch at the top right; until it is used, the page follows the system setting
const darkQ=matchMedia('(prefers-color-scheme: dark)');
function theme(){return document.documentElement.dataset.theme||(darkQ.matches?'dark':'light')}
function showTheme(){const d=theme()==='dark',b=$('bTheme');b.setAttribute('aria-checked',String(d));b.title=d?'Switch to light theme':'Switch to dark theme'}
function setTheme(t){if(t!=='light'&&t!=='dark')t=theme()==='dark'?'light':'dark';document.documentElement.dataset.theme=t;store.set('theme',t);showTheme();return t}
$('bTheme').onclick=()=>setTheme();darkQ.addEventListener('change',showTheme);showTheme();
$('dlg').addEventListener('close',()=>{if($('dlg').returnValue!=='apply')return;for(const k in DEF){const v=parseFloat($('s_'+k).value);if(isFinite(v)&&(v>0||k==='arot'))S[k]=v}METHOD=$('sMethod').value==='net'?'net':'full';store.set('method',METHOD);saveSettings()});
$('dReset').onclick=()=>{Object.assign(S,DEF);fillSet();$('sMethod').value='full'};
$('dFind').onclick=async()=>{const t=$('dFind').textContent;$('dFind').textContent='Searching…';const r=await findRotation();$('dFind').textContent=t;say(r!==null?`Camera rotation found: ${r}°.`:'The rotation could not be found from this pattern. Use one with clear bands close to the zone axis.')};

// ---------- manual ----------
$('toc').innerHTML=MANUAL.map(s=>`<a href="#m-${s.id}" data-m="${s.id}">${esc(s.t)}</a>`).join('');
$('mtext').innerHTML=`<p class="lead">How to read a Kikuchi pattern with this app, what the numbers mean, and how far to trust them.</p>`+MANUAL.map(s=>`<section id="m-${s.id}"><h2>${esc(s.t)}</h2>${s.h}</section>`).join('');
$('bandTable').innerHTML=`<thead><tr><th>Band</th><th>Planes through [110]</th><th class="n">Full width</th><th class="n">in degrees</th></tr></thead><tbody>`+FAM.map(b=>`<tr><td><i class="sw" style="background:${BCOL[b.n]}"></i>${b.n}</td><td>${PLANES[b.n]}</td><td class="n">${(2*b.w*1e3).toFixed(2)} mrad</td><td class="n">${(2*b.w/D2R).toFixed(3)}°</td></tr>`).join('')+'</tbody>';
{const ok=BENCH.filter(b=>b[1]!==null),med=a=>{const s=[...a].sort((x,y)=>x-y),m=s.length>>1;return s.length%2?s[m]:(s[m-1]+s[m])/2},top=.12;
 $('benchBars').innerHTML=[[0,2],[2,4],[4,6],[6,8]].map(([a,b])=>{const e=ok.filter(r=>r[0]>=a&&r[0]<b).map(r=>r[1]);return`<div class="brow"><span>${a}–${b}° off</span><div class="btrack" title="median and worst error"><i style="width:${med(e)/top*100}%"></i><b style="left:${Math.max(...e)/top*100}%"></b></div><span>${med(e).toFixed(3)}° · worst ${Math.max(...e).toFixed(3)}°</span></div>`}).join('')+`<p class="note">Black bar: median error. Orange mark: worst error. ${ok.length} patterns.</p>`;
 const far=BENCH.find(b=>b[1]===null);$('benchSum').innerHTML=`All <b>${ok.length}</b> patterns inside the search range were found with a median error of <b>${med(ok.map(r=>r[1])).toFixed(3)}°</b> and a worst error of <b>${Math.max(...ok.map(r=>r[1])).toFixed(3)}°</b>.`+(far?` The pattern ${far[0].toFixed(2)}° away, beyond the search range, scored ${far[2].toFixed(2)} and was refused.`:'')}
function gotoManual(id){tab('M');const el=id&&document.getElementById('m-'+id);if(el)setTimeout(()=>el.scrollIntoView({behavior:matchMedia('(prefers-reduced-motion:reduce)').matches?'auto':'smooth'}),30)}
document.addEventListener('click',e=>{const a=e.target.closest('a[href^="#m-"]');if(!a)return;e.preventDefault();gotoManual(a.getAttribute('href').slice(3))});
const spy=new IntersectionObserver(es=>{for(const e of es)if(e.isIntersecting){const id=e.target.id.slice(2);[...$('toc').children].forEach(a=>a.classList.toggle('on',a.dataset.m===id))}},{rootMargin:'-20% 0px -70% 0px'});
document.querySelectorAll('#mtext section').forEach(s=>spy.observe(s));

// ---------- tabs ----------
const TABS={A:'tabA',O:'tabO',P:'tabP',S:'tabS',M:'tabM'};
async function tab(m,quiet){if(m!=='P')autoRun=false;const prev=mode;mode=m;$('app').dataset.mode=m;for(const k in TABS)$(TABS[k]).setAttribute('aria-selected',k===m);
 $('series').hidden=m!=='S';$('manual').hidden=m!=='M';$('orient').hidden=m!=='O';$('prac').hidden=m!=='P';$('exs').hidden=m!=='A';if(m!=='O')VW.run++;
 if(m==='P'&&prev!=='P')await fresh();else if((m==='A'||m==='O')&&(prev==='P'||cur&&cur.meta.sim)&&!quiet)await example(ex,true);else if(m==='S'){renderSeries()}
 if(m==='O')renderOrient();if(m==='A'||m==='P')show();chips()}
for(const k in TABS)$(TABS[k]).onclick=()=>tab(k);
