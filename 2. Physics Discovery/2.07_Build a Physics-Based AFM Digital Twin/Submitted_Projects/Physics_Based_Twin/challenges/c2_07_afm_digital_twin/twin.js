// The tapping mode of twin.py for a web page: same equations, coarser table and time step. make_page.py checks it against twin.py.
const U0=-6.5,U1=6.5,NU=360,NA=110,AMIN=.02,AMAX=130,WW=.15,KT=4.11e-3,tables={};
function tableFor(gap,reach,n=360){ // force averaged over one cycle: attraction, contact, viscosity, loss at touch
 const key=gap+"_"+reach;if(tables[key])return tables[key];const T=new Float64Array(NU*NA*4),c=Float64Array.from({length:n},(_,i)=>Math.cos((i+.5)*Math.PI/n));
 for(let i=0;i<NU;i++){const dm=WW*Math.sinh(U0+(U1-U0)*i/(NU-1));for(let j=0;j<NA;j++){const A=(Math.sqrt(AMIN)+(Math.sqrt(AMAX)-Math.sqrt(AMIN))*j/(NA-1))**2;let a=0,b=0,v=0;
  for(let m=0;m<n;m++){const d=dm+A*(1+c[m]);if(d>gap)a-=c[m]/(6*d*d);else{const s=gap-d,q=Math.sqrt(s);a-=c[m]/(6*gap*gap);b+=s*q*c[m];v+=q*(1-c[m]*c[m])}}
  const o=4*(i*NA+j);T[o]=2*a/n;T[o+1]=2*b/n;T[o+2]=2*v/n;T[o+3]=1/(1+Math.exp(Math.min(60,Math.max(-60,(dm-reach)/.1))))/Math.PI}}
 return tables[key]=T}
const strengths=(p,R,soft)=>[p.H*R,4/3*p.E*soft*Math.sqrt(R),p.eta*1e-9*Math.sqrt(R),p.loss*R/10];
let IC=0,IV=0;
function averaged(T,c,zc,A,w){if(A<AMIN)A=AMIN;let x=(Math.asinh((zc-A)/WW)-U0)/(U1-U0)*(NU-1),y=(Math.sqrt(A)-Math.sqrt(AMIN))/(Math.sqrt(AMAX)-Math.sqrt(AMIN))*(NA-1);x=Math.min(Math.max(x,0),NU-1.001);y=Math.min(Math.max(y,0),NA-1.001);
 const i=x|0,j=y|0,p=x-i,q=y-j,a=(1-p)*(1-q),b=p*(1-q),e=(1-p)*q,d=p*q,o=4*(i*NA+j),o1=o+4*NA,g=k=>a*T[o+k]+b*T[o1+k]+e*T[o+4+k]+d*T[o1+4+k];IC=c[0]*g(0)+c[1]*g(1);IV=c[2]*A*w*g(2)+c[3]/A*g(3)}
let DR=0,DI=0;
function rate(T,c,zc,ar,ai,L){const A=Math.hypot(ar,ai);averaged(T,c,zc,A,L.w);const cr=A>1e-9?ar/A:1,ci=A>1e-9?ai/A:0,fr=IC*cr+IV*ci,fi=IC*ci-IV*cr,nr=L.F0+fr-L.g*ar+L.h*ai,ni=fi-L.g*ai-L.h*ar;DR=ni/(2*L.w*L.m);DI=-nr/(2*L.w*L.m)}
const gauss=()=>Math.sqrt(-2*Math.log(1-Math.random()))*Math.cos(2*Math.PI*Math.random());
function push(d,c,gap){return d>gap?-c[0]/(6*d*d):-c[0]/(6*gap*gap)+c[1]*(gap-d)**1.5}
// One line from left to right with feedback. h: surface already widened by the tip; s: 1 where the sample is soft. Returns one value per pixel (sub points each).
function scanLine(T,lev,h,s,hard,soft,o,sub){const w0=2*Math.PI*lev.f0,w=w0+2*Math.PI*lev.detune,r=w/w0,m=lev.k/(w0*w0),L={w,m,F0:lev.k*o.A0*Math.hypot(1-r*r,r/lev.Q),g:lev.k-m*w*w,h:m*w*w0/lev.Q},ph=Math.atan2(w*w0/lev.Q,w0*w0-w*w);
 let ar=o.A0*Math.cos(ph),ai=-o.A0*Math.sin(ph),dr=ar,di=ai,zi=h[0]+o.Asp+1.5,zp=zi;const n=h.length,ns=Math.max(1,Math.round(o.dwell/o.dt)),dt=o.dwell/ns,pre=Math.ceil(.03/o.dwell),kd=1-Math.exp(-2*Math.PI*o.fd*dt),kp=1-Math.exp(-2*Math.PI*o.fp*dt),sn=o.noise*Math.sqrt(.5/dt),sth=Math.sqrt(KT/lev.k*w0/lev.Q)*Math.sqrt(dt),N=n/sub,out={height:new Float64Array(N),amplitude:new Float64Array(N),phase:new Float64Array(N),force:new Float64Array(N)};
 for(let i=-pre;i<n;i++){const a=Math.max(i,0),h0=h[a],h1=i<0?h0:h[Math.min(a+1,n-1)],c=s[a]?soft:hard;let sz=0,sa=0,sr=0,si=0,sc=0,sA=0;
  for(let j=0;j<ns;j++){const zc=zp-(h0+(h1-h0)*j/ns),A=Math.hypot(ar,ai);averaged(T,c,zc-.02,A,w);const f1=IC;averaged(T,c,zc,A,w);const k=Math.min(40,1+(dt*w/lev.k*Math.abs(f1-IC)/.02|0)),q=dt/k;
   for(let u=0;u<k;u++){rate(T,c,zc,ar,ai,L);const x1=DR,y1=DI;rate(T,c,zc,ar+.5*q*x1,ai+.5*q*y1,L);const x2=DR,y2=DI;rate(T,c,zc,ar+.5*q*x2,ai+.5*q*y2,L);const x3=DR,y3=DI;rate(T,c,zc,ar+q*x3,ai+q*y3,L);ar+=q/6*(x1+2*x2+2*x3+DR);ai+=q/6*(y1+2*y2+2*y3+DI)}
   if(!o.quiet){ar+=sth*gauss();ai+=sth*gauss()}dr+=kd*(ar+(sn?sn*gauss():0)-dr);di+=kd*(ai+(sn?sn*gauss():0)-di);const det=Math.hypot(dr,di);zi+=o.gi*(o.Asp-det)*dt;zp+=kp*(zi-zp);sz+=zp;sa+=det;sr+=ar;si+=ai;sc+=zc;sA+=Math.hypot(ar,ai)}
  if(i>=0){const p=i/sub|0;out.height[p]+=sz/ns/sub;out.amplitude[p]+=sa/ns/sub;let f=Math.atan2(-si,sr)*180/Math.PI;f=((f+90)%360+360)%360-90;out.phase[p]+=f/sub;out.force[p]=Math.max(out.force[p],push((sc-sA)/ns,c,o.P.gap))}}
 return out}
