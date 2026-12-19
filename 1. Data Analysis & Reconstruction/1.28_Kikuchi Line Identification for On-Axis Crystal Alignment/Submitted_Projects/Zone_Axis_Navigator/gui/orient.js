// ===== All-zone-axes engine: the method of Kikuchi_GaAs_all_zone_axes.ipynb in plain JavaScript =====
// Orientations are 3x3 matrices G (arrays of rows) with: camera vector = G x crystal vector.
// The beam direction in crystal coordinates is G[2]. Checked against gui/net/axes_ref.py (the notebook's code).
const ORI=(()=>{
const D2R=Math.PI/180,LAMBDA=(kv=>{const V=kv*1e3;return 1.226426/Math.sqrt(V*(1+.97847e-6*V))})(300),LATTICE=.56533;   // nm
let K=20/52*LAMBDA,R=30.2;                                  // radians per camera pixel, disc radius in pixels (instrument settings)
let F=null,FN=0,SOFT=null,DICT=null,CNN=null,NEAR=null;

// ---------- small linear algebra ----------
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const unit=v=>{const n=Math.hypot(v[0],v[1],v[2]);return[v[0]/n,v[1]/n,v[2]/n]};
const mm=(A,B)=>A.map(r=>[0,1,2].map(j=>r[0]*B[0][j]+r[1]*B[1][j]+r[2]*B[2][j]));
const mv=(A,v)=>A.map(r=>r[0]*v[0]+r[1]*v[1]+r[2]*v[2]);
const tr=A=>[0,1,2].map(i=>[A[0][i],A[1][i],A[2][i]]);
function rotation(axis,deg){const[x,y,z]=unit(axis),t=deg*D2R,s=Math.sin(t),c=1-Math.cos(t),X=[[0,-z,y],[z,0,-x],[-y,x,0]],X2=mm(X,X);return[0,1,2].map(i=>[0,1,2].map(j=>(i===j?1:0)+s*X[i][j]+c*X2[i][j]))}
const perms=[[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]],signs=[];for(const a of[1,-1])for(const b of[1,-1])for(const c of[1,-1])signs.push([a,b,c]);
const det=m=>m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1])-m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])+m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]);
const SYMMETRY=[];for(const p of perms)for(const s of signs)SYMMETRY.push([0,1,2].map(i=>[0,1,2].map(j=>j===p[i]?s[i]:0)));
const ROTATIONS=SYMMETRY.filter(m=>det(m)>0);                // the 24 rotations of a cube
function orientation(beam,angle=0){const n=unit(beam),t=Math.abs(n[2])<.9?[0,0,1]:[1,0,0],x=unit(cross(t,n));return mm(rotation([0,0,1],angle),[x,cross(n,x),n])}
const acosd=v=>Math.acos(Math.max(-1,Math.min(1,v)))/D2R;
function misorientation(A,B){const C=mm(tr(B),A);let best=1e9;for(const S of ROTATIONS){let t=0;for(let i=0;i<3;i++)for(let j=0;j<3;j++)t+=S[i][j]*C[j][i];const a=acosd((t-1)/2);if(a<best)best=a}return best}   // trace(A S B^T) = trace(S B^T A)
function beamError(A,B){let best=1e9;for(const S of ROTATIONS){const a=acosd(dot(mm(A,S)[2],B[2]));if(a<best)best=a}return best}

// ---------- zone axes and families ----------
function family(axis){const set=new Map();for(const p of perms)for(const s of signs){const v=[0,1,2].map(i=>axis[p[i]]*s[i]);set.set(v.join(','),v)}
 return[...set.values()].sort((a,b)=>b[0]-a[0]||b[1]-a[1]||b[2]-a[2])}
const FAMILIES=[[0,0,1],[1,1,0],[1,1,1],[1,1,2],[0,1,2],[0,1,3],[1,2,2],[1,1,3],[1,2,3],[1,3,3]];
const ZONES=FAMILIES.flatMap(family),ZONES_UNIT=ZONES.map(unit);
const famKey=a=>a.map(Math.abs).sort((x,y)=>x-y).join(',');
const familyName=axis=>{const f=FAMILIES.find(f=>famKey(f)===famKey(axis));return f?'<'+f.join('')+'>':'<'+axis.map(Math.abs).sort().join('')+'>'};
const name=axis=>'['+axis.map(v=>v<0?'−'+(-v):String(v)).join(' ')+']';

// ---------- master pattern: band brightness for any crystal direction ----------
function setModel(D){const n=D.n,b=Uint8Array.from(atob(D.face),c=>c.charCodeAt(0)),s=(D.hi-D.lo)/255;F=new Float32Array(n*n);FN=n-1;let k=0;
 for(let i=0;i<n;i++)for(let j=0;j<=i;j++){const v=b[k++]*s+D.lo;F[i*n+j]=F[j*n+i]=v}
 CNN=loadCnn(D.cnn);SOFT=null;DICT=null;NEAR=null}
function look(M,d0,d1,d2){const a0=Math.abs(d0),a1=Math.abs(d1),a2=Math.abs(d2);let L,p,q;
 if(a0>=a1&&a0>=a2){L=a0;p=a1;q=a2}else if(a1>=a2){L=a1;p=a2;q=a0}else{L=a2;p=a0;q=a1}
 p/=L;q/=L;const n=FN,x=(p>q?p:q)*n,y=(p>q?q:p)*n;let i=x|0,j=y|0;if(i>n-1)i=n-1;if(j>n-1)j=n-1;const f=x-i,g=y-j,w=n+1,o=i*w+j;
 return(M[o]*(1-f)+M[o+w]*f)*(1-g)+(M[o+1]*(1-f)+M[o+w+1]*f)*g}
const master=d=>look(F,d[0],d[1],d[2]);

// ---------- filters (scipy's gaussian_filter: radius = int(4 sigma + 0.5), mode reflect) ----------
function kernel(s){const r=Math.floor(4*s+.5),k=new Float64Array(2*r+1);let t=0;for(let i=-r;i<=r;i++)t+=k[i+r]=Math.exp(-.5*i*i/(s*s));for(let i=0;i<k.length;i++)k[i]/=t;return k}
const reflect=(i,n)=>{if(n===1)return 0;for(;;){if(i<0)i=-i-1;else if(i>=n)i=2*n-1-i;else return i}};
function gauss1(a,s){const k=kernel(s),r=k.length>>1,n=a.length,o=new Float64Array(n);for(let i=0;i<n;i++){let v=0;for(let j=-r;j<=r;j++)v+=k[j+r]*a[reflect(i+j,n)];o[i]=v}return o}
function gauss2(a,w,h,s){const k=kernel(s),r=k.length>>1,b=new Float32Array(w*h),o=new Float32Array(w*h),ix=new Int32Array(w+2*r),iy=new Int32Array(h+2*r);
 for(let i=0;i<w+2*r;i++)ix[i]=reflect(i-r,w);for(let i=0;i<h+2*r;i++)iy[i]=reflect(i-r,h);
 for(let y=0;y<h;y++){const p=y*w;for(let x=0;x<w;x++){let v=0;for(let j=0;j<k.length;j++)v+=k[j]*a[p+ix[x+j]];b[p+x]=v}}
 for(let y=0;y<h;y++)for(let j=0;j<k.length;j++){const q=iy[y+j]*w,c=k[j],p=y*w;for(let x=0;x<w;x++)o[p+x]+=c*b[q+x]}return o}
function bil(a,w,h,x,y){if(x<0||y<0||x>w-1||y>h-1)return 0;let i=x|0,j=y|0;if(i>w-2)i=w-2;if(j>h-2)j=h-2;const f=x-i,g=y-j,p=j*w+i;return(a[p]*(1-f)+a[p+1]*f)*(1-g)+(a[p+w]*(1-f)+a[p+w+1]*f)*g}
function percentile(a,p){const b=Float64Array.from(a).sort(),x=p/100*(b.length-1),i=Math.floor(x);return i+1<b.length?b[i]+(b[i+1]-b[i])*(x-i):b[i]}

// ---------- pattern clean-up (section 6) ----------
function clean(image,w,h,c){const s=5e4/percentile(image,99.95),a=new Float32Array(w*h);for(let i=0;i<a.length;i++)a[i]=image[i]*s;
 const g=gauss2(a,w,h,1.5),L=new Float32Array(w*h),ring=new Int32Array(w*h);let nr=0;
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){const i=y*w+x;L[i]=Math.log(g[i]+40);ring[i]=Math.floor(Math.sqrt((x-c[0])**2+(y-c[1])**2));if(ring[i]+1>nr)nr=ring[i]+1}
 const cnt=new Float64Array(nr),sum=new Float64Array(nr);for(let i=0;i<L.length;i++){cnt[ring[i]]++;sum[ring[i]]+=L[i]}
 const mean=gauss1(sum.map((v,i)=>v/cnt[i]),2),H=new Float32Array(w*h),sq=new Float64Array(nr);
 for(let i=0;i<H.length;i++){H[i]=L[i]-mean[ring[i]];sq[ring[i]]+=H[i]*H[i]}
 const sd=gauss1(sq.map((v,i)=>Math.sqrt(v/cnt[i])),3),b=gauss2(H,w,h,14);
 for(let i=0;i<H.length;i++)H[i]=Math.max(-2.5,Math.min(2.5,(H[i]-b[i])/(sd[ring[i]]+.03)));return H}
function shadow(image,w,h,c){const u=[],v=[];let mx=0;for(let y=0;y<h;y++)for(let x=0;x<w;x++){const i=y*w+x,r=Math.hypot(x-c[0],y-c[1])/R;if(image[i]>mx)mx=image[i];if(r>1.2&&r<1.5)u.push(image[i]);else if(r>1.8&&r<2.1)v.push(image[i])}
 const med=a=>{const b=Float64Array.from(a).sort(),m=b.length>>1;return b.length?(b.length%2?b[m]:(b[m-1]+b[m])/2):0};return med(u)>25*Math.max(med(v),mx/5e4)}

// ---------- FFT (radix 2, in place) ----------
function fft(re,im,inv){const n=re.length;for(let i=1,j=0;i<n;i++){let b=n>>1;for(;j&b;b>>=1)j^=b;j^=b;if(i<j){let t=re[i];re[i]=re[j];re[j]=t;t=im[i];im[i]=im[j];im[j]=t}}
 for(let len=2;len<=n;len<<=1){const a=(inv?2:-2)*Math.PI/len,wr=Math.cos(a),wi=Math.sin(a);for(let i=0;i<n;i+=len){let cr=1,ci=0;for(let j=0;j<len>>1;j++){const p=i+j,q=p+(len>>1),xr=re[q]*cr-im[q]*ci,xi=re[q]*ci+im[q]*cr;re[q]=re[p]-xr;im[q]=im[p]-xi;re[p]+=xr;im[p]+=xi;const t=cr*wr-ci*wi;ci=cr*wi+ci*wr;cr=t}}}}

// ---------- dictionary of all beam directions (section 6) ----------
function allBeamDirections(step){const n=Math.floor(4*Math.PI/(step*D2R)**2),out=[],g=Math.PI*(3-Math.sqrt(5));
 for(let k=0;k<n;k++){const i=k+.5,z=1-2*i/n,p=i*g,r=Math.sqrt(1-z*z),d=[z,r*Math.cos(p),r*Math.sin(p)];if(d[0]>=d[1]-1e-3&&d[1]>=Math.abs(d[2])-1e-3)out.push(d)}return out}
const NA=256,NF=96;
function spectrum(vals,nr,wt,out,o){const re=new Float64Array(NA),im=new Float64Array(NA),P=new Float64Array(nr*NA);let ss=0;
 for(let r=0;r<nr;r++){let m=0;for(let a=0;a<NA;a++)m+=vals[r*NA+a];m/=NA;for(let a=0;a<NA;a++){const v=(vals[r*NA+a]-m)*wt[r];P[r*NA+a]=v;ss+=v*v}}
 const s=1/Math.sqrt(ss);for(let r=0;r<nr;r++){for(let a=0;a<NA;a++){re[a]=P[r*NA+a]*s;im[a]=0}fft(re,im,false);for(let f=0;f<NF;f++){out[o+2*(r*NF+f)]=re[f];out[o+2*(r*NF+f)+1]=im[f]}}}
function dictionary(){if(DICT)return DICT;const t0=Date.now();
 if(!SOFT){const n=FN+1;SOFT=gauss2(F,n,n,3*K*FN*1.35)}
 const rings=[];for(let r=2*R+2;r<4*R;r+=5)rings.push(r);const nr=rings.length,mr=rings.reduce((t,v)=>t+v,0)/nr,wt=rings.map(r=>Math.sqrt(r/mr));
 const rx=new Float64Array(nr*NA),ry=new Float64Array(nr*NA);for(let r=0;r<nr;r++)for(let a=0;a<NA;a++){const t=2*Math.PI*a/NA;rx[r*NA+a]=rings[r]*Math.cos(t);ry[r*NA+a]=rings[r]*Math.sin(t)}
 const beams=allBeamDirections(.42),base=beams.map(b=>orientation(b)),L=nr*NF*2,spectra=new Float32Array(beams.length*L),vals=new Float64Array(nr*NA);
 beams.forEach((b,k)=>{const G=base[k];for(let p=0;p<nr*NA;p++){const x=rx[p]*K,y=ry[p]*K;vals[p]=look(SOFT,x*G[0][0]+y*G[1][0]+G[2][0],x*G[0][1]+y*G[1][1]+G[2][1],x*G[0][2]+y*G[1][2]+G[2][2])}spectrum(vals,nr,wt,spectra,k*L)});
 DICT={rings,nr,wt,rx,ry,beams,base,spectra,L,ms:Date.now()-t0};return DICT}
function correlation(H,w,h,c,subset){const D=dictionary(),Hs=gauss2(H,w,h,3),vals=new Float64Array(D.nr*NA);for(let p=0;p<vals.length;p++)vals[p]=bil(Hs,w,h,c[0]+D.rx[p],c[1]+D.ry[p]);
 const q=new Float64Array(D.L);spectrum(vals,D.nr,D.wt,q,0);const rows=subset||D.beams.map((_,i)=>i),best=new Float64Array(rows.length),shift=new Int32Array(rows.length),re=new Float64Array(NA),im=new Float64Array(NA);
 rows.forEach((d,k)=>{re.fill(0);im.fill(0);const o=d*D.L;for(let f=1;f<NF;f++){let xr=0,xi=0;for(let r=0;r<D.nr;r++){const i=2*(r*NF+f),ar=D.spectra[o+i],ai=D.spectra[o+i+1],br=q[i],bi=q[i+1];xr+=ar*br+ai*bi;xi+=ar*bi-ai*br}
   re[f]=xr;im[f]=xi;re[NA-f]=xr;im[NA-f]=-xi}fft(re,im,true);let m=-1e9,s=0;for(let a=0;a<NA;a++)if(re[a]>m){m=re[a];s=a}best[k]=m/NA;shift[k]=s});
 return{rows,best,shift}}
function candidates(H,w,h,c,number,subset){const D=dictionary(),{rows,best,shift}=correlation(H,w,h,c,subset),order=[...best.keys()].sort((a,b)=>best[b]-best[a]),found=[];
 for(const k of order.slice(0,number*4)){const G=mm(rotation([0,0,1],360*shift[k]/NA),D.base[rows[k]]);if(found.every(o=>misorientation(G,o)>1.1))found.push(G);if(found.length>=number)break}return found}

// ---------- CNN for all orientations (section 7), batch norm folded into the convolutions ----------
function half(u16){const o=new Float32Array(u16.length);for(let i=0;i<u16.length;i++){const h=u16[i],s=h&0x8000?-1:1,e=(h>>10)&31,m=h&1023;o[i]=s*(e===0?m*2**-24:e===31?(m?NaN:Infinity):(1+m/1024)*2**(e-15))}return o}
function loadCnn(layers){return layers.map(l=>{const b=Uint8Array.from(atob(l.w),c=>c.charCodeAt(0));let w;
 if(l.bits===16)w=half(new Uint16Array(b.buffer,b.byteOffset,b.length>>1));else{const q=new Int8Array(b.buffer),per=q.length/l.o;w=new Float32Array(q.length);for(let i=0;i<q.length;i++)w[i]=q[i]*l.scale[(i/per)|0]}
 return{...l,w,b:Float32Array.from(l.b)}})}
function erf(x){const s=x<0?-1:1;x=Math.abs(x);const t=1/(1+.5*x),y=1-t*Math.exp(-x*x-1.26551223+t*(1.00002368+t*(.37409196+t*(.09678418+t*(-.18628806+t*(.27886807+t*(-1.13520398+t*(1.48851587+t*(-.82215223+t*.17087277)))))))));return s*y}
const gelu=x=>.5*x*(1+erf(x/Math.SQRT2));
function conv(x,C,Hh,W,l){const[kh,kw]=l.k,[sh,sw]=l.s,ph=kh>>1,pw=kw>>1,Ho=Math.floor((Hh+2*ph-kh)/sh)+1,Wo=Math.floor((W+2*pw-kw)/sw)+1,O=l.o,y=new Float32Array(O*Ho*Wo),wa=new Int32Array(Wo*kw);
 for(let ox=0;ox<Wo;ox++)for(let j=0;j<kw;j++)wa[ox*kw+j]=((ox*sw+j-pw)%W+W)%W;           // circular along the angle
 const col=new Float32Array(C*kh*kw);
 for(let oy=0;oy<Ho;oy++)for(let ox=0;ox<Wo;ox++){let p=0;for(let c=0;c<C;c++)for(let i=0;i<kh;i++){const yy=oy*sh+i-ph,ok=yy>=0&&yy<Hh,base=(c*Hh+yy)*W;for(let j=0;j<kw;j++)col[p++]=ok?x[base+wa[ox*kw+j]]:0}
  for(let o=0;o<O;o++){let v=l.b[o];const wo=o*col.length;for(let q=0;q<col.length;q++)v+=l.w[wo+q]*col[q];y[(o*Ho+oy)*Wo+ox]=gelu(v)}}
 return{y,C:O,H:Ho,W:Wo}}
function cnnForward(input){let x=input,C=1,Hh=24,W=NA;for(const l of CNN.filter(l=>!l.fc)){const r=conv(x,C,Hh,W,l);x=r.y;C=r.C;Hh=r.H;W=r.W}
 const z=new Float32Array(2*C);for(let c=0;c<C;c++){let mx=-1e30,s=0;for(let a=0;a<W;a++){let m=0;for(let i=0;i<Hh;i++)m+=x[(c*Hh+i)*W+a];m/=Hh;if(m>mx)mx=m;s+=m}z[c]=mx;z[C+c]=s/W}
 let v=z;for(const[k,l]of CNN.filter(l=>l.fc).entries()){const o=new Float32Array(l.o);for(let i=0;i<l.o;i++){let t=l.b[i];const r=i*l.i;for(let j=0;j<l.i;j++)t+=l.w[r+j]*v[j];o[i]=k===0?gelu(t):t}v=o}return v}
const CLASS_BEAMS=allBeamDirections(2.5),NR=24;
function cnnInput(H,w,h,c){const P=new Float32Array(NR*NA);for(let r=0;r<NR;r++){const rr=2*R+2+(4*R-2*R-2)*r/(NR-1);let m=0;for(let a=0;a<NA;a++){const t=2*Math.PI*a/NA,v=bil(H,w,h,c[0]+rr*Math.cos(t),c[1]+rr*Math.sin(t));P[r*NA+a]=v;m+=v}m/=NA;for(let a=0;a<NA;a++)P[r*NA+a]-=m}
 let s=0;for(const v of P)s+=v*v;s=Math.sqrt(s/(P.length-1));for(let i=0;i<P.length;i++)P[i]/=s;return P}
function nearClass(){if(NEAR)return NEAR;const D=dictionary(),c22=Math.cos(2.2*D2R),sym=CLASS_BEAMS.map(v=>ROTATIONS.map(S=>[0,1,2].map(j=>v[0]*S[0][j]+v[1]*S[1][j]+v[2]*S[2][j])));
 NEAR=sym.map(vs=>{const out=[];D.beams.forEach((b,i)=>{for(const v of vs)if(dot(b,v)>c22){out.push(i);break}});return out});return NEAR}
function cnn(H,w,h,c,best=12){const z=cnnForward(cnnInput(H,w,h,c)),mx=Math.max(...z),p=Array.from(z,v=>Math.exp(v-mx)),t=p.reduce((a,b)=>a+b,0),prob=p.map(v=>v/t),
 chosen=[...prob.keys()].sort((a,b)=>prob[b]-prob[a]).slice(0,best),near=nearClass(),set=new Set();for(const k of chosen)for(const i of near[k])set.add(i);
 return{subset:[...set].sort((a,b)=>a-b),beam:CLASS_BEAMS[chosen[0]],prob:prob[chosen[0]],top:chosen.slice(0,3).map(k=>({beam:CLASS_BEAMS[k],p:prob[k]}))}}

// ---------- fit of the full orientation (section 8) ----------
function pixels(step,leave){const n=Math.floor(Math.floor(4*R)/step)*step,x=[],y=[],ring=[],rr=[];
 for(let Y=-n;Y<=n;Y+=step)for(let X=-n;X<=n;X+=step){const r=Math.hypot(X,Y);if(!(r>2*R&&r<4*R))continue;if(leave!==undefined&&Math.floor(((Math.atan2(Y,X)/D2R+405)%360)/90)===leave)continue;x.push(X);y.push(Y);rr.push(r);ring.push(Math.floor((r-2*R)/8))}
 const L=x.length,nr=Math.max(...ring)+1,count=new Float64Array(nr);for(const g of ring)count[g]++;
 const ray=s=>{const a=new Float64Array(2*L);for(let i=0;i<L;i++){const f=(1+s/rr[i])*K;a[2*i]=x[i]*f;a[2*i+1]=y[i]*f}return a};
 return{x:Float64Array.from(x),y:Float64Array.from(y),ring:Int32Array.from(ring),count,nr,L,rays:ray(0),outer:ray(3),inner:ray(-3),b:new Float64Array(L),e:new Float64Array(L)}}
function normalise(p,v){const m=new Float64Array(p.nr);for(let i=0;i<p.L;i++)m[p.ring[i]]+=v[i];for(let i=0;i<p.nr;i++)m[i]/=p.count[i];let s=0;for(let i=0;i<p.L;i++){v[i]-=m[p.ring[i]];s+=v[i]*v[i]}s=1/Math.sqrt(s);for(let i=0;i<p.L;i++)v[i]*=s;return v}
function lookRays(r,i,G){const x=r[2*i],y=r[2*i+1];return look(F,x*G[0][0]+y*G[1][0]+G[2][0],x*G[0][1]+y*G[1][1]+G[2][1],x*G[0][2]+y*G[1][2]+G[2][2])}
function match(G,measured,p){const b=p.b,e=p.e;for(let i=0;i<p.L;i++){b[i]=lookRays(p.rays,i,G);e[i]=lookRays(p.outer,i,G)-lookRays(p.inner,i,G)}normalise(p,b);normalise(p,e);
 let a=0,bb=0,c=0;for(let i=0;i<p.L;i++){a+=b[i]*measured[i];bb+=e[i]*measured[i];c+=b[i]*e[i]}return a>0?Math.sqrt(Math.max((a*a-2*a*bb*c+bb*bb)/(1-c*c+1e-6),0)):0}
function neldermead(f,sim,xatol,fatol,maxiter){const N=sim[0].length;let fs=sim.map(f);const sort=()=>{const o=fs.map((v,i)=>i).sort((a,b)=>fs[a]-fs[b]||a-b);sim=o.map(i=>sim[i]);fs=o.map(i=>fs[i])};sort();
 for(let it=1;it<maxiter;it++){let dx=0,df=0;for(let k=1;k<=N;k++){df=Math.max(df,Math.abs(fs[0]-fs[k]));for(let j=0;j<N;j++)dx=Math.max(dx,Math.abs(sim[k][j]-sim[0][j]))}if(dx<=xatol&&df<=fatol)break;
  const xb=new Array(N).fill(0);for(let k=0;k<N;k++)for(let j=0;j<N;j++)xb[j]+=sim[k][j]/N;const w=sim[N],pt=c=>xb.map((v,j)=>(1+c)*v-c*w[j]);
  const xr=pt(1),fr=f(xr);let shrink=false;
  if(fr<fs[0]){const xe=pt(2),fe=f(xe);if(fe<fr){sim[N]=xe;fs[N]=fe}else{sim[N]=xr;fs[N]=fr}}
  else if(fr<fs[N-1]){sim[N]=xr;fs[N]=fr}
  else if(fr<fs[N]){const xc=pt(.5),fc=f(xc);if(fc<=fr){sim[N]=xc;fs[N]=fc}else shrink=true}
  else{const xc=xb.map((v,j)=>.5*v+.5*w[j]),fc=f(xc);if(fc<fs[N]){sim[N]=xc;fs[N]=fc}else shrink=true}
  if(shrink)for(let k=1;k<=N;k++){sim[k]=sim[k].map((v,j)=>sim[0][j]+.5*(v-sim[0][j]));fs[k]=f(sim[k])}
  sort()}return{x:sim[0],fun:fs[0]}}
const RX=a=>rotation([1,0,0],a),RY=a=>rotation([0,1,0],a),RZ=a=>rotation([0,0,1],a);
function fit(G,measured,p,size=.25){const turn=q=>mm(mm(mm(RX(q[0]),RY(q[1])),RZ(3*q[2])),G);let best=null;
 for(const s of size<.2?[-.05,.05]:[0]){const st=[s,s,0],simplex=[[0,0,0],[1,0,0],[0,1,0],[0,0,1.5]].map(r=>r.map((v,j)=>st[j]+size*v)),r=neldermead(q=>-match(turn(q),measured,p),simplex,.001,1e-6,250);if(!best||r.fun<best.fun)best=r}
 return[turn(best.x),-best.fun]}
let FINE,COARSE,SECTORS;const setPixels=()=>{FINE=pixels(2);COARSE=pixels(4);SECTORS=[0,1,2,3].map(k=>pixels(3,k))};setPixels();
function sample(H,w,h,c,p){const v=new Float64Array(p.L);for(let i=0;i<p.L;i++)v[i]=bil(H,w,h,c[0]+p.x[i],c[1]+p.y[i]);return normalise(p,v)}
const TWINS=[[1,1,1],[-1,1,1],[1,-1,1],[1,1,-1]].map(v=>rotation(v,60));

function read(H,w,h,c,o={}){const fine=sample(H,w,h,c,FINE),coarse=sample(H,w,h,c,COARSE),useCnn=o.cnn!==false;let method='CNN + fit';
 let trk=null;if(o.guess){trk=fit(fit(o.guess,coarse,COARSE,.4)[0],fine,FINE,.1);if(trk[1]>.6)return finish({G:trk[0],score:trk[1],lead:Infinity,others:[],method:'tracking',accepted:true},H,w,h,c,o)}
 const search=(subset,number)=>{const rough=candidates(H,w,h,c,number,subset).map(G=>fit(G,coarse,COARSE)).sort((a,b)=>b[1]-a[1]);
  let fin=rough.slice(0,4).map(([G])=>fit(G,fine,FINE,.1)).sort((a,b)=>b[1]-a[1]);fin=fin.concat(TWINS.map(T=>fit(mm(fin[0][0],T),fine,FINE,.1))).sort((a,b)=>b[1]-a[1]);
  const[G,score]=fin[0],rest=fin.slice(1).concat(rough.slice(4)).filter(t=>misorientation(t[0],G)>1.5),lead=score/Math.max(Math.max(0,...rest.map(t=>t[1])),1e-6);
  return{G,score,lead,others:rest.filter(t=>t[1]>.93*score).map(t=>t[0]),accepted:score>.6||score>.45&&lead>1.08}};
 let res=null,net=null;if(useCnn){net=cnn(H,w,h,c);res=search(net.subset,10)}
 if(!res||!res.accepted){const full=search(null,40);method=!useCnn||full.score>res.score+.005?'full search':method;if(method==='full search')res=full}
 // Studio addition (not in the notebook): near a symmetric zone axis two orientations can fit almost equally well.
 // When the stage move predicts one of them (o.guess) and it fits as well as the best, the move settles the choice.
 if(!res.accepted&&trk&&trk[1]>.45&&trk[1]>=res.score-.01){const lead=trk[1]/Math.max(1e-6,...[[res.G,res.score]].concat(res.others.map(G=>[G,0])).filter(t=>misorientation(t[0],trk[0])>1.5).map(t=>t[1]));
  res={G:trk[0],score:trk[1],lead,others:[],accepted:true};method='tracking (the stage move settles an ambiguity)'}
 res.method=method;res.cnn=net;return finish(res,H,w,h,c,o)}
function finish(res,H,w,h,c,o){res.variants=o.uncertainty===false?[]:SECTORS.map(p=>fit(res.G,sample(H,w,h,c,p),p,.1)[0]);return res}
const spread=v=>{const m=v.reduce((a,b)=>a+b,0)/v.length;return Math.sqrt(3/4*v.reduce((t,x)=>t+(x-m)**2,0))};

// ---------- stage geometry (double tilt, beta carried by alpha) and the tilt plan ----------
function stageAxes(dir){const a=dir*D2R,ma=[Math.sin(a),Math.cos(a),0],mb=[Math.cos(a),-Math.sin(a),0],z=[0,0,1];return[cross(z,ma),cross(z,mb)]}
function stage(alpha,beta,m){const[wa,wb]=stageAxes(m.dir);return mm(rotation(wa,alpha*m.gain),rotation(wb,beta))}
function plan(G,alpha,beta,m,fam){const crystal=mm(tr(stage(alpha,beta,m)),G),[wa,wb]=stageAxes(m.dir),h=cross(wa,wb)[2],out=[];
 ZONES.forEach((z,k)=>{if(fam&&famKey(z)!==famKey(fam))return;const n=ZONES_UNIT[k],v=mv(crystal,n);let best=null;
  for(const ht of[0,180]){let b=Math.atan2(-dot(v,wa)*h,v[2])/D2R+ht;const q=mv(rotation(wb,b),v);let a=Math.atan2(dot(q,wb)*h,q[2])/D2R;a=((a+180)%360+360)%360-180;b=((b+180)%360+360)%360-180;
   if(mv(mm(rotation(wa,a),rotation(wb,b)),v)[2]>.999999){a/=m.gain;const cost=Math.abs(a-alpha)+Math.abs(b-beta);if(!best||cost<best[0])best=[cost,a,b]}}
  if(best)out.push({axis:z,alpha:best[1],beta:best[2],da:best[1]-alpha,db:best[2]-beta,angle:acosd(dot(n,G[2])),reachable:Math.abs(best[1])<=m.alim&&Math.abs(best[2])<=m.blim})});
 return out.sort((a,b)=>a.angle-b.angle)}
// pole of a crystal axis in the camera: offset from the beam in degrees (tan mapping, as in the [110] view)
function pole(G,axis){const v=mv(G,unit(axis));return v[2]>0?{x:Math.atan(v[0]/v[2])/D2R,y:Math.atan(v[1]/v[2])/D2R,px:[v[0]/v[2]/K,v[1]/v[2]/K]}:null}

// ---------- Kikuchi bands (section 10) ----------
const PLANES=[[1,1,1],[2,2,0],[0,0,4],[1,1,3],[2,2,4]];
const lexNeg=v=>v[0]<0||v[0]===0&&(v[1]<0||v[1]===0&&v[2]<0);
function bands(G,width=125){const out=[];PLANES.forEach((pl,fi)=>{for(const hh of family(pl)){if(lexNeg(hh))continue;const n=mv(G,unit(hh)),side=Math.hypot(n[0],n[1]),bragg=Math.asin(LAMBDA*Math.hypot(...hh)/(2*LATTICE));
  if(side>.3&&Math.abs(n[2]/side)/K<width)out.push({plane:hh,family:pl,fi,normal:n,side,distance:Math.asin(Math.abs(n[2]))/D2R,half:bragg/D2R})}});
 return out.sort((a,b)=>a.fi-b.fi||a.distance-b.distance)}

// ---------- orientation descriptions (section 12) ----------
function euler(G){const g=tr(G),Phi=Math.acos(Math.max(-1,Math.min(1,g[2][2]))),m=v=>(v/D2R%360+360)%360;
 if(Math.sin(Phi)<1e-6)return[m(Math.atan2(g[0][1],g[0][0])),Phi/D2R,0];return[m(Math.atan2(g[2][0],-g[2][1])),Phi/D2R,m(Math.atan2(g[0][2],g[1][2]))]}
function ipfColor(d){const s=d.map(Math.abs).sort((a,b)=>b-a),n=Math.hypot(...s),[a,b,c]=s.map(v=>v/n),rgb=[a-b,(b-c)*Math.SQRT2,c*Math.sqrt(3)],mx=Math.max(...rgb);return rgb.map(v=>Math.sqrt(Math.max(0,Math.min(1,v/mx))))}

// ---------- digital twin: FluCam image from the master pattern (section 15) ----------
function flucam(G,w,h,c,rnd,contrast=.10,noise=8){const a=new Float32Array(w*h),g=G;
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){const X=(x-c[0])*K,Y=(y-c[1])*K,r=Math.hypot(x-c[0],y-c[1]),b=look(F,X*g[0][0]+Y*g[1][0]+g[2][0],X*g[0][1]+Y*g[1][1]+g[2][1],X*g[0][2]+Y*g[1][2]+g[2][2]);
  a[y*w+x]=20000*(r<R)+3000*Math.exp(-Math.max(r-R,0)/24)*(1+contrast*b)+20}
 const s=gauss2(a,w,h,.8);for(let i=0;i<s.length;i++)s[i]=Math.max(0,s[i]+rnd()*noise*Math.sqrt(a[i]));return s}

return{setModel,setScale(k,r){if(k!==K||r!==R){K=k;R=r;setPixels();SOFT=null;DICT=null;NEAR=null}},ready:()=>!!F,dictionary,candidates,cnn,cnnInput,cnnForward,read,fit,match,sample,clean,shadow,plan,stage,stageAxes,pole,bands,euler,ipfColor,flucam,
 rotation,orientation,misorientation,beamError,mm,mv,tr,unit,dot,cross,spread,family,familyName,name,famKey,ZONES,FAMILIES,ROTATIONS,CLASS_BEAMS,master,allBeamDirections,percentile,gauss2,
 get K(){return K},get R(){return R},LAMBDA,LATTICE,D2R}})();
if(typeof module!=='undefined')module.exports=ORI;
