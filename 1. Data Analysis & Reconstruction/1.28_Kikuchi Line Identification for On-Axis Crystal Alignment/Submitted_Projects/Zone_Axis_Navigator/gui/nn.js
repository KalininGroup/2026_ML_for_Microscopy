// ===== Neural network of the notebook (section 5), running in the browser =====
// A small CNN reads the pole position and its own uncertainty from the ring between 2 and 4 disc radii.
// Weights: netw.js (exported from kikuchi_cnn.pt by gui/net/export_net.py, batch norm folded in).
const CNN=(()=>{let L=null;const M=NETW.meta,NP=M.np;
 const b64=s=>{const b=atob(s),u=new Uint8Array(b.length);for(let i=0;i<b.length;i++)u[i]=b.charCodeAt(i);return u.buffer};
 const half=buf=>{const h=new Uint16Array(buf),f=new Float32Array(h.length);for(let i=0;i<h.length;i++){const v=h[i],s=v&0x8000?-1:1,e=(v>>10)&31,m=v&1023;f[i]=s*(e===0?m*2**-24:e===31?(m?NaN:Infinity):(1+m/1024)*2**(e-15))}return f};
 function weights(p,o){if(p.q===16)return half(b64(p.d));const q=new Int8Array(b64(p.d)),sc=new Float32Array(b64(p.sc)),n=q.length/o,f=new Float32Array(q.length);for(let i=0;i<q.length;i++)f[i]=q[i]*sc[(i/n)|0];return f}
 function load(){if(!L)L=NETW.layers.map(l=>({...l,W:weights(l.w,l.o),B:new Float32Array(b64(l.b))}));return L}
 function conv(x,H,l){const{o,i:ci,k,s}=l,p=k>>1,Hp=H+2*p,Ho=Math.floor((H+2*p-k)/s)+1,W=l.W,xp=new Float32Array(ci*Hp*Hp),y=new Float32Array(o*Ho*Ho);
  for(let c=0;c<ci;c++)for(let r=0;r<H;r++)xp.set(x.subarray((c*H+r)*H,(c*H+r+1)*H),(c*Hp+r+p)*Hp+p);   // zero padding once, so the inner loop has no tests
  for(let oc=0;oc<o;oc++){const Y=oc*Ho*Ho;y.fill(l.B[oc],Y,Y+Ho*Ho);
   for(let ic=0;ic<ci;ic++){const X=ic*Hp*Hp;for(let ky=0;ky<k;ky++)for(let kx=0;kx<k;kx++){const w=W[((oc*ci+ic)*k+ky)*k+kx];if(!w)continue;
    for(let oy=0;oy<Ho;oy++){const xr=X+(oy*s+ky)*Hp+kx,yr=Y+oy*Ho;if(s===1)for(let ox=0;ox<Ho;ox++)y[yr+ox]+=w*xp[xr+ox];else for(let ox=0;ox<Ho;ox++)y[yr+ox]+=w*xp[xr+ox*s]}}}}
  if(l.relu)for(let j=0;j<y.length;j++)if(y[j]<0)y[j]=0;return[y,Ho]}
 function fc(x,l){const y=new Float32Array(l.o);for(let r=0;r<l.o;r++){let a=l.B[r];const o=r*l.i;for(let c=0;c<l.i;c++)a+=l.W[o+c]*x[c];y[r]=l.relu&&a<0?0:a}return y}
 // the network's input: the cleaned pattern sampled every 3 pixels around the beam, each 8-pixel ring scaled to zero mean and unit RMS
 const G=Array.from({length:NP},(_,j)=>(j-NP/2+.5)*M.pxs);
 function input(h,R){const n=ENG.N,c=n/2,im=new Float32Array(NP*NP),idx=[],bin=[],v=[];
  for(let j=0;j<NP;j++)for(let i=0;i<NP;i++){const r=Math.hypot(G[i],G[j]);if(r>M.r0*R&&r<M.r1*R){const X=c+G[i],Y=c+G[j],x0=Math.floor(X),y0=Math.floor(Y),fx=X-x0,fy=Y-y0,a=k=>h[k]||0,k=y0*n+x0;
   idx.push(j*NP+i);bin.push(((r-M.r0*R)/M.bin)|0);v.push(a(k)*(1-fx)*(1-fy)+a(k+1)*fx*(1-fy)+a(k+n)*(1-fx)*fy+a(k+n+1)*fx*fy)}}
  const nb=Math.max(...bin)+1,s=new Float64Array(nb),q=new Float64Array(nb),m=new Float64Array(nb);
  for(let t=0;t<v.length;t++){s[bin[t]]+=v[t];m[bin[t]]++}for(let t=0;t<v.length;t++){v[t]-=s[bin[t]]/m[bin[t]];q[bin[t]]+=v[t]*v[t]}
  for(let t=0;t<v.length;t++)im[idx[t]]=Math.max(-2.5,Math.min(2.5,v[t]/(Math.sqrt(q[bin[t]]/m[bin[t]])+1e-6)));return im}
 function forward(im){let x=im,H=NP;for(const l of load()){if(l.type==='conv')[x,H]=conv(x,H,l);else x=fc(x,l)}return x}
 // tilt of the pole in the camera frame (deg, like the dictionary fit) and the network's own 1-sigma uncertainty
 function run(h,R){const t0=performance.now(),q=forward(input(h,R)),e=v=>Math.exp(Math.max(-8,Math.min(5,v))/2);return{dx:2*q[0],dy:2*q[1],sx:e(q[2]),sy:e(q[3]),ms:performance.now()-t0}}
 return{run,input,forward,load}})();
