"use strict";
// Same half-space intersections and numerical margins as the saved 20F experiment.
// Arrays are in time-major order, SW, SE, NW, NE. Thresholds are in kelvin.
function unpackArray(b64) {
 const data=Uint8Array.from(atob(b64),c=>c.charCodeAt(0)),view=new DataView(data.buffer);
 const out=new Float64Array(data.length/8);
 for(let j=0;j<out.length;j++)out[j]=view.getFloat64(j*8,true);
 return out;
}
function rampSetup(pack){
 const decode=p=>Object.fromEntries(Object.entries(p).map(([k,v])=>[k,unpackArray(v)]));
 return {pad:pack.pad,min:unpackArray(pack.lo),max:unpackArray(pack.hi),W:unpackArray(pack.W),common:decode(pack.common),signed:decode(pack.signed)};
}
function constrain(p,j,v,e,L,R,len){
 for(let b=0;b<8;b++){
    if(L[b]>R[b]+1e-8)continue;
    const n=b*len+j;
    if(v>p.hi[n]+e||v<p.lo[n]-e){L[b]=2;continue}
    const lower=p.sh[n],a=v-e-p.base_hi[n];
    if(lower>1e-11)L[b]=Math.max(L[b],a/lower);
    else if(lower< -1e-11)R[b]=Math.min(R[b],a/lower);
    else if(a>1e-11)L[b]=2;
    const upper=-p.sl[n],c=p.base_lo[n]-v-e;
    if(upper>1e-11)L[b]=Math.max(L[b],c/upper);
    else if(upper< -1e-11)R[b]=Math.min(R[b],c/upper);
    else if(c>1e-11)L[b]=2;
 }
}
function rampDecision(g,values,budget){
 if(!(Number.isFinite(budget)&&budget>=0)||values.length<4||values.length>80||values.length%4!==0||!values.every(Number.isFinite))throw Error('Check the error bound and all four columns.');
 const lo=new Float64Array(8),hi=new Float64Array(8).fill(1);
 const sLo=new Float64Array(8),sHi=new Float64Array(8).fill(1);
 const first=[21,21,21],live=[];const e=budget+g.pad;
 for(let t=0;t<values.length/4;t++){
   let point=false;
   for(let k=t*4;k<(t+1)*4;k++){
      const y=values[k];
      if(y<g.min[k]-e||y>g.max[k]+e)point=true;
      constrain(g.common,k,y,e,lo,hi,80)
   }
   for(let j=t*12;j<(t+1)*12;j++){
      let z=0;
      for(let i=0;i<4*(t+1);i++)z+=values[i]*g.W[j*80+i];
      constrain(g.signed,j,z,e,sLo,sHi,240)
   }
   let ok=0,combined=0;
   for(let j=0;j<8;j++){
     if(lo[j]<=hi[j]+1e-8)ok++;
     if(Math.max(lo[j],sLo[j])<=Math.min(hi[j],sHi[j])+1e-8)combined++;
   }
   if(point)first[0]=Math.min(first[0],t+1);
   if(!ok||point)first[1]=Math.min(first[1],t+1);
   if(!combined||!ok||point)first[2]=Math.min(first[2],t+1);
   live.push(first[2]<=t+1?0:combined)
 }
 return {first,live};
}
