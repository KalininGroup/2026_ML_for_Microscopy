import { registerHooks } from 'node:module';
import { readFileSync, writeSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { join } from 'node:path';
const url = name => pathToFileURL(join(process.env.TEMVIEW_ROOT,'js',name+'.js')).href;
registerHooks({load(id,ctx,next) {
  if(id!==url('physics')) return next(id,ctx);
  const marker='  if (grow) for (const p of parts) p.r =';
  const src=readFileSync(new URL(id),'utf8');
  if(src.split(marker).length!==2) throw Error('Unsupported TEM-view version');
  return {format:'module',shortCircuit:true,source:src.replace(marker,`
  if(globalThis.orientationSeed !== undefined){
    const sample=mulberry32(globalThis.orientationSeed);
    for(const p of parts) p.rot=sample()*Math.PI;
  }
`+marker)+'\nexport { makeGold as trial };'};
}});
const {Sim}=await import(url('sim'));
const {defaultState}=await import(url('state'));
const {specState}=await import(url('ops'));
const {SPECIMENS,trial}=await import(url('physics'));
const profile=JSON.parse(readFileSync(process.argv[2],'utf8'));
for(let i=0;i<=Number(process.argv[3]);i++){
  if(i){globalThis.orientationSeed=i; SPECIMENS.au=trial();}
  const s=defaultState();
  Object.assign(s,{mode:'diff',spec:'au'});
  const sim=new Sim(s);
  specState(s,sim,'au');
  Object.assign(s,{mode:'diff',camL:625,kV:200});
  Object.assign(s.profile,profile);
  sim.computeDiff();
  const buf=Buffer.from(Float32Array.from(sim.diffDisp.arr).buffer);
  for(let offset=0;offset<buf.length;) offset+=writeSync(1,buf,offset);
}
