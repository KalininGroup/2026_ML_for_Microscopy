import test,{before,after} from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import sharp from 'sharp';
import {startServer} from '../server.js';
import {createMicroRestore,pngSrc} from '../examples/frontend/microrestore.js';
import {TYPES} from '../algorithms/masks.js';

for(const k of ['ALLOWED_ORIGIN','FRONT_PUBLIC','VERCEL','VERCEL_ENV','API_TOKEN','DATABASE_URL','GEMINI_API_KEY','NODE_ENV']) delete process.env[k];
let server,url,client,index,sample_id;
const keys=['rmse','rmse_normalized','ssim','nll','coverage_1sigma','coverage_2sigma','error_std_corr'];
const run=()=>({sample_id});
const upload=async()=>({image:'data:image/png;base64,'+(await readFile(new URL('../examples/referencias/lattice.png',import.meta.url))).toString('base64'),mask_type:'random_lines',mask_params:{percentage:20,seed:42}});
const call=(data,origin='http://localhost:5173',headers={})=>fetch(url+'/api/predict',{method:'POST',
  headers:{'Content-Type':'application/json',Origin:origin,...headers},body:JSON.stringify(data)});
before(async()=>{
  server=await startServer(0);
  url='http://127.0.0.1:'+server.address().port;
  client=createMicroRestore(url+'/api/');
  index=await client.samples();
  sample_id=Object.values(index.samples).flat()[0].id;
});
after(()=>server.close());
test('Interfaz de muestras, siete métricas, mapas y escalas',async()=>{
  assert.equal(Object.keys(index.samples).length,5);
  assert.deepEqual(index.mask_types,TYPES);
  assert.equal(index.total,122);
  const first=Object.values(index.samples).flat()[0];
  assert.ok(pngSrc(first.thumbnail).startsWith('data:image/png;base64,'));
  const res=await call(run());
  assert.equal(res.status,200);
  assert.equal(res.headers.get('access-control-allow-origin'),'http://localhost:5173');
  const official=await res.json();
  assert.equal(official.has_ground_truth,false);
  assert.equal(official.mask_kind,first.mask_kind);
  assert.equal(official.abs_error_image,undefined);
  const result=await client.predict(await upload());
  assert.equal(result.missing,13056);
  assert.deepEqual(Object.keys(result.metrics).sort(),keys.slice().sort());
  assert.equal(result.calibration_curve.length,13);
  assert.equal(result.calibration_curve[8].observed,result.metrics.coverage_2sigma);
  for(const name of ['mean_image','masked_image','mask_image','std_image','abs_error_image']){
    const image=await sharp(Buffer.from(result[name],'base64')).metadata();
    assert.equal(image.format,'png');
    assert.deepEqual([image.width,image.height],[256,256]);
    assert.ok(result.scales[name].max>=result.scales[name].min);
    assert.equal(pngSrc(result[name]),'data:image/png;base64,'+result[name]);
  }
  assert.deepEqual(result.scales.masked_image,result.scales.mean_image);
});
test('Cliente JS y carga multipart de imagen incompleta más máscara',async()=>{
  const read=async p=>new Blob([await readFile(new URL('../examples/'+p,import.meta.url))]);
  const result=await client.predict({image:await read('incompleta/input.npy'),mask_type:'custom',
    mask:await read('incompleta/mask.png')});
  assert.equal(result.has_ground_truth,false);
  assert.equal(result.abs_error_image,undefined);
  assert.equal(result.missing,13056);
  assert.ok(keys.every(k=>result.metrics[k]===null));
  const complete=await client.predict({image:await read('referencias/lattice.png'),mask_type:'large_region',mask_params:{gap_width:12,height:24}});
  assert.equal(complete.missing,288);
  assert.ok(complete.metrics.ssim>0);
});
test('Matriz normalizada de 256×256 y máscara de usuario con referencia separada',async()=>{
  const reference=Array.from({length:256},(_,y)=>Array.from({length:256},(_,x)=>x+y));
  const mask=reference.map(row=>row.map((v,x)=>x>225?1:0));
  const image=reference.map(row=>row.map((v,x)=>x>225?null:v));
  const result=await client.predict({image,mask_type:'custom',mask,format:'matrix',ground_truth:reference});
  assert.equal(result.has_ground_truth,true);
  assert.ok(result.masked_image.every(row=>row.length===256));
  assert.equal(result.masked_image.length,256);
  assert.equal(result.masked_image[1][230],0);
  assert.equal(result.mask_image[1][230],1);
  assert.equal(result.mean_image[25][1],result.masked_image[25][1]);
  assert.equal(result.std_image[25][1],0);
  assert.equal(result.min,0);assert.equal(result.max,510);
  assert.ok(result.mean_image.every(row=>row.every(x=>x>=0&&x<=1)));
  assert.ok(Buffer.byteLength(JSON.stringify(result))<4_500_000);
  image[1][1]=0;
  assert.equal((await call({image,mask,ground_truth:reference})).status,422);
});
test('Las imágenes propias admiten seis máscaras y el benchmark agrupa solo casos del reto',async()=>{
  const data=await client.benchmark();
  assert.equal(data.case_count,index.total);
  assert.equal(data.validation,'observed_holdout');
  assert.equal(data.groups.length,Object.values(index.samples).filter(v=>v.length).length*6);
  const modality=Object.values(index.samples).flat()[0].modality;
  for(const mask_type of TYPES){
    const pred=await client.predict({...await upload(),mask_type});
    assert.equal(pred.mask_type,mask_type);
    const group=data.groups.find(x=>x.modality===modality&&x.mask_type===mask_type);
    assert.ok(pred.missing>0 && pred.missing<65536);
    assert.ok(group.count>0);
    assert.equal(group.calibration_curve.length,13);
  }
  assert.equal(data.calibration_curve.length,13);
});
test('Entrada base64, controles inválidos y rutas privadas aisladas',async()=>{
  const bytes=await readFile(new URL('../examples/referencias/grains.png',import.meta.url));
  const prediction=await client.predict({image:'data:image/png;base64,'+bytes.toString('base64'),mask_type:'scan_lines',mask_params:{line_width:5}});
  assert.equal(prediction.missing,13056);
  assert.equal((await call({})).status,400);
  assert.equal((await call({...run(),image:'bad'})).status,400);
  assert.equal((await call({sample_id:'fantasma'})).status,404);
  assert.equal((await call({...run(),mask_type:'custom'})).status,400);
  assert.equal((await call({...run(),mask_type:'otro'})).status,400);
  assert.equal((await call({...await upload(),method:'hybrid',consent:true})).status,503);
  assert.deepEqual(await (await fetch(url+'/api/history')).json(),[]);
});
test('CORS, acceso público del front sin base de datos y token obligatorio para Gemini',async()=>{
  const origin='https://mi-front.example';
  process.env.ALLOWED_ORIGIN=origin+'/';
  process.env.VERCEL='1';
  process.env.API_TOKEN='Z'.repeat(40);
  try{
    const preflight=await fetch(url+'/api/predict',{method:'OPTIONS',headers:{Origin:origin,'Access-Control-Request-Method':'POST'}});
    assert.equal(preflight.status,204);
    assert.equal(preflight.headers.get('access-control-allow-origin'),origin);
    assert.match(preflight.headers.get('access-control-allow-methods'),/POST/);
    assert.equal((await call(run(),origin)).status,200);
    assert.equal((await call(run(),'https://otra.example')).status,403);
    assert.equal((await call({...run(),method:'hybrid',consent:true},origin)).status,401);
    assert.equal((await fetch(url+'/api/images')).status,401);
    process.env.FRONT_PUBLIC='false';
    assert.equal((await call(run(),origin)).status,401);
    assert.equal((await fetch(url+'/api/samples')).status,401);
    assert.equal((await fetch(url+'/api/benchmark')).status,401);
    assert.equal((await call(run(),origin,{Authorization:'Bearer '+process.env.API_TOKEN})).status,200);
  }finally{
    for(const k of ['ALLOWED_ORIGIN','VERCEL','FRONT_PUBLIC','API_TOKEN'])delete process.env[k];
  }
});

test('Un NPY con huecos usa los NaN sin añadir una máscara simulada',async()=>{
  const file=await readFile(new URL('../reto-127/pares/stem/stem_0000__masked.npy',import.meta.url));
  const prediction=await client.predict({image:new Blob([file]),mask_type:'random_lines',mask_params:{percentage:60,seed:6}});
  const target=await client.predict({sample_id:'stem_0000'});
  assert.equal(prediction.mask_type,'custom');
  assert.equal(prediction.mask_params.source,'nan');
  assert.equal(prediction.has_ground_truth,false);
  assert.equal(prediction.abs_error_image,undefined);
  assert.ok(Object.values(prediction.metrics).every(v=>v===null));
  for(const key of ['mask_image','mean_image','masked_image','std_image','missing']) assert.equal(prediction[key],target[key]);
});
