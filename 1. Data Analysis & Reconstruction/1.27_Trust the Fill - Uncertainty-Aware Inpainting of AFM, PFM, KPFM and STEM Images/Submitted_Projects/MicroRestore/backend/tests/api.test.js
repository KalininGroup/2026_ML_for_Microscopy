// Solo usa un servidor efímero local. Los casos de Gemini usan respuestas simuladas.
import {test,after,before} from 'node:test';
import assert from 'node:assert/strict';
import {unzipSync} from 'fflate';
import {startServer} from '../server.js';
import {renderPng,toNpy,decodeImage} from '../utils/imageConverter.js';
import {synthetic} from '../algorithms/preprocessing.js';
import {generateMask} from '../algorithms/masks.js';

for(const key of ['GEMINI_API_KEY','API_TOKEN','DATABASE_URL','GEMINI_IMAGE_MODEL','VERCEL','VERCEL_ENV','NODE_ENV','ALLOWED_ORIGIN']) delete process.env[key];
const nativeFetch=globalThis.fetch;
let server,base;
before(async()=>{server=await startServer(0);base='http://127.0.0.1:'+server.address().port;});
after(()=>{server.close();});
async function request(route,data,status=200,extra={}) {
  const path=route.startsWith('/')?route:'/api/'+route;
  const opts={headers:{...extra}};
  if(data!==undefined) {
    opts.method='POST';
    opts.body=Buffer.isBuffer(data)?data:JSON.stringify(data);
    opts.headers['content-type']=Buffer.isBuffer(data)?'application/octet-stream':'application/json';
  }
  const res=await nativeFetch(base+path,opts);
  if (res.status!==status) assert.fail(path+' → '+res.status+' '+(await res.text()).slice(0,230));
  if (res.headers.get('content-type').includes('json')) return res.json();
  return Buffer.from(await res.arrayBuffer());
}
async function caseFor(image,mask) {
  const {id:imageId}=await request('images',image,201);
  const {id:maskId}=await request('masks',{imageId,...mask},201);
  return {imageId,maskId};
}
test('API local, resultados, exportación, historial y borrado en cascada',async()=>{
  assert.equal((await request('health')).storage,'memory');
  const ids=await caseFor({sample:'grains'},{type:'random_lines',fraction:.2,seed:42});
  const r=await request('reconstruction',ids,201);
  assert.equal(r.metrics.missing,13056);
  assert.equal(r.metrics.hasReference,true);
  assert.equal(typeof r.metrics.calibrated,'boolean');
  assert.ok(r.metrics.rmse>0);
  assert.deepEqual((await request('metrics?id='+r.id)),r.metrics);
  assert.equal((await request('history'))[0].id,r.id);
  assert.ok((await request('images')).some(i=>i.id===ids.imageId && !i.pixels));
  const data=unzipSync(await request(r.download));
  for(const name of ['input','mean','uncertainty','mask','reference','error']){
    assert.ok(data[name+'.png'].length>0 && data[name+'.npy'].length>0);
    assert.deepEqual(await request('reconstruction?id='+r.id+'&map='+name),Buffer.from(data[name+'.png']));
  }
  const mean=await decodeImage(data['mean.npy']), sigma=await decodeImage(data['uncertainty.npy']);
  const input=await decodeImage(data['input.npy']), ref=synthetic('grains');
  const mask=await decodeImage(data['mask.npy'],{mask:true});
  assert.ok(mean.every((v,i)=>mask[i]?Number.isNaN(input[i])&&Number.isFinite(v)&&sigma[i]>=0:v===ref[i]&&sigma[i]===0));
  const del=await nativeFetch(base+'/api/images?id='+ids.imageId,{method:'DELETE'});
  assert.equal(del.status,204);
  await request(r.download,undefined,404);
  await request('masks?id='+ids.maskId,undefined,404);
});
test('Datos propios incompletos y máscara externa sin error inventado',async()=>{
  const m=generateMask('small_holes',0.1,1), a=synthetic('lattice').map((x,i)=>m[i]?NaN:x*1e-7);
  const ids=await caseFor(toNpy(a),{maskBase64:toNpy(m).toString('base64')});
  const run=await request('reconstruction',ids,201);
  assert.equal(run.metrics.hasReference,false);
  assert.equal(run.metrics.mae,null);
  const data=unzipSync(await request(run.download));
  assert.ok(!data['error.png']&&!data['reference.npy']);
  await request('masks',{imageId:ids.imageId,type:'random_lines'},422);
  await request('reconstruction?id='+run.id+'&map=error',undefined,404);
});
test('Valida archivos, parámetros y relación de imagen con máscara',async()=>{
  const a=await caseFor({sample:'terraces'},{type:'early_stop'});
  const b=await request('images',{sample:'lattice'},201);
  await request('images',Buffer.from([4,3,2]),422);
  await request('images',Buffer.alloc(3145729),413);
  await request('masks',{imageId:b.id,fraction:1},400);
  await request('reconstruction',{...a,imageId:b.id},409);
  await request('reconstruction',{...a,method:'hybrid'},400);
  await request('gemini',{prompt:'Superficie'},503);
  await request('metrics?id=abc',undefined,400);
  await request('images',undefined,403,{Origin:'https://externo.invalid'});
});
test('En producción exige un secreto, valida autorización y falla si falta Neon',async()=>{
  process.env.VERCEL='1';
  try {
    await request('images',undefined,503);
    process.env.API_TOKEN='test'.repeat(12);
    await request('images',undefined,401);
    const reply=await request('images',undefined,503,{Authorization:'Bearer '+process.env.API_TOKEN});
    assert.match(reply.error,/DATABASE_URL/);
  } finally {delete process.env.VERCEL;delete process.env.API_TOKEN;}
});
test('Simulación del contrato Gemini para creación y edición. Solo salen la vista oculta y la máscara',async t=>{
  process.env.GEMINI_API_KEY='test-sin-red';
  const output=await renderPng(synthetic('lattice'));
  const calls=[];
  t.mock.method(globalThis,'fetch',async(url,opt)=>{
    calls.push({url,opt,body:JSON.parse(opt.body)});
    return Response.json({candidates:[{content:{parts:[{text:'ok'},{inlineData:{data:output.toString('base64'),mimeType:'image/png'}}]}}]});
  });
  try {
    const image=await request('gemini',{prompt:'Una red cristalina'},201);
    assert.equal(image.source,'gemini');
    assert.equal(calls[0].body.contents[0].parts.length,1);
    assert.ok(calls[0].url.endsWith(':generateContent'));
    assert.equal(calls[0].opt.headers['x-goog-api-key'],'test-sin-red');
    const ids=await caseFor({sample:'grains'},{type:'early_stop',fraction:.25});
    const run=await request('reconstruction',{...ids,method:'hybrid',consent:true},201);
    assert.ok(run.metrics.geminiModel);
    const parts=calls[1].body.contents[0].parts;
    assert.equal(parts.length,3);
    const unblack=await decodeImage(Buffer.from(parts[1].inlineData.data,'base64'));
    const mask=await decodeImage(Buffer.from(parts[2].inlineData.data,'base64'),{mask:true});
    assert.deepEqual(mask,generateMask('early_stop',.25,42));
    assert.ok(unblack.every((v,i)=>!mask[i]||v===0));
    assert.equal(calls.length,2);
  } finally {delete process.env.GEMINI_API_KEY;}
});
test('Una cuota agotada en Google se comunica sin filtrar la respuesta o la clave',async t=>{
  process.env.GEMINI_API_KEY='test-sin-red';
  t.mock.method(globalThis,'fetch',async()=>Response.json({error:'secreto'},{status:429}));
  try {const data=await request('gemini',{prompt:'Terrazas'},429);assert.doesNotMatch(data.error,/secreto|test-sin-red/);}
  finally {delete process.env.GEMINI_API_KEY;}
});
