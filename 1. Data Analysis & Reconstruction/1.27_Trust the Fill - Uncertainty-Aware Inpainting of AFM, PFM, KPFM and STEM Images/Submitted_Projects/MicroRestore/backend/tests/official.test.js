import test, { before, after } from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { startServer } from '../server.js'
import { officialCatalog, loadOfficialSample } from '../services/official.js'
import { decodeImage } from '../utils/imageConverter.js'
import { predict } from '../services/predict.js'

for (const k of ['DATABASE_URL', 'GEMINI_API_KEY', 'API_TOKEN', 'FRONT_PUBLIC']) delete process.env[k]
const origin = 'https://microrestore-frontend.vercel.app'
process.env.VERCEL = '1'
process.env.ALLOWED_ORIGIN = origin
let server, url
before(async () => {
  server = await startServer(0)
  url = 'http://127.0.0.1:' + server.address().port + '/api/'
})
after(() => server.close())

const get = (path) => fetch(url + path, { headers: { origin } })
const post = (body) => fetch(url + 'predict', {
  method: 'POST', headers: { origin, 'Content-Type': 'application/json' }, body: JSON.stringify(body)
})

test('El catálogo predeterminado es el reto 1.27 y mantiene CORS', async () => {
  const response = await get('samples?collection=official')
  assert.equal(response.status, 200)
  assert.equal(response.headers.get('access-control-allow-origin'), origin)
  const text = await response.text()
  assert.ok(Buffer.byteLength(text) < 4_400_000)
  const c = JSON.parse(text)
  assert.equal(c.total, 122)
  assert.equal(c.collection, 'official')
  assert.equal(c.synthetic, false)
  assert.deepEqual(Object.fromEntries(Object.entries(c.samples).map(([k,v]) => [k,v.length])),
    {afm_height:21,pfm_amplitude:21,topography:51,kpfm:10,haadf_stem:19})
  const all = Object.values(c.samples).flat()
  assert.equal(new Set(all.map(s => s.id)).size, 122)
  assert.ok(all.every(s=>!s.synthetic && s.thumbnail.startsWith('data:image/png;base64,')))
  assert.deepEqual(await (await get('samples')).json(), c)
  assert.equal((await get('samples?collection=demo')).status,400)
  assert.equal((await post({sample_id:'afm-height-01'})).status,404)
  const bench = await (await get('benchmark')).json()
  assert.equal(bench.case_count,122)
  assert.equal(bench.synthetic,false)
  assert.equal(bench.validation,'observed_holdout')
  assert.equal(bench.source_sha256,c.source_sha256)
  assert.equal((await get('samples?collection=desconocida')).status,400)
  assert.equal((await get('samples?collection=demo&collection=official')).status,400)
  const forbidden = await fetch(url+'samples?collection=official',{headers:{origin:'https://otra.example'}})
  assert.equal(forbidden.status,403)
})

test('Los 122 pares del reto coinciden con el índice, el manifiesto y la huella de origen', async () => {
  const c=officialCatalog()
  const hash=createHash('sha256')
  const read=async path=>{
    const bytes=await readFile(new URL('../reto-127/'+path,import.meta.url))
    hash.update(path).update(bytes)
    return bytes
  }
  const kinds=new Set()
  for (const group of Object.values(c.samples)) {
    const dataset=group[0].dataset
    const rows=JSON.parse(await read('manifiestos/'+dataset+'_manifest.json'))
    assert.equal(group.length,rows.length)
    for (const [i,entry] of group.entries()) {
      const meta=rows[i]
      assert.equal(meta.id,entry.id)
      assert.equal(meta.dataset,entry.dataset)
      assert.equal(meta.mask_kind,entry.mask_kind)
      assert.deepEqual(meta.shape,[256,256])
      assert.ok(Math.abs(meta.missing_fraction-entry.missing_fraction)<=0.000051)
      kinds.add(entry.mask_kind)
      const path='pares/'+dataset+'/'+entry.id
      await read(path+'__masked.npy')
      await read(path+'__mask.npy')
      const sample=await loadOfficialSample(entry.id)
      assert.equal(sample.missing,entry.missing_fraction*65536)
      assert.ok(sample.pixels.every((v,k)=>sample.mask[k] ? Number.isNaN(v) : Number.isFinite(v)))
    }
  }
  assert.deepEqual([...kinds].sort(),['blobs','cutoff','dropped_pixels','lakes','random_lines','scan_lines'])
  assert.equal(hash.digest('hex'),c.source_sha256)
  assert.equal(c.source_sha256,'ed89cd7a94a5961909b250a57e08828209f2a7a6613c35ea653f855d2b7e5a83')
})

test('Las seis clases oficiales reproducen la máscara asignada sin inventar valores de referencia', async () => {
  const cases = Object.values(officialCatalog().samples).map(group => group[0])
  const kinds = new Map()
  for (const s of officialCatalog().samples.afm_height) kinds.set(s.mask_kind,s)
  for (const s of [...cases,...kinds.values()]) {
    const r=await post({sample_id:s.id})
    assert.equal(r.status,200)
    assert.equal(r.headers.get('access-control-allow-origin'),origin)
    const pred=await r.json()
    assert.equal(pred.collection,'official')
    assert.equal(pred.dataset,s.dataset)
    assert.equal(pred.mask_kind,s.mask_kind)
    assert.equal(pred.mask_type,s.mask_type)
    assert.equal(pred.missing_fraction,s.missing_fraction)
    assert.equal(pred.has_ground_truth,false)
    assert.equal(pred.calibrated,pred.calibration.applied)
    assert.equal(pred.calibration.method,'geometry-holdout')
    assert.ok(Number.isFinite(pred.calibration.factor) && pred.calibration.factor>0)
    assert.equal(pred.synthetic,false)
    assert.equal(pred.abs_error_image,undefined)
    assert.deepEqual(pred.calibration_curve,[])
    assert.ok(Object.values(pred.metrics).every(v=>v===null))
    const orig=await loadOfficialSample(s.id)
    const png=await decodeImage(Buffer.from(pred.mask_image,'base64'),{mask:true})
    assert.deepEqual(png,orig.mask)
  }
})

test('Matriz del reto conserva valores observados, máscara y sigma cero en las mediciones', async () => {
  const sample_id='stem_0000'
  const response=await post({sample_id,format:'matrix'})
  const text=await response.text()
  assert.equal(response.status,200)
  assert.ok(Buffer.byteLength(text)<4_400_000)
  const r=JSON.parse(text)
  const {mask}=await loadOfficialSample(sample_id)
  assert.equal(r.modality,'haadf_stem')
  assert.equal(r.dataset,'stem')
  assert.equal(r.abs_error_image,undefined)
  assert.equal(r.has_ground_truth,false)
  const m=r.mean_image.flat(), input=r.masked_image.flat(), std=r.std_image.flat()
  assert.deepEqual(Uint8Array.from(r.mask_image.flat()),mask)
  assert.ok(m.length===65536 && m.every((v,i)=>Number.isFinite(v) && std[i]>=0 && std[i]<=1 &&
    (mask[i] || (v===input[i] && std[i]===0))))
})

test('Se rechazan sustituciones de máscara, parámetros y referencias en las entradas del reto', async () => {
  const sample_id='pfm_amplitude_0001'
  for (const extra of [{mask_type:'custom'},{mask_params:{}},{mask:'x'},{image:'x'},{ground_truth:'x'},
                       {has_ground_truth:true},{mask_type:'scan_lines'},{method:'hybrid',consent:true}]) {
    await assert.rejects(predict({sample_id,...extra}),e=>e.status===400)
  }
  assert.equal((await post({sample_id:'afm_height_9999'})).status,404)
  assert.equal(await loadOfficialSample('otra'),null)
})
