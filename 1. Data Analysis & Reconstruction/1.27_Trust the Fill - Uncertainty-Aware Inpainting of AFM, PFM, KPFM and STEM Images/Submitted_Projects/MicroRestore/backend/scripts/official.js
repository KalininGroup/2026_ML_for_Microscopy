/**
 * Reto 1.27 oficial: descarga los datos enmascarados del servidor de puntuación,
 * los reconstruye con el algoritmo de la API y envía mean + std para que el
 * servidor (que guarda la referencia oculta) devuelva métricas y mapas de error.
 *
 *   npm run official                       # los 5 datasets, con calibración
 *   npm run official -- kpfm stem          # solo algunos
 *   npm run official -- --no-calibrate     # σ sin calibrar (para comparar)
 *   npm run official -- --structured       # método v2 (cutoff AR + relleno Fourier)
 *   npm run official -- --no-score         # solo reconstruir, sin enviar
 *   npm run official -- --maps 2           # filas de mapas de error por tipo (0-3)
 *
 * Datos descargados: data/official/ (no se suben a git).
 * Resultados: outputs/official/<etiqueta>/ (métricas JSON, mapas PNG y predicciones .npz).
 */
import { mkdirSync, existsSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { unzipSync, zipSync } from 'fflate'
import { reconstructCalibrated } from '../algorithms/inpainting.js'
import { reconstructStructured } from '../algorithms/structure.js'

const SPACE = process.env.SCORING_SPACE_URL ?? 'https://adityaraghavan98-mic-hackathon-1-27-scoring.hf.space'
const API = `${SPACE}/gradio_api`
const DATASETS = ['afm_height', 'pfm_amplitude', 'topography', 'kpfm', 'stem']
const METRICS = ['nrmse', 'nmae', 'psnr', 'ssim', 'pearson', 'crps', 'calib_error', 'coverage_90', 'unc_err_corr']
const SIDE = 256, COUNT = SIDE * SIDE
const DATA_DIR = 'data/official'

const args = process.argv.slice(2)
const flag = name => args.includes(name)
const mapsAt = args.indexOf('--maps')
const maps = mapsAt >= 0 ? Math.max(0, Math.min(3, Number(args[mapsAt + 1]) || 0)) : 1
const chosen = args.filter((a, i) => DATASETS.includes(a) && args[i - 1] !== '--maps')
const datasets = chosen.length ? chosen : DATASETS
const calibrate = !flag('--no-calibrate')
const score = !flag('--no-score')
const structured = flag('--structured')
// --sigma-model: aplica el modelo global de σ sobre la calibración por imagen (comparación).
const sigmaModel = flag('--sigma-model')
const labelAt = args.indexOf('--label')
const label = labelAt >= 0 ? args[labelAt + 1] : structured ? 'structured' : calibrate ? 'calibrated' : 'raw'
// Nombre del dataset en el servidor → modalidad del modelo de σ.
const MODALITY = { stem: 'haadf_stem' }
const OUT_DIR = join('outputs/official', label)

// ---------------------------------------------------------------- servidor (Gradio REST)

async function call(endpoint, data) {
  const start = await fetch(`${API}/call/${endpoint}`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ data })
  })
  if (!start.ok) throw new Error(`${endpoint}: HTTP ${start.status}`)
  const { event_id: id } = await start.json()
  const stream = await fetch(`${API}/call/${endpoint}/${id}`)
  const text = await stream.text()
  let event = null
  for (const line of text.split('\n')) {
    if (line.startsWith('event:')) event = line.slice(6).trim()
    else if (line.startsWith('data:') && event === 'complete') return JSON.parse(line.slice(5))
    else if (line.startsWith('data:') && event === 'error') throw new Error(`${endpoint}: ${line.slice(5).trim() || 'error del servidor'}`)
  }
  throw new Error(`${endpoint}: el servidor no devolvió resultado`)
}

async function upload(bytes, name) {
  const form = new FormData()
  form.append('files', new Blob([bytes]), name)
  const res = await fetch(`${API}/upload`, { method: 'POST', body: form })
  if (!res.ok) throw new Error(`upload: HTTP ${res.status}`)
  const [path] = await res.json()
  return path
}

// ---------------------------------------------------------------- NPY / NPZ

function readNpy(bytes) {
  const buf = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.length)
  if (buf.toString('latin1', 1, 6) !== 'NUMPY') throw new Error('NPY inválido')
  const v = buf[6]
  const start = v === 1 ? 10 : 12
  const len = v === 1 ? buf.readUInt16LE(8) : buf.readUInt32LE(8)
  const header = buf.toString('latin1', start, start + len)
  const descr = header.match(/'descr':\s*'([^']+)'/)?.[1]
  const shape = header.match(/'shape':\s*\(([^)]*)\)/)?.[1].split(',').filter(s => s.trim()).map(Number)
  if (/True/.test(header.match(/'fortran_order':\s*(\w+)/)?.[1] ?? '')) throw new Error('NPY en orden Fortran no soportado')
  const n = shape.reduce((a, b) => a * b, 1)
  const off = start + len
  const out = new Float64Array(n)
  const view = new DataView(buf.buffer, buf.byteOffset + off)
  if (descr === '<f4') for (let i = 0; i < n; i++) out[i] = view.getFloat32(i * 4, true)
  else if (descr === '<f8') for (let i = 0; i < n; i++) out[i] = view.getFloat64(i * 8, true)
  else if (descr === '|b1' || descr === '|u1') for (let i = 0; i < n; i++) out[i] = view.getUint8(i)
  else throw new Error(`Tipo NPY no soportado: ${descr}`)
  return { data: out, shape }
}

function float32Npy(values) {
  let header = `{'descr': '<f4', 'fortran_order': False, 'shape': (${values.length},), }`
  const total = 10 + header.length + 1
  header = header.padEnd(header.length + ((64 - (total % 64)) % 64), ' ') + '\n'
  const head = Buffer.alloc(10)
  Buffer.from([0x93, 78, 85, 77, 80, 89, 1, 0]).copy(head)
  head.writeUInt16LE(header.length, 8)
  const body = Buffer.from(Float32Array.from(values).buffer)
  return new Uint8Array(Buffer.concat([head, Buffer.from(header, 'latin1'), body]))
}

// ---------------------------------------------------------------- datos

async function getData(dataset) {
  mkdirSync(DATA_DIR, { recursive: true })
  const zipPath = join(DATA_DIR, `${dataset}_masked.zip`)
  if (!existsSync(zipPath)) {
    const [file] = await call('get_data', [dataset])
    const res = await fetch(file.url)
    if (!res.ok) throw new Error(`descarga ${dataset}: HTTP ${res.status}`)
    writeFileSync(zipPath, Buffer.from(await res.arrayBuffer()))
    console.log(`  descargado ${zipPath}`)
  }
  const outer = unzipSync(readFileSync(zipPath))
  const manifest = JSON.parse(new TextDecoder().decode(outer[`${dataset}_manifest.json`]))
  const npz = unzipSync(outer[`${dataset}.npz`])
  const images = manifest.map(entry => {
    const masked = readNpy(npz[`${entry.id}__masked.npy`])
    const mask = readNpy(npz[`${entry.id}__mask.npy`])
    if (masked.data.length !== COUNT || mask.data.length !== COUNT) throw new Error(`${entry.id}: se esperaba 256 × 256`)
    return { ...entry, masked: masked.data, mask: Uint8Array.from(mask.data, v => (v ? 1 : 0)) }
  })
  return images
}

// ---------------------------------------------------------------- reconstrucción

function predict(image, dataset) {
  const pixels = Float64Array.from(image.masked, (v, i) => (image.mask[i] ? 0 : v))
  const { mean, sigma, calibration, strategy } = structured
    ? reconstructStructured(pixels, image.mask, { modality: MODALITY[dataset] ?? dataset, sigmaModel })
    : reconstructCalibrated(pixels, image.mask, { calibrate })
  let lo = Infinity, hi = -Infinity
  for (let i = 0; i < COUNT; i++) if (!image.mask[i]) { lo = Math.min(lo, pixels[i]); hi = Math.max(hi, pixels[i]) }
  const floor = Math.max((hi - lo) * 1e-4, 1e-12) // el servidor exige std > 0 donde falta
  const mu = [], sd = []
  for (let i = 0; i < COUNT; i++) {
    if (!image.mask[i]) continue
    mu.push(mean[i])
    sd.push(Math.max(sigma[i], floor))
  }
  return { mu, sd, factor: calibration?.applied ? calibration.factor : null, strategy }
}

// ---------------------------------------------------------------- informe

const fmt = v => (typeof v === 'number' ? v.toFixed(4).padStart(9) : String(v ?? '-').padStart(9))

function table(result) {
  const short = { calib_error: 'calib', coverage_90: 'cov90', unc_err_corr: 'unc_r' }
  const lines = [`${'mask type'.padEnd(16)}${METRICS.map(m => (short[m] ?? m).padStart(9)).join('')}${'n'.padStart(5)}`]
  for (const [group, v] of Object.entries(result.by_group ?? {}))
    lines.push(`${group.padEnd(16)}${METRICS.map(m => fmt(v[m])).join('')}${String(v.n).padStart(5)}`)
  lines.push(`${'OVERALL'.padEnd(16)}${METRICS.map(m => fmt(result.overall?.[m])).join('')}${String(result.overall?.n ?? '').padStart(5)}`)
  return lines.join('\n')
}

// ---------------------------------------------------------------- main

mkdirSync(OUT_DIR, { recursive: true })
const summary = { generated_at: new Date().toISOString(), method: structured ? 'structured-v3' : 'local', calibrated: calibrate, space: SPACE, datasets: {} }

for (const dataset of datasets) {
  console.log(`\n== ${dataset} (${label})`)
  const images = await getData(dataset)
  const payload = {}
  const factors = []
  const strategies = {}
  const t0 = Date.now()
  for (const image of images) {
    const { mu, sd, factor, strategy } = predict(image, dataset)
    if (strategy) (strategies[image.mask_kind] ??= []).push(strategy.kind + (strategy.model ? `(${strategy.model},w=${strategy.fourier_weight})` : strategy.fourier_weight !== undefined ? `(w=${strategy.fourier_weight},s=${strategy.fourier_stage})` : ''))
    payload[`${image.id}__mean.npy`] = float32Npy(mu)
    payload[`${image.id}__std.npy`] = float32Npy(sd)
    if (factor !== null) factors.push(factor)
  }
  console.log(`  ${images.length} imágenes reconstruidas en ${((Date.now() - t0) / 1000).toFixed(1)} s` +
    (calibrate ? ` · calibración aplicada en ${factors.length}/${images.length}` : ''))
  if (structured) for (const [k, v] of Object.entries(strategies)) console.log(`  ${k}: ${v.join(' ')}`)
  const npz = zipSync(payload, { level: 6 })
  writeFileSync(join(OUT_DIR, `${dataset}_predictions.npz`), npz)
  const entry = {
    images: images.length,
    mask_kinds: Object.fromEntries(Object.entries(Object.groupBy(images, i => i.mask_kind)).map(([k, v]) => [k, v.length])),
    calibration_factor: factors.length ? { min: Math.min(...factors), max: Math.max(...factors), mean: factors.reduce((a, b) => a + b, 0) / factors.length } : null
  }
  if (score) {
    const path = await upload(npz, 'predictions.npz')
    let [result] = await call('score', [{ path, meta: { _type: 'gradio.FileData' } }, dataset, maps])
    if (typeof result === 'string') result = JSON.parse(result)
    if (result.error) throw new Error(`${dataset}: ${result.error}`)
    for (const [k, m] of (result.maps ?? []).entries()) {
      const name = `${dataset}_map_${k}_${String(m.title).replace(/[^a-z0-9]+/gi, '_').replace(/^_|_$/g, '')}.png`
      writeFileSync(join(OUT_DIR, name), Buffer.from(m.png_base64, 'base64'))
    }
    const { maps: _omit, ...scores } = result
    writeFileSync(join(OUT_DIR, `${dataset}_scores.json`), JSON.stringify(scores, null, 2))
    entry.overall = scores.overall
    entry.by_group = scores.by_group
    if (scores.note) console.log(`  ${scores.note}`)
    console.log(table(scores))
  }
  summary.datasets[dataset] = entry
}

if (score) {
  // Promedio simple entre datasets (cada dataset pesa igual, como cada tipo de máscara dentro del servidor).
  const done = Object.values(summary.datasets).filter(d => d.overall)
  summary.mean_over_datasets = Object.fromEntries(METRICS.map(m => [m, done.reduce((a, d) => a + d.overall[m], 0) / done.length]))
  console.log(`\n== promedio de ${done.length} datasets\n${METRICS.map(m => `${m.padEnd(13)}${fmt(summary.mean_over_datasets[m])}`).join('\n')}`)
}
writeFileSync(join(OUT_DIR, 'summary.json'), JSON.stringify(summary, null, 2))

// Resumen oficial para la web (/api/benchmark lo devuelve en `official`). Solo con todos los datasets puntuados.
if (score && datasets.length === DATASETS.length) {
  const file = 'reto-127/official.json'
  const report = existsSync(file) ? JSON.parse(readFileSync(file, 'utf8')) : { methods: {} }
  report.source = 'Servidor de puntuación del reto 1.27 (referencia oculta)'
  report.space = SPACE
  report.image_count = Object.values(summary.datasets).reduce((a, d) => a + d.images, 0)
  report.metrics = METRICS
  report.final_method = report.final_method ?? 'structured'
  report.methods[label] = {
    generated_at: summary.generated_at,
    overall: summary.mean_over_datasets,
    datasets: Object.fromEntries(Object.entries(summary.datasets).map(([k, d]) => [k, { images: d.images, overall: d.overall, by_group: d.by_group }]))
  }
  writeFileSync(file, JSON.stringify(report, null, 2))
  console.log(`Resumen oficial actualizado en ${file}`)
}
console.log(`\nResultados en ${OUT_DIR}/`)
