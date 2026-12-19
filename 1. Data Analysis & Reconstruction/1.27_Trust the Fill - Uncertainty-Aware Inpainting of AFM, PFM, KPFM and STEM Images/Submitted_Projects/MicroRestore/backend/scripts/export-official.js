/**
 * Exporta las 122 imágenes oficiales y nuestras reconstrucciones a una carpeta legible.
 * Requiere haber corrido antes `npm run official -- --structured` (descarga + predicciones).
 *
 *   npm run official:export                     # -> ../output/imagenes_oficiales
 *   npm run official:export -- C:/otra/carpeta  # destino propio
 *
 * Por imagen: masked.npy (NaN = falta), mask.npy (1 = falta), mean.npy y std.npy (float32,
 * unidades originales), y masked.png / mean.png / std.png / panel.png para verlas.
 */
import { mkdirSync, readFileSync, writeFileSync, existsSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { unzipSync } from 'fflate'
import sharp from 'sharp'

const DATASETS = ['afm_height', 'pfm_amplitude', 'topography', 'kpfm', 'stem']
const SIDE = 256, COUNT = SIDE * SIDE
const DATA_DIR = 'data/official'
const PRED_DIR = process.env.PRED_DIR ?? 'outputs/official/structured'
const OUT = resolve(process.argv[2] ?? '../output/imagenes_oficiales')

function readNpy(bytes) {
  const buf = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.length)
  const v = buf[6], start = v === 1 ? 10 : 12
  const len = v === 1 ? buf.readUInt16LE(8) : buf.readUInt32LE(8)
  const header = buf.toString('latin1', start, start + len)
  const descr = header.match(/'descr':\s*'([^']+)'/)[1]
  const n = header.match(/'shape':\s*\(([^)]*)\)/)[1].split(',').filter(s => s.trim()).map(Number).reduce((a, b) => a * b, 1)
  const view = new DataView(buf.buffer, buf.byteOffset + start + len)
  const out = new Float64Array(n)
  for (let i = 0; i < n; i++) out[i] = descr === '<f4' ? view.getFloat32(i * 4, true) : descr === '<f8' ? view.getFloat64(i * 8, true) : view.getUint8(i)
  return out
}

function npy2d(values, dtype = '<f4') {
  let header = `{'descr': '${dtype}', 'fortran_order': False, 'shape': (${SIDE}, ${SIDE}), }`
  header = header.padEnd(header.length + ((64 - ((10 + header.length + 1) % 64)) % 64), ' ') + '\n'
  const head = Buffer.alloc(10)
  Buffer.from([0x93, 78, 85, 77, 80, 89, 1, 0]).copy(head)
  head.writeUInt16LE(header.length, 8)
  const body = dtype === '|u1' ? Buffer.from(Uint8Array.from(values)) : Buffer.from(Float32Array.from(values).buffer)
  return Buffer.concat([head, Buffer.from(header, 'latin1'), body])
}

function percentiles(values, lo = 0.01, hi = 0.99) {
  const v = values.filter(Number.isFinite).sort((a, b) => a - b)
  return [v[Math.floor(lo * (v.length - 1))], v[Math.floor(hi * (v.length - 1))]]
}

// Rampa cálida para σ (negro → violeta → naranja → amarillo).
const HEAT = [[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]]
function heat(t) {
  const x = Math.min(1, Math.max(0, t)) * (HEAT.length - 1), k = Math.min(HEAT.length - 2, Math.floor(x)), f = x - k
  return HEAT[k].map((c, j) => Math.round(c + (HEAT[k + 1][j] - c) * f))
}

function tile(values, mask, kind, [lo, hi]) {
  const rgb = Buffer.alloc(COUNT * 3)
  for (let i = 0; i < COUNT; i++) {
    let c
    if (kind === 'masked' && mask[i]) c = [43, 140, 190]
    else if (kind === 'std') c = mask[i] ? heat(hi > lo ? (values[i] - lo) / (hi - lo) : 0) : [40, 40, 40]
    else { const g = Math.round(255 * Math.min(1, Math.max(0, hi > lo ? (values[i] - lo) / (hi - lo) : 0.5))); c = [g, g, g] }
    rgb[i * 3] = c[0]; rgb[i * 3 + 1] = c[1]; rgb[i * 3 + 2] = c[2]
  }
  return rgb
}
const png = rgb => sharp(rgb, { raw: { width: SIDE, height: SIDE, channels: 3 } }).png().toBuffer()

async function panel(tiles) {
  const gap = 6, width = tiles.length * SIDE + (tiles.length - 1) * gap
  return sharp({ create: { width, height: SIDE, channels: 3, background: { r: 255, g: 255, b: 255 } } })
    .composite(tiles.map((t, k) => ({ input: t, raw: { width: SIDE, height: SIDE, channels: 3 }, left: k * (SIDE + gap), top: 0 })))
    .png().toBuffer()
}

mkdirSync(OUT, { recursive: true })
let total = 0
for (const dataset of DATASETS) {
  const zipPath = join(DATA_DIR, `${dataset}_masked.zip`)
  const predPath = join(PRED_DIR, `${dataset}_predictions.npz`)
  if (!existsSync(zipPath)) { console.log(`falta ${zipPath}: corre antes npm run official -- --structured`); continue }
  const outer = unzipSync(readFileSync(zipPath))
  const manifest = JSON.parse(new TextDecoder().decode(outer[`${dataset}_manifest.json`]))
  const data = unzipSync(outer[`${dataset}.npz`])
  const preds = existsSync(predPath) ? unzipSync(readFileSync(predPath)) : null
  const dir = join(OUT, dataset)
  mkdirSync(dir, { recursive: true })
  writeFileSync(join(dir, 'manifest.json'), JSON.stringify(manifest, null, 2))
  const scores = join(PRED_DIR, `${dataset}_scores.json`)
  if (existsSync(scores)) writeFileSync(join(dir, 'scores.json'), readFileSync(scores))
  for (const entry of manifest) {
    const masked = readNpy(data[`${entry.id}__masked.npy`])
    const mask = Uint8Array.from(readNpy(data[`${entry.id}__mask.npy`]), v => (v ? 1 : 0))
    const imgDir = join(dir, entry.id)
    mkdirSync(imgDir, { recursive: true })
    writeFileSync(join(imgDir, 'masked.npy'), npy2d(masked))
    writeFileSync(join(imgDir, 'mask.npy'), npy2d(mask, '|u1'))
    const range = percentiles(Array.from(masked).filter((_, i) => !mask[i]))
    const tiles = [tile(masked, mask, 'masked', range)]
    if (preds) {
      const mu = readNpy(preds[`${entry.id}__mean.npy`]), sd = readNpy(preds[`${entry.id}__std.npy`])
      const mean = Float64Array.from(masked), std = new Float64Array(COUNT)
      let k = 0
      for (let i = 0; i < COUNT; i++) if (mask[i]) { mean[i] = mu[k]; std[i] = sd[k]; k++ }
      writeFileSync(join(imgDir, 'mean.npy'), npy2d(mean))
      writeFileSync(join(imgDir, 'std.npy'), npy2d(std))
      tiles.push(tile(mean, mask, 'mean', range))
      tiles.push(tile(std, mask, 'std', [0, percentiles(sd, 0, 0.99)[1]]))
      writeFileSync(join(imgDir, 'mean.png'), await png(tiles[1]))
      writeFileSync(join(imgDir, 'std.png'), await png(tiles[2]))
    }
    writeFileSync(join(imgDir, 'masked.png'), await png(tiles[0]))
    writeFileSync(join(imgDir, 'panel.png'), await panel(tiles))
    total++
  }
  console.log(`${dataset}: ${manifest.length} imágenes${preds ? ' + reconstrucción' : ''}`)
}

console.log(`\n${total} imágenes exportadas en ${OUT}`)
