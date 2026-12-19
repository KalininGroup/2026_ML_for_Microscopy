// Índice reproducible de las entradas enmascaradas. Conserva las máscaras oficiales.
import { readFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'
import { join } from 'node:path'
import { createHash } from 'node:crypto'
import sharp from 'sharp'
import { decodeImage } from '../utils/imageConverter.js'

const base = fileURLToPath(new URL('../reto-127/', import.meta.url))
const sets = [
  ['afm_height', 'AFM', 21], ['pfm_amplitude', 'PFM', 21],
  ['topography', 'Topo', 51], ['kpfm', 'KPFM', 10], ['stem', 'STEM', 19]
]
const labels = {
  scan_lines: 'scan_lines', random_lines: 'random_lines', lakes: 'large_region',
  blobs: 'small_holes', dropped_pixels: 'dropped_pixels', cutoff: 'early_stop'
}

async function thumbnail(values, mask) {
  // Contraste de la vista previa. No interviene en la reconstrucción.
  const measured = values.filter(Number.isFinite).sort()
  const lo = measured[Math.floor(0.01 * measured.length)]
  const hi = measured[Math.floor(0.99 * measured.length)]
  const rgb = Buffer.alloc(3 * values.length)
  for (let i = 0; i < values.length; i++) {
    const pos = 3 * i
    if (mask[i]) {
      rgb[pos+1] = 169
      rgb[pos+2] = 212
    } else {
      const v = hi === lo ? 127 : Math.round(255 * (values[i] - lo) / (hi - lo))
      rgb.fill(Math.max(0, Math.min(255, v)), pos, pos + 3)
    }
  }
  const png = await sharp(rgb, { raw: { width: 256, height: 256, channels: 3 } })
    .resize(96, 96).png({ palette: true, colours: 128, dither: 0 }).toBuffer()
  return 'data:image/png;base64,' + png.toString('base64')
}

export async function buildOfficial(root = base) {
  const samples = {}, seen = new Set()
  const digest = createHash('sha256')
  async function source(path) {
    const bytes = await readFile(join(root, path))
    digest.update(path).update(bytes)
    return bytes
  }
  for (const [dataset, label, expected] of sets) {
    const modality = dataset === 'stem' ? 'haadf_stem' : dataset
    const rows = JSON.parse(await source('manifiestos/' + dataset + '_manifest.json'))
    if (!Array.isArray(rows) || rows.length !== expected) throw Error('Manifiesto incompleto de ' + dataset)
    const records = samples[modality] = []
    for (const row of rows) {
      const { id, mask_kind } = row
      if (row.dataset !== dataset || !new RegExp('^' + dataset + '_[0-9]{4}$').test(id) ||
        seen.has(id) || !Object.hasOwn(labels, mask_kind) ||
        !Array.isArray(row.shape) || row.shape.length !== 2 || !row.shape.every(v => v === 256)) {
        throw Error('Registro oficial inválido en ' + dataset)
      }
      seen.add(id)
      const stem = 'pares/' + dataset + '/' + id
      const values = await decodeImage(await source(stem + '__masked.npy'))
      const mask = await decodeImage(await source(stem + '__mask.npy'))
      const count = mask.reduce((sum,v) => sum + v, 0)
      if (!mask.every((v,i) => v === 1 ? Number.isNaN(values[i]) : v === 0 && Number.isFinite(values[i])) ||
          !count || count === mask.length || !Number.isFinite(row.missing_fraction) ||
          Math.abs(count / mask.length - row.missing_fraction) > 0.000051) {
        throw Error('La máscara no coincide con las mediciones de ' + id)
      }
      records.push({
        id, name: label + ' · ' + id.slice(-4), dataset, modality, synthetic: false,
        mask_kind, mask_type: labels[mask_kind], missing_fraction: count / mask.length,
        thumbnail: await thumbnail(values, mask)
      })
    }
  }
  const index = { collection: 'official', synthetic: false, total: seen.size, samples, source_sha256: digest.digest('hex') }
  if (Buffer.byteLength(JSON.stringify(index)) > 4_300_000) throw Error('El índice supera 4,3 MB.')
  return index
}
