import { tr } from './i18n'
import type { Catalog, ImageRequest, MaskKind, MicroRestore, Modality } from './microrestore'
import type { RealMaskType } from './labels'
import type { Source } from './types'

const counts: Record<Modality, number> = { afm_height: 21, pfm_amplitude: 21, topography: 51, kpfm: 10, haadf_stem: 19 }
const maskTypes: Record<MaskKind, RealMaskType> = {
  scan_lines: 'scan_lines', random_lines: 'random_lines', lakes: 'large_region',
  blobs: 'small_holes', dropped_pixels: 'dropped_pixels', cutoff: 'early_stop',
}

// Una API anterior puede ignorar el parámetro de colección. Verificamos ambos índices.
function validCatalog(c: Catalog): boolean {
  if (c?.collection !== 'official' || c.synthetic !== false || c.total !== 122 || !c.samples) return false
  if (Object.keys(c.samples).length !== Object.keys(counts).length) return false
  const ids = new Set<string>()
  for (const key of Object.keys(counts) as Modality[]) {
    const rows = c.samples[key]
    const dataset = key === 'haadf_stem' ? 'stem' : key
    if (!Array.isArray(rows) || rows.length !== counts[key]) return false
    for (const row of rows) {
      if (row?.synthetic !== false || row.dataset !== dataset || row.modality !== key ||
          !row.id.startsWith(dataset + '_') || !/^\d{4}$/.test(row.id.slice(dataset.length + 1)) ||
          !Object.hasOwn(maskTypes, row.mask_kind) || maskTypes[row.mask_kind] !== row.mask_type ||
          !Number.isFinite(row.missing_fraction) || row.missing_fraction <= 0 || row.missing_fraction >= 1 ||
          !row.thumbnail.startsWith('data:image/png;base64,') || typeof row.name !== 'string') return false
      ids.add(row.id)
    }
  }
  return ids.size === c.total
}

export async function loadCatalog(api: Pick<MicroRestore, 'samples'>, signal: AbortSignal): Promise<Catalog> {
  // El índice incluido en la app permite explorar las muestras sin esperar a la API.
  try {
    const response = await fetch('/reto-127/index.json', { signal, credentials: 'omit' })
    if (response.ok) {
      const catalog: Catalog = await response.json()
      if (validCatalog(catalog)) return catalog
    }
  } catch (error) {
    if (signal.aborted) throw error
  }
  const catalog = await api.samples(signal)
  if (!validCatalog(catalog)) throw new Error(tr('Catálogo del reto incompleto.', 'The challenge catalog is incomplete.'))
  return catalog
}

export function predictionInput(
  source: Exclude<Source, { kind: 'none' }>,
  maskType: RealMaskType,
  percentage: number,
  seed: number,
  modality: Modality | '' = '',
  ownMask?: File,
): ImageRequest {
  // En el reto cada medición llega con una sola máscara, asignada por los organizadores.
  if (source.kind === 'sample') return { sample_id: source.sample.id, format: 'both', method: 'structured' }
  const file = { image: source.file, ...(modality ? { modality } : {}), format: 'both' as const, method: 'structured' as const }
  return ownMask
    ? { ...file, mask_type: 'custom', mask: ownMask }
    : { ...file, mask_type: maskType, mask_params: { percentage, seed } }
}

// Una coincidencia de nombre solo sugiere una muestra. Solo los bytes exactos de
// una vista publicada permiten abrir automáticamente la medición del catálogo.
export async function recognizePreview(file: File, catalog: Catalog, signal: AbortSignal) {
  const hash = await crypto.subtle.digest('SHA-256', await file.arrayBuffer())
  const key = Array.from(new Uint8Array(hash), (n) => n.toString(16).padStart(2, '0')).join('')
  if (signal.aborted) return
  const response = await fetch('/reto-127/vistas.json', { signal, credentials: 'omit' })
  if (!response.ok) return
  const hashes: Record<string, string> = await response.json()
  return Object.values(catalog.samples).flat().find((sample) => sample.id === hashes[key])
}
