import { readFileSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { SIZE } from '../algorithms/masks.js';
import { ApiError } from '../utils/errorHandler.js';
import { decodeImage } from '../utils/imageConverter.js';

// Los nombres de la interfaz son categorías visuales. La máscara se lee del
// par oficial, sin regenerarla con los parámetros del simulador.
const maskTypes = {
  scan_lines: 'scan_lines', random_lines: 'random_lines', lakes: 'large_region',
  blobs: 'small_holes', dropped_pixels: 'dropped_pixels', cutoff: 'early_stop'
};
const counts = { afm_height: 21, pfm_amplitude: 21, topography: 51, kpfm: 10, stem: 19 };
const officialPattern = new RegExp('^(' + Object.keys(counts).join('|') + ')_[0-9]{4}$');
let index, byId;

export function isOfficialId(id) {
  return typeof id === 'string' && officialPattern.test(id);
}

function validateIndex(data) {
  const entries = new Map();
  if (data.collection !== 'official' || data.synthetic !== false ||
      Object.keys(data.samples).length !== Object.keys(counts).length) {
    throw Error('Colección no válida.');
  }
  for (const [dataset, count] of Object.entries(counts)) {
    const modality = dataset === 'stem' ? 'haadf_stem' : dataset;
    const rows = data.samples[modality];
    if (!Array.isArray(rows) || rows.length !== count) throw Error('Conjunto incompleto.');
    for (const item of rows) {
      if (!isOfficialId(item.id) || !item.id.startsWith(dataset + '_') || entries.has(item.id) ||
          item.dataset !== dataset || item.modality !== modality || item.synthetic !== false ||
          !Object.hasOwn(maskTypes, item.mask_kind) || item.mask_type !== maskTypes[item.mask_kind] ||
          !Number.isFinite(item.missing_fraction) || item.missing_fraction <= 0 || item.missing_fraction >= 1 ||
          typeof item.name !== 'string' || !item.thumbnail?.startsWith('data:image/png;base64,')) {
        throw Error('Entrada de catálogo no válida.');
      }
      entries.set(item.id, Object.freeze(item));
    }
    Object.freeze(rows);
  }
  if (entries.size !== data.total) throw Error('Total incorrecto.');
  Object.freeze(data.samples);
  return entries;
}

export function officialCatalog() {
  if (!index) {
    try {
      const path = new URL('../reto-127/index.json', import.meta.url);
      const data = JSON.parse(readFileSync(path, 'utf8'));
      byId = validateIndex(data);
      index = Object.freeze(data);
    } catch {
      throw new ApiError(503, 'No se pudo cargar el índice del reto 1.27. Revisa reto-127/index.json.');
    }
  }
  return index;
}

export async function loadOfficialSample(id) {
  if (!isOfficialId(id)) return null;
  officialCatalog();
  const info = byId.get(id);
  if (!info) return null;

  // Solo se usan rutas procedentes del índice validado. Nunca se interpola
  // una ruta ni un nombre de archivo de la petición.
  const prefix = '../reto-127/pares/' + info.dataset + '/' + info.id;
  try {
    const [pixels, binary] = await Promise.all(['__masked.npy', '__mask.npy'].map(async suffix =>
      decodeImage(await readFile(new URL(prefix + suffix, import.meta.url)))
    ));
    let missing = 0;
    for (let i = 0; i < SIZE; i++) {
      if (binary[i] === 1 && Number.isNaN(pixels[i])) missing++;
      else if (binary[i] !== 0 || !Number.isFinite(pixels[i])) throw Error('Máscara incompatible.');
    }
    if (missing / SIZE !== info.missing_fraction) throw Error('Fracción incorrecta.');
    return { pixels, mask: Uint8Array.from(binary), missing, info };
  } catch {
    throw new ApiError(503, 'La imagen oficial o su máscara faltan o no coinciden. Revisa reto-127/pares.');
  }
}
