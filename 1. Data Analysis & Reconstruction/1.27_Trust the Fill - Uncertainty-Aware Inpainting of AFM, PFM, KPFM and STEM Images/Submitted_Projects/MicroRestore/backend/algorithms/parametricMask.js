import { TYPES, SIDE, SIZE, generateMask } from './masks.js';
import { ApiError } from '../utils/errorHandler.js';

const fractionNames = ['fraction', 'percentage', 'percent', 'porcentaje'];
const bandNames = ['line_width', 'gap_width'];
const shapes = {
  scan_lines: bandNames,
  random_lines: bandNames,
  large_region: ['width', 'gap_width', 'height', 'x', 'y'],
  small_holes: ['radius', 'gap_width'],
  dropped_pixels: [],
  early_stop: []
};

function check(condition, message) {
  if (!condition) throw new ApiError(400, message);
}

function integer(name, value, min, max) {
  check(Number.isInteger(value) && value >= min && value <= max,
    name + ' debe ser un entero de ' + min + ' a ' + max + '.');
  return value;
}

// Evitar que el servidor elija entre dos unidades o alias contradictorios.
function singleKey(params, names) {
  const keys = names.filter(name => Object.hasOwn(params, name));
  check(keys.length <= 1, 'Usa solo uno de estos campos en cada solicitud: ' + names.join(', ') + '.');
  return keys[0];
}

// Mismo generador y orden de coordenadas que en masks.js.
function randomInt(seed) {
  return limit => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return Math.floor(limit * seed / 4294967296);
  };
}

function rectangle(raw, params) {
  const key = singleKey(raw, ['width', 'gap_width']);
  const side = Math.round(Math.sqrt(Math.round(SIZE * params.fraction)));
  const width = key ? integer(key, raw[key], 1, SIDE) : side;
  const height = Object.hasOwn(raw, 'height') ? integer('height', raw.height, 1, SIDE) : width;
  check(width * height < SIZE, 'Debe quedar visible al menos un píxel.');
  const random = randomInt(params.seed);
  const left = random(SIDE - width + 1), top = random(SIDE - height + 1);
  const x = Object.hasOwn(raw, 'x') ? integer('x', raw.x, 0, SIDE - width) : left;
  const y = Object.hasOwn(raw, 'y') ? integer('y', raw.y, 0, SIDE - height) : top;
  Object.assign(params, { width, height, x, y });
  const mask = new Uint8Array(SIZE);
  for (let row = y; row < y + height; row++) mask.fill(1, row * SIDE + x, row * SIDE + x + width);
  return mask;
}

function bands(type, raw, params) {
  const rows = Math.round(SIDE * params.fraction);
  const key = singleKey(raw, bandNames);
  const width = integer(key, raw[key], 1, rows);
  params.line_width = width;
  if (width === 1) return generateMask(type, params.fraction, params.seed);

  const mask = new Uint8Array(SIZE);
  const count = Math.ceil(rows / width);
  const free = SIDE - rows;
  const random = randomInt(params.seed);
  // Reservar, si hay espacio, una fila visible entre bandas. Los cortes
  // ordenados distribuyen las demás filas libres sin solapar las bandas.
  const gap = free >= count - 1 ? 1 : 0;
  const spare = free - gap * (count - 1);
  const offsets = Array.from({length: count}, () => random(spare + 1)).sort((a, b) => a - b);
  for (let i = 0; i < count; i++) {
    const padding = type === 'scan_lines'
      ? Math.round((i + 0.5) * free / count)
      : offsets[i] + i * gap;
    const start = i * width + padding;
    // La última banda puede ser más delgada para respetar la pérdida total.
    const height = Math.min(width, rows - i * width);
    mask.fill(1, start * SIDE, (start + height) * SIDE);
  }
  return mask;
}

function holes(raw, params) {
  const key = singleKey(raw, ['radius', 'gap_width']);
  const value = integer(key, raw[key], 1, key === 'radius' ? 32 : 64);
  params[key] = value;
  const diameter = key === 'radius' ? value * 2 : value;
  const radius = diameter / 2;
  const mask = new Uint8Array(SIZE);
  const random = randomInt(params.seed);
  const order = Uint32Array.from({length: SIZE}, (_, i) => i);
  let remaining = Math.round(params.fraction * SIZE);

  // Los diámetros pares se centran entre píxeles. Los impares, en un píxel.
  const offset = Math.floor((diameter - 1) / 2);
  for (let k = 0; k < SIZE && remaining; k++) {
    const j = k + random(SIZE - k), center = order[j];
    order[j] = order[k];
    if (mask[center]) continue;
    const left = center % SIDE - offset, top = Math.floor(center / SIDE) - offset;
    for (let dy = 0; dy < diameter && remaining; dy++) {
      const y = top + dy;
      if (y < 0 || y >= SIDE) continue;
      for (let dx = 0; dx < diameter && remaining; dx++) {
        const x = left + dx;
        if (x < 0 || x >= SIDE) continue;
        if ((dx + 0.5 - radius) ** 2 + (dy + 0.5 - radius) ** 2 > radius ** 2) continue;
        const index = y * SIDE + x;
        if (!mask[index]) {
          mask[index] = 1;
          remaining--;
        }
      }
    }
  }
  return mask;
}

/**
 * Mantiene los parámetros solicitados en params y reporta la pérdida efectiva
 * en missing. En large_region las dimensiones explícitas fijan el área.
 * La máscara usa 1 para datos ocultos y 0 para datos observados.
 */
export function buildMask(type, params = {}) {
  check(TYPES.includes(type), 'Tipo de máscara desconocido.');
  check(params !== null && typeof params === 'object' && !Array.isArray(params),
    'Los parámetros de la máscara deben ser un objeto JSON.');
  const common = [...fractionNames, 'seed'];
  const extra = Object.keys(params).filter(name => !common.includes(name));
  check(extra.every(name => shapes[type].includes(name)),
    'Parámetro de máscara no válido para ' + type + '.');

  const key = singleKey(params, fractionNames);
  const value = key ? params[key] : 0.20;
  const percentage = key && key !== 'fraction';
  check(Number.isFinite(value) && value >= (percentage ? 1 : 0.01) && value <= (percentage ? 75 : 0.75),
    percentage ? 'Usa un porcentaje numérico de 1 a 75.' : 'Usa una fracción numérica de 0.01 a 0.75.');
  const fraction = percentage ? value / 100 : value;
  const seed = Object.hasOwn(params, 'seed') ? integer('seed', params.seed, 0, 0xffffffff) : 42;
  const normalized = { fraction, seed };

  let mask;
  if (!extra.length) mask = generateMask(type, fraction, seed);
  else if (type === 'large_region') mask = rectangle(params, normalized);
  else if (type === 'small_holes') mask = holes(params, normalized);
  else mask = bands(type, params, normalized);

  return { mask, params: normalized, type, missing: mask.reduce((sum, pixel) => sum + pixel, 0) };
}
