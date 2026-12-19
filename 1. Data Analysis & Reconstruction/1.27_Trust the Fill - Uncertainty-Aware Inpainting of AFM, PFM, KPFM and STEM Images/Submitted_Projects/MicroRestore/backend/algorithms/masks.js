/** Variantes reproducibles del reto. Una posición marcada con 1 se oculta. */
export const SIDE = 256;
export const SIZE = SIDE * SIDE;
export const TYPES = Object.freeze([
  'scan_lines', 'random_lines', 'large_region',
  'small_holes', 'dropped_pixels', 'early_stop'
]);

// Generador congruencial para repetir la misma prueba con distintos métodos.
function randomGenerator(seed) {
  let state = seed;
  return limit => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return Math.floor((state / 4294967296) * limit);
  };
}

// Selección sin reemplazo. No hace falta barajar el resto de las posiciones.
function sample(population, count, random, visit) {
  const indices = Uint32Array.from({ length: population }, (_, i) => i);
  for (let i = 0; i < count; i++) {
    const j = i + random(population - i);
    visit(indices[j]);
    indices[j] = indices[i];
  }
}

export function generateMask(type, fraction = 0.25, seed = 42) {
  if (!TYPES.includes(type)) throw new RangeError('Tipo de máscara desconocido.');
  if (!Number.isFinite(fraction) || fraction <= 0 || fraction >= 1)
    throw new RangeError('La fracción debe ser mayor que cero y menor que uno.');
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff)
    throw new RangeError('Se requiere una semilla entera de 0 a 4294967295.');

  const random = randomGenerator(seed);
  const mask = new Uint8Array(SIZE);
  const count = Math.max(1, Math.min(SIZE - 1, Math.round(SIZE * fraction)));
  const rows = Math.max(1, Math.min(SIDE - 1, Math.round(SIDE * fraction)));
  const hideRow = y => mask.fill(1, y * SIDE, (y + 1) * SIDE);

  switch (type) {
    case 'scan_lines':
      for (let j = 0; j < rows; j++) hideRow(Math.floor((j + 0.5) * SIDE / rows));
      break;
    case 'random_lines':
      sample(SIDE, rows, random, hideRow);
      break;
    case 'large_region': {
      const side = Math.min(SIDE - 1, Math.max(1, Math.round(Math.sqrt(count))));
      const x = random(SIDE - side + 1), y = random(SIDE - side + 1);
      for (let j = y; j < y + side; j++) mask.fill(1, j * SIDE + x, j * SIDE + x + side);
      break;
    }
    case 'small_holes': {
      // Discos de radio variable. El último se recorta al llegar al total deseado.
      let remaining = count;
      const order = Uint32Array.from({ length: SIZE }, (_, i) => i);
      for (let k = 0; k < SIZE && remaining; k++) {
        const j = k + random(SIZE - k), center = order[j];
        order[j] = order[k];
        if (mask[center]) continue;
        const x = center % SIDE, y = Math.floor(center / SIDE), r = 3 + random(5);
        for (let dy = -r; dy <= r && remaining; dy++) {
          if (y + dy < 0 || y + dy >= SIDE) continue;
          const span = Math.floor(Math.sqrt(r * r - dy * dy));
          for (let dx = -span; dx <= span && remaining; dx++) {
            if (x + dx < 0 || x + dx >= SIDE) continue;
            const i = center + dy * SIDE + dx;
            if (!mask[i]) { mask[i] = 1; remaining--; }
          }
        }
      }
      break;
    }
    case 'dropped_pixels':
      sample(SIZE, count, random, i => { mask[i] = 1; });
      break;
    case 'early_stop':
      mask.fill(1, (SIDE - rows) * SIDE);
      break;
  }
  return mask;
}
