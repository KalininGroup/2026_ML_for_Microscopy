// Protocolo de validación. Cada tarea oculta una forma de hueco como las del reto sobre
// píxeles que sí se midieron, de modo que se conoce la referencia en lo oculto.
import { createHash } from 'node:crypto';
import { SIZE, generateMask } from '../algorithms/masks.js';

// Proporciones de las máscaras oficiales (medias de las 122 imágenes). El reto llama «lakes» a la
// región grande, pero ocupa ~4 %, no el 25 % de la validación anterior.
export const OFFICIAL_FRACTIONS = Object.freeze({
  scan_lines: 0.5, random_lines: 0.08, large_region: 0.04,
  small_holes: 0.02, dropped_pixels: 0.3, early_stop: 0.3
});
export const TYPES = Object.keys(OFFICIAL_FRACTIONS);
export const FOLDS = 5;

const hash32 = text => createHash('sha256').update(text).digest().readUInt32LE();

// Pliegue por imagen original: todas las máscaras de una imagen caen juntas (sin fugas).
export const foldOf = id => hash32('fold/' + id) % FOLDS;

/**
 * Devuelve { combined, held, known } o null si la tarea no deja suficiente contexto.
 * held = píxeles generados que además estaban medidos (donde se evalúa).
 */
export function makeTask(sample, type, seed = 2026) {
  const fraction = OFFICIAL_FRACTIONS[type];
  const base = hash32(sample.info.id + '/' + type) ^ seed;
  let best = null;
  // Se prueban varias posiciones y se conserva la que oculta más mediciones.
  for (let attempt = 0; attempt < 8; attempt++) {
    const generated = generateMask(type, fraction, (base + attempt * 7919) >>> 0);
    const combined = new Uint8Array(SIZE), held = [];
    let visible = 0;
    for (let i = 0; i < SIZE; i++) {
      combined[i] = sample.mask[i] | generated[i];
      if (generated[i] && !sample.mask[i]) held.push(i);
      if (!combined[i]) visible++;
    }
    if (held.length < 200 || visible < 1500) continue;
    if (!best || held.length > best.held.length) best = { combined, held: Uint32Array.from(held), known: Uint8Array.from(sample.mask, m => 1 - m) };
    // Las máscaras de referencia ya ocultan una parte: aceptamos la primera con ≥ 80 % de lo pedido.
    if (held.length >= 0.8 * fraction * SIZE) break;
  }
  return best;
}
