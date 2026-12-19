import { SIDE, SIZE } from './masks.js';

/**
 * Calibración de la desviación estimada con validación interna.
 *
 * Idea: para saber cuánto se equivoca el método con huecos como los reales,
 * se copia la forma de la máscara real, desplazada y envuelta por los bordes,
 * sobre píxeles que sí se midieron. Se reconstruye ocultando esa copia extra,
 * se compara el error con σ en esos píxeles y se obtiene un factor que ajusta σ.
 * Nunca se leen los valores ocultos de la máscara real.
 *
 * Limitaciones: la reconstrucción de prueba tiene más datos faltantes que la real
 * (la máscara real más su copia), por lo que el factor tiende a ser conservador.
 * Es una calibración interna: debe confirmarse con imágenes reales independientes.
 */
export const CALIBRATION = Object.freeze({
  method: 'geometry-holdout',
  trials: 4,
  minSamples: 400,   // píxeles de prueba mínimos para fiarse del factor
  minHidden: 150,    // un ensayo con menos píxeles nuevos ocultos se descarta
  minVisible: 1000,  // el ensayo debe dejar contexto suficiente
  clamp: [0.5, 6]
});

// Desplazamientos reproducibles, siempre lejos del origen para que la copia caiga en otro lugar.
function offsets(count) {
  let seed = 0x6d2b79f5;
  const next = () => (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296;
  return Array.from({ length: count }, () => {
    const pick = () => (next() < 0.5 ? -1 : 1) * (SIDE * 0.15 + Math.floor(next() * SIDE * 0.35));
    return [Math.round(pick()), Math.round(pick())];
  });
}

function quantile(sorted, q) {
  const position = (sorted.length - 1) * q;
  const low = Math.floor(position);
  const high = Math.min(sorted.length - 1, low + 1);
  return sorted[low] + (sorted[high] - sorted[low]) * (position - low);
}

/**
 * @param pixels  imagen con NaN (o cualquier valor) en los huecos reales
 * @param mask    1 en los huecos reales
 * @param reconstruct  función (pixels, mask) => { mean, sigma } sin calibrar
 * @returns { factor, samples, trials, applied, method }
 */
export function calibrationFactor(pixels, mask, reconstruct) {
  const ratios = [];
  let used = 0;
  for (const [dx, dy] of offsets(CALIBRATION.trials)) {
    const temporary = Uint8Array.from(mask);
    const held = [];
    for (let i = 0; i < SIZE; i++) {
      if (!mask[i]) continue;
      const x = (i % SIDE + dx + SIDE) % SIDE, y = (Math.floor(i / SIDE) + dy + SIDE) % SIDE;
      const j = y * SIDE + x;
      if (!mask[j] && !temporary[j]) { temporary[j] = 1; held.push(j); }
    }
    let visible = 0;
    for (let i = 0; i < SIZE; i++) visible += temporary[i] ? 0 : 1;
    if (held.length < CALIBRATION.minHidden || visible < CALIBRATION.minVisible) continue;
    const { mean, sigma } = reconstruct(pixels, temporary);
    used++;
    for (const j of held) {
      const error = Math.abs(pixels[j] - mean[j]);
      if (sigma[j] > 1e-12 && Number.isFinite(error)) ratios.push(error / sigma[j]);
    }
  }
  const none = { factor: 1, samples: ratios.length, trials: used, applied: false, method: CALIBRATION.method };
  if (ratios.length < CALIBRATION.minSamples) return none;

  ratios.sort((a, b) => a - b);
  // Un solo factor para que σ cubra lo que debe: 68,27 % dentro de 1σ y 95,45 % dentro de 2σ.
  const at1 = quantile(ratios, 0.6827), at2 = quantile(ratios, 0.9545) / 2;
  const factor = Math.sqrt(at1 * at2);
  if (!Number.isFinite(factor) || factor <= 0) return none;
  const [lo, hi] = CALIBRATION.clamp;
  return { ...none, factor: Math.min(hi, Math.max(lo, factor)), applied: true };
}
