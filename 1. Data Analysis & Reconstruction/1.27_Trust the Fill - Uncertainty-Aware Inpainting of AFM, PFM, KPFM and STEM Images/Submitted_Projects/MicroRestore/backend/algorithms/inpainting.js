import { SIZE } from './masks.js';
import { makeInterpolator } from './interpolation.js';
import { combine, estimateFloor } from './uncertainty.js';
import { calibrationFactor } from './calibration.js';

/**
 * Matrices planas por filas, de 256 × 256 píxeles. El algoritmo no accede
 * a valores de la imagen en las posiciones con máscara 1, ni para normalizar.
 * Devuelve la media y la desviación estimada en las unidades de entrada,
 * sin calibrar. Para usar el resultado en la API llama a reconstruct().
 */
export function reconstructRaw(pixels, mask, { prior = null } = {}) {
  if (pixels?.length !== SIZE || mask?.length !== SIZE || (prior !== null && prior?.length !== SIZE))
    throw new RangeError('La imagen, la máscara y la sugerencia deben ser de 256 × 256.');

  const mean = new Float64Array(SIZE), sigma = new Float64Array(SIZE);
  let lo = Infinity, hi = -Infinity, missing = 0;
  for (let i = 0; i < SIZE; i++) {
    if (mask[i] === 1) {
      if (prior !== null && !Number.isFinite(prior[i]))
        throw new RangeError('Hay valores no finitos en la sugerencia de reconstrucción.');
      missing++;
      continue;
    }
    if (mask[i] !== 0) throw new RangeError('La máscara debe usar 1 en los huecos y 0 en los datos medidos.');
    if (!Number.isFinite(pixels[i])) throw new RangeError('Los píxeles observados deben ser finitos.');
    mean[i] = pixels[i];
    lo = Math.min(lo, mean[i]);
    hi = Math.max(hi, mean[i]);
  }
  if (!missing || missing === SIZE) throw new RangeError('Se requieren datos visibles y datos faltantes.');
  const range = hi - lo;
  if (!Number.isFinite(range)) throw new RangeError('El rango de la imagen excede la precisión disponible.');
  if (range === 0) {
    for (let i = 0; i < SIZE; i++) if (mask[i]) mean[i] = lo;
    return { mean, sigma };
  }

  const values = new Float64Array(SIZE);
  for (let i = 0; i < SIZE; i++) if (!mask[i]) values[i] = (mean[i] - lo) / range;
  const floor = estimateFloor(values, mask);
  const interpolate = makeInterpolator(values, mask);
  for (let i = 0; i < SIZE; i++) {
    if (!mask[i]) continue;
    const hint = prior === null ? null : (Math.max(lo, Math.min(hi, prior[i])) - lo) / range;
    const estimate = combine(interpolate(i), hint);
    mean[i] = Math.max(lo, Math.min(hi, lo + range * estimate.mean));
    sigma[i] = range * Math.max(estimate.sigma, floor(estimate.sigma));
  }
  return { mean, sigma };
}

/**
 * Reconstrucción con la desviación calibrada. Devuelve { mean, sigma, calibration } con
 * calibration = { factor, samples, trials, applied, method }, o null si calibrate=false.
 */
export function reconstructCalibrated(pixels, mask, { prior = null, calibrate = true } = {}) {
  const result = reconstructRaw(pixels, mask, { prior });
  if (!calibrate) return { ...result, calibration: null };
  const calibration = calibrationFactor(pixels, mask, (p, m) => reconstructRaw(p, m));
  if (calibration.applied) {
    for (let i = 0; i < SIZE; i++) if (mask[i]) result.sigma[i] *= calibration.factor;
  }
  return { ...result, calibration };
}

/** Igual que reconstructCalibrated pero solo con { mean, sigma }. */
export function reconstruct(pixels, mask, options = {}) {
  const { mean, sigma } = reconstructCalibrated(pixels, mask, options);
  return { mean, sigma };
}
