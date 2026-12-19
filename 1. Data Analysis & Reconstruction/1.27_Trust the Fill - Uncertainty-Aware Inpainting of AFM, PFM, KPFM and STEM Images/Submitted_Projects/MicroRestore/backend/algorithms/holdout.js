// Reserva externa al ajuste de σ. La galería reproduce exactamente los puntos del informe.
import { createHash } from 'node:crypto';
import { SIZE } from './masks.js';
import { hide, limits } from './preprocessing.js';
import { reconstructCalibrated } from './inpainting.js';

export const HOLDOUT = Object.freeze({ fraction: 0.10, seed: 42 });
const { fraction, seed } = HOLDOUT;

// Reserva sin reemplazo de píxeles medidos. No se consulta su intensidad para elegirlos.
// Cada muestra tiene su propia secuencia estable, incluso si se reordena el catálogo.
export function reserveObserved({ info, mask, pixels }) {
  const measured = new Uint32Array(SIZE);
  let n = 0;
  for (let i = 0; i < SIZE; i++) {
    if (!mask[i]) {
      if (!Number.isFinite(pixels[i])) throw Error('Medición no válida en ' + info.id);
      measured[n++] = i;
    }
  }
  if (n < 2) throw Error('Se necesitan al menos dos mediciones en ' + info.id);
  const count = Math.max(1, Math.round(fraction * n));
  let state = createHash('sha256').update(seed + '/' + info.id).digest().readUInt32LE();
  const combined = mask.slice();
  for (let k = 0; k < count; k++) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    const j = k + Math.floor((state / 4294967296) * (n - k));
    const index = measured[j];
    measured[j] = measured[k];
    measured[k] = index;
    combined[index] = 1;
  }
  return { input: hide(pixels, combined), combined, held: measured.slice(0, count), measuredCount: n };
}

// P(|Z| ≤ k) para una normal estándar, de 0 a 3 en pasos de 0,25.
const expected = [
  0, 0.19741265136584743, 0.3829249225480262, 0.5467452952462636,
  0.6826894921370859, 0.7887004526662894, 0.8663855974622838,
  0.9198816862723658, 0.9544997361036416, 0.9755510546899105,
  0.9875806693484477, 0.9940404735298909, 0.9973002039367398
];

// La referencia es parcial. Se recorren exclusivamente los índices reservados,
// sin rellenar los huecos del reto con ceros ni con predicciones como referencia.
export function scoreHeld(pixels, { mean, sigma }, { input, held }) {
  const [lo, hi] = limits(input);
  const span = hi - lo;
  const hits = new Uint32Array(expected.length);
  let sumSquares = 0, nll = 0, n = 0, avgE = 0, avgS = 0, varE = 0, varS = 0, cov = 0;
  for (const i of held) {
    const e = Math.abs(pixels[i] - mean[i]), sd = sigma[i];
    if (!Number.isFinite(e) || !Number.isFinite(sd) || sd < 0) throw Error('Reserva o predicción no válida.');
    n++;
    const de = e - avgE, ds = sd - avgS;
    avgE += de / n;
    avgS += ds / n;
    varE += de * (e - avgE);
    varS += ds * (sd - avgS);
    cov += de * (sd - avgS);
    sumSquares += e ** 2;
    if (span > 0) {
      const err = e / span, scaledSd = Math.max(1e-6, sd / span);
      nll += Math.log(scaledSd) + 0.5 * (Math.log(2 * Math.PI) + (err / scaledSd) ** 2);
    }
    for (let j = 0; j < hits.length; j++) if (e <= (j / 4) * sd) hits[j]++;
  }
  if (!n) throw Error('La reserva está vacía.');
  const curve = expected.map((p, j) => ({ sigma: j / 4, expected: p, observed: hits[j] / n }));
  const rmse = Number.isFinite(sumSquares) ? Math.sqrt(sumSquares / n) : null;
  return {
    metrics: {
      rmse,
      rmse_normalized: span > 0 && rmse !== null ? rmse / span : null,
      ssim: null,
      nll: span > 0 && Number.isFinite(nll) ? nll / n : null,
      coverage_1sigma: curve[4].observed,
      coverage_2sigma: curve[8].observed,
      error_std_corr: varE > 0 && varS > 0 ? Math.max(-1, Math.min(1, cov / Math.sqrt(varE * varS))) : null
    },
    calibration_curve: curve
  };
}


export function validateObserved(sample) {
  const split = reserveObserved(sample);
  const prediction = reconstructCalibrated(split.input, split.combined);
  const result = scoreHeld(sample.pixels, prediction, split);
  return { split, prediction, result };
}
