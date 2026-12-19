import { evaluate } from './evaluation.js';
import { SIDE, SIZE } from './masks.js';

// P(|Z| ≤ k) = erf(k/√2) para Z normal estándar y k = 0, 0.25, ..., 3.
// Los valores se tabulan porque Math de JavaScript carece de erf.
const NORMAL_COVERAGE = [
  0, 0.19741265136584743, 0.3829249225480262, 0.5467452952462636,
  0.6826894921370859, 0.7887004526662894, 0.8663855974622838,
  0.9198816862723658, 0.9544997361036416, 0.9755510546899105,
  0.9875806693484477, 0.9940404735298909, 0.9973002039367398
];
const KERNEL = Float64Array.from({ length: 11 }, (_, j) => Math.exp(-0.5 * ((j - 5) / 1.5) ** 2));
const MASS = KERNEL.reduce((sum, w) => sum + w, 0) ** 2;

function reflect(x) {
  if (x < 0) return -x - 1;
  if (x >= SIDE) return 2 * SIDE - x - 1;
  return x;
}

/**
 * SSIM en ventanas gaussianas de 11 × 11, desviación espacial de 1,5 píxeles.
 * Se promedian únicamente los centros ocultos. La ventana necesita contexto,
 * por lo que usa el dato medido en todo vecino visible, ignorando cualquier
 * predicción fuera de la máscara. Los bordes se prolongan por reflexión.
 */
function localSsim(reference, mean, mask, range) {
  // Sin contraste de referencia solo se define la identidad exacta.
  if (!range) {
    for (let i = 0; i < SIZE; i++) if (mask[i] && reference[i] !== mean[i]) return null;
    return 1;
  }
  if (!Number.isFinite(range)) return null;
  // Dividir por el rango permite comparar intensidades de escala muy pequeña.
  const a = new Float64Array(SIZE), b = new Float64Array(SIZE);
  for (let i = 0; i < SIZE; i++) {
    a[i] = reference[i] / range;
    b[i] = mask[i] ? mean[i] / range : a[i];
  }
  const c1 = 0.01 ** 2, c2 = 0.03 ** 2;
  let total = 0, count = 0;
  for (let i = 0; i < SIZE; i++) {
    if (!mask[i]) continue;
    const x = i % SIDE, y = Math.floor(i / SIDE);
    let mA = 0, mB = 0, vA = 0, vB = 0, cov = 0;
    // Calcular momentos respecto al centro reduce la pérdida de precisión
    // cuando una textura de escaso contraste tiene una gran intensidad de fondo.
    for (let j = 0; j < 11; j++) {
      const row = reflect(y + j - 5) * SIDE;
      for (let k = 0; k < 11; k++) {
        const p = row + reflect(x + k - 5);
        const w = KERNEL[j] * KERNEL[k];
        const da = a[p] - a[i], db = b[p] - b[i];
        mA += w * da;
        mB += w * db;
        vA += w * da * da;
        vB += w * db * db;
        cov += w * da * db;
      }
    }
    mA /= MASS;
    mB /= MASS;
    vA = Math.max(0, vA / MASS - mA * mA);
    vB = Math.max(0, vB / MASS - mB * mB);
    cov = cov / MASS - mA * mB;
    mA += a[i];
    mB += b[i];
    const luminance = (2 * mA * mB + c1) / (mA * mA + mB * mB + c1);
    const structure = (2 * cov + c2) / (vA + vB + c2);
    total += luminance * structure;
    count++;
  }
  return Number.isFinite(total) ? Math.max(-1, Math.min(1, total / count)) : null;
}

/**
 * Diagnóstico de los huecos. Cada cobertura representa una fracción de 0 a 1.
 * La NLL es el promedio del logaritmo negativo de la densidad gaussiana en
 * unidades de la imagen, usando logaritmos naturales. Puede ser negativa.
 * Solo la NLL aplica el mínimo de sigma. Las coberturas evalúan sigma sin ajuste.
 */
export function diagnostics(reference, mean, sigma, mask) {
  if (reference == null) {
    return {
      metrics: {
        rmse: null, rmse_normalized: null, ssim: null, nll: null, coverage_1sigma: null,
        coverage_2sigma: null, error_std_corr: null
      },
      calibration_curve: [], sigma_floor: null
    };
  }
  // Reutilizar las comprobaciones y la correlación de Pearson de |error| y sigma.
  const { rmse, correlation, coverage2Sigma } = evaluate(reference, mean, sigma, mask);
  let lo = Infinity, hi = -Infinity;
  for (const v of reference) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  const range = hi - lo;
  // Usar una millonésima del rango. Si la imagen es constante, tomar el valor
  // absoluto de la constante como escala y usar 1 para una imagen de ceros.
  const floor = Number.isFinite(range)
    ? Math.max(Number.MIN_VALUE, 1e-6 * (range || Math.abs(hi) || 1)) : null;
  const hits = new Uint32Array(NORMAL_COVERAGE.length);
  const normalizer = 0.5 * Math.log(2 * Math.PI);
  let count = 0, nll = 0;
  for (let i = 0; i < SIZE; i++) {
    if (!mask[i]) continue;
    const error = Math.abs(reference[i] - mean[i]);
    count++;
    if (floor != null) {
      const sd = Math.max(sigma[i], floor);
      const term = normalizer + Math.log(sd) + 0.5 * (error / sd) ** 2;
      nll += (term - nll) / count;
    }
    for (let j = 0; j < hits.length; j++) if (error <= (j / 4) * sigma[i]) hits[j]++;
  }
  const curve = NORMAL_COVERAGE.map((expected, j) => ({
    sigma: j / 4, expected, observed: hits[j] / count
  }));
  return {
    metrics: {
      rmse,
      // RMSE dividido por el rango de la referencia: comparable entre imágenes y modalidades.
      rmse_normalized: Number.isFinite(range) && range > 0 && Number.isFinite(rmse) ? rmse / range : null,
      ssim: localSsim(reference, mean, mask, range),
      nll: floor != null && Number.isFinite(nll) ? nll : null,
      coverage_1sigma: curve[4].observed,
      coverage_2sigma: coverage2Sigma,
      error_std_corr: correlation
    },
    calibration_curve: curve, sigma_floor: floor
  };
}
