// Métricas de validación. Todas se calculan solo sobre los píxeles ocultos (held)
// y se normalizan por el rango de las mediciones, igual que la puntuación oficial.
import { SIDE } from '../algorithms/masks.js';

// erf de Abramowitz-Stegun 7.1.26 (error < 1.5e-7): sobra para CRPS y cobertura.
export function erf(x) {
  const s = Math.sign(x); x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return s * y;
}
export const cdf = z => 0.5 * (1 + erf(z / Math.SQRT2));
export const pdf = z => Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);

// Semianchos de los intervalos centrales nominales.
export const LEVELS = Object.freeze({ 50: 0.6744898, 80: 1.2815516, 90: 1.6448536, 95: 1.959964 });
export const RC_FRACTIONS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
export const DIST_BINS = [[1, 1], [2, 3], [4, 7], [8, 15], [16, Infinity]];

function pearson(a, b) {
  const n = a.length;
  let ma = 0, mb = 0;
  for (let i = 0; i < n; i++) { ma += a[i]; mb += b[i]; }
  ma /= n; mb /= n;
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < n; i++) { const x = a[i] - ma, y = b[i] - mb; sab += x * y; saa += x * x; sbb += y * y; }
  return saa > 0 && sbb > 0 ? sab / Math.sqrt(saa * sbb) : null;
}

// SSIM con ventana uniforme 7×7 centrada en píxeles ocultos. Solo cuentan las ventanas
// cuya referencia es conocida por completo (sin huecos del reto) y se promedian.
export function maskedSsim(truth, pred, known, held, range) {
  const C1 = (0.01 * range) ** 2, C2 = (0.03 * range) ** 2, r = 3;
  let total = 0, windows = 0;
  for (const i of held) {
    const x = i % SIDE, y = (i - x) / SIDE;
    if (x < r || y < r || x >= SIDE - r || y >= SIDE - r) continue;
    let ok = true, ma = 0, mb = 0;
    for (let dy = -r; dy <= r && ok; dy++) for (let dx = -r; dx <= r; dx++) {
      const j = i + dy * SIDE + dx;
      if (!known[j]) { ok = false; break; }
      ma += truth[j]; mb += pred[j];
    }
    if (!ok) continue;
    const n = (2 * r + 1) ** 2;
    ma /= n; mb /= n;
    let va = 0, vb = 0, c = 0;
    for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
      const j = i + dy * SIDE + dx, a = truth[j] - ma, b = pred[j] - mb;
      va += a * a; vb += b * b; c += a * b;
    }
    va /= n - 1; vb /= n - 1; c /= n - 1;
    total += ((2 * ma * mb + C1) * (2 * c + C2)) / ((ma * ma + mb * mb + C1) * (va + vb + C2));
    windows++;
  }
  return windows ? total / windows : null;
}

/**
 * @param truth  referencia (Float64Array de 256×256, válida en los píxeles conocidos)
 * @param pred   { mean, sigma|null }
 * @param held   índices ocultos evaluados
 * @param known  1 donde la referencia existe (mediciones originales)
 * @param range  rango de las mediciones (para normalizar)
 */
export function scoreRun(truth, { mean, sigma }, held, known, range) {
  const n = held.length;
  const e = new Float64Array(n);
  let se = 0, ae = 0;
  for (let k = 0; k < n; k++) {
    const i = held[k];
    e[k] = Math.abs(truth[i] - mean[i]) / range;
    se += e[k] * e[k];
    ae += e[k];
  }
  const rmse = Math.sqrt(se / n);
  const out = {
    nrmse: rmse,
    nmae: ae / n,
    psnr: rmse > 0 ? -20 * Math.log10(rmse) : null,
    ssim: maskedSsim(truth, mean, known, held, range),
    pearson: pearson(Array.from(held, i => truth[i]), Array.from(held, i => mean[i]))
  };
  if (!sigma) return out;

  const s = new Float64Array(n);
  for (let k = 0; k < n; k++) s[k] = Math.max(sigma[held[k]] / range, 1e-6);
  return { ...out, ...scoreSigma(e, s) };
}

// Métricas de incertidumbre a partir de errores absolutos normalizados e y σ normalizadas s.
export function scoreSigma(e, s) {
  const n = e.length;
  let crps = 0, nll = 0, sharp = 0;
  const hits = Object.fromEntries(Object.keys(LEVELS).map(l => [l, 0]));
  for (let k = 0; k < n; k++) {
    const z = (e[k] > 0 ? e[k] : 0) / s[k];   // |error|/σ; el CRPS gaussiano es par en z
    crps += s[k] * (z * (2 * cdf(z) - 1) + 2 * pdf(z) - 1 / Math.sqrt(Math.PI));
    nll += Math.log(s[k]) + 0.5 * Math.log(2 * Math.PI) + 0.5 * z * z;
    sharp += s[k];
    for (const [l, q] of Object.entries(LEVELS)) if (z <= q) hits[l]++;
  }
  const coverage = Object.fromEntries(Object.entries(hits).map(([l, h]) => [l, h / n]));
  // Error de calibración como en el reto: media de |cobertura − nominal| en 50/80/90/95.
  const calib = Object.entries(coverage).reduce((a, [l, c]) => a + Math.abs(c - l / 100), 0) / 4;
  // Riesgo-cobertura: error (RMSE) de los píxeles que se conservan al descartar los de mayor σ.
  const order = Array.from({ length: n }, (_, k) => k).sort((a, b) => s[a] - s[b]);
  const rc = RC_FRACTIONS.map(f => {
    const m = Math.max(1, Math.round(f * n));
    let sum = 0;
    for (let k = 0; k < m; k++) sum += e[order[k]] ** 2;
    return Math.sqrt(sum / m);
  });
  return { crps: crps / n, nll: nll / n, sharpness: sharp / n, coverage, calib_error: calib,
    unc_err_corr: pearson(e, s), rc };
}
