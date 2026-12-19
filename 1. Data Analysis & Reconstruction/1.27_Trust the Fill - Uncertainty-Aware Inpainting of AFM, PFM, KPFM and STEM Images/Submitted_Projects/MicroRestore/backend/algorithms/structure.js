import { SIDE, SIZE } from './masks.js';
import { reconstructRaw } from './inpainting.js';
import { biharmonicFill } from './biharmonic.js';
import { readFileSync } from 'node:fs';
import { sigmaFeatures, FEATURES } from './sigmaFeatures.js';
import { applySigmaModel } from './sigmaModel.js';
import { calibrationFactor } from './calibration.js';
import { shiftFill } from './shift.js';

/**
 * Reconstrucción con estructura (v2). Dos casos que la interpolación local hace mal:
 *
 * 1. Escaneo detenido (cutoff): cada columna pierde un tramo final contiguo. Se ajusta un
 *    modelo autorregresivo AR(p) a lo largo del eje de barrido con los datos visibles y se
 *    extrapola. La media decae hacia el valor medio y σ crece con la distancia al último dato
 *    (varianza de pronóstico del AR). El orden p y la escala de σ se eligen ocultando las
 *    últimas filas visibles y prediciéndolas (validación interna).
 *
 * 2. Huecos con textura o red periódica: relleno por umbral iterativo en Fourier (la red de
 *    STEM es casi dispersa en frecuencia). Se mezcla con la interpolación local con el peso que
 *    mejor predice una copia desplazada de la máscara sobre píxeles medidos.
 *
 * Nunca se leen los valores ocultos de la máscara real.
 */

export const STRUCTURE = Object.freeze({
  version: 'structured-v2',
  arOrders: [2, 4, 8, 16, 32, 48],
  fourierIterations: 48,
  holdoutTrials: 2,
  weights: [0, 0.25, 0.5, 0.75, 1],
  // Peso del relleno biarmónico frente a la interpolación local (se elige por validación interna).
  biharmonic: [0, 0.5, 1],
  // Suavizado horizontal (σ en píxeles) del historial antes del AR: evita rayas por columna.
  arSmooth: [2, 6]
});

// ------------------------------------------------------------------ utilidades

function stats(pixels, mask) {
  let lo = Infinity, hi = -Infinity, sum = 0, n = 0;
  for (let i = 0; i < SIZE; i++) {
    if (mask[i]) continue;
    const v = pixels[i];
    lo = Math.min(lo, v); hi = Math.max(hi, v); sum += v; n++;
  }
  return { lo, hi, range: hi - lo, mean: sum / n, n };
}

function quantile(sorted, q) {
  const position = (sorted.length - 1) * q;
  const low = Math.floor(position), high = Math.min(sorted.length - 1, low + 1);
  return sorted[low] + (sorted[high] - sorted[low]) * (position - low);
}

// Factor que lleva |error|/σ a la cobertura gaussiana (68,27 % en 1σ y 95,45 % en 2σ).
function factorFrom(ratios, clamp = [0.3, 8]) {
  if (ratios.length < 100) return null;
  ratios.sort((a, b) => a - b);
  const f = Math.sqrt(quantile(ratios, 0.6827) * quantile(ratios, 0.9545) / 2);
  return Number.isFinite(f) && f > 0 ? Math.min(clamp[1], Math.max(clamp[0], f)) : null;
}

// ------------------------------------------------------------------ escaneo detenido

// Índice lineal para (t, c): t avanza hacia la zona perdida, c recorre la otra dirección.
const ORIENTS = {
  bottom: (t, c) => t * SIDE + c,
  top: (t, c) => (SIDE - 1 - t) * SIDE + c,
  right: (t, c) => c * SIDE + t,
  left: (t, c) => c * SIDE + (SIDE - 1 - t)
};

/** Devuelve { orient, last } si la máscara es un escaneo detenido; last[c] = último t visible. */
export function detectCutoff(mask) {
  for (const [orient, at] of Object.entries(ORIENTS)) {
    const last = new Int32Array(SIDE);
    let ok = true, fullRows = 0;
    for (let c = 0; c < SIDE && ok; c++) {
      let t = 0;
      while (t < SIDE && !mask[at(t, c)]) t++;
      last[c] = t - 1;
      for (let u = t; u < SIDE; u++) if (!mask[at(u, c)]) { ok = false; break; }
      if (t === SIDE) ok = false; // columna completa: no es un corte en esta dirección
    }
    if (!ok) continue;
    const minLast = Math.min(...last), maxLast = Math.max(...last);
    if (minLast < 16 || maxLast - minLast > 2) continue; // el corte debe ser casi recto
    fullRows = SIDE - 1 - maxLast;
    if (fullRows >= 1) return { orient, last, at };
  }
  return null;
}

// Levinson-Durbin: coeficientes AR y varianza del ruido a partir de la autocovarianza.
function levinson(gamma, p) {
  let phi = new Float64Array(p + 1), err = gamma[0];
  if (!(err > 0)) return { phi: new Float64Array(p + 1), noise: 0 };
  for (let k = 1; k <= p; k++) {
    let acc = gamma[k];
    for (let j = 1; j < k; j++) acc -= phi[j] * gamma[k - j];
    const kappa = acc / err;
    const next = Float64Array.from(phi);
    next[k] = kappa;
    for (let j = 1; j < k; j++) next[j] = phi[j] - kappa * phi[k - j];
    phi = next;
    err *= 1 - kappa * kappa;
    if (!(err > 0)) { err = 1e-12 * gamma[0]; break; }
  }
  return { phi, noise: err };
}

/** Ajusta AR(p) con las filas t < rows (todas visibles) y devuelve el modelo. */
function fitAR(pixels, at, rows, p) {
  let sum = 0, n = 0;
  const from = Math.max(0, rows - 96); // media local de la parte final del escaneo
  for (let t = from; t < rows; t++) for (let c = 0; c < SIDE; c++) { sum += pixels[at(t, c)]; n++; }
  const mu = sum / n;
  const gamma = new Float64Array(p + 1);
  for (let l = 0; l <= p; l++) {
    let acc = 0, m = 0;
    for (let c = 0; c < SIDE; c++)
      for (let t = 0; t + l < rows; t++) { acc += (pixels[at(t, c)] - mu) * (pixels[at(t + l, c)] - mu); m++; }
    gamma[l] = m ? acc / m : 0;
  }
  const { phi, noise } = levinson(gamma, p);
  return { mu, phi, noise, p, variance: gamma[0] };
}

/** Pronóstico por columna desde last[c]+1 hasta steps filas. Devuelve media y σ por (t, c). */
function forecastAR(pixels, at, last, model, mean, sigma) {
  const { mu, phi, noise, p, variance } = model;
  const psi = [1];
  const horizon = SIDE;
  for (let h = 1; h < horizon; h++) {
    let s = 0;
    for (let j = 1; j <= Math.min(h, p); j++) s += phi[j] * psi[h - j];
    psi.push(s);
  }
  const cumVar = new Float64Array(horizon + 1);
  for (let h = 1; h <= horizon; h++) cumVar[h] = Math.min(variance, cumVar[h - 1] + noise * psi[h - 1] ** 2);
  const series = new Float64Array(SIDE);
  for (let c = 0; c < SIDE; c++) {
    for (let t = 0; t <= last[c]; t++) series[t] = pixels[at(t, c)] - mu;
    for (let t = last[c] + 1; t < SIDE; t++) {
      let s = 0;
      for (let j = 1; j <= p && t - j >= 0; j++) s += phi[j] * series[t - j];
      series[t] = s;
      const i = at(t, c);
      mean[i] = mu + s;
      sigma[i] = Math.sqrt(Math.max(cumVar[t - last[c]], 1e-30));
    }
  }
}

// Predictor lineal 2D: fila t a partir de las p filas anteriores en una ventana de ±r columnas.
function fitLS2D(pixels, at, rows, p, r, ridge = 1e-3) {
  let sum = 0, n = 0;
  const from = Math.max(0, rows - 96);
  for (let t = from; t < rows; t++) for (let c = 0; c < SIDE; c++) { sum += pixels[at(t, c)]; n++; }
  const mu = sum / n, k = p * (2 * r + 1);
  const A = new Float64Array(k * k), b = new Float64Array(k), x = new Float64Array(k);
  let variance = 0, m = 0;
  for (let t = p; t < rows; t++)
    for (let c = 0; c < SIDE; c++) {
      let q = 0;
      for (let j = 1; j <= p; j++)
        for (let d = -r; d <= r; d++) x[q++] = pixels[at(t - j, Math.min(SIDE - 1, Math.max(0, c + d)))] - mu;
      const y = pixels[at(t, c)] - mu;
      variance += y * y; m++;
      for (let u = 0; u < k; u++) { b[u] += x[u] * y; for (let v = u; v < k; v++) A[u * k + v] += x[u] * x[v]; }
    }
  for (let u = 0; u < k; u++) for (let v = 0; v < u; v++) A[u * k + v] = A[v * k + u];
  const scale = A.reduce((a, v, i) => (i % (k + 1) === 0 ? a + v : a), 0) / k;
  for (let u = 0; u < k; u++) A[u * k + u] += ridge * scale + 1e-12;
  // Eliminación gaussiana con pivoteo parcial.
  const coef = Float64Array.from(b);
  for (let col = 0; col < k; col++) {
    let piv = col;
    for (let row = col + 1; row < k; row++) if (Math.abs(A[row * k + col]) > Math.abs(A[piv * k + col])) piv = row;
    if (piv !== col) {
      for (let v = 0; v < k; v++) [A[col * k + v], A[piv * k + v]] = [A[piv * k + v], A[col * k + v]];
      [coef[col], coef[piv]] = [coef[piv], coef[col]];
    }
    const diag = A[col * k + col];
    for (let row = col + 1; row < k; row++) {
      const f = A[row * k + col] / diag;
      if (!f) continue;
      for (let v = col; v < k; v++) A[row * k + v] -= f * A[col * k + v];
      coef[row] -= f * coef[col];
    }
  }
  for (let row = k - 1; row >= 0; row--) {
    let acc = coef[row];
    for (let v = row + 1; v < k; v++) acc -= A[row * k + v] * coef[v];
    coef[row] = acc / A[row * k + row];
  }
  return { mu, coef, p, r, variance: variance / m };
}

function forecastLS2D(pixels, at, last, model, mean) {
  const { mu, coef, p, r } = model;
  const grid = new Float64Array(SIZE); // valores centrados en coordenadas (t, c)
  const minLast = Math.min(...last);
  for (let c = 0; c < SIDE; c++) for (let t = 0; t <= last[c]; t++) grid[t * SIDE + c] = pixels[at(t, c)] - mu;
  for (let t = minLast + 1; t < SIDE; t++) {
    for (let c = 0; c < SIDE; c++) {
      if (t <= last[c]) continue;
      let s = 0, q = 0;
      for (let j = 1; j <= p; j++)
        for (let d = -r; d <= r; d++) s += coef[q++] * grid[(t - j) * SIDE + Math.min(SIDE - 1, Math.max(0, c + d))];
      grid[t * SIDE + c] = s;
      mean[at(t, c)] = mu + s;
    }
  }
}

// Suaviza a lo largo de c (perpendicular al barrido) solo con datos medidos. Devuelve una
// matriz en coordenadas de imagen; los huecos conservan el valor suavizado de su fila.
function smoothAcross(pixels, mask, at, s) {
  const out = new Float64Array(SIZE);
  const r = Math.ceil(3 * s), g = Array.from({ length: 2 * r + 1 }, (_, k) => Math.exp(-((k - r) ** 2) / (2 * s * s)));
  for (let t = 0; t < SIDE; t++) for (let c = 0; c < SIDE; c++) {
    let sw = 0, sv = 0;
    for (let k = -r; k <= r; k++) {
      const cc = c + k;
      if (cc < 0 || cc >= SIDE) continue;
      const j = at(t, cc);
      if (mask[j]) continue;
      sw += g[k + r]; sv += g[k + r] * pixels[j];
    }
    out[at(t, c)] = sw ? sv / sw : 0;
  }
  return out;
}

// Relleno por traslaciones en las filas t > lst[c]. Donde ninguna traslación tiene fuente
// medida (bordes, zonas profundas) se usa el AR sobre el historial suavizado.
function cutoffShift(pixels, mask, at, rows, lst, mean, smooth) {
  const temp = Uint8Array.from(mask);
  for (let c = 0; c < SIDE; c++) for (let t = lst[c] + 1; t < SIDE; t++) temp[at(t, c)] = 1;
  const filled = shiftFill(pixels, temp);
  const fallback = new Float64Array(SIZE), unused = new Float64Array(SIZE);
  forecastAR(smooth, at, lst, fitAR(smooth, at, rows, Math.min(4, Math.floor(rows / 2) - 1)), fallback, unused);
  for (let c = 0; c < SIDE; c++) for (let t = lst[c] + 1; t < SIDE; t++) {
    const i = at(t, c);
    mean[i] = filled.valid[i] ? filled.mean[i] : fallback[i];
  }
}

function reconstructCutoff(pixels, mask, cut) {
  const { at, last } = cut;
  const minLast = Math.min(...last);
  const missingRows = SIDE - 1 - minLast;
  // Validación: ocultar las últimas filas visibles como si el escaneo se hubiera detenido antes.
  const hold = Math.max(4, Math.min(missingRows, Math.floor((minLast + 1) / 2)));
  const trainRows = minLast + 1 - hold;
  const fakeLast = new Int32Array(SIDE).fill(trainRows - 1);
  const heldIdx = [];
  for (let c = 0; c < SIDE; c++) for (let t = trainRows; t <= minLast; t++) heldIdx.push(at(t, c));

  // Candidatos: AR 1D por columna y predictor lineal 2D. Cada uno: run(rows, last) -> media.
  const candidates = [];
  for (const p of STRUCTURE.arOrders) if (p < trainRows / 2)
    candidates.push({ kind: 'ar', label: `ar${p}`, run: (rows, lst, mean, sigma) => forecastAR(pixels, at, lst, fitAR(pixels, at, rows, p), mean, sigma) });
  for (const [p, r] of [[4, 1], [8, 2], [16, 2]]) if (p < trainRows / 2)
    candidates.push({ kind: 'ls2d', label: `ls${p}x${2 * r + 1}`, run: (rows, lst, mean) => forecastLS2D(pixels, at, lst, fitLS2D(pixels, at, rows, p, r), mean) });
  // AR sobre el historial suavizado: la extrapolación no arrastra el ruido de la última línea.
  const smoothed = {};
  for (const b of STRUCTURE.arSmooth) {
    const smooth = smoothed[b] = smoothAcross(pixels, mask, at, b);
    for (const p of [4, 16]) if (p < trainRows / 2)
      candidates.push({ kind: 'ar', label: `ar${p}s${b}`, run: (rows, lst, mean, sigma) => forecastAR(smooth, at, lst, fitAR(smooth, at, rows, p), mean, sigma) });
  }
  // Traslaciones de la red: copia promediada de zonas medidas que se repiten (STEM, dominios).
  candidates.push({ kind: 'shift', label: 'shift', run: (rows, lst, mean) => cutoffShift(pixels, mask, at, rows, lst, mean, smoothed[STRUCTURE.arSmooth.at(-1)]) });

  let best = null;
  for (const cand of candidates) {
    const mean = new Float64Array(SIZE), sigma = new Float64Array(SIZE);
    cand.run(trainRows, fakeLast, mean, sigma);
    let se = 0;
    for (const i of heldIdx) { const e = pixels[i] - mean[i]; se += e * e; }
    const rmse = Math.sqrt(se / heldIdx.length);
    if (Number.isFinite(rmse) && (!best || rmse < best.rmse)) best = { cand, rmse, mean, sigma };
  }

  // σ empírica por distancia al último dato (h), medida en las filas ocultadas.
  // Más allá de lo validado crece hacia la desviación de la imagen (como un proceso estacionario).
  const { mean: total, n } = stats(pixels, mask);
  let v = 0;
  for (let i = 0; i < SIZE; i++) if (!mask[i]) v += (pixels[i] - total) ** 2;
  const sdTotal = Math.sqrt(v / n);
  const sigmaAt = new Float64Array(SIDE + 1);
  if (best) {
    const se = new Float64Array(hold + 1), cnt = new Float64Array(hold + 1);
    for (let c = 0; c < SIDE; c++) for (let t = trainRows; t <= minLast; t++) {
      const h = t - trainRows + 1, i = at(t, c);
      se[h] += (pixels[i] - best.mean[i]) ** 2; cnt[h]++;
    }
    let run = 0;
    for (let h = 1; h <= SIDE; h++) {
      const measured = h <= hold ? Math.sqrt(se[h] / cnt[h]) : 0;
      const extrap = Math.sqrt(se[hold] / cnt[hold]) + (sdTotal - Math.sqrt(se[hold] / cnt[hold])) * Math.min(1, (h - hold) / Math.max(hold, 1));
      run = Math.max(run, h <= hold ? measured : Math.max(extrap, measured));
      sigmaAt[h] = run;
    }
  }

  // Extrapolación en Fourier (continúa redes periódicas) mezclada con el mejor candidato.
  const W = STRUCTURE.weights;
  let w = 0, stage = 0;
  const ratios = [];
  const sigmaFor = (i, t, c, lst) => sigmaAt[Math.max(1, t - lst[c])];
  if (best) {
    const temp = Uint8Array.from(mask);
    for (const i of heldIdx) temp[i] = 1;
    const start = Float64Array.from(best.mean, (v, i) => (temp[i] ? v : pixels[i]));
    const stages = fourierFill(pixels, temp, start);
    let bestScore = Infinity;
    stages.forEach((f, s) => W.forEach(wk => {
      let se = 0;
      for (const i of heldIdx) { const e = pixels[i] - (wk * f[i] + (1 - wk) * best.mean[i]); se += e * e; }
      if (se < bestScore) { bestScore = se; w = wk; stage = s; }
    }));
    const f = stages[stage];
    for (let c = 0; c < SIDE; c++) for (let t = trainRows; t <= minLast; t++) {
      const i = at(t, c);
      const m = w * f[i] + (1 - w) * best.mean[i];
      const s = Math.hypot(sigmaFor(i, t, c, fakeLast), 2 * w * (1 - w) * (f[i] - best.mean[i]));
      if (s > 0) ratios.push(Math.abs(pixels[i] - m) / s);
    }
  }

  const base = new Float64Array(SIZE), unused = new Float64Array(SIZE);
  for (let i = 0; i < SIZE; i++) if (!mask[i]) base[i] = pixels[i];
  (best?.cand ?? candidates[0]).run(minLast + 1, last, base, unused);
  const f = w > 0 ? fourierFill(pixels, mask, base)[stage] : base;
  const mean = new Float64Array(SIZE), sigma = new Float64Array(SIZE);
  const factor = factorFrom(ratios);
  const { lo, hi } = stats(pixels, mask);
  for (let c = 0; c < SIDE; c++) for (let t = last[c] + 1; t < SIDE; t++) {
    const i = at(t, c);
    mean[i] = Math.max(lo, Math.min(hi, w * f[i] + (1 - w) * base[i]));
    sigma[i] = Math.hypot(sigmaFor(i, t, c, last), 2 * w * (1 - w) * (f[i] - base[i])) * (factor ?? 1);
  }
  for (let i = 0; i < SIZE; i++) if (!mask[i]) mean[i] = pixels[i];
  return {
    mean, sigma,
    calibration: { factor: factor ?? 1, samples: ratios.length, trials: 1, applied: !!factor, method: 'cutoff-holdout' },
    strategy: { kind: 'cutoff', orient: cut.orient, model: best?.cand.label ?? 'ar', fourier_weight: w, fourier_stage: stage }
  };
}

// ------------------------------------------------------------------ Fourier

function fft1d(re, im, inverse) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (2 * Math.PI / len) * (inverse ? 1 : -1);
    const wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let j = 0; j < len / 2; j++) {
        const a = i + j, b = a + len / 2;
        const xr = re[b] * cr - im[b] * ci, xi = re[b] * ci + im[b] * cr;
        re[b] = re[a] - xr; im[b] = im[a] - xi;
        re[a] += xr; im[a] += xi;
        const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
      }
    }
  }
  if (inverse) for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
}

const rowRe = new Float64Array(SIDE), rowIm = new Float64Array(SIDE);
function fft2d(re, im, inverse) {
  for (let pass = 0; pass < 2; pass++) {
    for (let a = 0; a < SIDE; a++) {
      for (let b = 0; b < SIDE; b++) {
        const i = pass ? b * SIDE + a : a * SIDE + b;
        rowRe[b] = re[i]; rowIm[b] = im[i];
      }
      fft1d(rowRe, rowIm, inverse);
      for (let b = 0; b < SIDE; b++) {
        const i = pass ? b * SIDE + a : a * SIDE + b;
        re[i] = rowRe[b]; im[i] = rowIm[b];
      }
    }
  }
}

/**
 * Umbral iterativo en Fourier. `start` es la estimación inicial (huecos ya rellenos).
 * Devuelve las estimaciones en varios niveles de umbral (de liso a detallado).
 */
function fourierFill(pixels, mask, start, iterations = STRUCTURE.fourierIterations, stages = 6) {
  const x = Float64Array.from(start);
  const re = new Float64Array(SIZE), im = new Float64Array(SIZE);
  const snapshots = [];
  let maxAC = 0;
  {
    re.set(x); im.fill(0); fft2d(re, im, false);
    for (let i = 1; i < SIZE; i++) maxAC = Math.max(maxAC, Math.hypot(re[i], im[i]));
  }
  const hiT = 0.25 * maxAC, loT = 0.004 * maxAC;
  const every = Math.floor(iterations / stages);
  for (let it = 0; it < iterations; it++) {
    const tau = hiT * (loT / hiT) ** (it / (iterations - 1));
    re.set(x); im.fill(0);
    fft2d(re, im, false);
    for (let i = 1; i < SIZE; i++) if (Math.hypot(re[i], im[i]) < tau) { re[i] = 0; im[i] = 0; }
    fft2d(re, im, true);
    for (let i = 0; i < SIZE; i++) x[i] = mask[i] ? re[i] : pixels[i];
    if ((it + 1) % every === 0) snapshots.push(Float64Array.from(x));
  }
  return snapshots;
}

// Copias desplazadas de la máscara sobre píxeles medidos (igual idea que la calibración).
function holdoutMasks(mask, trials) {
  let seed = 0x2545f491;
  const next = () => (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296;
  const result = [];
  for (let k = 0; k < trials; k++) {
    const pick = () => Math.round((next() < 0.5 ? -1 : 1) * (SIDE * 0.15 + Math.floor(next() * SIDE * 0.35)));
    const dx = pick(), dy = pick();
    const temp = Uint8Array.from(mask), held = [];
    for (let i = 0; i < SIZE; i++) {
      if (!mask[i]) continue;
      const j = ((Math.floor(i / SIDE) + dy + SIDE) % SIDE) * SIDE + ((i % SIDE) + dx + SIDE) % SIDE;
      if (!mask[j] && !temp[j]) { temp[j] = 1; held.push(j); }
    }
    // Debe quedar contexto visible suficiente para reconstruir el ensayo.
    let visible = 0;
    for (let i = 0; i < SIZE; i++) visible += temp[i] ? 0 : 1;
    if (held.length >= 150 && visible >= 1000) result.push({ temp, held });
  }
  return result;
}

function reconstructHoles(pixels, mask) {
  const base = reconstructRaw(pixels, mask);
  const trials = holdoutMasks(mask, STRUCTURE.holdoutTrials);
  if (!trials.length) {
    const cal = calibrationFactor(pixels, mask, (p, m) => reconstructRaw(p, m));
    if (cal.applied) for (let i = 0; i < SIZE; i++) if (mask[i]) base.sigma[i] *= cal.factor;
    return { ...base, calibration: cal, strategy: { kind: 'local' } };
  }
  // Para cada ensayo: local, biarmónico y etapas de Fourier; acumula el error cuadrático
  // por (peso biarmónico, etapa, peso Fourier).
  const W = STRUCTURE.weights, B = STRUCTURE.biharmonic;
  let score = null, records = [];
  for (const { temp, held } of trials) {
    const local = reconstructRaw(pixels, temp);
    const bih = biharmonicFill(pixels, temp);
    // Etapas de Fourier (de liso a detallado). Las traslaciones (shift.js) se probaron aquí y
    // empeoraban algunos huecos con solo 2 ensayos de validación: se usan solo en el barrido interrumpido.
    const stages = fourierFill(pixels, temp, local.mean);
    if (!score) score = B.map(() => stages.map(() => new Float64Array(W.length)));
    B.forEach((beta, q) => stages.forEach((f, s) => {
      for (const j of held) {
        const truth = pixels[j], base = (1 - beta) * local.mean[j] + beta * bih[j];
        W.forEach((w, k) => { const e = truth - (w * f[j] + (1 - w) * base); score[q][s][k] += e * e; });
      }
    }));
    records.push({ held, local, bih, stages });
  }
  let bestQ = 0, bestS = 0, bestK = 0;
  score.forEach((grid, q) => grid.forEach((row, s) => row.forEach((v, k) => { if (v < score[bestQ][bestS][bestK]) { bestQ = q; bestS = s; bestK = k; } })));
  const w = W[bestK], beta = B[bestQ];

  // σ: dispersión local + desacuerdo entre local y Fourier; escala calibrada con los mismos ensayos.
  const combine = (local, bih, f) => {
    const mean = new Float64Array(SIZE), sigma = new Float64Array(SIZE);
    for (let i = 0; i < SIZE; i++) {
      const base = (1 - beta) * local.mean[i] + beta * bih[i];
      mean[i] = w * f[i] + (1 - w) * base;
      const d = w > 0 && w < 1 ? f[i] - base : 0;
      // El desacuerdo entre local y biarmónico también cuenta como incertidumbre.
      const g = beta > 0 && beta < 1 ? bih[i] - local.mean[i] : 0;
      sigma[i] = Math.sqrt(local.sigma[i] ** 2 + (w * (1 - w) * 2 * d) ** 2 + (beta * (1 - beta) * 2 * g) ** 2);
    }
    return { mean, sigma };
  };
  const ratios = [];
  for (const { held, local, bih, stages } of records) {
    const { mean, sigma } = combine(local, bih, stages[bestS]);
    for (const j of held) if (sigma[j] > 1e-12) ratios.push(Math.abs(pixels[j] - mean[j]) / sigma[j]);
  }
  const fourier = w > 0 ? fourierFill(pixels, mask, base.mean)[bestS] : base.mean;
  const out = combine(base, beta > 0 ? biharmonicFill(pixels, mask) : base.mean, fourier);
  const factor = factorFrom(ratios, [0.5, 6]);
  const { lo, hi } = stats(pixels, mask);
  for (let i = 0; i < SIZE; i++) {
    if (!mask[i]) { out.mean[i] = pixels[i]; out.sigma[i] = 0; continue; }
    out.mean[i] = Math.max(lo, Math.min(hi, out.mean[i]));
    if (factor) out.sigma[i] *= factor;
  }
  return {
    ...out,
    alt: base.mean,
    calibration: { factor: factor ?? 1, samples: ratios.length, trials: records.length, applied: !!factor, method: 'geometry-holdout' },
    strategy: { kind: w === 0 ? 'local' : w === 1 ? 'fourier' : 'blend', fourier_weight: w, fourier_stage: bestS, biharmonic_weight: beta }
  };
}

// ------------------------------------------------------------------ entrada

// Modelo de σ entrenado con validación en las 122 imágenes (scripts/fit-sigma.js). Opcional.
let sigmaModel;
function loadSigmaModel() {
  if (sigmaModel === undefined) {
    try {
      const m = JSON.parse(readFileSync(new URL('../reto-127/sigma-model.json', import.meta.url), 'utf8'));
      sigmaModel = m.features?.join() === FEATURES.join() ? m : null;
    } catch { sigmaModel = null; }
  }
  return sigmaModel;
}

/**
 * Reconstrucción v2. Mismo contrato que reconstructCalibrated() más `strategy`.
 * pixels: Float64Array 256×256 (valores en huecos ignorados); mask: 1 = falta.
 * La σ entregada es la calibrada por imagen con copias desplazadas de la máscara real.
 * { sigmaModel: true } aplica además el modelo global de σ (reto-127/sigma-model.json). En el
 * servidor oficial mejoró la correlación σ–error pero empeoró la calibración y el CRPS, por eso
 * está desactivado por defecto. La salida incluye `alt` en ambos casos.
 */
export function reconstructStructured(pixels, mask, { sigmaModel: useModel = false, modality = null } = {}) {
  const { range } = stats(pixels, mask);
  if (!(range > 0)) return { ...reconstructRaw(pixels, mask), calibration: null, strategy: { kind: 'flat' } };
  const cut = detectCutoff(mask);
  const result = cut ? reconstructCutoff(pixels, mask, cut) : reconstructHoles(pixels, mask);
  const alt = result.alt ?? reconstructRaw(pixels, mask).mean;
  const model = useModel ? loadSigmaModel() : null;
  if (!model) return { ...result, alt };
  const features = sigmaFeatures(pixels, mask, result.mean, result.sigma, alt);
  const sigma = applySigmaModel(model, features, mask, result.sigma, modality);
  return { ...result, alt, sigma, sigma_before_model: result.sigma,
    calibration: { factor: model.scale, samples: model.trained_on.pixels, trials: model.trained_on.runs, applied: true, method: 'sigma-model' } };
}
