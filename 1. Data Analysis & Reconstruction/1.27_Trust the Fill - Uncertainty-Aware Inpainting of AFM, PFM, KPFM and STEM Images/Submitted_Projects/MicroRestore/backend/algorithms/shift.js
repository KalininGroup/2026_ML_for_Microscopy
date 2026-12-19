import { SIDE, SIZE } from './masks.js';

/**
 * Relleno por traslaciones (autosimilitud). Muchas imágenes de microscopía se repiten al
 * desplazarlas: la red atómica de STEM, los dominios alineados o las terrazas. Para cada
 * desplazamiento d se mide, solo con píxeles medidos, el error cuadrático medio entre la imagen
 * y su copia desplazada (autocorrelación enmascarada con FFT). Los desplazamientos con menor
 * error son las «traslaciones de la red». Cada píxel faltante se estima como el promedio
 * ponderado de los píxeles medidos que caen en esas traslaciones.
 *
 * Al promediar varias copias se reduce el ruido sin borrar los átomos, que es justo lo que
 * la interpolación o Fourier no logran en huecos anchos o escaneos interrumpidos.
 * Nunca se leen los valores ocultos: la máscara marca qué píxeles se pueden usar.
 */

export const SHIFT = Object.freeze({
  pad: 512,        // relleno con ceros para que la correlación no sea circular
  minShift: 4,     // los vecinos inmediatos ya los cubre la interpolación local
  minPairs: 2500,  // pares medidos mínimos para confiar en un desplazamiento
  keep: 48,        // traslaciones candidatas (mínimos locales del error)
  perPixel: 12,    // fuentes medidas que se promedian por píxel
  nms: 3           // radio de supresión de no mínimos
});

// ------------------------------------------------------------------ FFT 2D de tamaño fijo

const N = SHIFT.pad;
const LOG = Math.log2(N);
const REV = new Uint32Array(N);
for (let i = 0; i < N; i++) {
  let r = 0;
  for (let b = 0; b < LOG; b++) r |= ((i >> b) & 1) << (LOG - 1 - b);
  REV[i] = r;
}
const COS = new Float64Array(N / 2), SIN = new Float64Array(N / 2);
for (let i = 0; i < N / 2; i++) { COS[i] = Math.cos(2 * Math.PI * i / N); SIN[i] = Math.sin(2 * Math.PI * i / N); }

function fftLine(re, im, off, stride, inverse) {
  const tr = new Float64Array(N), ti = new Float64Array(N);
  for (let i = 0; i < N; i++) { tr[REV[i]] = re[off + i * stride]; ti[REV[i]] = im[off + i * stride]; }
  const sign = inverse ? 1 : -1;
  for (let len = 2; len <= N; len <<= 1) {
    const half = len >> 1, step = N / len;
    for (let i = 0; i < N; i += len) {
      for (let j = 0; j < half; j++) {
        const wr = COS[j * step], wi = sign * SIN[j * step];
        const a = i + j, b = a + half;
        const xr = tr[b] * wr - ti[b] * wi, xi = tr[b] * wi + ti[b] * wr;
        tr[b] = tr[a] - xr; ti[b] = ti[a] - xi;
        tr[a] += xr; ti[a] += xi;
      }
    }
  }
  const scale = inverse ? 1 / N : 1;
  for (let i = 0; i < N; i++) { re[off + i * stride] = tr[i] * scale; im[off + i * stride] = ti[i] * scale; }
}

function fft2(re, im, inverse) {
  for (let r = 0; r < N; r++) fftLine(re, im, r * N, 1, inverse);
  for (let c = 0; c < N; c++) fftLine(re, im, c, N, inverse);
}

// Copia una imagen 256×256 en la esquina de una matriz N×N y la transforma.
function spectrum(values) {
  const re = new Float64Array(N * N), im = new Float64Array(N * N);
  for (let y = 0; y < SIDE; y++) for (let x = 0; x < SIDE; x++) re[y * N + x] = values[y * SIDE + x];
  fft2(re, im, false);
  return { re, im };
}

// Σ_x f(x) g(x + d) para todos los d, en orden circular de N×N.
function correlate(F, G) {
  const re = new Float64Array(N * N), im = new Float64Array(N * N);
  for (let i = 0; i < N * N; i++) {
    re[i] = F.re[i] * G.re[i] + F.im[i] * G.im[i];
    im[i] = F.re[i] * G.im[i] - F.im[i] * G.re[i];
  }
  fft2(re, im, true);
  return re;
}

// ------------------------------------------------------------------ traslaciones

/**
 * Devuelve las traslaciones con menor error medio entre la imagen y su copia desplazada.
 * Cada elemento: { dy, dx, mse, pairs }. Ordenadas de mejor a peor.
 */
export function findShifts(pixels, mask, options = {}) {
  const { minShift, minPairs, keep, nms } = { ...SHIFT, ...options };
  let sum = 0, n = 0;
  for (let i = 0; i < SIZE; i++) if (!mask[i]) { sum += pixels[i]; n++; }
  if (n < minPairs) return [];
  const mu = sum / n;
  const V = new Float64Array(SIZE), X = new Float64Array(SIZE), X2 = new Float64Array(SIZE);
  for (let i = 0; i < SIZE; i++) if (!mask[i]) { V[i] = 1; X[i] = pixels[i] - mu; X2[i] = X[i] * X[i]; }
  const FV = spectrum(V), FX = spectrum(X), FX2 = spectrum(X2);
  const pairs = correlate(FV, FV);      // Σ V(x) V(x+d)
  const b = correlate(FX2, FV);         // Σ X²(x) V(x+d)
  const c = correlate(FV, FX2);         // Σ V(x) X²(x+d)
  const d = correlate(FX, FX);          // Σ X(x) X(x+d)

  // Error medio por desplazamiento en una rejilla (2·SIDE−1)², centrada en d = 0.
  const R = SIDE - 1, W = 2 * R + 1;
  const mse = new Float64Array(W * W).fill(Infinity);
  const count = new Float64Array(W * W);
  for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) {
    if (dy * dy + dx * dx < minShift * minShift) continue;
    const k = ((dy + N) % N) * N + ((dx + N) % N);
    const p = Math.round(pairs[k]);
    if (p < minPairs) continue;
    const s2 = b[k] + c[k] - 2 * d[k];
    const g = (dy + R) * W + (dx + R);
    mse[g] = Math.max(s2, 0) / p;
    count[g] = p;
  }

  // Mínimos locales (supresión de no mínimos) para no repetir la misma traslación.
  const found = [];
  for (let y = 0; y < W; y++) for (let x = 0; x < W; x++) {
    const g = y * W + x, v = mse[g];
    if (!Number.isFinite(v)) continue;
    let isMin = true;
    for (let u = -nms; u <= nms && isMin; u++) for (let w = -nms; w <= nms; w++) {
      if (!u && !w) continue;
      const yy = y + u, xx = x + w;
      if (yy < 0 || xx < 0 || yy >= W || xx >= W) continue;
      const o = mse[yy * W + xx];
      if (o < v || (o === v && yy * W + xx < g)) { isMin = false; break; }
    }
    if (isMin) found.push({ dy: y - R, dx: x - R, mse: v, pairs: count[g] });
  }
  found.sort((p, q) => p.mse - q.mse);
  return found.slice(0, keep);
}

/**
 * Estima los píxeles con mask = 1 a partir de los medidos que caen en las mejores traslaciones.
 * Devuelve { mean, sigma, valid, shifts }. valid[i] = 0 si ninguna traslación tenía fuente medida
 * (el llamador decide el respaldo). `shifts` permite reutilizar las traslaciones ya halladas.
 */
export function shiftFill(pixels, mask, { shifts = null, perPixel = SHIFT.perPixel } = {}) {
  const list = shifts ?? findShifts(pixels, mask);
  const mean = new Float64Array(SIZE), sigma = new Float64Array(SIZE), valid = new Uint8Array(SIZE);
  if (!list.length) return { mean, sigma, valid, shifts: list };
  const best = list[0].mse || 1e-12;
  // Peso relativo: una traslación con el doble de error pesa cuatro veces menos.
  const weights = list.map(s => (best / Math.max(s.mse, 1e-12)) ** 2);
  for (let y = 0; y < SIDE; y++) for (let x = 0; x < SIDE; x++) {
    const i = y * SIDE + x;
    if (!mask[i]) continue;
    let sw = 0, sv = 0, sv2 = 0, se = 0, used = 0;
    for (let k = 0; k < list.length && used < perPixel; k++) {
      const yy = y + list[k].dy, xx = x + list[k].dx;
      if (yy < 0 || xx < 0 || yy >= SIDE || xx >= SIDE) continue;
      const j = yy * SIDE + xx;
      if (mask[j]) continue;
      const w = weights[k], v = pixels[j];
      sw += w; sv += w * v; sv2 += w * v * v; se += w * list[k].mse; used++;
    }
    if (!used) continue;
    const m = sv / sw;
    mean[i] = m;
    valid[i] = 1;
    // Error esperado de una copia (mse/2 por cada lado) más la dispersión entre copias.
    const spread = Math.max(0, sv2 / sw - m * m);
    sigma[i] = Math.sqrt(se / sw / 2 + spread / used);
  }
  return { mean, sigma, valid, shifts: list };
}
