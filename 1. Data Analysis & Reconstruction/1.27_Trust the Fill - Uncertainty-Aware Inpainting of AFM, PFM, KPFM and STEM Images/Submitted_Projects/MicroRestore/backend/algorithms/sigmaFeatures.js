// Rasgos por píxel para estimar la incertidumbre. Solo usan la media reconstruida, σ base y
// las mediciones visibles: nunca los valores ocultos.
import { SIDE, SIZE } from './masks.js';

export const FEATURES = ['bias', 'log_sigma', 'log_dist', 'log_hole', 'log_grad', 'log_texture', 'log_disagree', 'log_texture3', 'deviation', 'context', 'level'];

// Distancia euclídea aproximada (chamfer 3-4) al dato visible más cercano, en píxeles.
export function distanceToObserved(mask) {
  const d = new Float64Array(SIZE);
  for (let i = 0; i < SIZE; i++) d[i] = mask[i] ? 1e9 : 0;
  const relax = (i, j, w) => { if (d[j] + w < d[i]) d[i] = d[j] + w; };
  for (let y = 0; y < SIDE; y++) for (let x = 0; x < SIDE; x++) {
    const i = y * SIDE + x;
    if (x > 0) relax(i, i - 1, 3);
    if (y > 0) { relax(i, i - SIDE, 3); if (x > 0) relax(i, i - SIDE - 1, 4); if (x < SIDE - 1) relax(i, i - SIDE + 1, 4); }
  }
  for (let y = SIDE - 1; y >= 0; y--) for (let x = SIDE - 1; x >= 0; x--) {
    const i = y * SIDE + x;
    if (x < SIDE - 1) relax(i, i + 1, 3);
    if (y < SIDE - 1) { relax(i, i + SIDE, 3); if (x < SIDE - 1) relax(i, i + SIDE + 1, 4); if (x > 0) relax(i, i + SIDE - 1, 4); }
  }
  return d.map(v => v / 3);
}

// Tamaño (píxeles) del hueco conexo (4 vecinos) al que pertenece cada píxel oculto.
export function holeSizes(mask) {
  const size = new Uint32Array(SIZE), seen = new Uint8Array(SIZE);
  for (let s = 0; s < SIZE; s++) {
    if (!mask[s] || seen[s]) continue;
    const stack = [s], cells = [];
    seen[s] = 1;
    while (stack.length) {
      const i = stack.pop();
      cells.push(i);
      const x = i % SIDE;
      for (const j of [x > 0 ? i - 1 : -1, x < SIDE - 1 ? i + 1 : -1, i - SIDE, i + SIDE]) {
        if (j < 0 || j >= SIZE || !mask[j] || seen[j]) continue;
        seen[j] = 1;
        stack.push(j);
      }
    }
    for (const i of cells) size[i] = cells.length;
  }
  return size;
}

// Desviación típica de las mediciones visibles en una ventana (2r+1)² alrededor de cada píxel.
function localStats(pixels, mask, r = 7) {
  const sum = new Float64Array((SIDE + 1) ** 2), sq = new Float64Array(sum.length), cnt = new Float64Array(sum.length);
  const S = SIDE + 1;
  for (let y = 0; y < SIDE; y++) for (let x = 0; x < SIDE; x++) {
    const i = y * SIDE + x, j = (y + 1) * S + x + 1, v = mask[i] ? 0 : pixels[i], c = mask[i] ? 0 : 1;
    sum[j] = v + sum[j - 1] + sum[j - S] - sum[j - S - 1];
    sq[j] = v * v + sq[j - 1] + sq[j - S] - sq[j - S - 1];
    cnt[j] = c + cnt[j - 1] + cnt[j - S] - cnt[j - S - 1];
  }
  const box = (t, x, y) => {
    const x0 = Math.max(0, x - r), x1 = Math.min(SIDE, x + r + 1), y0 = Math.max(0, y - r), y1 = Math.min(SIDE, y + r + 1);
    return t[y1 * S + x1] - t[y0 * S + x1] - t[y1 * S + x0] + t[y0 * S + x0];
  };
  const std = new Float64Array(SIZE), avg = new Float64Array(SIZE), frac = new Float64Array(SIZE);
  const area = (2 * r + 1) ** 2;
  for (let y = 0; y < SIDE; y++) for (let x = 0; x < SIDE; x++) {
    const i = y * SIDE + x, n = box(cnt, x, y);
    frac[i] = n / area;
    if (n < 4) continue;
    const m = box(sum, x, y) / n;
    avg[i] = m;
    std[i] = Math.sqrt(Math.max(0, box(sq, x, y) / n - m * m));
  }
  return { std, avg, frac };
}

// Módulo del gradiente de Sobel de la media reconstruida.
function gradient(mean) {
  const g = new Float64Array(SIZE);
  const at = (x, y) => mean[Math.min(SIDE - 1, Math.max(0, y)) * SIDE + Math.min(SIDE - 1, Math.max(0, x))];
  for (let y = 0; y < SIDE; y++) for (let x = 0; x < SIDE; x++) {
    const gx = at(x + 1, y - 1) + 2 * at(x + 1, y) + at(x + 1, y + 1) - at(x - 1, y - 1) - 2 * at(x - 1, y) - at(x - 1, y + 1);
    const gy = at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1) - at(x - 1, y - 1) - 2 * at(x, y - 1) - at(x + 1, y - 1);
    g[y * SIDE + x] = Math.hypot(gx, gy) / 8;
  }
  return g;
}

/**
 * @param pixels visibles (los huecos se ignoran)
 * @param mean   media reconstruida, `alt` una segunda reconstrucción para medir el desacuerdo (o null)
 * @returns { range, vector(i) } con el vector de rasgos normalizado por el rango de las mediciones
 */
export function sigmaFeatures(pixels, mask, mean, sigma, alt = null) {
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < SIZE; i++) if (!mask[i]) { lo = Math.min(lo, pixels[i]); hi = Math.max(hi, pixels[i]); }
  const range = hi - lo || 1;
  const dist = distanceToObserved(mask), hole = holeSizes(mask), grad = gradient(mean);
  const wide = localStats(pixels, mask, 7), fine = localStats(pixels, mask, 3), context = localStats(pixels, mask, 15);
  const tex = wide.std;
  const eps = 1e-3;
  return {
    range,
    vector(i) {
      return [
        1,
        Math.log(sigma[i] / range + 1e-4),
        Math.log(1 + dist[i]),
        Math.log(1 + hole[i]),
        Math.log(grad[i] / range + eps),
        Math.log(tex[i] / range + eps),
        alt ? Math.log(Math.abs(mean[i] - alt[i]) / range + eps) : Math.log(eps),
        Math.log(fine.std[i] / range + eps),
        Math.abs(mean[i] - wide.avg[i]) / range,
        context.frac[i],
        (mean[i] - lo) / range
      ];
    },
    dist
  };
}
