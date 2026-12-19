// Relleno biarmónico (Δ²u = 0) con las mediciones fijas, resuelto por gradiente conjugado.
import { SIDE, SIZE } from './masks.js';
import { makeInterpolator } from './interpolation.js';

// Punto de partida: interpolación lineal por cuatro ejes, en las unidades de la imagen.
function linearStart(pixels, mask) {
  const values = Float64Array.from(pixels, (v, i) => (mask[i] ? 0 : v));
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < SIZE; i++) if (!mask[i]) { lo = Math.min(lo, values[i]); hi = Math.max(hi, values[i]); }
  const range = hi - lo || 1;
  for (let i = 0; i < SIZE; i++) if (!mask[i]) values[i] = (values[i] - lo) / range;
  const interpolate = makeInterpolator(values, mask);
  const out = Float64Array.from(values, v => lo + range * v);
  for (let i = 0; i < SIZE; i++) if (mask[i]) out[i] = lo + range * interpolate(i).linear;
  return out;
}

// Laplaciano biarmónico con reflexión en los bordes.
function bilaplacian(v, out) {
  const lap = new Float64Array(SIZE);
  const at = (arr, x, y) => arr[Math.min(SIDE - 1, Math.max(0, y)) * SIDE + Math.min(SIDE - 1, Math.max(0, x))];
  for (let y = 0; y < SIDE; y++) for (let x = 0; x < SIDE; x++)
    lap[y * SIDE + x] = at(v, x + 1, y) + at(v, x - 1, y) + at(v, x, y + 1) + at(v, x, y - 1) - 4 * v[y * SIDE + x];
  for (let y = 0; y < SIDE; y++) for (let x = 0; x < SIDE; x++)
    out[y * SIDE + x] = at(lap, x + 1, y) + at(lap, x - 1, y) + at(lap, x, y + 1) + at(lap, x, y - 1) - 4 * lap[y * SIDE + x];
}

// Relleno biarmónico: Δ²u = 0 en los huecos con las mediciones fijas, resuelto por gradiente conjugado.
export function biharmonicFill(pixels, mask, iterations = 300) {
  const base = linearStart(pixels, mask);
  const u = Float64Array.from(base);
  const idx = [];
  for (let i = 0; i < SIZE; i++) if (mask[i]) idx.push(i);
  const full = new Float64Array(SIZE), tmp = new Float64Array(SIZE);
  const known = Float64Array.from(pixels, (v, i) => (mask[i] ? 0 : v));
  bilaplacian(known, tmp);
  const b = idx.map(i => -tmp[i]);
  const apply = x => {
    full.fill(0);
    idx.forEach((i, k) => { full[i] = x[k]; });
    bilaplacian(full, tmp);
    return idx.map(i => tmp[i]);
  };
  let x = idx.map(i => u[i]);
  let r = apply(x).map((a, k) => b[k] - a), p = r.slice();
  let rs = r.reduce((s, v) => s + v * v, 0);
  const rs0 = rs;
  for (let it = 0; it < iterations && rs > 1e-14 * rs0; it++) {
    const Ap = apply(p);
    const alpha = rs / p.reduce((s, v, k) => s + v * Ap[k], 0);
    for (let k = 0; k < x.length; k++) { x[k] += alpha * p[k]; r[k] -= alpha * Ap[k]; }
    const rsNew = r.reduce((s, v) => s + v * v, 0);
    for (let k = 0; k < p.length; k++) p[k] = r[k] + (rsNew / rs) * p[k];
    rs = rsNew;
  }
  const out = Float64Array.from(pixels, (v, i) => (mask[i] ? 0 : v));
  idx.forEach((i, k) => { out[i] = x[k]; });
  return out;
}
