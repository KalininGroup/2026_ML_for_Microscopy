// Referencias sencillas para comprobar que el método propuesto aporta algo.
import { SIDE, SIZE } from '../algorithms/masks.js';
import { makeInterpolator } from '../algorithms/interpolation.js';
import { biharmonicFill } from '../algorithms/biharmonic.js';

const NEIGHBORS = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]];

// Vecino más cercano (BFS multifuente de ocho vecinos).
export function nearest(pixels, mask) {
  const out = Float64Array.from(pixels, (v, i) => (mask[i] ? 0 : v));
  const seen = Uint8Array.from(mask, m => (m ? 0 : 1));
  let queue = [];
  for (let i = 0; i < SIZE; i++) if (seen[i]) queue.push(i);
  while (queue.length) {
    const next = [];
    for (const i of queue) {
      const x = i % SIDE, y = (i - x) / SIDE;
      for (const [dx, dy] of NEIGHBORS) {
        const a = x + dx, b = y + dy;
        if (a < 0 || b < 0 || a >= SIDE || b >= SIDE) continue;
        const j = b * SIDE + a;
        if (!seen[j]) { seen[j] = 1; out[j] = out[i]; next.push(j); }
      }
    }
    queue = next;
  }
  return { mean: out, sigma: null };
}

// Interpolación lineal por cuatro ejes (la componente «linear» del interpolador del proyecto).
export function linear(pixels, mask) {
  const values = Float64Array.from(pixels, (v, i) => (mask[i] ? 0 : v));
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < SIZE; i++) if (!mask[i]) { lo = Math.min(lo, values[i]); hi = Math.max(hi, values[i]); }
  const range = hi - lo || 1;
  for (let i = 0; i < SIZE; i++) if (!mask[i]) values[i] = (values[i] - lo) / range;
  const interpolate = makeInterpolator(values, mask);
  // Las mediciones se copian tal cual; la normalización solo se usa para interpolar.
  const out = Float64Array.from(pixels, (v, i) => (mask[i] ? 0 : v));
  for (let i = 0; i < SIZE; i++) if (mask[i]) out[i] = lo + range * interpolate(i).linear;
  return { mean: out, sigma: null };
}

export const biharmonic = (pixels, mask) => ({ mean: biharmonicFill(pixels, mask), sigma: null });
