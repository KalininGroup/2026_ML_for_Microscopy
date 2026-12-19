import test from 'node:test';
import assert from 'node:assert/strict';
import { SIDE, SIZE } from '../algorithms/masks.js';
import { findShifts, shiftFill } from '../algorithms/shift.js';
import { reconstructStructured } from '../algorithms/structure.js';

// Red hexagonal con ruido fuerte (como HAADF-STEM): la media local la borra, las traslaciones no.
function noisyLattice(seed = 11) {
  const noise = () => ((seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296 - 0.5) * 1.2;
  const a = 2 * Math.PI / 11;
  return Float64Array.from({ length: SIZE }, (_, i) => {
    const x = i % SIDE, y = Math.floor(i / SIDE);
    const v = Math.cos(a * x) + Math.cos(a * (x / 2 + y * Math.sqrt(3) / 2)) + Math.cos(a * (-x / 2 + y * Math.sqrt(3) / 2));
    return v + noise();
  });
}
function clean() {
  const a = 2 * Math.PI / 11;
  return Float64Array.from({ length: SIZE }, (_, i) => {
    const x = i % SIDE, y = Math.floor(i / SIDE);
    return Math.cos(a * x) + Math.cos(a * (x / 2 + y * Math.sqrt(3) / 2)) + Math.cos(a * (-x / 2 + y * Math.sqrt(3) / 2));
  });
}
const rmse = (truth, mean, mask) => {
  let se = 0, n = 0;
  for (let i = 0; i < SIZE; i++) if (mask[i]) { se += (truth[i] - mean[i]) ** 2; n++; }
  return Math.sqrt(se / n);
};
const cutoff = rows => Uint8Array.from({ length: SIZE }, (_, i) => (Math.floor(i / SIDE) >= SIDE - rows ? 1 : 0));

test('findShifts encuentra traslaciones de la red sin mirar los huecos', () => {
  const pixels = noisyLattice();
  const mask = cutoff(77);
  const hidden = Float64Array.from(pixels, (v, i) => (mask[i] ? 1e9 : v)); // un valor oculto absurdo no debe influir
  const shifts = findShifts(hidden, mask);
  assert.ok(shifts.length > 5);
  // El mejor desplazamiento es (casi) un vector de la red: la imagen desplazada se parece mucho.
  const best = shifts[0];
  assert.ok(Math.hypot(best.dy, best.dx) >= 4);
  assert.ok(best.mse < 1.0, `mse ${best.mse}`);
});

test('shiftFill continúa una red ruidosa en un barrido interrumpido mejor que la media', () => {
  const pixels = noisyLattice(), truth = clean();
  const mask = cutoff(77);
  const out = shiftFill(pixels, mask);
  let valid = 0;
  for (let i = 0; i < SIZE; i++) if (mask[i] && out.valid[i]) valid++;
  assert.ok(valid > 0.9 * 77 * SIDE);
  const mean = Float64Array.from(out.mean, (v, i) => (out.valid[i] ? v : 0));
  const flat = new Float64Array(SIZE);
  // Respecto de la red limpia, el error es muy inferior al de predecir el promedio (0).
  assert.ok(rmse(truth, mean, mask) < 0.5 * rmse(truth, flat, mask), `${rmse(truth, mean, mask)} vs ${rmse(truth, flat, mask)}`);
  for (let i = 0; i < SIZE; i++) if (mask[i] && out.valid[i]) assert.ok(out.sigma[i] > 0);
});

test('structured elige las traslaciones en una red cortada y no deja la zona borrosa', () => {
  const pixels = noisyLattice(), truth = clean();
  const mask = cutoff(77);
  const input = Float64Array.from(pixels, (v, i) => (mask[i] ? NaN : v));
  const out = reconstructStructured(input, mask, { sigmaModel: false });
  assert.equal(out.strategy.kind, 'cutoff');
  // La amplitud de la red reconstruida en la zona perdida se conserva (no se aplana).
  let ampTruth = 0, ampMean = 0, n = 0;
  for (let i = 0; i < SIZE; i++) if (mask[i]) { ampTruth += truth[i] ** 2; ampMean += out.mean[i] ** 2; n++; }
  assert.ok(Math.sqrt(ampMean / n) > 0.6 * Math.sqrt(ampTruth / n));
  assert.ok(rmse(truth, out.mean, mask) < 0.5 * Math.sqrt(ampTruth / n));
  for (let i = 0; i < SIZE; i++) if (!mask[i]) assert.equal(out.mean[i], pixels[i]);
});
