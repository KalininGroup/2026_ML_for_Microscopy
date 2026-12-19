import test, { before, after } from 'node:test';
import assert from 'node:assert/strict';
import { SIDE, SIZE } from '../algorithms/masks.js';
import { detectCutoff, reconstructStructured } from '../algorithms/structure.js';
import { reconstructCalibrated } from '../algorithms/inpainting.js';
import { loadOfficialSample } from '../services/official.js';
import { startServer } from '../server.js';

for (const k of ['ALLOWED_ORIGIN', 'FRONT_PUBLIC', 'VERCEL', 'VERCEL_ENV', 'API_TOKEN', 'DATABASE_URL', 'GEMINI_API_KEY', 'NODE_ENV']) delete process.env[k];

// Red periódica 2D con un poco de ruido determinista (imita una imagen de STEM).
function lattice() {
  let seed = 7;
  const noise = () => ((seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296 - 0.5) * 0.1;
  return Float64Array.from({ length: SIZE }, (_, i) => {
    const x = i % SIDE, y = Math.floor(i / SIDE);
    return Math.cos((2 * Math.PI * x) / 8) * Math.cos((2 * Math.PI * y) / 8) + noise();
  });
}
const rmse = (truth, mean, mask) => {
  let se = 0, n = 0;
  for (let i = 0; i < SIZE; i++) if (mask[i]) { se += (truth[i] - mean[i]) ** 2; n++; }
  return Math.sqrt(se / n);
};
const hidden = (pixels, mask) => Float64Array.from(pixels, (v, i) => (mask[i] ? NaN : v));

test('detectCutoff reconoce un escaneo detenido en los cuatro lados y nada más', () => {
  const bottom = Uint8Array.from({ length: SIZE }, (_, i) => (Math.floor(i / SIDE) >= 180 ? 1 : 0));
  assert.equal(detectCutoff(bottom)?.orient, 'bottom');
  const left = Uint8Array.from({ length: SIZE }, (_, i) => (i % SIDE < 40 ? 1 : 0));
  assert.equal(detectCutoff(left)?.orient, 'left');
  // Último renglón a medio escanear: sigue siendo un corte.
  const partial = Uint8Array.from(bottom);
  for (let c = 0; c < 100; c++) partial[179 * SIDE + c] = 1;
  assert.equal(detectCutoff(partial)?.orient, 'bottom');
  const holes = new Uint8Array(SIZE);
  for (let i = 0; i < SIZE; i += 7) holes[i] = 1;
  assert.equal(detectCutoff(holes), null);
});

test('structured extrapola un escaneo detenido mejor que la interpolación local', () => {
  const truth = lattice();
  const mask = Uint8Array.from({ length: SIZE }, (_, i) => (Math.floor(i / SIDE) >= 192 ? 1 : 0));
  const local = reconstructCalibrated(hidden(truth, mask), mask);
  const v2 = reconstructStructured(hidden(truth, mask), mask);
  assert.equal(v2.strategy.kind, 'cutoff');
  assert.ok(rmse(truth, v2.mean, mask) < 0.5 * rmse(truth, local.mean, mask));
  for (let i = 0; i < SIZE; i++) {
    if (!mask[i]) assert.equal(v2.mean[i], truth[i]);
    else assert.ok(Number.isFinite(v2.mean[i]) && v2.sigma[i] > 0);
  }
});

test('structured rellena huecos de una red periódica sin borrarla', () => {
  const truth = lattice();
  const mask = new Uint8Array(SIZE);
  for (const [cx, cy] of [[60, 60], [180, 90], [100, 190], [200, 200]])
    for (let y = -9; y <= 9; y++) for (let x = -9; x <= 9; x++)
      if (x * x + y * y <= 81) mask[(cy + y) * SIDE + cx + x] = 1;
  const local = reconstructCalibrated(hidden(truth, mask), mask);
  const v2 = reconstructStructured(hidden(truth, mask), mask);
  assert.ok(v2.strategy.fourier_weight > 0);
  assert.ok(rmse(truth, v2.mean, mask) < 0.5 * rmse(truth, local.mean, mask));
});

let server, url;
before(async () => { server = await startServer(0); url = 'http://127.0.0.1:' + server.address().port; });
after(() => server.close());

test('POST /api/predict acepta method=structured y devuelve la estrategia', async () => {
  const res = await fetch(url + '/api/predict', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ sample_id: 'afm_height_0000', method: 'structured', format: 'both' })
  });
  assert.equal(res.status, 200);
  const r = await res.json();
  assert.equal(r.method, 'structured');
  assert.ok(['local', 'fourier', 'blend'].includes(r.strategy.kind));
  assert.equal(typeof r.calibrated, 'boolean');
  assert.equal(r.sample_id, 'afm_height_0000');
  assert.equal(r.mask_kind, 'scan_lines');
  assert.equal(r.synthetic, false);
  assert.equal(r.has_ground_truth, false);
  assert.ok(Object.values(r.metrics).every(v => v === null));
  assert.ok(r.mean_image.length > 0);
  const sample = await loadOfficialSample(r.sample_id);
  assert.deepEqual(Uint8Array.from(r.matrices.mask_image.flat()), sample.mask);
  const bad = await fetch(url + '/api/predict', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ sample_id: 'afm_height_0000', method: 'magic' })
  });
  assert.equal(bad.status, 400);
});

test('structured calcula el error real al ocultar píxeles de una imagen propia completa', async () => {
  const res = await fetch(url + '/api/predict', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image: Array.from(lattice()), mask_type: 'small_holes',
      mask_params: { percentage: 10, seed: 3 }, method: 'structured', format: 'matrix' })
  });
  assert.equal(res.status, 200);
  const r = await res.json();
  assert.equal(r.method, 'structured');
  assert.equal(r.has_ground_truth, true);
  assert.ok(Number.isFinite(r.metrics.rmse_normalized) && r.metrics.rmse_normalized >= 0);
});
