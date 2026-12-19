import test from 'node:test';
import assert from 'node:assert/strict';
import { SIDE, SIZE, TYPES, generateMask } from '../algorithms/masks.js';
import { reconstruct } from '../algorithms/inpainting.js';
import { makeInterpolator } from '../algorithms/interpolation.js';
import { combine } from '../algorithms/uncertainty.js';
import { evaluate } from '../algorithms/evaluation.js';

const reference = Float64Array.from({ length: SIZE }, (_, i) =>
  Math.sin(i % SIDE / 9) + Math.cos(Math.floor(i / SIDE) / 7)
);
const sum = a => a.reduce((s, n) => s + n, 0);

test('Seis máscaras distintas, reproducibles y con el tamaño solicitado', () => {
  assert.equal(new Set(TYPES).size, 6);
  for (const type of TYPES) {
    const mask = generateMask(type, 0.25, 17);
    assert.ok(mask instanceof Uint8Array);
    assert.equal(mask.length, SIZE);
    assert.equal(sum(mask), SIZE / 4);
    assert.deepEqual(mask, generateMask(type, 0.25, 17));
    for (const fraction of [0.00001, 0.05, 0.6, 0.999999]) {
      const count = sum(generateMask(type, fraction, 0));
      assert.ok(count > 0 && count < SIZE);
    }
  }
  const end = generateMask('early_stop', 0.25);
  assert.ok(end.slice(-64 * SIDE).every(Boolean));
  const regular = generateMask('scan_lines', 0.25);
  assert.ok(regular.every((value, i) => value === Number(Math.floor(i / SIDE) % 4 === 2)));
  assert.notDeepEqual(generateMask('random_lines', 0.2, 1), generateMask('random_lines', 0.2, 2));
});

for (const type of TYPES) {
  test(type + ' conserva los datos medidos y no utiliza valores ocultos', () => {
    const mask = generateMask(type, 0.2, 39);
    const input = reference.map((v, i) => mask[i] ? NaN : v);
    const { mean, sigma } = reconstruct(input, mask);
    assert.ok(mean instanceof Float64Array && sigma instanceof Float64Array);
    assert.deepEqual(reconstruct(reference, mask), { mean, sigma });
    assert.ok(mean.every((v, i) => mask[i] ? Number.isFinite(v) : Object.is(v, reference[i])));
    assert.ok(sigma.every((v, i) => mask[i] ? Number.isFinite(v) && v >= 0 : v === 0));
    assert.ok(input.every((v, i) => mask[i] ? Number.isNaN(v) : v === reference[i]));
    const scores = evaluate(reference, mean, sigma, mask);
    assert.ok(scores.rmse >= scores.mae && scores.mae > 0);
    assert.ok(scores.coverage2Sigma >= 0 && scores.coverage2Sigma <= 1);
    if (type === 'dropped_pixels') assert.ok(scores.mae < 0.05);
  });
}

test('Sugerencia generativa acotada y utilizada únicamente en los huecos', () => {
  const mask = generateMask('dropped_pixels', 0.2);
  const prior = reference.map((_, i) => mask[i] ? 20000 : NaN);
  const base = reconstruct(reference, mask);
  const hybrid = reconstruct(reference, mask, { prior });
  const max = reference.reduce((v, x, i) => mask[i] ? v : Math.max(v, x), -Infinity);
  assert.ok(hybrid.mean.every((v, i) => mask[i]
    ? Math.abs(v - (0.9 * base.mean[i] + 0.1 * max)) < 1e-12
    : v === reference[i]));
  assert.notDeepEqual(base.mean, hybrid.mean);
  assert.ok(hybrid.sigma.every((v, i) => mask[i] ? Number.isFinite(v) && v >= 0 : v === 0));
});

test('Incertidumbre en regiones grandes y ausencia de referencia', () => {
  const mask = generateMask('early_stop', 0.5);
  const { mean, sigma } = reconstruct(reference, mask);
  assert.ok(sum(sigma.slice(-SIDE)) > sum(sigma.slice(SIZE / 2, SIZE / 2 + SIDE)));
  const { meanSigma, ...rest } = evaluate(null, mean, sigma, mask);
  assert.ok(meanSigma > 0);
  assert.deepEqual(rest, { mae: null, rmse: null, psnrDb: null, coverage2Sigma: null, correlation: null });
});

test('Una única observación y un rango constante no producen NaN', () => {
  const mask = new Uint8Array(SIZE).fill(1);
  mask[7] = 0;
  const { mean, sigma } = reconstruct(reference, mask);
  assert.ok(mean.every(v => v === reference[7]));
  assert.ok(sigma.every(v => v === 0));
  assert.deepEqual(evaluate(mean, mean, sigma, mask), {
    mae: 0, rmse: 0, psnrDb: null, meanSigma: 0, coverage2Sigma: 1, correlation: null
  });
});

test('Métricas usan errores ocultos y una escala pequeña no se redondea a cero', () => {
  const mask = new Uint8Array(SIZE), ref = new Float64Array(SIZE);
  const mean = new Float64Array(SIZE).fill(999), sigma = new Float64Array(SIZE);
  mask[0] = mask[1] = 1;
  ref[2] = 1e-210;
  mean[0] = 3e-211;
  mean[1] = 4e-211;
  sigma[0] = 1e-211;
  sigma[1] = 2e-211;
  const scores = evaluate(ref, mean, sigma, mask);
  assert.ok(Math.abs(scores.mae / 1e-211 - 3.5) < 1e-12);
  assert.ok(Math.abs(scores.rmse / 1e-211 - Math.sqrt(12.5)) < 1e-12);
  assert.ok(Math.abs(scores.psnrDb - 10 * Math.log10(8)) < 1e-10);
  assert.equal(scores.coverage2Sigma, 0.5);
  assert.ok(Math.abs(scores.correlation - 1) < 1e-12);
});

test('Rechaza formas, máscaras, tipos de pérdida y datos no válidos', () => {
  assert.throws(() => generateMask('other'), RangeError);
  assert.throws(() => generateMask('random_lines', 0), RangeError);
  assert.throws(() => generateMask('random_lines', 0.2, -1), RangeError);
  const mask = generateMask('early_stop');
  assert.throws(() => reconstruct(reference, mask.slice(2)), RangeError);
  assert.throws(() => reconstruct(reference, new Uint8Array(SIZE)), RangeError);
  assert.throws(() => reconstruct(reference, new Uint8Array(SIZE).fill(1)), RangeError);
  assert.throws(() => reconstruct(new Float64Array(SIZE).fill(NaN), mask), RangeError);
  assert.throws(() => reconstruct(reference, mask, { prior: [0] }), RangeError);
  mask[0] = 255;
  assert.throws(() => reconstruct(reference, mask), RangeError);
});

test('El ajuste interno eleva la incertidumbre sin alterar la interpolación', () => {
  const mask = generateMask('random_lines', 0.25, 1);
  const values = Float64Array.from(mask, (missing, i) =>
    missing ? 0 : (Math.sin(i * 811) + 1) / 2
  );
  // Mantener el rango observado en [0, 1] para reproducir la normalización.
  const first = mask.indexOf(0);
  values[first] = 0;
  values[first + 1] = 1;
  const { mean, sigma } = reconstruct(values, mask);
  const raw = makeInterpolator(values, mask);
  let raised = 0;
  for (let i = 0; i < SIZE; i++) {
    if (!mask[i]) continue;
    const candidate = combine(raw(i), null);
    assert.equal(mean[i], candidate.mean);
    assert.ok(sigma[i] >= candidate.sigma);
    if (sigma[i] > candidate.sigma) raised++;
  }
  assert.ok(raised > 0);
});
