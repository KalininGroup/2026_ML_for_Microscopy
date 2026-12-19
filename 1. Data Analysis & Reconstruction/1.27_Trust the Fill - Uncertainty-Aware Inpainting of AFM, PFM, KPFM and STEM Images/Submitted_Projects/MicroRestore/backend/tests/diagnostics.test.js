import test from 'node:test';
import assert from 'node:assert/strict';
import { diagnostics } from '../algorithms/diagnostics.js';
import { evaluate } from '../algorithms/evaluation.js';
import { generateMask, SIDE, SIZE } from '../algorithms/masks.js';

const image = () => new Float64Array(SIZE);
const close = (actual, expected, tol = 1e-11) => {
  assert.ok(Number.isFinite(actual) && Math.abs(actual - expected) <= tol,
    String(actual) + ' no coincide con ' + expected);
};

test('El contrato sin referencia no inventa valores ni una curva', () => {
  const mask = generateMask('early_stop');
  const result = diagnostics(null, image(), image(), mask);
  assert.deepEqual(result, {
    metrics: {
      rmse: null, rmse_normalized: null, ssim: null, nll: null, coverage_1sigma: null,
      coverage_2sigma: null, error_std_corr: null
    },
    calibration_curve: [], sigma_floor: null
  });
});

test('Métricas en los huecos y curva normal bilateral con extremos inclusivos', () => {
  const ref = image(), mean = image(), sigma = image(), mask = new Uint8Array(SIZE);
  ref[90] = 10;
  mask.fill(1, 0, 4);
  mean.set([0, -1, 4, -9]);
  sigma.set([1, 1, 2, 3]);
  const { metrics, calibration_curve: curve, sigma_floor: floor } = diagnostics(ref, mean, sigma, mask);
  const baseline = evaluate(ref, mean, sigma, mask);
  assert.equal(metrics.rmse, baseline.rmse);
  assert.equal(metrics.error_std_corr, baseline.correlation);
  assert.equal(metrics.coverage_2sigma, baseline.coverage2Sigma);
  close(metrics.rmse, Math.sqrt(98 / 4));
  close(metrics.nll, Math.log(2 * Math.PI) / 2 + (Math.log(6) + 7) / 4);
  close(floor, 1e-5);
  assert.equal(curve.length, 13);
  assert.deepEqual(curve[0], { sigma: 0, expected: 0, observed: 0.25 });
  assert.equal(metrics.coverage_1sigma, 0.50);
  assert.equal(metrics.coverage_2sigma, 0.75);
  assert.equal(curve[4].observed, metrics.coverage_1sigma);
  assert.equal(curve[8].observed, metrics.coverage_2sigma);
  assert.equal(curve[12].observed, 1);
  close(curve[4].expected, 0.6826894921370859);
  close(curve[8].expected, 0.9544997361036416);
  close(curve[12].expected, 0.9973002039367398);
  for (let i = 1; i < curve.length; i++) {
    assert.equal(curve[i].sigma, i / 4);
    assert.ok(curve[i].expected > curve[i - 1].expected);
    assert.ok(curve[i].observed >= curve[i - 1].observed);
  }
  // Ningún valor predicho o sigma ajeno a los huecos cambia los indicadores.
  const result = diagnostics(ref, mean, sigma, mask);
  mean.fill(999, 4);
  sigma.fill(111, 4);
  assert.deepEqual(diagnostics(ref, mean, sigma, mask), result);
});

test('SSIM de un impulso aislado en el centro y en la esquina reflejada', () => {
  const weights = Array.from({ length: 11 }, (_, j) => Math.exp(-((j - 5) ** 2) / 4.5));
  const total = weights.reduce((a, b) => a + b, 0);
  for (const center of [0, 128 * SIDE + 128]) {
    const ref = image(), mean = image(), sigma = image(), mask = new Uint8Array(SIZE);
    ref[SIZE - 1] = 1;
    mean[center] = sigma[center] = mask[center] = 1;
    const { metrics } = diagnostics(ref, mean, sigma, mask);
    // El impulso tiene media p y varianza poblacional p(1-p).
    const p = ((weights[5] + (center === 0 ? weights[6] : 0)) / total) ** 2;
    const expected = 0.0001 / (p * p + 0.0001) * 0.0009 / (p * (1 - p) + 0.0009);
    close(metrics.ssim, expected);
    assert.equal(metrics.error_std_corr, null);
  }
});

test('Sigma nula se estabiliza solo para NLL. La curva conserva su valor original', () => {
  const ref = image(), mean = image(), sigma = image(), mask = new Uint8Array(SIZE);
  mask[0] = 1;
  ref[20] = 1;
  mean[0] = 1e-7;
  const { metrics, sigma_floor, calibration_curve } = diagnostics(ref, mean, sigma, mask);
  assert.equal(sigma_floor, 1e-6);
  close(metrics.nll, 0.5 * Math.log(2 * Math.PI) + Math.log(1e-6) + 0.005);
  assert.equal(sigma[0], 0);
  assert.ok(calibration_curve.every(point => point.observed === 0));
  assert.equal(metrics.error_std_corr, null);
});

test('Escalas físicas diminutas conservan SSIM y cambian NLL en el logaritmo de la escala', () => {
  const mask = generateMask('dropped_pixels', 0.05, 42);
  const ref = Float64Array.from(mask, (_, i) => Math.sin(i / 9));
  const mean = ref.map((v, i) => mask[i] ? v + Math.cos(i / 7) * 0.2 : v);
  const sigma = ref.map((_, i) => 0.1 + 0.01 * Math.sin(i / 5));
  const normal = diagnostics(ref, mean, sigma, mask);
  const k = 1e-210;
  const scaled = diagnostics(ref.map(v => v * k), mean.map(v => v * k), sigma.map(v => v * k), mask);
  close(scaled.metrics.ssim, normal.metrics.ssim);
  close(scaled.metrics.nll, normal.metrics.nll + Math.log(k), 1e-9);
  close(scaled.metrics.rmse / k, normal.metrics.rmse);
  close(scaled.sigma_floor / k, normal.sigma_floor);
  assert.deepEqual(scaled.calibration_curve, normal.calibration_curve);
});

test('Identidad exacta, rango nulo y métricas indefinidas', () => {
  const ref = image().fill(4), mean = ref.slice(), sigma = image();
  const mask = generateMask('large_region');
  const exact = diagnostics(ref, mean, sigma, mask);
  assert.equal(exact.metrics.ssim, 1);
  assert.equal(exact.metrics.rmse, 0);
  assert.equal(exact.metrics.error_std_corr, null);
  assert.equal(exact.sigma_floor, 4e-6);
  assert.ok(Number.isFinite(exact.metrics.nll));
  mean[mask.indexOf(1)] = 5;
  assert.equal(diagnostics(ref, mean, sigma, mask).metrics.ssim, null);
});

test('Valida dimensiones, sigma negativa, referencia incompleta y máscara vacía', () => {
  const ref = image(), mean = image(), sigma = image(), mask = new Uint8Array(SIZE);
  assert.throws(() => diagnostics(ref, mean, sigma, mask), RangeError);
  mask[0] = 1;
  assert.throws(() => diagnostics(ref, mean, sigma.slice(1), mask), RangeError);
  sigma[0] = -1;
  assert.throws(() => diagnostics(ref, mean, sigma, mask), RangeError);
  sigma[0] = 1;
  ref[2] = NaN;
  assert.throws(() => diagnostics(ref, mean, sigma, mask), RangeError);
});
