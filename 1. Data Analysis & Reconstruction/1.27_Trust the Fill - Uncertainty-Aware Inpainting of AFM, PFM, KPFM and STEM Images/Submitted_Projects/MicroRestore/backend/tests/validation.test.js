import test from 'node:test';
import assert from 'node:assert/strict';
import { SIZE, SIDE } from '../algorithms/masks.js';
import { biharmonicFill } from '../algorithms/biharmonic.js';
import { assessReliability, RELIABILITY } from '../algorithms/reliability.js';
import { sigmaFeatures, FEATURES, distanceToObserved, holeSizes } from '../algorithms/sigmaFeatures.js';
import { initModel, predictLog, trainStep, newState } from '../algorithms/sigmaModel.js';
import { makeTask, TYPES, foldOf, FOLDS } from '../validation/protocol.js';
import { scoreRun, scoreSigma, erf } from '../validation/metrics.js';
import { nearest, linear, biharmonic } from '../validation/baselines.js';
import { summarize } from '../validation/aggregate.js';

// Imagen suave: z = a·x + b·y + curvatura leve. Un relleno biarmónico debe reproducirla casi exacta.
const smooth = () => Float64Array.from({ length: SIZE }, (_, i) => {
  const x = (i % SIDE) / SIDE, y = Math.floor(i / SIDE) / SIDE;
  return 2 * x + y + 0.5 * Math.sin(2 * x) * y;
});
const block = (x0, y0, w, h) => {
  const m = new Uint8Array(SIZE);
  for (let y = y0; y < y0 + h; y++) m.fill(1, y * SIDE + x0, y * SIDE + x0 + w);
  return m;
};

test('El relleno biarmónico reproduce una superficie suave dentro de un hueco', () => {
  const truth = smooth(), mask = block(100, 100, 20, 20);
  const filled = biharmonicFill(Float64Array.from(truth, (v, i) => (mask[i] ? NaN : v)), mask);
  let worst = 0;
  for (let i = 0; i < SIZE; i++) {
    if (mask[i]) worst = Math.max(worst, Math.abs(filled[i] - truth[i]));
    else assert.equal(filled[i], truth[i]);
  }
  assert.ok(worst < 0.02, 'error máximo ' + worst);
});

test('Los baselines respetan las mediciones y mejoran con la calidad del método', () => {
  const truth = smooth(), mask = block(60, 60, 30, 30);
  const input = Float64Array.from(truth, (v, i) => (mask[i] ? NaN : v));
  const err = f => { const { mean } = f(input, mask); let s = 0; for (let i = 0; i < SIZE; i++) if (mask[i]) s += (mean[i] - truth[i]) ** 2; return Math.sqrt(s / 900); };
  const e = { nearest: err(nearest), linear: err(linear), biharmonic: err(biharmonic) };
  assert.ok(e.biharmonic < e.linear && e.linear < e.nearest, JSON.stringify(e));
  for (const f of [nearest, linear, biharmonic]) {
    const { mean } = f(input, mask);
    for (let i = 0; i < SIZE; i += 997) if (!mask[i]) assert.equal(mean[i], truth[i]);
  }
});

test('El protocolo oculta solo mediciones, respeta las proporciones oficiales y separa por imagen', () => {
  const mask = block(0, 0, 40, 256);               // un hueco previo del reto
  const pixels = Float64Array.from({ length: SIZE }, (_, i) => Math.sin(i / 97));
  const sample = { info: { id: 'afm_height_0001' }, mask, pixels };
  for (const type of TYPES) {
    const task = makeTask(sample, type);
    assert.ok(task, type);
    for (const i of task.held) { assert.equal(mask[i], 0, 'solo píxeles medidos'); assert.equal(task.combined[i], 1); }
    for (let i = 0; i < SIZE; i++) if (mask[i]) assert.equal(task.combined[i], 1);
  }
  assert.deepEqual(makeTask(sample, 'small_holes').held, makeTask(sample, 'small_holes').held);
  const folds = new Set(Array.from({ length: 122 }, (_, i) => foldOf('img_' + i)));
  assert.equal(folds.size, FOLDS);
  assert.equal(foldOf('x'), foldOf('x'));
});

test('Las métricas gaussianas coinciden con valores conocidos', () => {
  assert.ok(Math.abs(erf(1) - 0.8427007929) < 1e-6);
  // Si σ coincide con el error absoluto de todos, |e|/σ = 1 → cobertura 1σ del 68 % y CRPS = σ·0,6024.
  const e = Float64Array.from({ length: 200 }, () => 0.1), s = Float64Array.from({ length: 200 }, () => 0.1);
  const r = scoreSigma(e, s);
  assert.equal(r.coverage[50], 0);                 // z = 1 > 0,67
  assert.equal(r.coverage[80], 1);
  assert.ok(Math.abs(r.crps - 0.1 * 0.6024) < 1e-3, String(r.crps));
  assert.equal(r.rc.length, 10);
  assert.ok(Math.abs(r.sharpness - 0.1) < 1e-12);
});

test('scoreRun solo mira los píxeles ocultos y normaliza por el rango', () => {
  const truth = smooth(), known = new Uint8Array(SIZE).fill(1);
  const mean = Float64Array.from(truth, v => v + 0.1), sigma = new Float64Array(SIZE).fill(0.1);
  const held = Uint32Array.from([5000, 5001, 5002, 9000, 9001]);
  const range = 3;
  const r = scoreRun(truth, { mean, sigma }, held, known, range);
  assert.ok(Math.abs(r.nrmse - 0.1 / range) < 1e-12);
  assert.ok(Math.abs(r.nmae - 0.1 / range) < 1e-12);
  assert.ok(r.ssim === null || r.ssim <= 1);
});

test('Los rasgos de σ tienen las dimensiones esperadas y no leen los píxeles ocultos', () => {
  const truth = smooth(), mask = block(100, 100, 30, 30);
  const mean = Float64Array.from(truth), sigma = new Float64Array(SIZE).fill(0.05);
  const a = Float64Array.from(truth, (v, i) => (mask[i] ? NaN : v)), b = Float64Array.from(truth, (v, i) => (mask[i] ? 1e9 : v));
  const fa = sigmaFeatures(a, mask, mean, sigma), fb = sigmaFeatures(b, mask, mean, sigma);
  const i = 110 * SIDE + 110;
  assert.equal(fa.vector(i).length, FEATURES.length);
  assert.deepEqual(fa.vector(i), fb.vector(i));    // el valor oculto es irrelevante
  assert.ok(distanceToObserved(mask)[i] >= 10);
  assert.equal(holeSizes(mask)[i], 900);
});

test('El modelo de σ aprende que el error crece con una característica informativa', () => {
  const D = FEATURES.length, model = initModel(D, 4), state = newState();
  const batch = Array.from({ length: 400 }, (_, k) => {
    const x = new Array(D).fill(0); x[0] = 1; x[1] = Math.log(0.05); x[2] = (k % 20) / 5;   // «distancia»
    return { x, e: 0.01 * Math.exp(0.5 * x[2]) };
  });
  const first = trainStep(model, state, batch, 0.02, 1e-3);
  let last = first;
  for (let i = 0; i < 300; i++) last = trainStep(model, state, batch, 0.02, 1e-3);
  assert.ok(last < first, 'la pérdida debe bajar');
  const lo = batch[0].x, hi = batch[19].x;
  assert.ok(predictLog(model, hi) > predictLog(model, lo), 'σ debe crecer con la característica');
});

test('La fiabilidad clasifica los huecos por σ relativa y resume el estado', () => {
  const mask = new Uint8Array(SIZE); mask.fill(1, 0, 1000);
  const sigma = new Float64Array(SIZE);
  sigma.fill(0.01, 0, 500); sigma.fill(0.06, 500, 800); sigma.fill(0.2, 800, 1000);
  const { levels, summary } = assessReliability(sigma, mask, 1);
  assert.equal(levels[0], 1); assert.equal(levels[600], 2); assert.equal(levels[900], 3); assert.equal(levels[2000], 0);
  assert.ok(Math.abs(summary.fractions.reliable - 0.5) < 1e-12);
  assert.ok(Math.abs(summary.fractions.unreliable - 0.2) < 1e-12);
  assert.equal(summary.status, 'caution');
  assert.equal(RELIABILITY.thresholds.unreliable, 0.12);
  sigma.fill(0.3, 0, 1000);
  assert.equal(assessReliability(sigma, mask, 1).summary.status, 'unreliable');
  sigma.fill(0.01, 0, 1000);
  assert.equal(assessReliability(sigma, mask, 1).summary.status, 'ok');
});

test('El bootstrap por imagen devuelve un intervalo que contiene la media', () => {
  const rows = Array.from({ length: 40 }, (_, i) => ({ id: 'i' + (i % 20), v: (i % 20) / 20 }));
  const s = summarize(rows, r => r.v);
  assert.equal(s.images, 20);
  assert.ok(s.lo <= s.value && s.value <= s.hi);
});

test('predict con structured entrega la σ calibrada por imagen y el resumen de fiabilidad', async () => {
  const { predict } = await import('../services/predict.js');
  const r = await predict({ sample_id: 'afm_height_0003', method: 'structured', format: 'matrix' });
  assert.notEqual(r.calibration.method, 'sigma-model');
  const f = r.reliability.fractions;
  assert.ok(Math.abs(f.reliable + f.caution + f.unreliable - 1) < 1e-9);
  assert.ok(['ok', 'caution', 'unreliable'].includes(r.reliability.status));
  assert.equal(r.reliability.hidden, r.missing);
  assert.equal(r.reliability_image.length, 256);
  assert.deepEqual(r.scales.reliability_image, { min: 0, max: 3 });
});

test('El archivo del modelo de σ coincide con los rasgos del código', async () => {
  const { readFileSync } = await import('node:fs');
  const m = JSON.parse(readFileSync(new URL('../reto-127/sigma-model.json', import.meta.url), 'utf8'));
  assert.deepEqual(m.features, FEATURES);
  assert.equal(m.w.length, FEATURES.length);
  assert.equal(m.W1.length, m.hidden);
  assert.ok(m.scale > 0.5 && m.scale < 2);
  assert.equal(Object.keys(m.scale_by_modality).length, 5);
});

test('/api/benchmark incluye la validación por máscara con intervalos y fiabilidad', async () => {
  const { benchmark } = await import('../services/benchmark.js');
  const { masked_validation: validation, validation: kind } = benchmark();
  assert.equal(kind, 'observed_holdout');
  assert.equal(validation.protocol.images, 122);
  assert.deepEqual(validation.protocol.masks, TYPES);
  for (const m of validation.methods) {
    const g = validation.nrmse.global[m];
    assert.ok(g.lo <= g.value && g.value <= g.hi, m);
  }
  // El método entregado debe batir al vecino más cercano en todas las máscaras.
  for (const t of TYPES) assert.ok(validation.nrmse.by_mask[t].structured.value < validation.nrmse.by_mask[t].nearest.value, t);
  assert.equal(validation.uncertainty.variants['modelo × escala/modalidad'].risk_coverage.length, 10);
  assert.equal(validation.reliability.thresholds.unreliable, 0.12);
});
