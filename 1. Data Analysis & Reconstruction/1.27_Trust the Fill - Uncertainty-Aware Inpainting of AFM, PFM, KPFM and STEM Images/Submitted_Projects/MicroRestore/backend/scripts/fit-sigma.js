// Ajusta el modelo de σ y lo valida con validación cruzada por imagen (5 pliegues).
// Uso: node scripts/fit-sigma.js [dir] [--write]
import { readFileSync, writeFileSync } from 'node:fs';
import { FEATURES } from '../algorithms/sigmaFeatures.js';
import { initModel, predictLog, trainStep, newState } from '../algorithms/sigmaModel.js';
import { foldOf, FOLDS } from '../validation/protocol.js';
import { scoreSigma, LEVELS } from '../validation/metrics.js';
import { summarize } from '../validation/aggregate.js';

const dir = process.argv[2]?.startsWith('--') ? 'outputs/validation' : process.argv[2] ?? 'outputs/validation';
const { records } = JSON.parse(readFileSync(`${dir}/records.json`, 'utf8'));
const runs = records.filter(r => r.pixels?.length).map(r => ({ ...r, fold: foldOf(r.id) }));
const D = FEATURES.length;
const STEPS = 700, BATCH = 6000;

function rng(seed) { let s = seed >>> 0; return () => (s = (Math.imul(1664525, s) + 1013904223) >>> 0) / 4294967296; }

function fit(train, hidden, seed = 3) {
  const px = train.flatMap(r => r.pixels.map(p => ({ x: p.x, e: p.e })));
  const m = initModel(D, hidden, seed), st = newState(), random = rng(seed);
  // Estandariza los rasgos con los datos de entrenamiento.
  for (let k = 0; k < D; k++) {
    let a = 0; for (const p of px) a += p.x[k];
    a /= px.length;
    let v = 0; for (const p of px) v += (p.x[k] - a) ** 2;
    m.mean[k] = a; m.scale[k] = Math.sqrt(v / px.length) || 1;
  }
  for (let it = 0; it < STEPS; it++) {
    const batch = Array.from({ length: Math.min(BATCH, px.length) }, () => px[Math.floor(random() * px.length)]);
    trainStep(m, st, batch, it < STEPS * 0.7 ? 0.01 : 0.003, 1e-3);
  }
  return m;
}

const quantile = (arr, q) => { const a = Float64Array.from(arr).sort(); return a[Math.min(a.length - 1, Math.floor(q * a.length))]; };
// Escala conforme: c tal que el 90 % de |e|/σ cae dentro de 1,645·c. Calibrar los cuatro niveles
// a la vez no mejora el error de calibración (los errores no son gaussianos: cov50 ≈ 0,56 con cov90 ≈ 0,90),
// así que se prioriza la cobertura del 90 %, la cifra oficial que el jurado señaló.
const ratioQ = (rows, m) => quantile(rows.flatMap(r => r.pixels.map(p => p.e / Math.exp(predictLog(m, p.x)))), 0.9) / LEVELS[90];

// Escala conforme (cobertura del 90 %): global y por modalidad, con encogimiento si hay pocas imágenes.
function calibrate(train, m) {
  const global = ratioQ(train, m), byModality = {};
  for (const mod of new Set(train.map(r => r.modality))) {
    const rows = train.filter(r => r.modality === mod), images = new Set(rows.map(r => r.id)).size;
    byModality[mod] = global * (ratioQ(rows, m) / global) ** (images / (images + 4));
  }
  return { global, byModality };
}

const names = ['base', 'base × escala', 'lineal × escala/modalidad', 'modelo × escala/modalidad'];
const results = Object.fromEntries(names.map(k => [k, []]));
for (let fold = 0; fold < FOLDS; fold++) {
  const train = runs.filter(r => r.fold !== fold), test = runs.filter(r => r.fold === fold);
  const identity = initModel(D, 0), linear = fit(train, 0), full = fit(train, 10);
  const cId = calibrate(train, identity), cLin = calibrate(train, linear), cFull = calibrate(train, full);
  const setups = { base: [identity, () => 1], 'base × escala': [identity, () => cId.global],
    'lineal × escala/modalidad': [linear, r => cLin.byModality[r.modality] ?? cLin.global],
    'modelo × escala/modalidad': [full, r => cFull.byModality[r.modality] ?? cFull.global] };
  for (const r of test) {
    for (const [name, [m, scale]] of Object.entries(setups)) {
      const k = scale(r);
      const e = r.pixels.map(p => p.e), s = r.pixels.map(p => Math.max(1e-6, Math.exp(predictLog(m, p.x)) * k));
      results[name].push({ id: r.id, modality: r.modality, type: r.type, ...scoreSigma(e, s) });
    }
  }
  console.log(`pliegue ${fold} listo`);
}

const f = (s, d = 3) => (s ? `${s.value.toFixed(d)} [${s.lo.toFixed(d)},${s.hi.toFixed(d)}]` : '—');
const lines = ['| σ | corr σ–error | CRPS | NLL | calib | cov50 | cov80 | cov90 | cov95 | sharpness | NRMSE al 50 % |', '|---|---|---|---|---|---|---|---|---|---|---|'];
for (const [name, rows] of Object.entries(results)) {
  const g = pick => summarize(rows, pick);
  lines.push(`| ${name} | ${f(g(r => r.unc_err_corr))} | ${f(g(r => r.crps), 4)} | ${f(g(r => r.nll))} | ${f(g(r => r.calib_error))} | ${f(g(r => r.coverage[50]), 2)} | ${f(g(r => r.coverage[80]), 2)} | ${f(g(r => r.coverage[90]), 2)} | ${f(g(r => r.coverage[95]), 2)} | ${f(g(r => r.sharpness), 4)} | ${f(g(r => r.rc[4]), 4)} |`);
}
for (const key of ['modality', 'type']) {
  lines.push('', `Por ${key} (base → modelo): corr σ–error · cobertura 90 % · CRPS`);
  for (const k of [...new Set(runs.map(r => r[key]))].sort()) {
    const a = results.base.filter(r => r[key] === k), b = results['modelo × escala/modalidad'].filter(r => r[key] === k);
    const g = (rows, pick) => summarize(rows, pick)?.value;
    lines.push(`  ${k}: ${g(a, r => r.unc_err_corr)?.toFixed(3)} → ${g(b, r => r.unc_err_corr)?.toFixed(3)} · ${g(a, r => r.coverage[90])?.toFixed(3)} → ${g(b, r => r.coverage[90])?.toFixed(3)} · ${g(a, r => r.crps)?.toFixed(4)} → ${g(b, r => r.crps)?.toFixed(4)}`);
  }
}
// Resumen estructurado para la web y el informe (validate-summary.js).
const pickStats = rows => {
  const g = pick => summarize(rows, pick);
  const slim = x => (x ? { value: x.value, lo: x.lo, hi: x.hi } : null);
  return { corr: slim(g(r => r.unc_err_corr)), crps: slim(g(r => r.crps)), nll: slim(g(r => r.nll)), calib_error: slim(g(r => r.calib_error)),
    cov50: slim(g(r => r.coverage[50])), cov80: slim(g(r => r.coverage[80])), cov90: slim(g(r => r.coverage[90])), cov95: slim(g(r => r.coverage[95])),
    sharpness: slim(g(r => r.sharpness)), images: new Set(rows.map(r => r.id)).size };
};
const rcOf = rows => rows[0].rc.map((_, k) => ({ coverage: (k + 1) / 10, nrmse: rows.reduce((a, r) => a + r.rc[k], 0) / rows.length }));
const cv = { folds: FOLDS, variants: {} };
for (const [name, rows] of Object.entries(results)) {
  cv.variants[name] = { global: pickStats(rows), risk_coverage: rcOf(rows), by_modality: {}, by_mask: {} };
  for (const k of new Set(rows.map(r => r.modality))) cv.variants[name].by_modality[k] = pickStats(rows.filter(r => r.modality === k));
  for (const k of new Set(rows.map(r => r.type))) cv.variants[name].by_mask[k] = pickStats(rows.filter(r => r.type === k));
}
writeFileSync(`${dir}/sigma-cv.json`, JSON.stringify(cv));
const report = lines.join('\n');
console.log('\n' + report);
writeFileSync(`${dir}/sigma-cv.md`, report + '\n');

if (process.argv.includes('--write')) {
  const m = fit(runs, 10), c = calibrate(runs, m);
  writeFileSync(new URL('../reto-127/sigma-model.json', import.meta.url), JSON.stringify({
    version: 2, features: FEATURES, hidden: m.hidden, D: m.D, w: m.w, W1: m.W1, b1: m.b1, w2: m.w2, mean: m.mean, scale_x: m.scale,
    scale: c.global, scale_by_modality: c.byModality,
    trained_on: { images: new Set(runs.map(r => r.id)).size, runs: runs.length, pixels: runs.reduce((a, r) => a + r.pixels.length, 0) },
    cv_note: 'Resultados fuera de muestra (5 pliegues por imagen) en sigma-cv.md',
    generated_at: new Date().toISOString()
  }));
  console.log('Modelo guardado en reto-127/sigma-model.json');
}
