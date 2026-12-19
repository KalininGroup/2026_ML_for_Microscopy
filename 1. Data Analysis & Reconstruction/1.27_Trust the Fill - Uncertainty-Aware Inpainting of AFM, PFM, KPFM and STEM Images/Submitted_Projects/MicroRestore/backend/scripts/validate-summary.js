// Empaqueta la validación en reto-127/validation.json para /api/benchmark.
// Uso: node scripts/validate-summary.js [dir]   (requiere validate, validate-report y fit-sigma antes)
import { readFileSync, writeFileSync } from 'node:fs';
import { table, distanceCoverage } from '../validation/aggregate.js';
import { OFFICIAL_FRACTIONS, TYPES, FOLDS } from '../validation/protocol.js';
import { RELIABILITY } from '../algorithms/reliability.js';
import { summarize } from '../validation/aggregate.js';

const dir = process.argv[2] ?? 'outputs/validation3';
const { methods, records, generated_at } = JSON.parse(readFileSync(`${dir}/records.json`, 'utf8'));
const cv = JSON.parse(readFileSync(`${dir}/sigma-cv.json`, 'utf8'));
const modalities = [...new Set(records.map(r => r.modality))];
const slim = x => (x ? { value: x.value, lo: x.lo, hi: x.hi } : null);

const nrmse = { global: {}, by_modality: Object.fromEntries(modalities.map(m => [m, {}])), by_mask: Object.fromEntries(TYPES.map(t => [t, {}])) };
const physics = {};
for (const m of methods) {
  nrmse.global[m] = slim(table(records, m, ['all'], () => 'all').all.nrmse);
  for (const [bucket, keys, key] of [['by_modality', modalities, r => r.modality], ['by_mask', TYPES, r => r.type]]) {
    const t = table(records, m, keys, key);
    for (const k of keys) nrmse[bucket][k][m] = slim(t[k].nrmse);
  }
  physics[m] = {};
  for (const mod of modalities) {
    const rows = records.filter(r => r.modality === mod && r.methods[m]?.physics);
    const g = k => slim(summarize(rows, r => r.methods[m].physics[k]));
    physics[m][mod] = { gradient_ratio: g('gradient_ratio'), roughness_ratio: g('roughness_ratio'), edge_preservation: g('edge_preservation'),
      ...(mod === 'haadf_stem' ? { fourier_peak_recovery: g('fourier_peak_recovery'), fourier_peak_intensity: g('fourier_peak_intensity') } : {}) };
  }
}
const ssim = {};
for (const m of methods) ssim[m] = slim(table(records, m, ['all'], () => 'all').all.ssim);

const out = {
  version: 1, generated_at, source_run: generated_at,
  protocol: {
    runs: records.length, images: new Set(records.map(r => r.id)).size, masks: TYPES, fractions: OFFICIAL_FRACTIONS, folds: FOLDS,
    description: 'Se oculta cada una de las seis formas de pérdida sobre píxeles medidos de las 122 imágenes oficiales y se reconstruye con el mismo método que se entrega. Las métricas se calculan solo sobre lo ocultado y se normalizan por el rango de las mediciones. Los intervalos son bootstrap por imagen (95 %).',
    leakage: 'El modelo de σ se evalúa con validación cruzada de 5 pliegues por imagen: las máscaras de una misma imagen nunca están en entrenamiento y prueba a la vez.',
    limitation: 'La referencia solo existe donde hubo medición; el servidor del reto conserva la referencia completa y su puntuación oficial se calcula aparte.'
  },
  methods, nrmse, ssim, physics,
  uncertainty: { note: 'σ de la reconstrucción estructurada, antes («base») y después del modelo de σ, fuera de muestra.', ...cv },
  distance_coverage: distanceCoverage(records),
  reliability: { thresholds: RELIABILITY.thresholds, expected_error: RELIABILITY.expected_error }
};
writeFileSync(new URL('../reto-127/validation.json', import.meta.url), JSON.stringify(out));
console.log('reto-127/validation.json', Math.round(JSON.stringify(out).length / 1024), 'KB');
