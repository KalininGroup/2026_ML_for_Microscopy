// Precalcula fuera del servidor la comparación del método local por modalidad y máscara.
import { mkdir, rename, rm, writeFile } from 'node:fs/promises';
import { officialCatalog, loadOfficialSample } from '../services/official.js';
import { TYPES } from '../algorithms/masks.js';
import { HOLDOUT, validateObserved } from '../algorithms/holdout.js';

const names = ['rmse', 'rmse_normalized', 'ssim', 'nll', 'coverage_1sigma', 'coverage_2sigma', 'error_std_corr'];

function average(values) {
  const valid = values.filter(Number.isFinite);
  return { value: valid.length ? valid.reduce((sum,x) => sum + x, 0) / valid.length : null,
    count: valid.length };
}

// Cada caso es una imagen con una máscara. No se promedian medias de grupos,
// pues las modalidades pueden tener cantidades de muestras distintas.
export function aggregateCases(cases) {
  const metrics = {}, valid_counts = {}, points = new Map();
  for (const name of names) {
    const result = average(cases.map(c => c.metrics[name]));
    metrics[name] = result.value;
    valid_counts[name] = result.count;
  }
  for (const { calibration_curve } of cases) {
    for (const { sigma, expected, observed } of calibration_curve) {
      if (!points.has(sigma)) points.set(sigma, { sigma, expected, values: [] });
      const point = points.get(sigma);
      if (point.expected !== expected) throw Error('Se encontraron curvas de referencia incompatibles.');
      point.values.push(observed);
    }
  }
  const calibration_curve = [...points.values()].sort((a,b) => a.sigma - b.sigma)
    .map(({ sigma, expected, values }) => ({ sigma, expected, observed: average(values).value }));
  return { metrics, valid_counts, calibration_curve };
}

async function calculate() {
  const { samples, total, source_sha256 } = officialCatalog();
  const all = [], groups = [], perCase = [];
  let heldTotal = 0, observedTotal = 0;
  for (const [modality, entries] of Object.entries(samples)) {
    const cases = new Map(TYPES.map(type => [type, []]));
    for (const { id, mask_type, mask_kind } of entries) {
      const sample = await loadOfficialSample(id);
      const { split, prediction, result } = validateObserved(sample);
      perCase.push({ sample_id:id, modality, mask_type, mask_kind, held_pixels:split.held.length,
        calibrated:prediction.calibration.applied, metrics:result.metrics });
      cases.get(mask_type).push({ ...result, mask_kind, heldCount: split.held.length });
      all.push(result);
      heldTotal += split.held.length;
      observedTotal += split.measuredCount;
    }
    for (const [type, rows] of cases) {
      if (!rows.length) continue;
      const count = rows.reduce((sum, row) => sum + row.heldCount, 0);
      groups.push({ modality, mask_type: type, mask_kind: rows[0].mask_kind, count: rows.length,
        held_pixels: count, masked_pixels_per_image: count / rows.length, ...aggregateCases(rows) });
    }
    console.log(modality, '·', entries.length, 'imágenes');
  }
  if (!all.length || all.length !== total) throw Error('Verifica las muestras y el total del catálogo.');
  return {
    method: 'local', validation: 'observed_holdout', synthetic: false, generated_at: new Date().toISOString(),
    source_sha256, mask_params: HOLDOUT, sample_count: total, case_count: all.length,
    observed_pixels: observedTotal, held_pixels: heldTotal,
    ...aggregateCases(all), groups, cases:perCase,
    aggregation: {
      unit: 'Un caso por imagen del reto. Las filas agrupan imágenes según su modalidad y su máscara original.',
      holdout: 'En cada imagen se reservó el 10 % de las mediciones, redondeado al entero más cercano. Se usó muestreo uniforme sin reemplazo con semilla 42 e identificador por imagen. Se evaluaron ' + heldTotal + ' de ' + observedTotal + ' mediciones.',
      method: 'La interpolación local recibe únicamente los píxeles que quedan tras ocultar la reserva y los huecos originales. El error se mide solo en la reserva. masked_pixels_per_image es la cantidad media de píxeles reservados por imagen del grupo.',
      normalization: 'El RMSE conserva las unidades originales. Para comparar entre imágenes, rmse_normalized y la NLL utilizan el rango visible tras retirar la reserva. Con rango cero se omiten estas dos métricas. Solo para la NLL gaussiana se aplica un mínimo de 0,000001 a la desviación normalizada.',
      mean: 'Cada imagen válida tiene el mismo peso. Se omiten los valores nulos y valid_counts indica cuántas imágenes aportan a cada métrica.',
      sigma: 'La calibración interna de σ usa la geometría de la máscara combinada y solo las mediciones que quedaron visibles tras la reserva.',
      calibration: 'La curva promedia la fracción de aciertos de cada imagen para cada múltiplo de la desviación estimada. La cobertura esperada supone errores normales centrados.',
      limits: 'La reserva aleatoria solo mide el desempeño sobre píxeles observados. Los huecos originales carecen de referencia local y la puntuación oficial se calcula por separado. El SSIM se omite porque faltan datos en las ventanas de comparación.'
    }
  };
}

async function main() {
  const output = new URL('../reto-127/', import.meta.url);
  const temporary = new URL('benchmark-' + process.pid + '.tmp', output);
  const report = await calculate();
  await mkdir(output, { recursive: true });
  try {
    await writeFile(temporary, JSON.stringify(report, null, 2) + '\n');
    await rename(temporary, new URL('benchmark.json', output));
  } finally {
    await rm(temporary, { force: true });
  }
  console.log('Informe guardado en reto-127/benchmark.json ·', report.case_count, 'casos');
}

if (import.meta.main) {
  main().catch(error => { console.error(error.message); process.exitCode = 1; });
}
