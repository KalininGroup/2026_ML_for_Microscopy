import { benchmark } from './benchmark.js';
import { MODALITIES } from './catalog.js';
import { officialCatalog, loadOfficialSample } from './official.js';
import { SIZE, TYPES } from '../algorithms/masks.js';
import { limits } from '../algorithms/preprocessing.js';
import { HOLDOUT, validateObserved } from '../algorithms/holdout.js';
import { renderPng } from '../utils/imageConverter.js';
import { ApiError, requireValue } from '../utils/errorHandler.js';

const MAX_LIMIT = 6;

// La galería reconstruye la misma reserva que el benchmark. Para comparar con
// un valor real se dispone solo de los píxeles medidos y reservados.
async function renderCase(item, rank) {
  const sample = await loadOfficialSample(item.sample_id);
  if (!sample) throw new ApiError(503, 'El informe no coincide con las muestras del reto.');
  const { split, prediction, result } = validateObserved(sample);
  const { mean, sigma, calibration } = prediction;
  const { input, combined, held } = split;
  const error = new Float64Array(SIZE).fill(NaN);
  for (const i of held) error[i] = Math.abs(sample.pixels[i] - mean[i]);
  const range = limits(input);
  const missing = sample.missing + held.length;
  const maps = {
    masked_image: [input, range],
    mean_image: [mean, range],
    std_image: [sigma, [0, limits(sigma)[1]]],
    mask_image: [combined, [0, 1]],
    abs_error_image: [error, [0, limits(error)[1]]]
  };
  const output = {
    rank, ...item, ...result, collection: 'official', dataset: sample.info.dataset,
    validation: 'observed_holdout', synthetic: false, has_ground_truth: false,
    method: 'local', gemini_model: null, width: 256, height: 256,
    mask_params: HOLDOUT, missing, missing_fraction: missing / SIZE, held_pixels: held.length,
    calibrated: calibration.applied, calibration, format: 'base64', mime_type: 'image/png',
    min: range[0], max: range[1], scales: {}, sigma_floor: range[1] > range[0] ? 1e-6 * (range[1] - range[0]) : null
  };
  for (const [name, [values, bounds]] of Object.entries(maps)) {
    output.scales[name] = { min: bounds[0], max: bounds[1] };
    const heat = name === 'std_image' || name === 'abs_error_image';
    output[name] = (await renderPng(values, { range: bounds, mask: name === 'mask_image', heat })).toString('base64');
  }
  return output;
}

export async function cases({ order = 'worst', limit = '3', modality = null, mask_type: maskType = null } = {}) {
  requireValue(order === 'worst' || order === 'best', 'order debe ser worst o best.');
  const count = Number(limit);
  requireValue(Number.isInteger(count) && count >= 1 && count <= MAX_LIMIT, `limit debe ser un entero de 1 a ${MAX_LIMIT}.`);
  requireValue(modality === null || MODALITIES.includes(modality), 'Modalidad no válida.');
  requireValue(maskType === null || TYPES.includes(maskType), 'Tipo de máscara no válido.');

  const report = benchmark();
  if (report.source_sha256 !== officialCatalog().source_sha256 ||
      report.mask_params?.fraction !== HOLDOUT.fraction || report.mask_params?.seed !== HOLDOUT.seed) {
    throw new ApiError(503, 'Actualiza el informe del reto con npm run benchmark.');
  }
  const pool = report.cases.filter(c =>
    (modality === null || c.modality === modality) &&
    (maskType === null || c.mask_type === maskType) &&
    Number.isFinite(c.metrics.rmse_normalized));
  requireValue(pool.length, 'No hay casos con esos filtros.', 404);
  const sign = order === 'worst' ? -1 : 1;
  pool.sort((a, b) => sign * (a.metrics.rmse_normalized - b.metrics.rmse_normalized));

  const results = [];
  for (const item of pool.slice(0, count)) results.push(await renderCase(item, results.length + 1));
  return { order, validation: report.validation, total: pool.length, mask_params: HOLDOUT, cases: results };
}
