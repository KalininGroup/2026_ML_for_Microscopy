import { readFileSync } from 'node:fs';
import { ApiError } from '../utils/errorHandler.js';

// Resultados de las 122 imágenes oficiales (npm run official). Opcional: null si no existe.
function official() {
  try {
    return JSON.parse(readFileSync(new URL('../reto-127/official.json', import.meta.url), 'utf8'));
  } catch {
    return null;
  }
}

// Validación con las seis formas de pérdida (npm run validate). Opcional: null si no existe.
function validation() {
  try {
    return JSON.parse(readFileSync(new URL('../reto-127/validation.json', import.meta.url), 'utf8'));
  } catch {
    return null;
  }
}

// La función HTTP solo lee el informe empacado. No reconstruye el catálogo
// durante una solicitud y no necesita Neon, Gemini ni las muestras originales.
export function benchmark() {
  try {
    const report = JSON.parse(readFileSync(new URL('../reto-127/benchmark.json', import.meta.url), 'utf8'));
    if (report.validation !== 'observed_holdout' || report.synthetic !== false ||
        report.sample_count !== 122 || report.case_count !== report.sample_count ||
        !Array.isArray(report.cases) || report.cases.length !== report.case_count ||
        !report.groups?.length || !report.metrics || !report.held_pixels) throw Error();
    return { ...report, official: official(), masked_validation: validation() };
  } catch {
    throw new ApiError(503, 'Falta un informe válido. Ejecuta npm run benchmark y vuelve a desplegar.');
  }
}
