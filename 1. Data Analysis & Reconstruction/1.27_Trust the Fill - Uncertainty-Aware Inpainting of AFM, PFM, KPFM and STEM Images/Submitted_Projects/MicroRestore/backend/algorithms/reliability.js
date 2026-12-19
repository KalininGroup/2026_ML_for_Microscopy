/**
 * Detección de regiones no fiables. Los umbrales usan σ relativa al rango de las mediciones y
 * salen de la validación en las 122 imágenes (npm run validate): el error medio de cada tramo
 * es el observado allí, no una promesa para imágenes nuevas.
 *   fiable      σ < 4 % del rango   error medio ≈ 1,2 % del rango (53 % de los píxeles ocultos)
 *   con cautela 4 %–12 %            error medio ≈ 6 %             (34 %)
 *   no fiable   σ ≥ 12 %            error medio ≈ 11 %            (13 %)
 */
export const RELIABILITY = Object.freeze({
  thresholds: { caution: 0.04, unreliable: 0.12 },
  expected_error: { reliable: 0.012, caution: 0.06, unreliable: 0.11 },
  // Más de este porcentaje de huecos no fiables pone toda la reconstrucción en entredicho.
  statusLimits: { unreliable: 0.25, caution: 0.05 }
});

export const LEVEL = Object.freeze({ observed: 0, reliable: 1, caution: 2, unreliable: 3 });

/** @returns { levels: Uint8Array, summary } con fracciones sobre los píxeles ocultos. */
export function assessReliability(sigma, mask, range) {
  const levels = new Uint8Array(sigma.length);
  const { caution, unreliable } = RELIABILITY.thresholds;
  const count = { reliable: 0, caution: 0, unreliable: 0 };
  let hidden = 0;
  for (let i = 0; i < sigma.length; i++) {
    if (!mask[i]) continue;
    hidden++;
    const s = range > 0 ? sigma[i] / range : 0;
    const level = s >= unreliable ? 'unreliable' : s >= caution ? 'caution' : 'reliable';
    levels[i] = LEVEL[level];
    count[level]++;
  }
  const fractions = Object.fromEntries(Object.entries(count).map(([k, v]) => [k, hidden ? v / hidden : 0]));
  const { statusLimits } = RELIABILITY;
  const status = fractions.unreliable > statusLimits.unreliable ? 'unreliable'
    : fractions.unreliable > statusLimits.caution || fractions.caution > 0.5 ? 'caution' : 'ok';
  return {
    levels,
    summary: { status, fractions, thresholds: RELIABILITY.thresholds, expected_error: RELIABILITY.expected_error, hidden }
  };
}
