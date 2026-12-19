import { makeInterpolator } from './interpolation.js';

/**
 * Media y varianza poblacional ponderadas de las estimaciones locales.
 * La variable prior es una sugerencia externa opcional, limitada al 10 %.
 */
export function combine({ edge, linear, near, wide, distance, sd }, prior) {
  const external = prior == null ? 0 : 0.10;
  const base = 0.55 * edge + 0.25 * linear + 0.15 * near + 0.05 * wide;
  const mean = Math.max(0, Math.min(1, (1 - external) * base + external * (prior ?? 0)));
  const variance = (1 - external) * (
    0.55 * (edge - mean) ** 2 + 0.25 * (linear - mean) ** 2 +
    0.15 * (near - mean) ** 2 + 0.05 * (wide - mean) ** 2
  ) + external * ((prior ?? 0) - mean) ** 2;

  // Un hueco grande puede hacer coincidir varias extrapolaciones incorrectas.
  // Añadimos una varianza heurística independiente que aumenta con la distancia
  // al dato visible y se satura en la varianza de las intensidades observadas.
  // El parámetro 16 está en píxeles. Se debe calibrar en datos independientes.
  const gap = sd * (1 - Math.exp(-Math.max(0, distance - 1) / 16));
  return { mean, sigma: Math.sqrt(variance + gap * gap) };
}

/**
 * Ajuste interno sin referencia. Se oculta temporalmente cerca del 10 % de los
 * datos visibles. Cuando hay líneas completas perdidas se apartan filas enteras,
 * para que los vecinos del píxel de prueba se parezcan a los disponibles.
 * La selección depende solo de la geometría de la máscara y de una semilla fija.
 */
export function estimateFloor(values, mask) {
  const size = mask.length, side = Math.sqrt(size);
  let lines = 0, visible = 0;
  for (let y = 0; y < side; y++) {
    let missing = 0;
    for (let i = y * side; i < (y + 1) * side; i++) missing += mask[i];
    visible += side - missing;
    if (missing === side) lines++;
  }
  const noFloor = () => 0;
  if (visible < 1000) return noFloor;
  // El barajado parcial evita que los puntos de prueba caigan siempre en los
  // mismos lugares que una máscara aleatoria del reto.
  const useRows = lines > 0 && lines * side === size - visible;
  const available = [];
  const stride = useRows ? side : 1;
  for (let i = 0; i < size; i += stride) if (!mask[i]) available.push(i);
  const count = Math.round(available.length / 10);
  if (!count) return noFloor;
  const temporary = Uint8Array.from(mask);
  let seed = 0xa34f15b3;
  for (let k = 0; k < count; k++) {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    const j = k + Math.floor((seed / 4294967296) * (available.length - k));
    const i = available[j];
    available[j] = available[k];
    temporary.fill(1, i, i + stride);
  }

  // La reconstrucción temporal solo emplea vecinos que siguen visibles.
  // No se usa la imagen generativa, que pudo haber visto los puntos de prueba.
  const training = new Float64Array(size);
  for (let i = 0; i < size; i++) if (!temporary[i]) training[i] = values[i];
  const interpolate = makeInterpolator(training, temporary);
  const samples = [];
  for (let i = 0; i < size; i++) {
    if (mask[i] || !temporary[i]) continue;
    const { mean, sigma } = combine(interpolate(i), null);
    samples.push({ sigma, error2: (values[i] - mean) ** 2 });
  }

  // Agrupar por cuantiles evita estimar el error de una zona difícil con el
  // de una zona homogénea. Exigir al menos 100 ejemplos por grupo.
  samples.sort((a, b) => a.sigma - b.sigma);
  const bins = Math.max(1, Math.min(8, Math.floor(samples.length / 100)));
  const limits = [], floors = [];
  let start = 0;
  for (let b = 1; b <= bins; b++) {
    let end = Math.floor(samples.length * b / bins);
    if (end - start < 100) continue;
    while (end < samples.length && samples[end - 1].sigma === samples[end].sigma) end++;
    if (samples.length - end < 100) end = samples.length;
    let total = 0;
    for (let j = start; j < end; j++) total += samples[j].error2;
    limits.push(samples[end - 1].sigma);
    floors.push(Math.sqrt(total / (end - start)));
    start = end;
  }
  return sigma => {
    let bin = 0;
    while (bin < limits.length - 1 && sigma > limits[bin]) bin++;
    return floors[bin];
  };
}
