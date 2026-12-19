import { SIDE, SIZE } from './masks.js';

const STRIDE = SIDE + 1;

/**
 * Tabla de áreas acumuladas. Suma y cuenta solo datos medidos para promediar
 * ventanas de cualquier tamaño en tiempo constante.
 */
function summedArea(values, mask) {
  const sum = new Float64Array(STRIDE * STRIDE);
  const count = new Uint32Array(sum.length);
  let average = 0, m2 = 0, n = 0;
  for (let y = 0; y < SIDE; y++) {
    let rowSum = 0, rowCount = 0;
    for (let x = 0; x < SIDE; x++) {
      const i = y * SIDE + x, j = (y + 1) * STRIDE + x + 1;
      if (!mask[i]) {
        rowSum += values[i];
        rowCount++;
        const delta = values[i] - average;
        average += delta / ++n;
        m2 += delta * (values[i] - average);
      }
      sum[j] = sum[j - STRIDE] + rowSum;
      count[j] = count[j - STRIDE] + rowCount;
    }
  }
  return { sum, count, sd: Math.sqrt(Math.max(0, m2 / n)) };
}

function box(table, x, y, radius) {
  const left = Math.max(0, x - radius), right = Math.min(SIDE, x + radius + 1);
  const top = Math.max(0, y - radius) * STRIDE;
  const bottom = Math.min(SIDE, y + radius + 1) * STRIDE;
  return table[bottom + right] - table[bottom + left] - table[top + right] + table[top + left];
}

function localEstimate({ sum, count }, x, y, r) {
  return Math.max(0, Math.min(1, box(sum, x, y, r) / box(count, x, y, r)));
}

// Distancia de Chebyshev al dato más próximo. Cada ventana es un cuadrado.
function nearestRadius(count, x, y) {
  let a = 0, b = 1;
  while (!box(count, x, y, b)) { a = b; b *= 2; }
  while (b > a + 1) {
    const mid = (a + b) >> 1;
    if (box(count, x, y, mid)) b = mid;
    else a = mid;
  }
  return b;
}

// El primer valor observable de cada rayo se obtiene con una pasada ordenada.
// El cero indica que se alcanzó el borde sin encontrar una medición.
function distances(mask, dx, dy) {
  const distance = new Uint16Array(SIZE);
  const step = dy * SIDE + dx;
  for (let k = 0; k < SIZE; k++) {
    const i = step > 0 ? SIZE - 1 - k : k;
    if (!mask[i]) continue;
    const j = i + step, x = i % SIDE + dx;
    if (x < 0 || x >= SIDE || j < 0 || j >= SIZE) continue;
    if (!mask[j] || distance[j]) distance[i] = distance[j] + 1;
  }
  return distance;
}

export function makeInterpolator(values, mask) {
  const area = summedArea(values, mask);
  const directions = [[1, 0], [0, 1], [1, 1], [1, -1]].map(([dx, dy]) => ({
    step: dy * SIDE + dx, norm2: dx * dx + dy * dy,
    before: distances(mask, -dx, -dy), after: distances(mask, dx, dy)
  }));

  return function interpolate(i) {
    const x = i % SIDE, y = Math.floor(i / SIDE);
    const distance = nearestRadius(area.count, x, y);
    const near = localEstimate(area, x, y, distance);
    const wide = localEstimate(area, x, y, 2 * distance);
    let weighted = 0, weight = 0, smooth = 0, smoothWeight = 0;
    for (const { before, after, norm2, step } of directions) {
      const a = before[i], b = after[i];
      if (!a && !b) continue;
      const left = values[i - a * step], right = values[i + b * step];
      const both = a && b;
      // Cuando solo hay un vecino, se prolonga su valor con un peso menor.
      const candidate = both ? (left * b + right * a) / (a + b) : a ? left : right;
      const w = (both ? 1 : 0.04) / (norm2 * (a + b) ** 2);
      const contrast = both ? Math.abs(left - right) : 0;
      // Las direcciones con menor contraste suelen seguir mejor un contorno.
      const edgeWeight = w / (1 + contrast / Math.max(0.2 * area.sd, 1e-9));
      weighted += edgeWeight * candidate;
      weight += edgeWeight;
      smooth += w * candidate;
      smoothWeight += w;
    }
    return {
      edge: weight ? weighted / weight : near,
      linear: smoothWeight ? smooth / smoothWeight : near,
      near, wide, distance, sd: area.sd
    };
  };
}
