import { parentPort } from 'node:worker_threads';
import { loadOfficialSample } from '../services/official.js';
import { reconstructCalibrated } from '../algorithms/inpainting.js';
import { reconstructStructured } from '../algorithms/structure.js';
import { sigmaFeatures } from '../algorithms/sigmaFeatures.js';
import { nearest, linear, biharmonic } from './baselines.js';
import { makeTask, OFFICIAL_FRACTIONS } from './protocol.js';
import { scoreRun, LEVELS, DIST_BINS } from './metrics.js';
import { physicalMetrics } from './physics.js';

const METHODS = {
  nearest: (p, m) => nearest(p, m),
  linear: (p, m) => linear(p, m),
  biharmonic: (p, m) => biharmonic(p, m),
  local: (p, m) => reconstructCalibrated(p, m),
  structured: (p, m) => reconstructStructured(p, m, { sigmaModel: false })
};

// Muestra estable de píxeles para ajustar la incertidumbre (máx. `limit` por tarea).
function subsample(held, limit, seed) {
  if (held.length <= limit) return Array.from(held);
  const out = [], step = held.length / limit;
  for (let k = 0; k < limit; k++) out.push(held[Math.min(held.length - 1, Math.floor((k + ((seed * 0.618) % 1)) * step))]);
  return out;
}

parentPort.on('message', async ({ id, type, methods, pixelLimit }) => {
  try {
    const sample = await loadOfficialSample(id);
    const task = makeTask(sample, type);
    if (!task) return parentPort.postMessage({ id, type, skipped: true });
    const input = Float64Array.from(sample.pixels, (v, i) => (task.combined[i] ? NaN : v));
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < sample.pixels.length; i++) if (!sample.mask[i]) { lo = Math.min(lo, sample.pixels[i]); hi = Math.max(hi, sample.pixels[i]); }
    const range = hi - lo || 1;
    const record = { id, type, modality: sample.info.modality, official_kind: sample.info.mask_kind,
      held: task.held.length, held_fraction: task.held.length / sample.pixels.length, requested: OFFICIAL_FRACTIONS[type], range, methods: {} };
    const means = {};
    for (const name of methods) {
      const t = Date.now();
      const out = METHODS[name](input, task.combined);
      means[name] = out;
      record.methods[name] = { ...scoreRun(sample.pixels, out, task.held, task.known, range), ms: Date.now() - t,
        ...(out.strategy ? { strategy: out.strategy.kind } : {}),
        physics: physicalMetrics(sample.info.modality, sample.pixels, out.mean, task.held, task.known) };
    }
    if (pixelLimit && means.structured) {
      const { mean, sigma } = means.structured;
      const alt = means.structured.alt ?? null;
      const f = sigmaFeatures(input, task.combined, mean, sigma, alt);
      const rows = subsample(task.held, pixelLimit, id.length + type.length);
      record.pixels = rows.map(i => ({ x: f.vector(i).map(v => +v.toFixed(5)), e: +(Math.abs(sample.pixels[i] - mean[i]) / range).toFixed(7), s: +(sigma[i] / range).toFixed(7) }));
      // Cobertura al 90 % por distancia al borde del hueco, con todos los píxeles ocultos.
      record.dist90 = DIST_BINS.map(([a, b]) => {
        let h = 0, n = 0;
        for (const i of task.held) {
          const d = Math.round(f.dist[i]);
          if (d < a || d > b) continue;
          n++;
          if (Math.abs(sample.pixels[i] - mean[i]) <= LEVELS[90] * Math.max(sigma[i], 1e-9)) h++;
        }
        return [h, n];
      });
    }
    parentPort.postMessage({ id, type, record });
  } catch (error) {
    parentPort.postMessage({ id, type, error: String(error?.stack ?? error) });
  }
});
