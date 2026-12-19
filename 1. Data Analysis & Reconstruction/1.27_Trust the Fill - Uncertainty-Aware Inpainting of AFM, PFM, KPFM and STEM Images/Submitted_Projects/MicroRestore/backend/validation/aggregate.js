// Agregación de ejecuciones: medias por imagen con intervalos bootstrap por imagen original.
import { RC_FRACTIONS, DIST_BINS } from './metrics.js';

const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
function rng(seed) { let s = seed >>> 0; return () => (s = (Math.imul(1664525, s) + 1013904223) >>> 0) / 4294967296; }

// Media de una métrica por ejecución y IC 95 % remuestreando imágenes completas.
export function summarize(rows, pick, { boot = 400, seed = 7 } = {}) {
  const byImage = new Map();
  for (const r of rows) {
    const v = pick(r);
    if (v == null || !Number.isFinite(v)) continue;
    if (!byImage.has(r.id)) byImage.set(r.id, []);
    byImage.get(r.id).push(v);
  }
  const groups = [...byImage.values()];
  if (!groups.length) return null;
  const point = mean(groups.map(mean));
  const random = rng(seed);
  const draws = [];
  for (let b = 0; b < boot; b++) {
    const sample = Array.from({ length: groups.length }, () => groups[Math.floor(random() * groups.length)]);
    draws.push(mean(sample.map(mean)));
  }
  draws.sort((a, b) => a - b);
  return { value: point, lo: draws[Math.floor(0.025 * boot)], hi: draws[Math.floor(0.975 * boot)], images: groups.length };
}

export const METRICS = ['nrmse', 'nmae', 'psnr', 'ssim', 'pearson', 'crps', 'calib_error', 'unc_err_corr', 'sharpness'];

export function table(records, method, keys, rowKey) {
  const out = {};
  for (const k of keys) {
    const rows = records.filter(r => rowKey(r) === k && r.methods[method]);
    out[k] = { runs: rows.length };
    for (const m of [...METRICS, 'cov50', 'cov80', 'cov90', 'cov95']) {
      out[k][m] = summarize(rows, r => {
        const x = r.methods[method];
        return m.startsWith('cov') ? x.coverage?.[m.slice(3)] : x[m];
      });
    }
  }
  return out;
}

// Riesgo-cobertura medio (error de los píxeles conservados) de un método con σ.
export function riskCoverage(records, method) {
  const rows = records.filter(r => r.methods[method]?.rc);
  return RC_FRACTIONS.map((f, k) => ({ coverage: f, nrmse: mean(rows.map(r => r.methods[method].rc[k])) }));
}

// Cobertura 90 % por distancia al dato observado (agrupando todos los píxeles).
export function distanceCoverage(records) {
  const bins = DIST_BINS.map(() => [0, 0]);
  for (const r of records) r.dist90?.forEach(([h, n], k) => { bins[k][0] += h; bins[k][1] += n; });
  return DIST_BINS.map(([a, b], k) => ({ from: a, to: Number.isFinite(b) ? b : null, pixels: bins[k][1], coverage90: bins[k][1] ? bins[k][0] / bins[k][1] : null }));
}
