// Métricas físicas sobre la región oculta, separadas de las métricas visuales.
// La referencia solo existe donde hubo medición; en los huecos del reto se coloca la propia
// reconstrucción en ambas imágenes, de modo que las diferencias provienen solo de lo oculto.
import { SIDE, SIZE } from '../algorithms/masks.js';

function composite(base, truth, mean, held, known) {
  const t = new Float64Array(SIZE), p = new Float64Array(SIZE);
  const isHeld = new Uint8Array(SIZE);
  for (const i of held) isHeld[i] = 1;
  for (let i = 0; i < SIZE; i++) {
    t[i] = known[i] ? truth[i] : mean[i];
    p[i] = isHeld[i] || !known[i] ? mean[i] : truth[i];
  }
  return { t, p, isHeld };
}

function gradient(a) {
  const g = new Float64Array(SIZE);
  for (let y = 1; y < SIDE - 1; y++) for (let x = 1; x < SIDE - 1; x++) {
    const i = y * SIDE + x;
    g[i] = Math.hypot(a[i + 1] - a[i - 1], a[i + SIDE] - a[i - SIDE]) / 2;
  }
  return g;
}

// Pasa-altos: valor menos media 5×5. Su desviación mide la rugosidad local.
function highPass(a) {
  const h = new Float64Array(SIZE);
  for (let y = 2; y < SIDE - 2; y++) for (let x = 2; x < SIDE - 2; x++) {
    let s = 0;
    for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) s += a[(y + dy) * SIDE + x + dx];
    h[y * SIDE + x] = a[y * SIDE + x] - s / 25;
  }
  return h;
}

const median = a => { const s = [...a].sort((x, y) => x - y); return s.length ? s[Math.floor(s.length / 2)] : null; };

// FFT 2D directa por filas/columnas (256 = 2^8).
function fft(re, im, inverse = false) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (2 * Math.PI / len) * (inverse ? 1 : -1), wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k, b = i + k + len / 2;
        const tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
        [cr, ci] = [cr * wr - ci * wi, cr * wi + ci * wr];
      }
    }
  }
}

function powerSpectrum(a) {
  const re = new Float64Array(SIZE), im = new Float64Array(SIZE), rr = new Float64Array(SIDE), ri = new Float64Array(SIDE);
  let mean = 0;
  for (let i = 0; i < SIZE; i++) mean += a[i];
  mean /= SIZE;
  // Ventana de Hann para limitar las fugas espectrales por los bordes de la imagen.
  const hann = k => 0.5 - 0.5 * Math.cos((2 * Math.PI * k) / (SIDE - 1));
  for (let y = 0; y < SIDE; y++) for (let x = 0; x < SIDE; x++) re[y * SIDE + x] = (a[y * SIDE + x] - mean) * hann(x) * hann(y);
  for (let pass = 0; pass < 2; pass++) for (let u = 0; u < SIDE; u++) {
    for (let v = 0; v < SIDE; v++) { const i = pass ? v * SIDE + u : u * SIDE + v; rr[v] = re[i]; ri[v] = im[i]; }
    fft(rr, ri);
    for (let v = 0; v < SIDE; v++) { const i = pass ? v * SIDE + u : u * SIDE + v; re[i] = rr[v]; im[i] = ri[v]; }
  }
  const power = new Float64Array(SIZE);
  for (let i = 0; i < SIZE; i++) power[i] = re[i] * re[i] + im[i] * im[i];
  return power;
}

// Picos locales del espectro (excluye bajas frecuencias) y su intensidad.
function topPeaks(power, count = 8, minRadius = 4) {
  const peaks = [];
  for (let v = 0; v < SIDE; v++) for (let u = 0; u < SIDE; u++) {
    const fu = Math.min(u, SIDE - u), fv = Math.min(v, SIDE - v);
    if (Math.hypot(fu, fv) < minRadius) continue;
    const p = power[v * SIDE + u];
    let max = true;
    for (let dv = -1; dv <= 1 && max; dv++) for (let du = -1; du <= 1; du++) {
      if ((du || dv) && power[((v + dv + SIDE) % SIDE) * SIDE + (u + du + SIDE) % SIDE] > p) { max = false; break; }
    }
    if (max) peaks.push({ u, v, p });
  }
  return peaks.sort((a, b) => b.p - a.p).slice(0, count);
}

export function physicalMetrics(modality, truth, mean, held, known) {
  const { t, p, isHeld } = composite(null, truth, mean, held, known);
  const gt = gradient(t), gp = gradient(p), ht = highPass(t), hp = highPass(p);
  const idx = [];
  for (const i of held) {
    const x = i % SIDE, y = (i - x) / SIDE;
    if (x >= 2 && y >= 2 && x < SIDE - 2 && y < SIDE - 2) idx.push(i);
  }
  if (idx.length < 50) return null;
  const sum = (g, f = i => g[i]) => idx.reduce((a, i) => a + f(i), 0);
  const rms = g => Math.sqrt(sum(g, i => g[i] * g[i]) / idx.length);
  const out = {
    // 1 = misma nitidez; < 1 = la reconstrucción suaviza.
    gradient_ratio: sum(gp) / (sum(gt) || 1e-12),
    roughness_ratio: rms(hp) / (rms(ht) || 1e-12)
  };
  // Conservación de bordes: gradiente reconstruido / real en el 10 % de píxeles con más gradiente real.
  const strong = [...idx].sort((a, b) => gt[b] - gt[a]).slice(0, Math.max(10, Math.round(idx.length * 0.1)));
  out.edge_preservation = strong.reduce((a, i) => a + gp[i], 0) / (strong.reduce((a, i) => a + gt[i], 0) || 1e-12);

  if (modality === 'haadf_stem' && held.length >= 1500) {
    const pt = powerSpectrum(t), pp = powerSpectrum(p), peaks = topPeaks(pt);
    let found = 0;
    const ratios = [];
    for (const { u, v, p: power } of peaks) {
      // Se busca el máximo del espectro reconstruido en el entorno ±1.
      let best = 0;
      for (let dv = -1; dv <= 1; dv++) for (let du = -1; du <= 1; du++) best = Math.max(best, pp[((v + dv + SIDE) % SIDE) * SIDE + (u + du + SIDE) % SIDE]);
      ratios.push(best / power);
      if (best >= 0.5 * power) found++;
    }
    out.fourier_peak_recovery = peaks.length ? found / peaks.length : null;
    out.fourier_peak_intensity = median(ratios);
  }
  return out;
}
