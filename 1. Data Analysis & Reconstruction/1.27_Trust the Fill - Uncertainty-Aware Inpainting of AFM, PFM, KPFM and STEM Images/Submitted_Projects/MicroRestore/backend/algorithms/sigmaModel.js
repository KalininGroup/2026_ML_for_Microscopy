// Modelo de incertidumbre: log σ = parte lineal + red pequeña (tanh), entrenado por máxima
// verosimilitud gaussiana de |error|. Los pesos salen de scripts/fit-sigma.js.
const clampLog = v => Math.max(Math.log(1e-6), Math.min(Math.log(10), v));

export function initModel(D, hidden = 10, seed = 1) {
  let s = seed >>> 0;
  const rnd = () => ((s = (Math.imul(1664525, s) + 1013904223) >>> 0) / 4294967296 - 0.5) * 0.4;
  return {
    D, hidden,
    w: Array.from({ length: D }, (_, k) => (k === 1 ? 1 : 0)),          // empieza en σ_nueva = σ_base
    W1: Array.from({ length: hidden }, () => Array.from({ length: D }, rnd)),
    b1: new Array(hidden).fill(0),
    w2: new Array(hidden).fill(0),                                       // la red aporta 0 al inicio
    mean: new Array(D).fill(0), scale: new Array(D).fill(1)
  };
}

const norm = (m, x) => x.map((v, k) => (v - m.mean[k]) / m.scale[k]);

export function predictLog(m, x) {
  const z = norm(m, x);
  let out = 0;
  for (let k = 0; k < m.D; k++) out += m.w[k] * x[k];
  for (let j = 0; j < m.hidden; j++) {
    let a = m.b1[j];
    for (let k = 1; k < m.D; k++) a += m.W1[j][k] * z[k];
    out += m.w2[j] * Math.tanh(a);
  }
  return clampLog(out);
}

// Un paso de gradiente (Adam) sobre un lote de {x, e}. Devuelve la pérdida.
export function trainStep(m, st, batch, lr, lambda) {
  const D = m.D, H = m.hidden;
  const g = { w: new Array(D).fill(0), W1: m.W1.map(r => r.map(() => 0)), b1: new Array(H).fill(0), w2: new Array(H).fill(0) };
  let loss = 0;
  for (const { x, e } of batch) {
    const z = norm(m, x), h = new Array(H);
    let out = 0;
    for (let k = 0; k < D; k++) out += m.w[k] * x[k];
    for (let j = 0; j < H; j++) {
      let a = m.b1[j];
      for (let k = 1; k < D; k++) a += m.W1[j][k] * z[k];
      h[j] = Math.tanh(a);
      out += m.w2[j] * h[j];
    }
    const ls = clampLog(out), sigma = Math.exp(ls), q = (e / sigma) ** 2;
    loss += ls + 0.5 * q;
    const d = 1 - q;                                                     // d(pérdida)/d(log σ)
    for (let k = 0; k < D; k++) g.w[k] += d * x[k];
    for (let j = 0; j < H; j++) {
      g.w2[j] += d * h[j];
      const back = d * m.w2[j] * (1 - h[j] * h[j]);
      g.b1[j] += back;
      for (let k = 1; k < D; k++) g.W1[j][k] += back * z[k];
    }
  }
  const n = batch.length;
  const step = (param, grad, key, reg = 0, anchor = 0) => {
    const gg = grad / n + 2 * lambda * (param - anchor) * reg;
    st.m[key] = 0.9 * (st.m[key] ?? 0) + 0.1 * gg;
    st.v[key] = 0.999 * (st.v[key] ?? 0) + 0.001 * gg * gg;
    return param - lr * (st.m[key] / (1 - 0.9 ** st.t)) / (Math.sqrt(st.v[key] / (1 - 0.999 ** st.t)) + 1e-8);
  };
  st.t++;
  for (let k = 0; k < D; k++) m.w[k] = step(m.w[k], g.w[k], 'w' + k, 1, k === 1 ? 1 : 0);
  for (let j = 0; j < H; j++) {
    m.b1[j] = step(m.b1[j], g.b1[j], 'b' + j);
    m.w2[j] = step(m.w2[j], g.w2[j], 'v' + j, 1);
    for (let k = 1; k < D; k++) m.W1[j][k] = step(m.W1[j][k], g.W1[j][k], `W${j}_${k}`, 1);
  }
  return loss / n;
}

export const newState = () => ({ t: 0, m: {}, v: {} });

// Aplica el modelo ajustado (con su escala conforme) a las matrices de un resultado.
export function applySigmaModel(model, features, mask, sigma, modality = null) {
  // En el archivo guardado, scale_x estandariza los rasgos y scale es la escala conforme.
  const net = { ...model, scale: model.scale_x };
  const scale = (modality && model.scale_by_modality?.[modality]) || model.scale;
  const out = Float64Array.from(sigma);
  for (let i = 0; i < sigma.length; i++) {
    if (!mask[i]) { out[i] = 0; continue; }
    out[i] = Math.exp(predictLog(net, features.vector(i))) * features.range * scale;
  }
  return out;
}
