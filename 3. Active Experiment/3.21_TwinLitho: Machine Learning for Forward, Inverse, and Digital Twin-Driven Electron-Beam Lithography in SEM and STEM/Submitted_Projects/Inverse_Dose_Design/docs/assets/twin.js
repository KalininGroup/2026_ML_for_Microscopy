/* TwinLitho in the browser.
 *
 * A JavaScript port of the host's reduced-order e-beam lithography model
 * (third_party/twinlitho/twinlitho.py), the host's physics baseline
 * (TwinLitho.inverse, 35 projected-gradient steps) and our margin solver
 * (tli/solver.py). The Python solver uses SciPy's L-BFGS-B; here a projected
 * L-BFGS with the same loss, bounds and iteration cap stands in for it, so
 * scores are close to, but not exactly, the Python ones.
 *
 * Works as a classic script (window.TL), in a Web Worker (self.TL) and in Node.
 */
(function (root) {
  'use strict';

  const PRESETS = {
    'SEM PMMA/Si':  { pitch: 0.5, core: 1.10, halo: 13, fraction: 0.18, gain: 1, contrast: 12, dx: 0, dy: 0, cap: 4 },
    'SEM HSQ/Si':   { pitch: 0.5, core: 0.85, halo: 15, fraction: 0.22, gain: 1, contrast: 16, dx: 0, dy: 0, cap: 4 },
    'STEM PMMA/Si': { pitch: 0.5, core: 0.65, halo: 18, fraction: 0.09, gain: 1, contrast: 12, dx: 0, dy: 0, cap: 4 },
    'STEM HSQ/Si':  { pitch: 0.5, core: 0.55, halo: 20, fraction: 0.11, gain: 1, contrast: 16, dx: 0, dy: 0, cap: 4 },
  };

  function gaussian(sigmaPx) {
    const r = Math.ceil(4 * sigmaPx);
    const k = new Float64Array(2 * r + 1);
    let s = 0;
    for (let i = -r; i <= r; i++) { const v = Math.exp(-0.5 * (i / sigmaPx) ** 2); k[i + r] = v; s += v; }
    for (let i = 0; i < k.length; i++) k[i] /= s;
    return k;
  }

  // 1-D convolution along rows (axis 1) or columns (axis 0), zero outside (scipy mode='constant').
  function conv1d(src, dst, n, k, axis) {
    const r = (k.length - 1) >> 1;
    for (let a = 0; a < n; a++) {          // a = the fixed index
      for (let b = 0; b < n; b++) {        // b = output position along the axis
        const lo = Math.max(0, b - r), hi = Math.min(n - 1, b + r);
        let s = 0;
        if (axis === 1) { const row = a * n; for (let j = lo; j <= hi; j++) s += k[j - b + r] * src[row + j]; dst[a * n + b] = s; }
        else { for (let j = lo; j <= hi; j++) s += k[j - b + r] * src[j * n + a]; dst[b * n + a] = s; }
      }
    }
  }

  // Pivoted Cholesky of the n x n matrix of a 1-D Gaussian convolution: K ~ L L^T.
  // Returns null when the kernel is not wide enough for this to pay off; the caller
  // then keeps the direct convolution.
  function lowRank(k, n) {
    const rad = (k.length - 1) >> 1;
    if (rad < n - 1) return null;                 // only kernels that span the whole field
    const K = (i, j) => k[j - i + rad];
    const d = new Float64Array(n); for (let i = 0; i < n; i++) d[i] = K(i, i);
    const tol = 1e-15 * d[0], maxR = n >> 2, cols = [];
    for (let r = 0; r < maxR; r++) {
      let piv = 0; for (let i = 1; i < n; i++) if (d[i] > d[piv]) piv = i;
      if (d[piv] <= tol) break;
      const c = new Float64Array(n), sq = Math.sqrt(d[piv]);
      for (let i = 0; i < n; i++) { let v = K(i, piv); for (const p of cols) v -= p[i] * p[piv]; c[i] = v / sq; }
      for (let i = 0; i < n; i++) d[i] -= c[i] * c[i];
      cols.push(c);
    }
    let rest = 0; for (let i = 0; i < n; i++) rest = Math.max(rest, d[i]);
    if (rest > tol) return null;                  // did not converge: keep the exact passes
    const r = cols.length, L = new Float64Array(n * r);
    for (let q = 0; q < r; q++) for (let i = 0; i < n; i++) L[i * r + q] = cols[q][i];
    return { L, r };
  }

  function shift(a, n, dx, dy) {
    const out = new Float64Array(n * n);
    for (let y = 0; y < n; y++) {
      const sy = y - dy; if (sy < 0 || sy >= n) continue;
      for (let x = 0; x < n; x++) { const sx = x - dx; if (sx < 0 || sx >= n) continue; out[y * n + x] = a[sy * n + sx]; }
    }
    return out;
  }

  class Twin {
    constructor(process, n = 80) {
      this.p = Object.assign({}, process);
      this.n = n;
      this.core = gaussian(this.p.core / this.p.pitch);
      this.halo = gaussian(this.p.halo / this.p.pitch);
      this.t1 = new Float64Array(n * n); this.t2 = new Float64Array(n * n);
      this.haloL = lowRank(this.halo, n);
      if (this.haloL) { const r = this.haloL.r; this.u1 = new Float64Array(n * r); this.u2 = new Float64Array(r * r); this.u3 = new Float64Array(r * r); }
    }
    blur(a) {
      const n = this.n, f = this.p.fraction, out = new Float64Array(n * n);
      conv1d(a, this.t1, n, this.core, 0); conv1d(this.t1, this.t2, n, this.core, 1);
      for (let i = 0; i < out.length; i++) out[i] = (1 - f) * this.t2[i];
      if (this.haloL) this.haloBlurLowRank(a, this.t2);
      else { conv1d(a, this.t1, n, this.halo, 0); conv1d(this.t1, this.t2, n, this.halo, 1); }
      for (let i = 0; i < out.length; i++) out[i] += f * this.t2[i];
      return out;
    }
    // Halo blur as K a K with K = L L^T (K is the n x n matrix of the 1-D halo
    // convolution): out = L (L^T a L) L^T. Same result as the two direct passes
    // to about 1e-15, in a fifth of the work, because the wide halo is smooth.
    haloBlurLowRank(a, out) {
      const n = this.n, { L, r } = this.haloL, A = this.u1, B = this.u2, Cm = this.u3;
      // A = a L   (n x r)
      for (let y = 0; y < n; y++) for (let q = 0; q < r; q++) { let s = 0; for (let x = 0; x < n; x++) s += a[y * n + x] * L[x * r + q]; A[y * r + q] = s; }
      // B = L^T A (r x r)
      for (let p = 0; p < r; p++) for (let q = 0; q < r; q++) { let s = 0; for (let y = 0; y < n; y++) s += L[y * r + p] * A[y * r + q]; B[p * r + q] = s; }
      // Cm = B L^T, stored as r x n in A
      for (let p = 0; p < r; p++) for (let x = 0; x < n; x++) { let s = 0; for (let q = 0; q < r; q++) s += B[p * r + q] * L[x * r + q]; A[p * n + x] = s; }
      // out = L Cm (n x n)
      for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { let s = 0; for (let p = 0; p < r; p++) s += L[y * r + p] * A[p * n + x]; out[y * n + x] = s; }
    }
    forward(dose) {
      const e = shift(this.blur(dose), this.n, this.p.dx, this.p.dy), g = this.p.gain;
      for (let i = 0; i < e.length; i++) e[i] *= g;
      return e;
    }
    adjoint(signal) {
      const e = this.blur(shift(signal, this.n, -this.p.dx, -this.p.dy)), g = this.p.gain;
      for (let i = 0; i < e.length; i++) e[i] *= g;
      return e;
    }
    // Hard development: the soft response expit(c (E - 1)) is above 0.5 exactly when E > 1.
    develop(exposure) {
      const m = new Uint8Array(exposure.length);
      for (let i = 0; i < m.length; i++) m[i] = exposure[i] > 1 ? 1 : 0;
      return m;
    }
  }

  // ---- Host baseline: projected gradient on 0.5 (E - 1.4 t)^2 + penalty * dose, 35 steps.
  function hostPhysics(sim, target, steps = 35, penalty = 0.008) {
    const N = target.length, cap = sim.p.cap, rate = 0.95 / sim.p.gain ** 2;
    let dose = new Float64Array(N);
    for (let i = 0; i < N; i++) dose[i] = Math.min(cap, Math.max(0, 1.6 * target[i]));
    for (let s = 0; s < steps; s++) {
      const e = sim.forward(dose);
      for (let i = 0; i < N; i++) e[i] -= 1.4 * target[i];
      const g = sim.adjoint(e);
      for (let i = 0; i < N; i++) dose[i] = Math.min(cap, Math.max(0, dose[i] - rate * (g[i] + penalty)));
    }
    return dose;
  }

  // ---- Our margin loss (tli/solver.py).
  function softplus(z) { return z > 30 ? z : Math.log1p(Math.exp(z)); }
  function sigmoid(z) { return z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)); }

  function marginLoss(sim, target, dose, k, margin, lam) {
    const N = target.length, e = sim.forward(dose), w = new Float64Array(N);
    let v = 0, dsum = 0;
    for (let i = 0; i < N; i++) {
      const inside = target[i] > 0.5, sign = inside ? -1 : 1, off = inside ? 1 + margin : -(1 - margin);
      const z = sign * e[i] + off;
      v += softplus(k * z);
      w[i] = sigmoid(k * z) * sign;
      dsum += dose[i];
    }
    const g = sim.adjoint(w);
    for (let i = 0; i < N; i++) g[i] = g[i] / N + lam / N;
    return [v / (k * N) + lam * dsum / N, g];
  }

  // Projected L-BFGS with an active set, standing in for SciPy's L-BFGS-B.
  function marginSolve(sim, target, opts = {}) {
    const k = opts.k ?? 24, margin = opts.margin ?? 0.10, lam = opts.lam ?? 1e-3;
    const maxiter = opts.maxiter ?? 200, m = opts.memory ?? 20, cap = sim.p.cap, N = target.length;
    const onIter = opts.onIter;
    let x = new Float64Array(N);
    const init = opts.initial;
    for (let i = 0; i < N; i++) x[i] = Math.min(cap, Math.max(0, init ? init[i] : 1.6 * target[i]));
    let [f, g] = marginLoss(sim, target, x, k, margin, lam);
    const S = [], Y = [], R = [];
    let it = 0;
    for (; it < maxiter; it++) {
      // free variables: not pinned at a bound by the gradient
      const free = new Uint8Array(N);
      let pg = 0;
      for (let i = 0; i < N; i++) {
        const pinned = (x[i] <= 0 && g[i] > 0) || (x[i] >= cap && g[i] < 0);
        free[i] = pinned ? 0 : 1;
        if (!pinned) pg = Math.max(pg, Math.abs(g[i]));
      }
      if (pg < 1e-9) break;
      // two-loop recursion on the free subspace
      const q = new Float64Array(N);
      for (let i = 0; i < N; i++) q[i] = free[i] ? g[i] : 0;
      const alpha = new Float64Array(S.length);
      for (let j = S.length - 1; j >= 0; j--) {
        let a = 0; for (let i = 0; i < N; i++) if (free[i]) a += S[j][i] * q[i];
        a *= R[j]; alpha[j] = a;
        for (let i = 0; i < N; i++) if (free[i]) q[i] -= a * Y[j][i];
      }
      let gamma = 1;
      if (S.length) { const j = S.length - 1; let sy = 0, yy = 0; for (let i = 0; i < N; i++) { sy += S[j][i] * Y[j][i]; yy += Y[j][i] * Y[j][i]; } gamma = sy / yy; }
      else { gamma = 1 / Math.max(pg, 1e-12) * 0.1; }
      for (let i = 0; i < N; i++) q[i] *= gamma;
      for (let j = 0; j < S.length; j++) {
        let b = 0; for (let i = 0; i < N; i++) if (free[i]) b += Y[j][i] * q[i];
        b *= R[j];
        for (let i = 0; i < N; i++) if (free[i]) q[i] += S[j][i] * (alpha[j] - b);
      }
      const d = new Float64Array(N);
      let dg = 0;
      for (let i = 0; i < N; i++) { d[i] = free[i] ? -q[i] : 0; dg += d[i] * g[i]; }
      if (!(dg < 0)) { // fall back to steepest descent
        S.length = 0; Y.length = 0; R.length = 0;
        for (let i = 0; i < N; i++) d[i] = free[i] ? -g[i] * 0.1 / pg : 0;
      }
      // backtracking line search on the projected path
      let t = 1, xn, fn, gn, ok = false;
      for (let ls = 0; ls < 25; ls++) {
        xn = new Float64Array(N);
        let dec = 0;
        for (let i = 0; i < N; i++) { xn[i] = Math.min(cap, Math.max(0, x[i] + t * d[i])); dec += g[i] * (xn[i] - x[i]); }
        [fn, gn] = marginLoss(sim, target, xn, k, margin, lam);
        if (fn <= f + 1e-4 * dec) { ok = true; break; }
        t *= 0.5;
      }
      if (!ok) break;
      const s = new Float64Array(N), y = new Float64Array(N);
      let sy = 0;
      for (let i = 0; i < N; i++) { s[i] = xn[i] - x[i]; y[i] = gn[i] - g[i]; sy += s[i] * y[i]; }
      if (sy > 1e-12) { S.push(s); Y.push(y); R.push(1 / sy); if (S.length > m) { S.shift(); Y.shift(); R.shift(); } }
      const rel = (f - fn) / Math.max(Math.abs(f), Math.abs(fn), 1);
      x = xn; f = fn; g = gn;
      if (onIter && it % 10 === 0) onIter(it, f, x);
      if (rel < 2.2e-9) { it++; break; } // SciPy's default ftol
    }
    return { dose: x, loss: f, iterations: it };
  }

  function iou(a, b) {
    let u = 0, o = 0;
    for (let i = 0; i < a.length; i++) { const p = a[i] > 0.5, q = b[i] > 0.5; if (p || q) u++; if (p && q) o++; }
    return u ? o / u : 1;
  }

  // ---- Shape generators (same formulas as the host's geometry(), with a small seeded RNG).
  function rng(seed) { let s = (seed >>> 0) || 1; return () => { s ^= s << 13; s >>>= 0; s ^= s >> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; }; }
  function geometry(family, seed, n = 80, pitch = 0.5) {
    const R = rng(seed * 7919 + 17), U = (a, b) => a + (b - a) * R();
    const ox = U(-2, 2), oy = U(-2, 2), width = U(1.3, 4.2), period = U(6, 10);
    const edge = n * pitch * 0.39, m = new Float64Array(n * n);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const y = (j - (n - 1) / 2) * pitch - oy, x = (i - (n - 1) / 2) * pitch - ox;
      const gx = Math.abs(x - period * Math.round(x / period)), gy = Math.abs(y - period * Math.round(y / period));
      let on;
      if (family === 'lines') on = gx < width / 2;
      else if (family === 'dots') on = Math.hypot(gx, gy) < width / 2;
      else if (family === 'rings') on = Math.abs(Math.hypot(gx, gy) - period * 0.28) < width / 3;
      else if (family === 'bowtie') { const u = Math.abs(x) - width / 2; on = u > 0 && u < 13 && Math.abs(y) < 0.65 * u; }
      m[j * n + i] = on && Math.abs(x) < edge && Math.abs(y) < edge ? 1 : 0;
    }
    return m;
  }

  const TL = { PRESETS, Twin, hostPhysics, marginSolve, marginLoss, iou, geometry, gaussian };
  if (typeof module !== 'undefined' && module.exports) module.exports = TL;
  root.TL = TL;
})(typeof self !== 'undefined' ? self : this);
