// DriftTwin engine: virtual AFM + identified twin (Kalman filter) + baselines, ported from the Python
// package (drifttwin/instrument.py, observe.py, correct.py, scan.py). Checked against Python by
// tests/test_web_engine.py (golden values, noiseless run).
const DT = (() => {
  // ---------- random numbers (mulberry32 + Box-Muller); zero noise when noiseless ----------
  function rng(seed, off) {
    if (off) return { n: () => 0, u: (a) => a };
    let a = (seed * 2654435761) >>> 0 || 1;
    const r = () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    return { n: () => Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r()), u: (lo, hi) => lo + (hi - lo) * r() };
  }

  // ---------- programme ----------
  function knots(p) {
    const t = [0], T = [p.T_start_C], lab = [];
    if (p.pre_hold_min > 0) { t.push(p.pre_hold_min * 60); T.push(p.T_start_C); lab.push("pre"); }
    for (const s of p.steps) {
      const last = T[T.length - 1];
      if (s.ramp_to_C !== undefined) {
        const dT = s.ramp_to_C - last; const dur = dT ? Math.abs(dT) / s.rate_C_per_min * 60 : 0;
        t.push(t[t.length - 1] + dur); T.push(s.ramp_to_C); lab.push(dT > 0 ? "heat" : "cool");
      } else { t.push(t[t.length - 1] + s.hold_min * 60); T.push(last); lab.push(last > p.T_start_C + 0.5 ? "hold" : "rest"); }
    }
    return { t, T, lab };
  }
  function interp(x, xs, ys) {
    if (x <= xs[0]) return ys[0];
    for (let i = 1; i < xs.length; i++) if (x <= xs[i]) {
      const w = xs[i] - xs[i - 1]; return w ? ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / w : ys[i];
    }
    return ys[ys.length - 1];
  }
  function phaseAt(K, x) { let i = 0; while (i + 1 < K.t.length && K.t[i + 1] <= x) i++; return K.lab[Math.min(i, K.lab.length - 1)]; }

  // ---------- virtual instrument ----------
  function network(cfg) {
    const names = Object.keys(cfg.nodes).filter(k => !k.startsWith("_"));
    const ix = {}; names.forEach((k, i) => ix[k] = i);
    const n = names.length, C = names.map(k => cfg.nodes[k].C), conv = names.map(k => cfg.nodes[k].conv);
    const L = Array.from({ length: n }, () => new Float64Array(n));
    for (const [a, b, g] of cfg.links) { const i = ix[a], j = ix[b]; L[i][j] += g; L[j][i] += g; L[i][i] -= g; L[j][j] -= g; }
    return { names, ix, n, C, conv, L };
  }
  function solve(A, b) { // Gaussian elimination with partial pivoting
    const n = b.length, M = A.map((r, i) => [...r, b[i]]);
    for (let c = 0; c < n; c++) {
      let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]];
      for (let r = c + 1; r < n; r++) { const f = M[r][c] / M[c][c]; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
    }
    const x = new Array(n).fill(0);
    for (let r = n - 1; r >= 0; r--) { let s = M[r][n]; for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k]; x[r] = s / M[r][r]; }
    return x;
  }
  function simulate(cfg, prog, opt = {}) {
    const R = rng(opt.seed || 0, opt.noiseless), net = network(cfg), { names, ix, n, C, conv, L } = net;
    const amb = cfg.ambient, gap = cfg.gap, ex = cfg.convection_exponent, ht = cfg.heater;
    const K = knots(prog), N = Math.ceil(K.t[K.t.length - 1]) + 1;
    const sp = new Float64Array(N), Ta = new Float64Array(N);
    const ph0 = R.u(0, 2 * Math.PI);
    let rw = 0;
    for (let k = 0; k < N; k++) {
      sp[k] = interp(k, K.t, K.T);
      rw += R.n() * amb.rw_K_per_sqrt_s;
      Ta[k] = amb.T_C + amb.sine_amp_K * Math.sin(2 * Math.PI * k / amb.sine_period_s + ph0) + rw;
    }
    const sh = Ta[0] - amb.T_C - amb.sine_amp_K * Math.sin(ph0);
    for (let k = 0; k < N; k++) Ta[k] -= sh;
    const iS = ix.S, iK = ix.K, iH = ix.H;
    const q = new Float64Array(n);
    function deriv(T, Tamb, P, out) {
      for (let i = 0; i < n; i++) {
        let s = 0; const Li = L[i]; for (let j = 0; j < n; j++) s += Li[j] * T[j];
        const d = T[i] - Tamb; const g = conv[i] * (0.6 + 0.4 * Math.pow(Math.abs(d) / 20, ex));
        out[i] = s - g * d;
      }
      const Tm = 0.5 * (T[iS] + T[iK]) + 273.15, gg = gap.G0 + gap.rad_coeff * Math.pow(Tm / 295, 3);
      const qg = gg * (T[iS] - T[iK]); out[iS] -= qg; out[iK] += qg; out[iH] += P;
      for (let i = 0; i < n; i++) out[i] /= C[i];
      return out;
    }
    // steady state with heater clamped at T_start
    let T = new Float64Array(n).fill(Ta[0]); T[iH] = prog.T_start_C;
    const free = names.map((_, i) => i).filter(i => i !== iH);
    for (let rep = 0; rep < 3; rep++) for (let it = 0; it < 60; it++) {
      const f0 = deriv(T, Ta[0], 0, new Float64Array(n)), f = free.map(i => f0[i]);
      if (Math.max(...f.map(Math.abs)) < 1e-12) break;
      const J = free.map(() => new Array(free.length).fill(0));
      free.forEach((j, jj) => { const Tp = Float64Array.from(T); Tp[j] += 1e-4; const fp = deriv(Tp, Ta[0], 0, new Float64Array(n));
        free.forEach((i, ii) => J[ii][jj] = (fp[i] - f0[i]) / 1e-4); });
      const dx = solve(J, f); free.forEach((i, ii) => T[i] -= dx[ii]);
    }
    const Pss = -deriv(T, Ta[0], 0, new Float64Array(n))[iH] * C[iH];
    let I = Pss / ht.Ki_W_per_Ks, hs = T[iH];
    const a_s = 1 / (ht.sensor_tau_s + 1);
    const Tout = names.map(() => new Float64Array(N)), power = new Float64Array(N);
    const k1 = new Float64Array(n), k2 = new Float64Array(n), k3 = new Float64Array(n), k4 = new Float64Array(n), tmp = new Float64Array(n);
    for (let k = 0; k < N; k++) {
      hs += a_s * (T[iH] - hs);
      const e = sp[k] - hs; let P = ht.Kp_W_per_K * e + ht.Ki_W_per_Ks * I;
      if ((P > 0 && P < ht.P_max_W) || (P <= 0 && e > 0) || (P >= ht.P_max_W && e < 0)) I += e;
      P = Math.min(Math.max(P, 0), ht.P_max_W); power[k] = P;
      for (let i = 0; i < n; i++) Tout[i][k] = T[i];
      deriv(T, Ta[k], P, k1);
      for (let i = 0; i < n; i++) tmp[i] = T[i] + 0.5 * k1[i]; deriv(tmp, Ta[k], P, k2);
      for (let i = 0; i < n; i++) tmp[i] = T[i] + 0.5 * k2[i]; deriv(tmp, Ta[k], P, k3);
      for (let i = 0; i < n; i++) tmp[i] = T[i] + k3[i]; deriv(tmp, Ta[k], P, k4);
      const Tn = new Float64Array(n); for (let i = 0; i < n; i++) Tn[i] = T[i] + (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6; T = Tn;
    }
    const mech = mechanics(Tout, ix, cfg, R, N);
    const sensors = sensorReadings(Tout, ix, cfg, R, N);
    const s = cfg.sensors, every = s.f0_period_s, f0_t = [], f0 = [];
    for (let k = 0; k < N; k += every) { f0_t.push(k); f0.push(s.f0_Hz_per_K * (Tout[iK][k] - Tout[iK][0]) + R.n() * s.f0_noise_Hz); }
    return { N, sp, T: Tout, names, ix, Ta, power, d: mech.d, gain: mech.gain, sensors, f0_t, f0, K };
  }
  function mechanics(T, ix, cfg, R, N) {
    const m = cfg.mechanics, mat = cfg.materials, nm = 1e9;
    const g = (k) => { const a = T[ix[k]], o = new Float64Array(N); for (let i = 0; i < N; i++) o[i] = a[i] - a[0]; return o; };
    const S = g("S"), H = g("H"), B1 = g("B1"), B2 = g("B2"), B3 = g("B3"), G1 = g("G1"), G2 = g("G2"),
      FN1 = g("FN1"), FN2 = g("FN2"), FN3 = g("FN3"), FF1 = g("FF1"), FF2 = g("FF2"), FF3 = g("FF3"), P = g("P"), Kc = g("K");
    const bend = mat.alpha_al * m.frame_L ** 2 / (2 * m.frame_w) * nm, th = m.bend_dir_deg * Math.PI / 180;
    const d = [new Float64Array(N), new Float64Array(N), new Float64Array(N)], gain = new Float64Array(N);
    const sl = m.slip; let s = 0, thr = sl.threshold_nm + sl.threshold_sd_nm * R.n();
    const rB = m.r_B, nB = Math.hypot(rB[0], rB[1]) + 1e-30;
    const rw = [0, 0, 0];
    for (let k = 0; k < N; k++) {
      const TB = (B1[k] + B2[k] + B3[k]) / 3, TG = (G1[k] + G2[k]) / 2, TFN = (FN1[k] + FN2[k] + FN3[k]) / 3, TFF = (FF1[k] + FF2[k] + FF3[k]) / 3;
      const terms = [[m.r_S, mat.alpha_steel, S[k], 1], [m.r_H, mat.alpha_alumina, H[k], 1], [m.r_B, mat.alpha_steel, TB, 1],
        [m.r_G, mat.alpha_al, TG, 1], [m.r_P, mat.alpha_al, P[k], -1], [m.r_K, mat.alpha_si, Kc[k], -1]];
      let x = 0, y = 0;
      for (const [r, a, TT, sg] of terms) { x += sg * r[0] * a * nm * TT; y += sg * r[1] * a * nm * TT; }
      x -= Math.cos(th) * bend * (TFN - TFF); y -= Math.sin(th) * bend * (TFN - TFF);
      const z = S[k] * (mat.alpha_steel * m.h_S_steel + mat.alpha_si * m.h_S_si) * nm + H[k] * mat.alpha_alumina * m.h_H * nm
        + TB * mat.alpha_steel * m.h_B * nm + TG * mat.alpha_al * m.h_G * nm - 0.5 * (TFN + TFF) * mat.alpha_al * m.frame_L * nm
        + P[k] * mat.alpha_al * m.h_P * nm + Kc[k] * m.bimorph_nm_per_K;
      const mis = sl.mismatch_nm_per_K * (S[k] - B1[k]), exc = mis - s;
      if (Math.abs(exc) > thr) { s += sl.release_frac * exc; thr = Math.max(3, sl.threshold_nm + sl.threshold_sd_nm * R.n()); }
      x += rB[0] / nB * s; y += rB[1] / nB * s;
      for (let a = 0; a < 3; a++) rw[a] += R.n() * m.rw_nm_per_sqrt_s;
      d[0][k] = x + rw[0]; d[1][k] = y + rw[1]; d[2][k] = z + rw[2];
      gain[k] = 1 + m.scanner_gain_per_K * P[k];
    }
    for (let a = 0; a < 3; a++) { const d0 = d[a][0]; for (let k = 0; k < N; k++) d[a][k] -= d0; }
    return { d, gain };
  }
  function sensorReadings(T, ix, cfg, R, N) {
    const s = cfg.sensors, out = {};
    for (const name of s.candidates) {
      const tau = name === "H" ? cfg.heater.sensor_tau_s : s.tau_s, res = name === "H" ? s.H_resolution_K : s.resolution_K;
      const x = T[ix[name]], a = 1 / (tau + 1), y = new Float64Array(N); let acc = x[0];
      for (let k = 0; k < N; k++) { acc += a * (x[k] - acc); y[k] = Math.round((acc + R.n() * s.noise_K) / res) * res; }
      out[name] = y;
    }
    return out;
  }

  // ---------- observations ----------
  function observe(run, tw, opt = {}) {
    const R = rng((opt.seed || 0) + 1000, opt.noiseless), N = run.N, every = opt.fix_every_s || 256, zs = opt.zline_sigma || 5;
    const zline = new Float64Array(N); for (let k = 0; k < N; k++) zline[k] = run.d[2][k] + R.n() * zs;
    const fix_idx = [], fix = [[], [], []], fsig = [opt.fix_sigma || 3, opt.fix_sigma || 3, 1];
    for (let t = every; t <= N - 1 + 1e-9; t += every) { fix_idx.push(Math.round(t)); }
    for (const k of fix_idx) for (let a = 0; a < 3; a++) fix[a].push(run.d[a][k] + R.n() * fsig[a]);
    const sensors = {}; for (const s of tw.sensors) if (s !== "H") sensors[s] = run.sensors[s];
    return { N, H: run.sensors.H, sensors, f0_t: run.f0_t, f0: run.f0, zline, zline_sigma: zs, fix_idx, fix, fix_sigma: fsig, sp: run.sp };
  }

  // ---------- corrections ----------
  function lastFix(obs) { const j = new Int32Array(obs.N).fill(-1); let p = -1;
    for (let k = 0; k < obs.N; k++) { while (p + 1 < obs.fix_idx.length && obs.fix_idx[p + 1] <= k) p++; j[k] = p; } return j; }
  function zTrack(obs, c) { const cs = new Float64Array(obs.N + 1); for (let k = 0; k < obs.N; k++) cs[k + 1] = cs[k] + obs.zline[k];
    c[2][0] = 0; for (let k = 1; k < obs.N; k++) { const a = Math.max(0, k - 5); c[2][k] = (cs[k] - cs[a]) / (k - a); } return c; }
  function zeros(N) { return [new Float64Array(N), new Float64Array(N), new Float64Array(N)]; }
  function offset(obs) { const j = lastFix(obs), c = zeros(obs.N);
    for (let k = 0; k < obs.N; k++) if (j[k] >= 0) for (let a = 0; a < 3; a++) c[a][k] = obs.fix[a][j[k]]; return zTrack(obs, c); }
  function linear(obs) { const j = lastFix(obs), c = zeros(obs.N);
    for (let k = 0; k < obs.N; k++) { const b = j[k]; if (b < 0) continue;
      for (let a = 0; a < 3; a++) { c[a][k] = obs.fix[a][b];
        if (b >= 1) { const v = (obs.fix[a][b] - obs.fix[a][b - 1]) / (obs.fix_idx[b] - obs.fix_idx[b - 1]); c[a][k] += v * (k + 0.25 - obs.fix_idx[b]); } } }
    return zTrack(obs, c); }
  function sensreg(obs, W, lags) {
    const N = obs.N, base = [Array.from(obs.H, v => v - obs.H[0])];
    for (const y of Object.values(obs.sensors)) base.push(Array.from(y, v => v - y[0]));
    const feats = [...base];
    for (const tau of lags || []) { const a = 1 / (tau * 60 + 1);
      for (const b of base) { const f = new Float64Array(N); let acc = 0; for (let k = 0; k < N; k++) { acc += a * (b[k] - acc); f[k] = acc; } feats.push(f); } }
    feats.push(new Float64Array(N).fill(1));
    const p = zeros(N);
    for (let a = 0; a < 3; a++) for (let k = 0; k < N; k++) { let s = 0; for (let i = 0; i < feats.length; i++) s += W[a][i] * feats[i][k]; p[a][k] = s; }
    const j = lastFix(obs), c = zeros(N);
    for (let k = 0; k < N; k++) for (let a = 0; a < 3; a++) c[a][k] = j[k] >= 0 ? p[a][k] + obs.fix[a][j[k]] - p[a][obs.fix_idx[j[k]]] : p[a][k];
    return zTrack(obs, c);
  }
  // heater-history regression: heater rise + low-pass copies (taus s), linear map W (3 x n), re-anchored at fixes
  function hhRaw(obs, W, taus) {
    const N = obs.N, nf = taus.length + 2, a = taus.map(t => 1 / (t + 1)), acc = new Array(taus.length).fill(0);
    const p = zeros(N);
    for (let k = 0; k < N; k++) {
      const h = obs.H[k] - obs.H[0], f = [h];
      for (let i = 0; i < taus.length; i++) { acc[i] += a[i] * (h - acc[i]); f.push(acc[i]); }
      f.push(1);
      for (let ax = 0; ax < 3; ax++) { let s = 0; for (let i = 0; i < nf; i++) s += W[ax][i] * f[i]; p[ax][k] = s; }
    }
    return p;
  }
  function heathist(obs, W, taus) {
    const N = obs.N, p = hhRaw(obs, W, taus);
    const j = lastFix(obs), c = zeros(N);
    for (let k = 0; k < N; k++) for (let ax = 0; ax < 3; ax++) c[ax][k] = j[k] >= 0 ? p[ax][k] + obs.fix[ax][j[k]] - p[ax][obs.fix_idx[j[k]]] : p[ax][k];
    return zTrack(obs, c);
  }
  // noise-weighted re-anchoring (scalar random-walk Kalman filter on the residual) + height-residual Z
  function heathistW(obs, W, taus, q) {
    const N = obs.N, p = hhRaw(obs, W, taus), c = zeros(N);
    for (let ax = 0; ax < 2; ax++) {
      let o = 0, P = 0, tl = 0, kp = 0;
      for (let i = 0; i < obs.fix_idx.length; i++) { const k = obs.fix_idx[i];
        for (let m = kp; m < k; m++) c[ax][m] = p[ax][m] + o;
        P += q[ax] * (k - tl); tl = k; const K = P / (P + obs.fix_sigma[ax] ** 2);
        o += K * (obs.fix[ax][i] - p[ax][k] - o); P *= (1 - K); kp = k; }
      for (let m = kp; m < N; m++) c[ax][m] = p[ax][m] + o;
    }
    const r = new Float64Array(N + 1); for (let k = 0; k < N; k++) r[k + 1] = r[k] + obs.zline[k] - p[2][k];
    c[2][0] = p[2][0]; for (let k = 1; k < N; k++) { const a = Math.max(0, k - 5); c[2][k] = p[2][k] + (r[k] - r[a]) / (k - a); }
    return c;
  }
  function kalman(obs, tw) {
    const kf = tw.kf, n = 13, N = obs.N, Ad = tw.Ad, bd = tw.bd, Cd = tw.Cd, hd = tw.hd, qv = kf.q_v;
    const F = Array.from({ length: n }, (_, i) => new Float64Array(n).fill(0).map((_, j) => i === j ? 1 : 0));
    for (let i = 0; i < 7; i++) for (let j = 0; j < 7; j++) F[i][j] = Ad[i][j];
    for (let a = 0; a < 3; a++) F[7 + a][10 + a] = 1;
    const B = new Float64Array(n); for (let i = 0; i < 7; i++) B[i] = bd[i];
    const Q = Array.from({ length: n }, () => new Float64Array(n));
    for (let i = 0; i < 7; i++) Q[i][i] = kf.q_T ** 2;
    for (let a = 0; a < 3; a++) { const q = qv[a] ** 2, p = 7 + a, v = 10 + a; Q[p][p] = q / 3; Q[p][v] = Q[v][p] = q / 2; Q[v][v] = q; }
    const Hd = [0, 1, 2].map(a => { const r = new Float64Array(n); for (let i = 0; i < 7; i++) r[i] = Cd[a][i]; r[7 + a] = 1; return r; });
    let x = new Float64Array(n); let P = Array.from({ length: n }, () => new Float64Array(n));
    for (let a = 0; a < 3; a++) { P[7 + a][7 + a] = 1; P[10 + a][10 + a] = 1e-4; }
    const dH = Array.from(obs.H, v => v - obs.H[0]);
    const nodeIx = {}; tw.nodes.forEach((k, i) => nodeIx[k] = i);
    const sens = Object.entries(obs.sensors).map(([name, y]) => { const r = new Float64Array(n); r[nodeIx[tw.sensor_node[name]]] = tw.sensor_gain[name] ?? 1; return [r, y, y[0]]; });
    const f0m = new Map(); if (kf.use_f0) obs.f0_t.forEach((k, i) => f0m.set(k, obs.f0[i] - obs.f0[0]));
    const f0r = new Float64Array(n); f0r[nodeIx.K] = tw.f0_gain;
    const fixm = new Map(); obs.fix_idx.forEach((k, i) => fixm.set(k, [obs.fix[0][i], obs.fix[1][i], obs.fix[2][i]]));
    const c = zeros(N), Ph = new Float64Array(n), tmp = Array.from({ length: n }, () => new Float64Array(n));
    const dot = (h, v) => { let s = 0; for (let i = 0; i < n; i++) s += h[i] * v[i]; return s; };
    function upd(h, y, r) {
      for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < n; j++) s += P[i][j] * h[j]; Ph[i] = s; }
      const S = dot(h, Ph) + r, inn = y - dot(h, x);
      for (let i = 0; i < n; i++) x[i] += Ph[i] / S * inn;
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) P[i][j] -= Ph[i] * Ph[j] / S;
    }
    for (let k = 0; k < N; k++) {
      if (k > 0) {
        const xn = new Float64Array(n); for (let i = 0; i < n; i++) { let s = B[i] * dH[k - 1]; for (let j = 0; j < n; j++) s += F[i][j] * x[j]; xn[i] = s; } x = xn;
        for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { let s = 0; for (let l = 0; l < n; l++) s += F[i][l] * P[l][j]; tmp[i][j] = s; }
        for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { let s = Q[i][j]; for (let l = 0; l < n; l++) s += tmp[i][l] * F[j][l]; P[i][j] = s; }
      }
      for (const [r, y, y0] of sens) upd(r, y[k] - y0, kf.sensor_sigma ** 2);
      if (f0m.has(k)) upd(f0r, f0m.get(k), 0.25);
      if (k > 0) upd(Hd[2], obs.zline[k - 1] - hd[2] * dH[k - 1], obs.zline_sigma ** 2);
      if (fixm.has(k)) { const f = fixm.get(k); for (let a = 0; a < 3; a++) upd(Hd[a], f[a] - hd[a] * dH[k], obs.fix_sigma[a] ** 2); }
      for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { const m = 0.5 * (P[i][j] + P[j][i]); P[i][j] = P[j][i] = m; }
      const x1 = new Float64Array(n); for (let i = 0; i < n; i++) { let s = B[i] * dH[k]; for (let j = 0; j < n; j++) s += F[i][j] * x[j]; x1[i] = s; }
      for (let a = 0; a < 3; a++) { const o0 = dot(Hd[a], x) + hd[a] * dH[k], o1 = dot(Hd[a], x1) + hd[a] * dH[k]; c[a][k] = o0 + 0.25 * (o1 - o0); }
    }
    return c;
  }

  // ---------- sample and images ----------
  function heightAt(s, x, y) {
    const p = s.pitch, u = ((x + 0.25 * p) % p + p) % p - 0.5 * p, v = ((y + 0.25 * p) % p + p) % p - 0.5 * p;
    const sx = 0.5 * (1 - Math.tanh((Math.abs(u) - s.side / 2) / s.edge)), sy = 0.5 * (1 - Math.tanh((Math.abs(v) - s.side / 2) / s.edge));
    let h = s.height * sx * sy + 1.5 * 0.5 * (1 + Math.tanh((0.35 * x - y + 900) / 20));
    for (let i = 0; i < s.px.length; i++) { const d2 = (x - s.px[i]) ** 2 + (y - s.py[i]) ** 2; if (d2 < 40000) h += s.ph[i] * Math.exp(-d2 / (2 * s.pr[i] ** 2)); }
    return h;
  }
  // frame of `px` pixels starting at second t0; e = residual (3 arrays), lines last `scale` seconds each
  function frame(s, t0, e, gain, px, size = 5000, lines = 256, absolute = false) {
    const img = new Float64Array(px * px), step = lines / px;
    for (let i = 0; i < px; i++) {
      const t = Math.min(Math.round(t0 + i * step), e[0].length - 1);
      const ex = e[0][t] - (absolute ? 0 : e[0][t0]), ey = e[1][t] - (absolute ? 0 : e[1][t0]), g = gain ? gain[t] : 1;
      const yn = ((i + 0.5) / px - 0.5) * size;
      for (let j = 0; j < px; j++) { const xn = ((j + 0.5) / px - 0.5) * size; img[i * px + j] = heightAt(s, g * xn - ex, g * yn - ey); }
    }
    return img;
  }
  function warp(e, t0, L = 256) {
    let mx = 0, my = 0; const n = Math.min(L, e[0].length - t0);
    for (let k = t0; k < t0 + n; k++) { mx += e[0][k]; my += e[1][k]; } mx /= n; my /= n;
    let w = 0; for (let k = t0; k < t0 + n; k++) w = Math.max(w, Math.hypot(e[0][k] - mx, e[1][k] - my)); return w;
  }
  // frame metrics (same definitions as drifttwin.evaluate.frame_metrics): shape, mean offset, on-target
  function metrics(e, t0, L = 256) {
    const n = Math.min(L, e[0].length - t0); let mx = 0, my = 0;
    for (let k = t0; k < t0 + n; k++) { mx += e[0][k]; my += e[1][k]; } mx /= n; my /= n;
    let sh = 0, on = 0;
    for (let k = t0; k < t0 + n; k++) { sh = Math.max(sh, Math.hypot(e[0][k] - mx, e[1][k] - my)); on = Math.max(on, Math.hypot(e[0][k], e[1][k])); }
    return { shape: sh, offset: Math.hypot(mx, my), onTarget: on };
  }
  function rms(e, mask) { let s = 0, n = 0; for (let k = 0; k < e[0].length; k++) if (!mask || mask[k]) { s += e[0][k] ** 2 + e[1][k] ** 2; n++; } return Math.sqrt(s / Math.max(n, 1)); }

  return { knots, interp, phaseAt, simulate, observe, offset, linear, sensreg, heathist, heathistW, kalman, frame, warp, metrics, rms, heightAt };
})();
if (typeof module !== "undefined") module.exports = DT;
