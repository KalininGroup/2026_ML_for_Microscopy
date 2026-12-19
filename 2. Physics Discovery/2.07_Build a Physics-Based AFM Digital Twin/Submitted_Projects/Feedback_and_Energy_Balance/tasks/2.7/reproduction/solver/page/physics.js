// Contact-mode AFM twin physics in JavaScript: a line-by-line port of round-1 afm27.c / afm.py (SIMULATED). Units nm, s, nN (k in nN/nm), E in GPa (nN/nm^2).
const KP_RATIO = 30e-6;
function hertzTable(k, E, R, Fad) {
  const A = 4 / 3 * E * Math.sqrt(R), cOff = -Fad / k, dc = 0.01, dmax = 60 / k;
  const dl = [0]; const g0 = Math.log(1e-4), g1 = Math.log(400.0);
  for (let i = 0; i < 6000; i++) dl.push(Math.exp(g0 + (g1 - g0) * i / 5999));
  const c = [], d = [];
  for (let i = 0; i < dl.length; i++) { const dd = (A * Math.pow(dl[i], 1.5) - Fad) / k; if (dd <= dmax + 5) { d.push(dd); c.push(dd + dl[i]); } }
  const cEnd = c[c.length - 1], n = Math.ceil((cEnd - cOff) / dc), dg = new Float64Array(n); let j = 0;
  for (let i = 0; i < n; i++) { const x = cOff + i * dc; while (j < c.length - 2 && c[j + 1] < x) j++; const t = (x - c[j]) / (c[j + 1] - c[j]); dg[i] = d[j] + Math.min(Math.max(t, 0), 1) * (d[j + 1] - d[j]); }
  return { cOff, dc, dg };
}
function setpointInfo(k, E, R, F0, Fad) {
  const A = 4 / 3 * E * Math.sqrt(R), dl = Math.pow((F0 + Fad) / A, 2 / 3), kc = 1.5 * A * Math.sqrt(dl);
  return { delta: dl, kc: kc, g: kc / (k + kc), dsp: F0 / k };
}
function loopL(w, Ki, Kp, g, wz, zeta, taud, tauc) {   // returns [re, im]
  // (Ki/s + Kp) g e^{-s taud} wz^2/(s^2+2 zeta wz s + wz^2) /(1+s tauc), s = jw
  const cm = (a, b) => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]], cd = (a, b) => { const den = b[0] * b[0] + b[1] * b[1]; return [(a[0] * b[0] + a[1] * b[1]) / den, (a[1] * b[0] - a[0] * b[1]) / den]; };
  const s = [0, w]; let r = cd([Ki, 0], s); r = [r[0] + Kp, r[1]]; r = [r[0] * g, r[1] * g];
  r = cm(r, [Math.cos(-w * taud), Math.sin(-w * taud)]);
  const den = [wz * wz - w * w, 2 * zeta * wz * w]; r = cm(r, cd([wz * wz, 0], den)); r = cd(r, [1, w * tauc]); return r;
}
function kiCrit(g, kpRatio, wz, zeta, taud, tauc) {
  const N = 60000, lo = Math.log(10), hi = Math.log(2e6); let prev = null, unwrapped = 0, prevAng = null;
  for (let i = 0; i < N; i++) {
    const w = Math.exp(lo + (hi - lo) * i / (N - 1)); const L = loopL(w, 1.0, kpRatio, g, wz, zeta, taud, tauc); let ang = Math.atan2(L[1], L[0]);
    if (prevAng !== null) { let d = ang - prevAng; while (d > Math.PI) d -= 2 * Math.PI; while (d < -Math.PI) d += 2 * Math.PI; unwrapped += d; } else unwrapped = ang;
    prevAng = ang;
    if (unwrapped < -Math.PI) {   // crossing between w_prev and w
      const wp = prev.w, up = prev.u; const wc = wp + (w - wp) * (-Math.PI - up) / (unwrapped - up); const Lc = loopL(wc, 1.0, kpRatio, g, wz, zeta, taud, tauc);
      return { Ki: 1 / Math.hypot(Lc[0], Lc[1]), f180: wc / 2 / Math.PI };
    }
    prev = { w: w, u: unwrapped };
  }
  return { Ki: Infinity, f180: NaN };
}
function dilate(h, nx, ny, ds, R) {
  let hmin = 1e300, hmax = -1e300; for (let i = 0; i < h.length; i++) { if (h[i] < hmin) hmin = h[i]; if (h[i] > hmax) hmax = h[i]; }
  const H = hmax - hmin, ucut = 0.94 * R, dcut = R * (1 - Math.cos(1.2217304763960306)), sl = Math.tan(1.2217304763960306);
  let rmax; { const dd = Math.min(H, dcut); rmax = Math.sqrt(R * R - (R - dd) * (R - dd)); if (H > dcut) rmax = ucut + (H - dcut) / sl; }
  const w = Math.ceil(rmax / ds) + 1, nk = 2 * w + 1, kd = new Float64Array(nk * nk);
  for (let a = -w; a <= w; a++) for (let b = -w; b <= w; b++) { const u = Math.sqrt(a * a + b * b) * ds; kd[(a + w) * nk + (b + w)] = (u <= ucut) ? R - Math.sqrt(R * R - u * u) : dcut + (u - ucut) * sl; }
  const out = new Float64Array(nx * ny);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    let best = -1e300;
    for (let a = -w; a <= w; a++) { let jj = j + a; if (jj < 0) jj = 0; if (jj >= ny) jj = ny - 1;
      for (let b = -w; b <= w; b++) { let ii = i + b; if (ii < 0) ii = 0; if (ii >= nx) ii = nx - 1; const v = h[jj * nx + ii] - kd[(a + w) * nk + (b + w)]; if (v > best) best = v; } }
    out[j * nx + i] = best;
  }
  return out;
}
function interp2(h, nx, ny, ds, pad, x, y) {
  let gx = (x + pad) / ds, gy = (y + pad) / ds;
  if (gx < 0) gx = 0; if (gy < 0) gy = 0; if (gx > nx - 1.001) gx = nx - 1.001; if (gy > ny - 1.001) gy = ny - 1.001;
  const i = Math.floor(gx), j = Math.floor(gy), fx = gx - i, fy = gy - j, p = j * nx + i;
  return (1 - fy) * ((1 - fx) * h[p] + fx * h[p + 1]) + fy * ((1 - fx) * h[p + nx] + fx * h[p + nx + 1]);
}
function makeRng(seed) { let a = seed >>> 0 || 1; const u = () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  let has = false, save = 0; return () => { if (has) { has = false; return save; } const u1 = u() + 1e-12, u2 = u(), r = Math.sqrt(-2 * Math.log(u1)); save = r * Math.sin(2 * Math.PI * u2); has = true; return r * Math.cos(2 * Math.PI * u2); }; }
function chooseDt(Tpix) { return Math.max(2e-6, Tpix / 300); }
// p: {L,nx,ny,v,k,E,R,F0,Fad,Ki,kpRatio,fz,zeta,taud,tauc,noiseD,noiseZ,vx,vy,vz,dt,seed}
function runContact(surf, p, env) {
  const nxs = surf.nx, nys = surf.ny, ds = surf.ds, pad = surf.pad;
  if (!env) env = dilate(surf.h, nxs, nys, ds, p.R);
  const tb = hertzTable(p.k, p.E, p.R, p.Fad), dtab = tb.dg, nt = dtab.length, c0 = tb.cOff, dc = tb.dc;
  const tab = (c) => { if (c <= c0) return 0.0; const g = (c - c0) / dc, i = Math.floor(g); if (i >= nt - 1) return dtab[nt - 1] + (dtab[nt - 1] - dtab[nt - 2]) / dc * (c - (c0 + (nt - 1) * dc)); const f = g - i; return dtab[i] * (1 - f) + dtab[i + 1] * f; };
  const L = p.L, nx = p.nx, ny = p.ny, v = p.v, pw = L / nx, Tpix = pw / v; const dtIn = p.dt || chooseDt(Tpix);
  let nsub = Math.ceil(Tpix / dtIn); if (nsub < 2) nsub = 2; const h = Tpix / nsub; const alpha = 1 - Math.exp(-h / p.tauc);
  const tn = 30e-6, an = Math.exp(-h / tn), bn = Math.sqrt(1 - an * an); const rng = (p.noiseD > 0 || p.noiseZ > 0) ? makeRng(p.seed || 1) : null;
  const wz = 2 * Math.PI * p.fz, nd = Math.max(0, Math.round(p.taud / h)), nb = nd + 1, buf = new Float64Array(nb); const Kp = p.Ki * p.kpRatio, dsp = p.F0 / p.k;
  let lo = c0, hi = c0 + (nt - 1) * dc; for (let it = 0; it < 80; it++) { const m = 0.5 * (lo + hi); if (tab(m) < dsp) lo = m; else hi = m; } const csp = 0.5 * (lo + hi);
  const out = { zTr: new Float64Array(nx * ny), zRt: new Float64Array(nx * ny), eTr: new Float64Array(nx * ny), eRt: new Float64Array(nx * ny), fTr: new Float64Array(nx * ny), fRt: new Float64Array(nx * ny), fmax: 0 };
  const lineSkip = (nx / ny) * 2 * L / v; const tauTh = p.tauTh || 0, t0 = p.t0 || 0; const vx = p.vx || 0, vy = p.vy || 0, vz = p.vz || 0;
  let z = 0, zv = 0, integ = 0, d = dsp, nzn = 0, bi = 0, fmax = -1e300, tline0 = 0;
  const drift = (t) => (tauTh > 0) ? tauTh * Math.exp(-t0 / tauTh) * (1 - Math.exp(-t / tauTh)) : t;
  for (let j = 0; j < ny; j++) {
    const y = (j + 0.5) * L / ny;
    { const kd0 = drift(tline0); const sf = interp2(env, nxs, nys, ds, pad, 0.5 * pw + vx * kd0, y + vy * kd0) + vz * kd0; z = sf - csp; zv = 0; integ = z; d = dsp; buf.fill(z); bi = 0; }
    for (let dir = 0; dir < 2; dir++) {
      const tl = tline0 + dir * (L / v);
      for (let ip = 0; ip < nx; ip++) {
        const ix = (dir === 0) ? ip : (nx - 1 - ip), xa = ix * pw, xb = (ix + 1) * pw; let fpk = -1e300, zrec = 0, erec = 0;
        for (let s = 0; s < nsub; s++) {
          const fr = (s + 0.5) / nsub, x = (dir === 0) ? (xa + fr * pw) : (xb - fr * pw), t = tl + (ip + fr) * Tpix, kdec = drift(t);
          const surfH = interp2(env, nxs, nys, ds, pad, x + vx * kdec, y + vy * kdec) + vz * kdec, c = surfH - z, de = tab(c);
          d += (de - d) * alpha;
          let meas = d; if (rng && p.noiseD > 0) { nzn = nzn * an + bn * rng(); meas = d + p.noiseD * nzn; }
          const e = meas - dsp; integ += p.Ki * e * h; const u = Kp * e + integ;
          buf[bi] = u; bi++; if (bi >= nb) bi = 0; const ud = buf[bi];
          if (wz * h > 0.3) { zv = (ud - z) / h; z = ud; } else { const za = wz * wz * (ud - z) - 2 * p.zeta * wz * zv; zv += za * h; z += zv * h; }
          const F = p.k * d; if (F > fpk) fpk = F; if (F > fmax) fmax = F;
          if (s === (nsub >> 1)) { zrec = z; erec = e; }
        }
        const zo = zrec + ((rng && p.noiseZ > 0) ? p.noiseZ * rng() : 0), id = j * nx + ix;
        if (dir === 0) { out.zTr[id] = zo; out.eTr[id] = erec; out.fTr[id] = fpk; } else { out.zRt[id] = zo; out.eRt[id] = erec; out.fRt[id] = fpk; }
      }
    }
    tline0 += lineSkip;
  }
  out.fmax = fmax; out.dsp = dsp; return out;
}
if (typeof module !== "undefined") module.exports = { runContact, kiCrit, setpointInfo, dilate, hertzTable, chooseDt, KP_RATIO };
