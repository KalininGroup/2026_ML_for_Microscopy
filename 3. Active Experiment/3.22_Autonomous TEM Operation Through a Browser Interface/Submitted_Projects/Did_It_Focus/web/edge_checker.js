/* Image-only focus checker for the UCF browser TEM (gold particle, lab 03). JavaScript twin of edge_checker.py.
   Idea: the gold particle has straight edges facing three directions. A fringe runs along each edge and its width depends
   on the focus in that direction. With perfect optics all directions agree; with astigmatism they do not.
   Input: grey pictures only. It never sees a knob, a display value or the simulator's internals. */
const EdgeChecker = (() => {
  const A0 = 35.26, EDGES = [[A0, 'slant'], [-A0, 'slant'], [180 - A0, 'slant'], [180 + A0, 'slant'], [90, 'flat'], [-90, 'flat']];
  const HALF = { slant: 2.2, flat: 1.3 }, NU = 105, M = 65, RAD = Math.PI / 180;

  function percentile(sorted, p) { const i = (sorted.length - 1) * p / 100, a = Math.floor(i), b = Math.min(a + 1, sorted.length - 1); return sorted[a] + (sorted[b] - sorted[a]) * (i - a); }
  function gaussian(im, W, H, sigma) {
    const r = Math.floor(4 * sigma + .5), k = []; let s = 0; for (let i = -r; i <= r; i++) { const v = Math.exp(-.5 * i * i / sigma / sigma); k.push(v); s += v; }
    const refl = (i, n) => { while (i < 0 || i >= n) i = i < 0 ? -i - 1 : 2 * n - 1 - i; return i; }, t = new Float64Array(W * H), o = new Float64Array(W * H);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { let v = 0; for (let j = -r; j <= r; j++) v += k[j + r] * im[refl(y + j, H) * W + x]; t[y * W + x] = v / s; }
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { let v = 0; for (let j = -r; j <= r; j++) v += k[j + r] * t[y * W + refl(x + j, W)]; o[y * W + x] = v / s; }
    return o;
  }
  function locate(im, N, dx) {                               // the biggest dark object in the picture
    const s = gaussian(im, N, N, .35 / dx), q = Float64Array.from(s).sort(), cut = (percentile(q, 10) + percentile(q, 90)) / 2, seen = new Uint8Array(N * N); let best = [];
    for (let i = 0; i < N * N; i++) {
      if (seen[i] || s[i] >= cut) continue; const c = [i]; seen[i] = 1;
      for (let h = 0; h < c.length; h++) { const p = c[h], x = p % N; for (const j of [x ? p - 1 : -1, x < N - 1 ? p + 1 : -1, p - N, p + N]) if (j >= 0 && j < N * N && !seen[j] && s[j] < cut) { seen[j] = 1; c.push(j); } }
      if (c.length > best.length) best = c;
    }
    return best;
  }
  function profiles(im, N, dx) {                             // mean brightness across each edge that lies inside the picture
    const px = locate(im, N, dx), out = []; if (!px.length) return out;
    EDGES.forEach(([a, kind], id) => {
      const t = a * RAD, nx = Math.cos(t), ny = -Math.sin(t), d = Float64Array.from(px, p => (p % N) * nx + Math.floor(p / N) * ny), e = percentile(Float64Array.from(d).sort(), 99.5), near = [];
      px.forEach((p, i) => { if (d[i] > e - .5 / dx) near.push(-(p % N) * ny + Math.floor(p / N) * nx); });
      const c = percentile(Float64Array.from(near).sort(), 50), nv = Math.ceil(2 * HALF[kind] / .06 - 1e-9), p = new Float64Array(NU); let ok = true;
      for (let i = 0; i < NU; i++) {
        let sum = 0, n = 0; const u = (-2.6 + .05 * i) / dx + e;
        for (let j = 0; j < nv; j++) {
          const v = (-HALF[kind] + .06 * j) / dx + c, X = u * nx - v * ny, Y = u * ny + v * nx;
          if (!(X > 2 && X < N - 3 && Y > 2 && Y < N - 3) || (Y > .84 * N && X < .32 * N)) continue;      // outside, or on the scale bar
          const x0 = Math.floor(X), y0 = Math.floor(Y), fx = X - x0, fy = Y - y0, k = y0 * N + x0;
          sum += (im[k] * (1 - fx) + im[k + 1] * fx) * (1 - fy) + (im[k + N] * (1 - fx) + im[k + N + 1] * fx) * fy; n++;
        }
        if (n / nv < .5) { ok = false; break; } p[i] = sum / n;
      }
      if (ok) out.push({ id, angle: a, kind, p });
    });
    return out;
  }
  function residuals(p, R) {                                 // misfit to the reference edge at every reference focus
    const best = new Float64Array(R.length).fill(Infinity);
    for (let s = 0; s <= NU - M; s++) {
      let m = 0; for (let i = 0; i < M; i++) m += p[s + i]; m /= M; let sw = 0; for (let i = 0; i < M; i++) sw += (p[s + i] - m) ** 2; if (sw <= 0) continue; sw = Math.sqrt(sw);
      R.forEach((r, f) => { let c = 0; for (let i = 0; i < M; i++) c += r[i] * (p[s + i] - m); c = Math.min(1, Math.max(0, c / sw)); best[f] = Math.min(best[f], 1 - c * c); });
    }
    return best;
  }
  /* shots: [{im, N, dx, nudge}]  nudge = the focus change the agent itself made since its first look, in nm */
  function measure(shots, lib, aMax = 130, cLo = -170, cHi = 60) {
    const F0 = lib.F[0], dF = lib.F[1] - F0, nF = lib.F.length, T = [];
    for (const s of shots) for (const e of profiles(s.im, s.N, s.dx)) { const th = -2 * e.angle * RAD; T.push({ c: Math.cos(th), s: Math.sin(th), dir: ((Math.round(-2 * e.angle) % 360) + 360) % 360, n: s.nudge, r: residuals(e.p, lib[e.kind]) }); }
    if (T.length < 3 || new Set(T.map(t => t.dir)).size < 3) return null;
    const cost = (c, x, y) => { let v = 0; for (const t of T) { const g = (c + t.n + x * t.c + y * t.s - F0) / dF; if (g < 0 || g > nF - 1) v += 1; else { const i = Math.min(nF - 2, Math.floor(g)); v += t.r[i] + (t.r[i + 1] - t.r[i]) * (g - i); } } return v / T.length; };
    let b = [9, 0, 0, 0]; const tryAt = (c, x, y) => { if (Math.hypot(x, y) > aMax) return; const v = cost(c, x, y); if (v < b[0] - 1e-12) b = [v, c, x, y]; };
    for (let c = cLo; c <= cHi; c += 5) for (let x = -aMax; x <= aMax; x += 10) for (let y = -aMax; y <= aMax; y += 10) tryAt(c, x, y);
    for (const st of [2.5, 1]) { const [, c, x, y] = b; b = [9, c, x, y]; for (let i = -4; i <= 4; i++) for (let j = -5; j <= 5; j++) for (let k = -5; k <= 5; k++) tryAt(c + st * i, x + st * j, y + st * k); }
    return { defocus: b[1], a1x: b[2], a1y: b[3], astig: Math.hypot(b[2], b[3]), misfit: b[0], edges: T.length };
  }
  function verdict(m, target = -60, tol = 20, astigMax = 20) {
    if (!m || m.misfit > .3) return 'cannot tell';           // too few edges, or nothing like a gold edge
    return Math.abs(m.defocus - target) <= tol && m.astig <= astigMax ? 'in focus' : 'not in focus';
  }
  return { measure, verdict, profiles };
})();
if (typeof module !== 'undefined') module.exports = EdgeChecker;
