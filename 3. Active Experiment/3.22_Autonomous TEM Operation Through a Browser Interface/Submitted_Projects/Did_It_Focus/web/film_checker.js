/* Film checker for one real TEM photograph. JavaScript twin of film_checker.py / focus_checker.py (check_photo).
   Bare carbon film shows rings in its spectrum; astigmatism turns the rings into ellipses or crosses.
   One photograph cannot say whether it is over or under focus, so only the size of the defocus is given.
   Runs as a Web Worker in the page, or under node for testing. */
const FilmChecker = (() => {
  const LAM = 2.5079e-3, NF = 1024, HP = 70, PHOTO_EVIDENCE_MIN = .05, ASTIG_MAX = 20;
  /* ---- Fourier transforms: power of two, and any length (Bluestein) ---- */
  function fft2n(n) {
    const c = new Float64Array(n / 2), s = new Float64Array(n / 2), rev = new Uint32Array(n), b = Math.log2(n);
    for (let i = 0; i < n / 2; i++) { c[i] = Math.cos(2 * Math.PI * i / n); s[i] = -Math.sin(2 * Math.PI * i / n); } for (let i = 0; i < n; i++) { let r = 0; for (let j = 0; j < b; j++) r |= ((i >> j) & 1) << (b - 1 - j); rev[i] = r; }
    return (re, im) => {
      for (let i = 0; i < n; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
      for (let len = 2; len <= n; len <<= 1) { const h = len >> 1, st = n / len; for (let i = 0; i < n; i += len) for (let j = 0, k = 0; j < h; j++, k += st) { const a = i + j, d = a + h, xr = re[d] * c[k] - im[d] * s[k], xi = re[d] * s[k] + im[d] * c[k]; re[d] = re[a] - xr; im[d] = im[a] - xi; re[a] += xr; im[a] += xi; } }
    };
  }
  function fftAny(n) {
    if ((n & (n - 1)) === 0) return fft2n(n);
    let m = 1; while (m < 2 * n) m <<= 1; const F = fft2n(m), wr = new Float64Array(n), wi = new Float64Array(n), br = new Float64Array(m), bi = new Float64Array(m), ar = new Float64Array(m), ai = new Float64Array(m);
    for (let i = 0; i < n; i++) { const t = Math.PI * ((i * i) % (2 * n)) / n; wr[i] = Math.cos(t); wi[i] = -Math.sin(t); br[i] = wr[i]; bi[i] = -wi[i]; if (i) { br[m - i] = br[i]; bi[m - i] = bi[i]; } } F(br, bi);
    return (re, im) => {
      ar.fill(0); ai.fill(0); for (let i = 0; i < n; i++) { ar[i] = re[i] * wr[i] - im[i] * wi[i]; ai[i] = re[i] * wi[i] + im[i] * wr[i]; } F(ar, ai);
      for (let i = 0; i < m; i++) { const r = ar[i] * br[i] - ai[i] * bi[i]; ai[i] = -(ar[i] * bi[i] + ai[i] * br[i]); ar[i] = r; } F(ar, ai);       // inverse, by conjugation
      for (let i = 0; i < n; i++) { const r = ar[i] / m, q = -ai[i] / m; re[i] = r * wr[i] - q * wi[i]; im[i] = r * wi[i] + q * wr[i]; }
    };
  }
  /* power of a real n x n tile at frequencies |k| <= K (output side 2K+1, centre = zero), padded to size pad */
  function power(tile, n, pad, K, F) {
    const S = 2 * K + 1, cr = new Float64Array((K + 1) * pad), ci = new Float64Array((K + 1) * pad), re = new Float64Array(pad), im = new Float64Array(pad);
    for (let y = 0; y < n; y += 2) {                                      // two real rows at a time
      re.fill(0); im.fill(0); for (let x = 0; x < n; x++) { re[x] = tile[y * n + x]; if (y + 1 < n) im[x] = tile[(y + 1) * n + x]; } F(re, im);
      for (let k = 0; k <= K; k++) { const j = (pad - k) % pad; cr[k * pad + y] = (re[k] + re[j]) / 2; ci[k * pad + y] = (im[k] - im[j]) / 2; if (y + 1 < n) { cr[k * pad + y + 1] = (im[k] + im[j]) / 2; ci[k * pad + y + 1] = (re[j] - re[k]) / 2; } }
    }
    const out = new Float64Array(S * S);
    for (let k = 0; k <= K; k++) { const a = cr.subarray(k * pad, k * pad + pad), b = ci.subarray(k * pad, k * pad + pad); F(a, b); for (let l = -K; l <= K; l++) { const j = (l + pad) % pad, v = a[j] * a[j] + b[j] * b[j]; out[(l + K) * S + K + k] = v; out[(K - l) * S + K - k] = v; } }
    return out;
  }
  const hann = n => Float64Array.from({ length: n }, (_, i) => .5 - .5 * Math.cos(2 * Math.PI * i / (n - 1)));
  const median = a => { a = Float64Array.from(a).sort(); const n = a.length; return n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2; };
  function smooth(im, W, H, sig) {
    const r = Math.floor(4 * sig + .5), k = []; let s = 0; for (let i = -r; i <= r; i++) { const v = Math.exp(-.5 * i * i / sig / sig); k.push(v); s += v; }
    const f = (i, n) => { while (i < 0 || i >= n) i = i < 0 ? -i - 1 : 2 * n - 1 - i; return i; }, t = new Float64Array(W * H), o = new Float64Array(W * H);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { let v = 0; for (let j = -r; j <= r; j++) v += k[j + r] * im[f(y + j, H) * W + x]; t[y * W + x] = v / s; }
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { let v = 0; for (let j = -r; j <= r; j++) v += k[j + r] * t[y * W + f(x + j, W)]; o[y * W + x] = v / s; } return o;
  }
  const stats = a => { let m = 0; for (const v of a) m += v; m /= a.length; let s = 0; for (const v of a) s += (v - m) ** 2; return [m, Math.sqrt(s / a.length)]; };
  const rank = v => { const o = v.map((_, i) => i).sort((a, b) => v[a] - v[b] || a - b), r = []; o.forEach((i, k) => r[i] = k / v.length); return r; };

  function looksLikeAPhoto(im, W, H) { const w = Math.ceil(W / 8), h = Math.ceil(H / 8), s = new Float64Array(w * h); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) s[y * w + x] = im[y * 8 * W + x * 8]; const [m, d] = stats(smooth(s, w, h, 4)); return d / m < .35; }
  const tileSize = dx => Math.trunc(Math.min(NF, 12 / dx));
  function tileRows(H, dx) { const M = tileSize(dx), st = Math.max(1, Math.floor(M / 3)), ys = []; for (let y = 0; y < H - M + 1; y += st) ys.push(y); return ys; }
  /* scores the tiles of some rows; im starts at picture row y0, so a helper needs only its own strip */
  function scoreTiles(im, y0, W, H, dx, ys, say) {
    const M = tileSize(dx), st = Math.max(1, Math.floor(M / 3)), F = fftAny(M), h = hann(M), K = Math.min(Math.floor((M - 1) / 2), Math.ceil(6 * M * dx)), S = 2 * K + 1, ring = [], C = [];
    for (let y = -K; y <= K; y++) for (let x = -K; x <= K; x++) { const q = Math.hypot(x, y) / (M * dx); if (q > 1.7 && q < 6) ring.push([(y + K) * S + x + K, Math.floor(q / .25)]); }
    const t = new Float64Array(M * M);
    ys.forEach((y, iy) => {
      const o = y - y0;
      for (let x = 0; x < W - M + 1; x += st) {
        if (y + M > .94 * H && (x < .12 * W || x + M > .86 * W)) continue;
        let mean = 0; for (let j = 0; j < M; j++) for (let i = 0; i < M; i++) mean += im[(o + j) * W + x + i]; mean /= M * M;
        for (let j = 0; j < M; j++) for (let i = 0; i < M; i++) t[j * M + i] = (im[(o + j) * W + x + i] - mean) * h[i] * h[j];
        const w = Math.ceil(M / 4), s = new Float64Array(w * w); for (let j = 0; j < w; j++) for (let i = 0; i < w; i++) s[j * w + i] = im[(o + j * 4) * W + x + i * 4];
        const low = stats(smooth(s, w, w, .35 / dx / 4))[1], P = power(t, M, M, K, F), bins = {}; for (const [k, b] of ring) (bins[b] ||= []).push(P[k]);
        let pk = 0; for (const b in bins) { const md = median(bins[b]); for (const v of bins[b]) pk = Math.max(pk, v / md); } C.push([y, x, mean, low / mean, pk]);
      } say((iy + 1) / ys.length);
    }); return C;
  }
  function bestTiles(C, dx) {                               // bright, even tiles with no crystal spots; skips the caption corners
    const a = rank(C.map(c => -c[2])), b = rank(C.map(c => c[3])), d = rank(C.map(c => c[4])), sc = C.map((_, i) => a[i] + b[i] + 2 * d[i]);
    return { M: tileSize(dx), spots: sc.map((_, i) => i).sort((i, j) => sc[i] - sc[j]).slice(0, 8).map(i => [C[i][0], C[i][1]]) };
  }
  function tilePower(im, W, dx, spots, M) {
    const h = hann(M), F = fft2n(NF), S = 2 * HP + 1, out = new Float64Array(S * S), t = new Float64Array(M * M);
    for (const [y, x] of spots) { let m = 0; for (let j = 0; j < M; j++) for (let i = 0; i < M; i++) m += im[(y + j) * W + x + i]; m /= M * M; for (let j = 0; j < M; j++) for (let i = 0; i < M; i++) t[j * M + i] = (im[(y + j) * W + x + i] - m) / m * h[i] * h[j]; const P = power(t, M, NF, HP, F); for (let i = 0; i < out.length; i++) out[i] += P[i] / spots.length; }
    return { P: out, fr: 1 / (NF * dx) };
  }
  function fitter(P, fr, cs, winNm, stride) {
    const S = 2 * HP + 1, q = [], th = [], y = []; let c = 0;
    for (let j = -HP; j <= 0; j++) for (let i = -HP; i <= HP; i++) { const Q = Math.hypot(i, j) * fr; if (Q > .45 && Q < 3.6 && c++ % stride === 0) { q.push(Q); th.push(Math.atan2(-j, i)); y.push(Math.log(P[(j + HP) * S + i + HP])); } }
    const n = q.length, c2 = Float64Array.from(th, t => Math.cos(2 * t)), s2 = Float64Array.from(th, t => Math.sin(2 * t)), Y = Float64Array.from(y), qm = q.reduce((a, b) => a + b) / n, B = [];
    const add = f => { const v = Float64Array.from({ length: n }, (_, i) => f(i)); for (let r = 0; r < 2; r++) for (const b of B) { let d = 0; for (let i = 0; i < n; i++) d += v[i] * b[i]; for (let i = 0; i < n; i++) v[i] -= d * b[i]; } let s = 0; for (const x of v) s += x * x; s = Math.sqrt(s); for (let i = 0; i < n; i++) v[i] /= s; B.push(v); };
    for (let p = 0; p < 6; p++) add(i => ((q[i] - qm) / 1.6) ** p); for (let p = 0; p < 4; p++) add(i => ((q[i] - qm) / 1.6) ** p * c2[i]); for (let p = 0; p < 4; p++) add(i => ((q[i] - qm) / 1.6) ** p * s2[i]);
    for (const b of B) { let d = 0; for (let i = 0; i < n; i++) d += Y[i] * b[i]; for (let i = 0; i < n; i++) Y[i] -= d * b[i]; } let yy = 0; for (const v of Y) yy += v * v;
    const E = [.9, 1.6, 2.6, 5].map(s => Float64Array.from(q, v => Math.exp(-((v / s) ** 2)))), k1 = Float64Array.from(q, v => 2 * Math.PI * LAM * v * v), k0 = Float64Array.from(q, v => Math.PI * cs * LAM ** 3 * v ** 4 + .14), bq = Float64Array.from(q, v => .5 * (4 * Math.PI * LAM * v * .55 / winNm) ** 2), cq = Float64Array.from(q, v => cs * LAM * LAM * v * v), g = new Float64Array(n);
    const nb = B.length, BB = new Float64Array(n * nb), EE = new Float64Array(n * 4); for (let i = 0; i < n; i++) { for (let b = 0; b < nb; b++) BB[i * nb + b] = B[b][i]; for (let e = 0; e < 4; e++) EE[i * 4 + e] = E[e][i]; }
    const C = new Float64Array(4 * nb);
    return (c, ax, ay) => {
      const a2 = ax * ax + ay * ay, G = new Float64Array(16), b = new Float64Array(4); C.fill(0);
      for (let i = 0; i < n; i++) {
        const f = c + ax * c2[i] + ay * s2[i], h = f + cq[i], w = bq[i] * (h * h + a2); if (w > 30) continue; const v = Math.cos(k1[i] * f + k0[i]) * Math.exp(-w), o = i * 4, u = i * nb;
        for (let e = 0; e < 4; e++) { const xe = v * EE[o + e]; b[e] += xe * Y[i]; for (let d = 0; d <= e; d++) G[e * 4 + d] += xe * v * EE[o + d]; for (let k = 0; k < nb; k++) C[e * nb + k] += xe * BB[u + k]; }
      }
      for (let e = 0; e < 4; e++) for (let d = 0; d <= e; d++) { let s = 0; for (let k = 0; k < nb; k++) s += C[e * nb + k] * C[d * nb + k]; G[e * 4 + d] -= s; G[d * 4 + e] = G[e * 4 + d]; }
      const tr = 1e-6 * (G[0] + G[5] + G[10] + G[15]); for (let e = 0; e < 4; e++) G[e * 5] += tr; const x = Float64Array.from(b);
      for (let i = 0; i < 4; i++) for (let j = i + 1; j < 4; j++) { const r = G[j * 4 + i] / G[i * 5]; for (let k = i; k < 4; k++) G[j * 4 + k] -= r * G[i * 4 + k]; x[j] -= r * x[i]; }
      for (let i = 3; i >= 0; i--) { for (let k = i + 1; k < 4; k++) x[i] -= G[i * 4 + k] * x[k]; x[i] /= G[i * 5]; } return (b[0] * x[0] + b[1] * x[1] + b[2] * x[2] + b[3] * x[3]) / yy;
    };
  }
  const cList = () => { const l = []; for (let c = -800; c <= 800; c += 25) l.push(c); return l; };
  function tryFits(quick, cs, say) { return cs.map((c, i) => { const res = []; for (let A = 0; A <= 800; A += 40) for (let p = 0; p < (A ? 180 : 1); p += 12) { const x = A * Math.cos(p * Math.PI / 90), y = A * Math.sin(p * Math.PI / 90); res.push([quick(c, x, y), c, x, y]); } say((i + 1) / cs.length); return res; }); }
  function refuse(im, W, H, dx) {
    if (!(dx > 0)) return { verdict: 'cannot tell', why: 'The scale is missing.' };
    if (dx > .07) return { verdict: 'cannot tell', why: 'The magnification is too low to show the rings.' };
    if (Math.min(W, H) * dx < 14) return { verdict: 'cannot tell', why: 'The picture covers too small an area.' };
    if (!looksLikeAPhoto(im, W, H)) return { verdict: 'cannot tell', why: 'This does not look like a TEM photograph. Is it a diffraction pattern?' };
  }
  function conclude(res, full, spots, M, P, fr) {
    res.sort((a, b) => b[0] - a[0]); let best = [-1];
    for (const r of res.slice(0, 12)) { let cur = r.slice(1), v = full(...cur); for (const st of [16, 8, 4, 2, 1]) { let moved = true; while (moved) { moved = false; for (let d = 0; d < 3; d++) for (const sg of [-st, st]) { const z = cur.slice(); z[d] += sg; const w = full(...z); if (w > v) { v = w; cur = z; moved = true; } } } } if (v > best[0]) best = [v, ...cur]; }
    let [ev, c, ax, ay] = best; if (ay < 0 && Math.abs(c) < 400) { c = -c; ax = -ax; ay = -ay; }
    const astig = Math.hypot(ax, ay), r = { defocusSize: Math.abs(c), astig, axis: Math.atan2(ay, ax) * 90 / Math.PI, evidence: ev, spots, tile: M, power: P, side: 2 * HP + 1, fr };
    if (ev < PHOTO_EVIDENCE_MIN) return { ...r, verdict: 'cannot tell', why: 'No clear rings from carbon film.' };
    return { ...r, verdict: astig > ASTIG_MAX ? 'astigmatism found' : 'no large astigmatism' };
  }
  const FILM = 'Finding bare carbon film', RINGS = 'Fitting the rings';
  function check(im, W, H, dx, csMm = 1, say = () => {}) {                     // one thread
    const no = refuse(im, W, H, dx); if (no) return no;
    const { M, spots } = bestTiles(scoreTiles(im, 0, W, H, dx, tileRows(H, dx), f => say(.45 * f, FILM)), dx), { P, fr } = tilePower(im, W, dx, spots, M), cs = csMm * 1e6;
    return conclude(tryFits(fitter(P, fr, cs, M * dx, 3), cList(), f => say(.45 + .5 * f, RINGS)).flat(), fitter(P, fr, cs, M * dx, 1), spots, M, P, fr);
  }
  /* the same steps shared among helpers; ask(jobs, say) runs one job per helper and returns the answers in order */
  async function checkShared(im, W, H, dx, csMm, say, helpers, ask) {
    const no = refuse(im, W, H, dx); if (no) return no;
    const M0 = tileSize(dx), ys = tileRows(H, dx), n = Math.min(helpers, ys.length), parts = Array.from({ length: n }, (_, i) => ys.slice(Math.floor(i * ys.length / n), Math.floor((i + 1) * ys.length / n)));
    const C = (await ask(parts.map(p => ({ job: 'tiles', im: im.slice(p[0] * W, (p[p.length - 1] + M0) * W), y0: p[0], W, H, dx, ys: p })), f => say(.45 * f, FILM))).flat();
    const { M, spots } = bestTiles(C, dx), { P, fr } = tilePower(im, W, dx, spots, M), cs = csMm * 1e6, all = cList(), got = await ask(Array.from({ length: helpers }, (_, i) => ({ job: 'fits', P, fr, cs, win: M * dx, c: all.filter((_, k) => k % helpers === i) })), f => say(.45 + .5 * f, RINGS));
    return conclude(all.flatMap((_, k) => got[k % helpers][Math.floor(k / helpers)]), fitter(P, fr, cs, M * dx, 1), spots, M, P, fr);
  }
  const help = (d, say) => d.job === 'tiles' ? scoreTiles(d.im, d.y0, d.W, d.H, d.dx, d.ys, say) : tryFits(fitter(d.P, d.fr, d.cs, d.win, 3), d.c, say);
  return { check, checkShared, help };
})();
if (typeof module !== 'undefined') module.exports = FilmChecker;
else if (typeof WorkerGlobalScope !== 'undefined') {
  const crew = [];
  const ask = (jobs, say) => { const part = jobs.map(() => 0); return Promise.all(jobs.map((job, i) => new Promise((ok, bad) => { const w = crew[i] ||= new Worker(self.location.href); w.onerror = e => bad(new Error(e.message || 'helper stopped')); w.onmessage = ({ data: m }) => { if (m.error) bad(new Error(m.error)); else if (m.part != null) { part[i] = m.part; say(part.reduce((a, b) => a + b) / part.length); } else ok(m.answer); }; w.postMessage(job, job.im ? [job.im.buffer] : []); }))); };
  onmessage = async e => {
    const d = e.data; if (d.job) { try { postMessage({ answer: FilmChecker.help(d, f => postMessage({ part: f })) }); } catch (x) { postMessage({ error: String(x) }); } return; }
    const say = (f, t) => postMessage({ progress: f, text: t }), n = Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 2)));
    try { let r; if (n > 1 && typeof Worker !== 'undefined') try { r = await FilmChecker.checkShared(d.im, d.W, d.H, d.dx, d.cs, say, n, ask); } catch (x) { console.log(String(x)); } postMessage({ result: r || FilmChecker.check(d.im, d.W, d.H, d.dx, d.cs, say) }); } catch (x) { postMessage({ error: String(x) }); }
    crew.forEach(w => w.terminate());
  };
}
