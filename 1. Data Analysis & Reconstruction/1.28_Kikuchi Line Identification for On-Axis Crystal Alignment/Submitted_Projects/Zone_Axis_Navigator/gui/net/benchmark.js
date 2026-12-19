// Accuracy of the studio's own engine and network on simulated patterns of known tilt (run by benchmark.py).
//   node gui/net/benchmark.js <gui folder> <folder with test.json and test.f32>
// Each abTEM pattern is put on the camera like a measured one (beam disc, blur, shot noise of the measured patterns),
// then found three ways: full dictionary search, network alone, network then local fit (the "network first" method).
const fs = require('fs'), path = require('path'), [gui, tmp] = process.argv.slice(2);
global.ENG = require(path.join(gui, 'engine.js'));
const load = f => (0, eval)(fs.readFileSync(path.join(gui, f), 'utf8').replace(/^const (DATA|NETW|CNN)=/m, 'globalThis.$1='));
load('data.js'); load('netw.js'); load('nn.js');
global.atob = global.atob || (s => Buffer.from(s, 'base64').toString('binary'));
global.performance = global.performance || require('perf_hooks').performance;
ENG.setMaster(Float32Array.from(Buffer.from(DATA.master, 'base64'), v => v / 255 * 8 - 4), DATA.size, DATA.half);

const meta = JSON.parse(fs.readFileSync(path.join(tmp, 'test.json'))), buf = fs.readFileSync(path.join(tmp, 'test.f32'));
const all = new Float32Array(buf.buffer, buf.byteOffset, buf.length / 4);
const N = ENG.N, R = meta.probe, TMAX = 8, o = { K: meta.scale * ENG.LAM, R, phi: meta.phi, tmax: TMAX };
let seed = 3; const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647 };
const gn = () => { let u = 0; while (!u) u = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(6.2832 * rnd()) };
const ok = q => q.ncc > .5 || (q.ncc > .35 && q.lead > 1.15);          // the app's accept rule (no HAADF shadow in simulations)
const unsure = n => Math.hypot(n.sx, n.sy) > .5;

const res = [];
for (let k = 0; k < meta.n; k++) {
  const s = meta.s, h = s >> 1, I = all.subarray(k * s * s, (k + 1) * s * s), a = new Float32Array(N * N), ring = [];
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const X = Math.min(s - 1, Math.max(0, x - N / 2 + h)), Y = Math.min(s - 1, Math.max(0, y - N / 2 + h)), r = Math.hypot(x - N / 2, y - N / 2);
    a[y * N + x] = I[Y * s + X]; if (r > 2 * R && r < 2.3 * R) ring.push(I[Y * s + X]);
  }
  ring.sort((p, q) => p - q); const md = ring[ring.length >> 1];
  for (let i = 0; i < N * N; i++) { const r = Math.hypot(i % N - N / 2, (i / N | 0) - N / 2); a[i] = 20000 * (r < R) + 500 * a[i] / md + 20 }
  const b = ENG.gauss(a, N, N, .8); for (let i = 0; i < N * N; i++) b[i] = Math.max(0, b[i] + 9 * gn() * Math.sqrt(a[i]));
  const sc = 5e4 / ENG.pct(b, .9995); for (let i = 0; i < N * N; i++) b[i] *= sc;
  const H = ENG.flatten(b), t = meta.t[k], err = q => Math.hypot(q.dx - t[0], q.dy - t[1]);
  const full = ENG.index(H, o), net = CNN.run(H, R);
  let nf = null; if (!unsure(net)) { const l = ENG.index(H, { ...o, near: [net.dx, net.dy], width: 1.6, tmax: 9.5 }); if (l.ncc > .5) nf = l }
  if (!nf) nf = full;
  res.push({ mat: meta.mat[k], d: Math.hypot(...t), full: ok(full) && Math.hypot(full.dx, full.dy) <= TMAX ? err(full) : null,
             net: unsure(net) ? null : err(net), nf: ok(nf) ? err(nf) : null });
}
const row = (name, key) => {
  const E = res.map(r => r[key]).filter(v => v !== null).sort((p, q) => p - q);
  if (!E.length) return console.log(`${name.padEnd(32)} found 0 of ${res.length}`);
  console.log(`${name.padEnd(32)} median ${E[E.length >> 1].toFixed(3)}°  worst ${E[E.length - 1].toFixed(3)}°  found ${E.length} of ${res.length}`);
};
console.log(`Tilt error on ${res.length} simulated patterns (${meta.counts}), up to ${Math.max(...res.map(r => r.d)).toFixed(1)}° from [110]; master ${DATA.master_source ? DATA.master_source.file : '?'}, network ${NETW.meta.source}`);
row('Full dictionary search', 'full'); row('Network alone', 'net'); row('Network first, then local fit', 'nf');
