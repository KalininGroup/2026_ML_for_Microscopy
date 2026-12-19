// Ronchigram path of the fork's source blur, checked against a dense version of itself.
// compute() averages the coherent Ronchigram over 16 fixed Gaussian probe offsets (sourceSamples). An incoherent
// source is exactly an incoherent sum over probe positions, so the only approximations are the sample count and
// the FWHM -> sd conversion. Here the same compute() runs with 1024 offsets drawn from the same Gaussian, and the
// two are compared, with the point-source image for scale.
//   TEMVIEW_ROOT=vendor/TEM-view-coherence node align/twinfork/blurcheck.mjs
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const root = resolve(process.env.TEMVIEW_ROOT ?? '');
const mod = (f) => import(pathToFileURL(join(root, 'js', f)).href);
const [{ Sim }, { defaultState }, ops, { ScriptCore }, { describe }, prof] = await Promise.all(
  [mod('sim.js'), mod('state.js'), mod('ops.js'), mod('scripting.js'), mod('voice.js'), mod('profile.js')]);

const S = defaultState();
S.mode = 'tem'; S.spec = 'au';
const sim = new Sim(S);
ops.specState(S, sim, 'au');
const run = (op) => { ops.runOpState(S, sim, op); return op.op === 'analyze' ? (op.result ?? { error: op.error }) : describe(op); };
const api = { S, sim, setSpec: (v) => ops.specState(S, sim, v), setMode: (m) => ops.modeState(S, sim, m) };
const core = new ScriptCore({ name: 'blurcheck', S, sim, run, busy: () => null, scenarioApi: api });
core.call('set', { mode: 'ronch', kV: 200, corrector: true });
core.call('aberrations', { Cs_um: 0 });

const setSource = (fwhm) => {
  const pr = prof.sanitizeProfile({ ...S.profile, sourceSize: fwhm });
  S.profile = pr; S.csUnc = pr.CsUnc; S.corrector = pr.corrector; sim.invalidate('profile'); sim.invalidate('all');
};
const image = () => { sim.ronch.compute(); return Float64Array.from(sim.ronch.disp.arr); };
const corr = (a, b) => {
  const n = a.length; let ma = 0, mb = 0;
  for (let i = 0; i < n; i++) { ma += a[i]; mb += b[i]; }
  ma /= n; mb /= n;
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < n; i++) { const x = a[i] - ma, y = b[i] - mb; sab += x * y; saa += x * x; sbb += y * y; }
  return sab / Math.sqrt(saa * sbb);
};
// contrast of the fine structure: rms about the image after a 9 px box blur, a ring/speckle measure
const fine = (a) => {
  const W = Math.round(Math.sqrt(a.length)), b = new Float64Array(a.length);
  for (let y = 0; y < W; y++) for (let x = 0; x < W; x++) {
    let s = 0, c = 0;
    for (let dy = -4; dy <= 4; dy++) for (let dx = -4; dx <= 4; dx++) {
      const yy = y + dy, xx = x + dx; if (yy < 0 || xx < 0 || yy >= W || xx >= W) continue; s += a[yy * W + xx]; c++;
    }
    b[y * W + x] = a[y * W + x] - s / c;
  }
  let m = 0; for (const v of a) m += v; m /= a.length;
  let r = 0; for (const v of b) r += v * v;
  return Math.sqrt(r / a.length) / m;
};

for (const df of [300]) {  // 300 and 400 gave identical numbers: the set call does not move the Ronchigram defocus here
  core.call('set', { defocus_nm: df });
  setSource(0.05); const p0 = image();
  for (const fwhm of [0.7, 1, 2]) {
    setSource(fwhm);
    const f16 = image();
    const orig = sim.ronch.sourceSamples.bind(sim.ronch), sd = fwhm / 2.355;
    let seed = 12345;
    const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return (seed + 0.5) / 4294967296; };
    sim.ronch.sourceSamples = () => Array.from({ length: 1024 }, () => {
      const r = Math.sqrt(-2 * Math.log(rnd())), t = 2 * Math.PI * rnd();
      return [sd * r * Math.cos(t), sd * r * Math.sin(t)];
    });
    const dense = image();
    sim.ronch.sourceSamples = orig;
    console.log(`defocus ${df} nm  source ${fwhm} A FWHM: r(16, 1024) ${corr(f16, dense).toFixed(4)}  ` +
      `r(point, 1024) ${corr(p0, dense).toFixed(4)}  fine contrast point ${fine(p0).toFixed(3)} 16 ${fine(f16).toFixed(3)} 1024 ${fine(dense).toFixed(3)}`);
  }
}
