'use strict';
/* Submission videos for challenges 3.2 and 3.3, drawn frame by frame on one canvas.

   Every frame is a pure function of time, so the same code plays live in a browser (video.html) and
   exports exact frames (video.html?export=1, driven by build.py). Hand-drawn strokes are jittered
   polylines from a seeded generator. The microscope images are frames of the scored runs, shown
   untouched. The drawing primitives and the layout follow the video of my entry for problem 1.22
   (github.com/PEEKPerformer/find-it-measure-it, scripts/video), so the three videos look alike.

   A drawing appears when its phrase is spoken: each shot of script_32.json / script_33.json names cue
   phrases, build.py finds when each is said, and a scene asks k('name') for the seconds since then. */

const W = 1920, H = 1080, FPS = 30;
const C = { paper: '#fbf8f1', ink: '#23252b', blue: '#257de0', orange: '#f47230', aqua: '#00a884',
  gray: '#878a92', light: '#cfd1d6', red: '#d64545' };
const FONT = '"Bradley Hand", "Chalkboard SE", "Noteworthy", cursive';
const CAM = { x: 1712, y: 866, r: 158 };          // webcam circle (the presenter goes here)
const F = { x: 70, y: 176, w: 1024, h: 768 };     // a microscope frame, one screen pixel per image pixel
const RX = 1150;                                  // left edge of the caption column beside a frame

let DATA = null, TIMING = null, SCRIPT = null;
let BOIL = 0;
const q = new URLSearchParams(location.search);
const canvas = document.getElementById('c');
const ctx = canvas.getContext('2d');

// ---------------------------------------------------------------- math and randomness
function rng(seed) {
  let a = seed >>> 0;
  return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
const ease = (x) => { x = clamp(x); return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2; };
const E = (u, a, b) => ease((u - a) / (b - a));           // eased progress from a to b
const L = (u, a, b) => clamp((u - a) / (b - a));          // linear progress
const lerp = (a, b, t) => a + (b - a) * t;

// ---------------------------------------------------------------- hand-drawn primitives
function resample(pts, step = 7) {
  const out = [pts[0]];
  for (let i = 1; i < pts.length; i++) {
    const [x0, y0] = pts[i - 1], [x1, y1] = pts[i];
    const n = Math.max(1, Math.round(Math.hypot(x1 - x0, y1 - y0) / step));
    for (let k = 1; k <= n; k++) out.push([x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n]);
  }
  return out;
}
function wobble(pts, seed, amp) {
  const r = rng(seed), P = resample(pts), n = P.length;
  const f1 = 0.004 + r() * 0.004, f2 = 0.018 + r() * 0.02, p1 = r() * 6.28, p2 = r() * 6.28, p3 = r() * 6.28;
  let s = 0; const out = [];
  for (let i = 0; i < n; i++) {
    const a = P[Math.max(0, i - 1)], b = P[Math.min(n - 1, i + 1)];
    let dx = b[0] - a[0], dy = b[1] - a[1]; const len = Math.hypot(dx, dy) || 1; dx /= len; dy /= len;
    if (i > 0) s += Math.hypot(P[i][0] - P[i - 1][0], P[i][1] - P[i - 1][1]);
    const d = amp * (0.75 * Math.sin(s * f1 * 6.28 + p1) + 0.3 * Math.sin(s * f2 * 6.28 + p2)) + (r() - 0.5) * amp * 0.2;
    const e = amp * 0.6 * Math.sin(s * f1 * 4.1 + p3);
    out.push([P[i][0] - dy * d + dx * e, P[i][1] + dx * d + dy * e]);
  }
  return out;
}
function strokePts(P, p) {
  if (p <= 0) return;
  const n = Math.max(2, Math.ceil(P.length * Math.min(1, p)));
  ctx.beginPath(); ctx.moveTo(P[0][0], P[0][1]);
  for (let i = 1; i < n; i++) ctx.lineTo(P[i][0], P[i][1]);
  ctx.stroke();
}
// sk: a sketched stroke through pts. Two passes; only the lighter one "boils" from frame to frame.
function sk(pts, o = {}) {
  const { seed = 1, p = 1, w = 4, color = C.ink, amp = 2.2, double = true, alpha = 1 } = o;
  if (p <= 0 || alpha <= 0) return;
  ctx.save(); ctx.lineCap = 'round'; ctx.lineJoin = 'round'; ctx.strokeStyle = color; ctx.globalAlpha = alpha;
  ctx.lineWidth = w; strokePts(wobble(pts, seed * 7919 + 1, amp), p);
  if (double) { ctx.globalAlpha = alpha * 0.5; ctx.lineWidth = w * 0.65; strokePts(wobble(pts, seed * 104729 + 13 + BOIL * 977, amp * 1.25), p); }
  ctx.restore();
}
const rectPts = (x, y, w, h) => [[x - 3, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y - 4]];
function arcPts(cx, cy, rx, ry, a0, a1, n = 40) {
  const out = [];
  for (let i = 0; i <= n; i++) { const a = a0 + (a1 - a0) * i / n; out.push([cx + rx * Math.cos(a), cy + ry * Math.sin(a)]); }
  return out;
}
const ringPts = (cx, cy, rx, ry = rx, a0 = -2.2) => arcPts(cx, cy, rx, ry, a0, a0 + 6.6, 64);
function hatchLines(x, y, w, h, o) {
  const { seed = 1, color = C.light, gap = 12, p = 1, lw = 2.5, alpha = 1 } = o;
  ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.lineCap = 'round'; ctx.globalAlpha = alpha;
  const r = rng(seed * 31 + 5), n = Math.ceil((w + h) / gap), m = Math.ceil(n * Math.min(1, p));
  for (let i = 0; i < m; i++) {
    const s = i * gap + (r() - 0.5) * gap * 0.5;
    const a = [x + s + (r() - 0.5) * 3, y - 2], b = [x + s - h + (r() - 0.5) * 3, y + h + 2];
    ctx.beginPath(); ctx.moveTo(a[0], a[1]);
    ctx.quadraticCurveTo((a[0] + b[0]) / 2 + (r() - 0.5) * 5, (a[1] + b[1]) / 2 + (r() - 0.5) * 5, b[0], b[1]); ctx.stroke();
  }
}
function hatch(x, y, w, h, o = {}) {
  const { p = 1, clipW = w } = o;
  if (p <= 0 || clipW <= 0) return;
  ctx.save(); ctx.beginPath(); ctx.rect(x, y, clipW, h); ctx.clip();
  hatchLines(x, y, w, h, o);
  ctx.restore();
}
function hatchRing(cx, cy, r0, r1, o = {}) {              // hatching between two circles
  if ((o.p === undefined ? 1 : o.p) <= 0) return;
  ctx.save(); ctx.beginPath(); ctx.arc(cx, cy, r1, 0, 6.2832); ctx.arc(cx, cy, r0, 0, 6.2832); ctx.clip('evenodd');
  hatchLines(cx - r1, cy - r1, 2 * r1, 2 * r1, o);
  ctx.restore();
}
function tw(s, size) { ctx.save(); ctx.font = `bold ${size}px ${FONT}`; const w = ctx.measureText(s).width; ctx.restore(); return w; }
function txt(s, x, y, o = {}) {
  const { size = 44, color = C.ink, p = 1, align = 'left', alpha = 1 } = o;
  if (p <= 0 || alpha <= 0) return 0;
  ctx.save(); ctx.font = `bold ${size}px ${FONT}`; ctx.fillStyle = color; ctx.globalAlpha = alpha; ctx.textBaseline = 'alphabetic';
  const full = ctx.measureText(s).width;
  const x0 = align === 'center' ? x - full / 2 : align === 'right' ? x - full : x;
  ctx.fillText(s.slice(0, Math.ceil(s.length * Math.min(1, p))), x0, y);
  ctx.restore(); return full;
}
function wrap(s, size, maxW) {
  ctx.save(); ctx.font = `bold ${size}px ${FONT}`;
  const out = []; let cur = '';
  for (const w of s.split(' ')) {
    const t = cur ? cur + ' ' + w : w;
    if (ctx.measureText(t).width > maxW && cur) { out.push(cur); cur = w; } else cur = t;
  }
  if (cur) out.push(cur);
  ctx.restore(); return out;
}
function para(s, x, y, maxW, o = {}) {                    // wrapped text that types on line after line
  const { size = 40, p = 1 } = o, lh = o.lh || size * 1.25, lines = wrap(s, size, maxW);
  let done = 0;
  lines.forEach((ln, i) => { txt(ln, x, y + i * lh, { ...o, p: clamp((p * s.length - done) / ln.length) }); done += ln.length + 1; });
  return lines.length;
}
function arrow(pts, o = {}) {
  sk(pts, o);
  const p = o.p === undefined ? 1 : o.p;
  if (p < 0.95) return;
  const [x1, y1] = pts[pts.length - 1], [x0, y0] = pts[pts.length - 2];
  const a = Math.atan2(y1 - y0, x1 - x0), hl = o.head || 26;
  for (const da of [2.6, -2.6]) sk([[x1, y1], [x1 + hl * Math.cos(a + da), y1 + hl * Math.sin(a + da)]], { ...o, p: 1, seed: (o.seed || 1) + 3 + da, amp: 1 });
}
function bar(x, y, len, h, color, g, seed, o = {}) {
  if (g <= 0) return;
  const Lg = Math.max(6, len * ease(g));
  hatch(x, y, Math.max(len, 6), h, { seed, color, gap: o.gap || 6.5, lw: o.lw || 3.4, clipW: Lg, alpha: o.alpha || 0.9 });
  sk(rectPts(x, y, Lg, h), { seed: seed + 1, color: o.edge || color, w: 3, amp: 1.3 });
}
function cross(x, y, s, p, seed, color = C.red, w = 7) {
  sk([[x - s, y - s], [x + s, y + s]], { seed, p: L(p, 0, 0.5), color, w, amp: 1.5 });
  sk([[x + s, y - s], [x - s, y + s]], { seed: seed + 1, p: L(p, 0.5, 1), color, w, amp: 1.5 });
}
function tick(x, y, s, p, seed, color = C.aqua, w = 6) {
  sk([[x - s, y], [x - s * 0.3, y + s * 0.7], [x + s, y - s * 0.8]], { seed, p, color, w, amp: 1.2 });
}
function dot(x, y, r, color, alpha = 1) {
  if (alpha <= 0) return;
  ctx.save(); ctx.globalAlpha = alpha; ctx.fillStyle = color; ctx.beginPath(); ctx.arc(x, y, r, 0, 6.2832); ctx.fill(); ctx.restore();
}
function stopwatch(cx, cy, r, color, p, angle) {
  sk(ringPts(cx, cy, r), { seed: cx + cy, p, color, w: 5 });
  sk([[cx, cy - r - 2], [cx, cy - r - 16]], { seed: cx + 2, p: L(p, 0.6, 0.8), color, w: 6, double: false });
  sk([[cx - 12, cy - r - 18], [cx + 12, cy - r - 18]], { seed: cx + 3, p: L(p, 0.7, 0.9), color, w: 6, double: false });
  if (p > 0.9) sk([[cx, cy], [cx + (r - 14) * Math.sin(angle), cy - (r - 14) * Math.cos(angle)]], { seed: cx + 4, color, w: 5, amp: 0.8, double: false });
}
function gauge(cx, cy, r, p, a, seed, label, done) {      // a meter: half a dial, a needle at angle a from upright
  sk(arcPts(cx, cy, r, r, Math.PI, 2 * Math.PI, 30), { seed, p, w: 5 });
  sk([[cx - r - 8, cy], [cx + r + 8, cy]], { seed: seed + 1, p, w: 4 });
  for (let i = -2; i <= 2; i++) {
    const b = i * 0.6;
    sk([[cx + (r - 16) * Math.sin(b), cy - (r - 16) * Math.cos(b)], [cx + r * Math.sin(b), cy - r * Math.cos(b)]],
      { seed: seed + 5 + i, p: L(p, 0.5, 1), w: i === 0 ? 5 : 3, double: false, color: i === 0 ? C.aqua : C.gray });
  }
  if (p > 0.8) sk([[cx, cy - 4], [cx + (r - 26) * Math.sin(a), cy - 4 - (r - 26) * Math.cos(a)]], { seed: seed + 11, color: C.orange, w: 7, amp: 0.8, double: false });
  txt(label, cx, cy + 52, { size: 36, align: 'center', color: C.gray, p: L(p, 0.4, 1) });
  tick(cx, cy - r - 44, 20, done, seed + 12);
}
let paperTex = null;
function paper() {
  if (!paperTex) {
    paperTex = document.createElement('canvas'); paperTex.width = W; paperTex.height = H;
    const g = paperTex.getContext('2d'); g.fillStyle = C.paper; g.fillRect(0, 0, W, H);
    const r = rng(42);
    for (let i = 0; i < 2600; i++) { g.fillStyle = `rgba(90,70,40,${0.02 + r() * 0.035})`; g.fillRect(r() * W, r() * H, 1 + r() * 2.2, 1 + r() * 2.2); }
    const v = g.createRadialGradient(W / 2, H / 2, H * 0.45, W / 2, H / 2, H * 1.05);
    v.addColorStop(0, 'rgba(0,0,0,0)'); v.addColorStop(1, 'rgba(80,60,30,0.10)'); g.fillStyle = v; g.fillRect(0, 0, W, H);
  }
  ctx.drawImage(paperTex, 0, 0);
}
function veil(x, y, w, h, a) {                            // lay paper back over a region (to fade a drawing out)
  if (a <= 0) return;
  ctx.save(); ctx.globalAlpha = clamp(a); ctx.drawImage(paperTex, x, y, w, h, x, y, w, h); ctx.restore();
}
function card(x, y, w, h, seed, a = 1) {                  // a paper label, for a note on top of a frame
  if (a <= 0) return;
  veil(x, y, w, h, a); sk(rectPts(x, y, w, h), { seed, w: 4, amp: 1.6, alpha: a });
}
function camRing() {
  sk(ringPts(CAM.x, CAM.y, CAM.r + 7), { seed: 901, color: C.blue, w: 6, amp: 2.5 });
  if (!TIMING.webcam) txt('you, on webcam', CAM.x, CAM.y + 10, { size: 30, color: C.light, align: 'center' });
}
function title(s, k, sub) {
  const w = tw(s, 62);
  txt(s, 70, 112, { size: 62, p: L(k, 0, 0.5) });
  sk([[70, 134], [70 + w, 127]], { seed: 11, p: E(k, 0.3, 0.9), color: C.orange, w: 6 });
  if (sub) txt(sub, 70 + w + 44, 112, { size: 38, color: C.gray, p: L(k, 0.3, 0.9) });
}

// ---------------------------------------------------------------- frames of the scored runs
const IMG = new Map();
function loadImage(key, url) {                            // a request that fails is tried again: a frame that did not load is drawn as white paper
  const img = new Image(), rec = { img, ok: false };
  let n = 0;
  rec.ready = new Promise((res) => {
    img.onload = () => { rec.ok = true; res(); };
    img.onerror = () => { if (++n > 6) return res(); setTimeout(() => { img.src = `${url}?again=${n}`; }, 300 * n); };
  });
  img.src = url; IMG.set(key, rec);
  return rec.ready;
}
function pic(key, x, y, w, h, o = {}) {                   // an image, untouched, in a hand-drawn frame
  const { crop, seed = 77, alpha = 1, frame = 1 } = o;
  if (alpha <= 0) return;
  const rec = IMG.get(key);
  ctx.save(); ctx.globalAlpha = alpha; ctx.fillStyle = '#fff'; ctx.fillRect(x, y, w, h);
  if (rec && rec.ok) {
    ctx.imageSmoothingQuality = 'high';
    if (crop) ctx.drawImage(rec.img, crop.x, crop.y, crop.w, crop.h, x, y, w, h); else ctx.drawImage(rec.img, x, y, w, h);
  }
  ctx.restore();
  sk(rectPts(x - 4, y - 4, w + 8, h + 8), { seed, w: 5, amp: 2.4, p: frame, alpha });
}
const niceLen = (um) => { const e = Math.pow(10, Math.floor(Math.log10(um))), m = um / e; return (m >= 5 ? 5 : m >= 2 ? 2 : 1) * e; };
const lenLabel = (um) => (um >= 0.9999 ? `${+um.toPrecision(2)} µm` : `${Math.round(um * 1000)} nm`);
function scaleBar(x, y, px, label, p = 1, note) {         // drawn on the paper under an image, never on it
  sk([[x + 4, y], [x + 4 + px, y]], { seed: 301, w: 5, amp: 1, p });
  sk([[x + 4, y - 10], [x + 4, y + 10]], { seed: 302, w: 4, amp: 0.6, p, double: false });
  sk([[x + 4 + px, y - 10], [x + 4 + px, y + 10]], { seed: 303, w: 4, amp: 0.6, p, double: false });
  txt(label, x + px + 24, y + 11, { size: 32, p });
  if (note) txt(note, x + F.w, y + 11, { size: 32, color: C.gray, align: 'right', p });
}
const DETECTOR = { etd: 'secondary electrons', bse: 'backscatter', inlens: 'in-lens detector' };
function frameInfo(f, zoom = 1, p = 1) {                  // scale bar and settings under the frame at F
  const len = niceLen(f.hfw * 0.2 / zoom);
  const note = `${Math.round(f.mag).toLocaleString('en-US')}×  ·  ${f.kv.toFixed(1)} kV  ·  ` + (zoom > 1 ? `enlarged ${zoom}×` : DETECTOR[f.det] || f.det);
  scaleBar(F.x, F.y + F.h + 34, len / f.pix * zoom, lenLabel(len), p, note);
}
const fr = (task, i) => DATA.tasks[task].frames[i - 1];
function showFrame(task, i, o = {}) {
  pic(`${task}/${i}`, F.x, F.y, F.w, F.h, o);
  frameInfo(fr(task, i), o.crop ? F.w / o.crop.w : 1);
}
function markRing(task, i, r, p, seed = 201) {            // a ring around the reported position, where the frame shows it
  const m = fr(task, i).mark;
  if (!m || m[0] < 30 || m[0] > F.w - 30 || m[1] < 30 || m[1] > F.h - 30) return null;
  sk(ringPts(F.x + m[0], F.y + m[1], r), { seed, p, color: C.blue, w: 7 });
  return [F.x + m[0], F.y + m[1]];
}
function closing(k, lines) {
  txt(SCRIPT.repo_url, 120, 890, { size: 54, color: C.blue, p: L(k, 0, 0.8) });
  sk([[120, 912], [120 + tw(SCRIPT.repo_url, 54), 906]], { seed: 120, p: E(k, 0.6, 1.2), color: C.blue, w: 5 });
  txt(lines, 120, 978, { size: 36, color: C.gray, p: L(k, 0.5, 1.4) });
}
function nextShot(t, k) {                                  // the last shot of both videos: what I would build next
  title('What I would build next', t);
  const kt = k('toolkit'), kl = k('llm'), kp = k('pick'), x0 = 150, x1 = 1500, xc = 800, y = 500;
  txt('the protocols as a toolkit', 120, 236, { size: 70, p: L(kt, 0, 0.9) });
  sk([[x0, y], [x1, y]], { seed: 851, p: E(kt, 0.5, 1.5), w: 6 });                      // a time line, split where the clock starts
  sk([[xc, y - 120], [xc, y + 150]], { seed: 852, p: E(kt, 1.0, 1.6), color: C.orange, w: 6 });
  txt('the clock starts', xc, y - 136, { size: 34, color: C.orange, align: 'center', p: L(kt, 1.3, 1.9) });
  txt('before', x0, y - 30, { size: 36, color: C.gray, p: L(kt, 1.2, 1.8) });
  txt('during the run', xc + 40, y - 30, { size: 36, color: C.gray, p: L(kt, 1.4, 2.0) });
  txt('an LLM adapts a protocol', x0, y + 70, { size: 46, p: L(kl, 0, 0.8) });
  txt('to a task it has not seen', x0, y + 126, { size: 46, p: L(kl, 0.4, 1.2) });
  txt('a decision model picks one', xc + 40, y + 70, { size: 46, color: C.blue, p: L(kp, 0, 0.8) });
  txt('in a fraction of a second', xc + 40, y + 126, { size: 46, color: C.blue, p: L(kp, 0.5, 1.3) });
  txt('a faithful simulator makes the rehearsal cheap', 120, 742, { size: 46, p: L(k('sim'), 0, 0.9) });
  txt('each shortcut the agent finds shows where it differs from the microscope', 120, 798, { size: 36, color: C.gray, p: L(k('shortcut'), 0, 1.0) });
  closing(k('repo'), 'Brenden Ferland  ·  University of Connecticut  ·  built with Claude');
}
function noModel(k) {
  txt('no language model', RX, 800, { size: 46, p: L(k, 0, 0.6) });
  txt('while the clock ran', RX, 856, { size: 46, p: L(k, 0.4, 1.0) });
  sk([[RX, 876], [RX + tw('while the clock ran', 46), 870]], { seed: 131, p: E(k, 0.9, 1.4), color: C.orange, w: 6 });
}
// a run of frames, one after the other between t0 and t1: which one is up at time t, and for how long it has been
function flip(n, t, t0, t1) {
  const x = clamp((t - t0) / (t1 - t0), 0, 0.99999) * n, i = Math.floor(x);
  return [i, (x - i) * (t1 - t0) / n];
}
function taskCaption(task, lt) {
  const T = DATA.tasks[task];
  const n = para(T.what, RX, 262, 690, { size: 48, p: L(lt, 0, 0.35) });
  const y = 262 + n * 60 + 104, s = T.score.toFixed(0);
  txt(s, RX, y, { size: 120, color: C.blue, p: L(lt, 0.15, 0.4) });
  txt('of 1000', RX + tw(s, 120) + 22, y, { size: 46, color: C.gray, p: L(lt, 0.25, 0.5) });
  return y;
}

// ---------------------------------------------------------------- scenes, challenge 3.2
const ASTIG_CROP = { x: 412, y: 256, w: 256, h: 192 };    // where fine lines in both directions meet, enlarged 4 times
const HUNT = {
  hook: {
    draw(t, d, k) {
      title('Universal SEM Defect Hunt', t + 0.6, 'challenge 3.2');
      showFrame('track-short', 6);
      const m = markRing('track-short', 6, 96, E(k('particle'), 0, 0.7));
      txt('a particle shorting', RX, 262, { size: 48, p: L(k('particle'), 0.1, 0.7) });
      txt('two metal lines', RX, 318, { size: 48, p: L(k('particle'), 0.5, 1.1) });
      if (m) arrow([[RX - 18, 292], [960, 330], [m[0] + 100, m[1] - 52]], { seed: 202, p: E(k('particle'), 0.6, 1.3), color: C.blue, w: 5, head: 22 });
      stopwatch(RX + 42, 436, 38, C.orange, E(k('found'), 0, 0.5), t * 5);
      txt('found in under 4 s', RX + 104, 452, { size: 48, color: C.orange, p: L(k('found'), 0.2, 0.9) });
      txt('all nine defect hunts', RX, 530, { size: 40, color: C.gray, p: L(k('score'), 0, 0.6) });
      txt('8965', RX, 646, { size: 140, color: C.blue, p: L(k('points'), 0, 0.5) });
      txt('of 9000', RX + tw('8965', 140) + 24, 646, { size: 52, color: C.gray, p: L(k('points'), 0.5, 1.0) });
      txt('1st of 16 teams', RX, 740, { size: 42, color: C.orange, p: L(k('rank'), 0, 0.7) });
      noModel(k('nomodel'));
    },
  },

  rule: {
    draw(t, d, k) {
      title('Every second costs about a point', t);
      txt('score = 1000 × accuracy × exp(−t / 900 s)', 150, 226, { size: 46, p: L(t, 0.4, 1.6) });
      const X0 = 150, Y0 = 880, GW = 860, GH = 500;
      sk([[X0, Y0], [X0, Y0 - GH - 40]], { seed: 81, p: E(t, 0.3, 0.9), w: 4 });
      sk([[X0 - 2, Y0], [X0 + GW + 40, Y0]], { seed: 82, p: E(t, 0.5, 1.1), w: 4 });
      txt('1000', X0 - 16, Y0 - GH + 12, { size: 32, color: C.gray, align: 'right', p: L(t, 0.8, 1.2) });
      txt('0', X0 - 16, Y0 + 10, { size: 32, color: C.gray, align: 'right', p: L(t, 0.8, 1.2) });
      [[0, '0'], [300, '5 min'], [600, '10 min']].forEach(([s, lab], i) => {
        const x = X0 + s / 600 * GW;
        sk([[x, Y0 - 8], [x, Y0 + 8]], { seed: 83 + i, p: L(t, 0.9, 1.2), w: 3, double: false });
        txt(lab, x, Y0 + 46, { size: 32, color: C.gray, align: 'center', p: L(t, 0.9, 1.3) });
      });
      txt('time on the server clock', X0 + GW / 2, Y0 + 96, { size: 32, color: C.gray, align: 'center', p: L(t, 1.0, 1.6) });
      const curve = [];
      for (let s = 0; s <= 600; s += 10) curve.push([X0 + s / 600 * GW, Y0 - GH * Math.exp(-s / 900)]);
      sk(curve, { seed: 86, p: E(t, 1.0, 2.6), color: C.blue, w: 6 });
      txt('about 1 point', 520, 340, { size: 56, color: C.orange, p: L(k('point'), 0, 0.5) });
      txt('lost every second', 520, 402, { size: 56, color: C.orange, p: L(k('point'), 0.3, 0.9) });
      arrow([[508, 372], [440, 386], [X0 + 196, Y0 - GH * Math.exp(-125 / 900) - 14]], { seed: 87, p: E(k('point'), 0.5, 1.0), color: C.orange, w: 5, head: 20 });
      // an agent that asks a model at every step
      const pm = k('model');
      hatch(RX, 250, 300, 96, { seed: 91, color: C.orange, gap: 9, p: E(pm, 0.2, 0.9), alpha: 0.55 });
      sk(rectPts(RX, 250, 300, 96), { seed: 92, p: E(pm, 0, 0.6), w: 5 });
      txt('ask a model', RX + 150, 312, { size: 42, align: 'center', p: L(pm, 0.2, 0.7) });
      arrow([[RX + 312, 298], [RX + 398, 298]], { seed: 93, p: E(pm, 0.6, 1.0), w: 5, head: 18 });
      sk(rectPts(RX + 410, 250, 150, 96), { seed: 94, p: E(pm, 0.8, 1.3), w: 5 });
      txt('act', RX + 485, 312, { size: 42, align: 'center', p: L(pm, 1.0, 1.3) });
      arrow([[RX + 485, 356], [RX + 440, 398], [RX + 200, 400], [RX + 150, 358]], { seed: 95, p: E(pm, 1.2, 1.9), w: 4, head: 18, color: C.gray });
      txt('seconds, at every step', RX, 462, { size: 40, color: C.orange, p: L(pm, 1.3, 2.0) });
      stopwatch(RX + tw('seconds, at every step', 40) + 52, 452, 26, C.orange, E(pm, 1.6, 2.1), t * 5);
      // the split: the model before the clock, the script on it
      const pb = k('before');
      sk([[RX, 580], [RX + 690, 580]], { seed: 96, p: E(pb, 0, 0.7), w: 4 });
      sk([[RX + 470, 520], [RX + 470, 640]], { seed: 97, p: E(pb, 0.4, 0.8), color: C.red, w: 6 });
      txt('clock starts', RX + 470, 506, { size: 32, color: C.red, align: 'center', p: L(pb, 0.5, 1.0) });
      bar(RX, 548, 452, 28, C.blue, L(k('claude'), 0, 0.8), 98);
      txt('Claude writes and', RX, 630, { size: 36, color: C.blue, p: L(k('claude'), 0.2, 0.9) });
      txt('rehearses a protocol', RX, 672, { size: 36, color: C.blue, p: L(k('claude'), 0.7, 1.4) });
      bar(RX + 484, 548, 44, 28, C.ink, L(k('claude'), 1.4, 1.8), 99);
      txt('script', RX + 484, 630, { size: 36, p: L(k('claude'), 1.5, 1.9) });
      txt('only', RX + 484, 672, { size: 36, p: L(k('claude'), 1.7, 2.1) });
    },
  },

  steps: {
    draw(t, d, k) {
      title('One hunt, step by step', t);
      const S = [['one', '1  align from the read-outs', 'three settings, no image'], ['two', '2  cancel the astigmatism', 'from three test frames'],
        ['three', '3  survey at low voltage', 'so the surface does not charge'], ['four', '4  zoom in, report the center', '']];
      const cur = k('four') >= 0 ? 3 : k('three') >= 0 ? 2 : k('two') >= 0 ? 1 : 0;
      S.forEach(([c, a, b], i) => {
        const y = 262 + i * 112, kk = i === 0 ? t - 0.3 : k(c);
        txt(a, RX, y, { size: 44, color: i === cur ? C.blue : C.ink, p: L(kk, 0, 0.6), alpha: i < cur ? 0.5 : 1 });
        txt(b, RX + 52, y + 42, { size: 32, color: C.gray, p: L(kk, 0.3, 0.9), alpha: i < cur ? 0.6 : 1 });
      });
      if (cur === 0) {                                     // the instrument's read-outs, as three meters; no image exists yet
        const g = t - 0.5;
        sk(rectPts(F.x - 4, F.y - 4, F.w + 8, F.h + 8), { seed: 77, w: 5, amp: 2.4, p: E(t, 0, 0.6) });
        txt("the instrument's read-outs", F.x + 48, F.y + 96, { size: 46, p: L(g, 0, 0.7) });
        [['source tilt', 0.75], ['source shift', -0.6], ['aperture', 0.9]].forEach(([lab, a0], i) => {
          const g0 = k('one') - 0.2 - i * 0.9;
          gauge(F.x + 200 + i * 312, F.y + 440, 118, E(g, 0.2 + i * 0.2, 0.9 + i * 0.2), a0 * (1 - E(g0, 0, 0.8)), 410 + i * 20, lab, L(g0, 0.8, 1.1));
        });
        txt('no image taken', F.x + 48, F.y + 690, { size: 46, color: C.orange, p: L(k('noimage'), 0, 0.6) });
      } else if (cur === 1) {                              // three test frames, enlarged where lines in both directions meet
        const [i, lt] = flip(3, t, k.t('two'), k.t('three') - 0.2);
        pic(`track-short/${i + 1}`, F.x, F.y, F.w, F.h, { crop: ASTIG_CROP });
        frameInfo(fr('track-short', i + 1), 4);
        const s = fr('track-short', i + 1).stig, f = (v) => (Math.abs(v) < 0.005 ? '0' : (v > 0 ? '+' : '−') + Math.abs(v).toFixed(1));
        card(F.x + 28, F.y + 28, 470, 78, 420 + i);
        txt(`stigmator  ${f(s[0])} ,  ${f(s[1])}`, F.x + 52, F.y + 82, { size: 42, p: L(lt, 0, 0.25) });
      } else if (cur === 2) {
        showFrame('track-short', 4);
        markRing('track-short', 4, 44, E(k('particle'), 0, 0.6));
      } else {
        const late = k('reports') >= 0;
        showFrame('track-short', late ? 6 : 5);
        markRing('track-short', late ? 6 : 5, late ? 96 : 52, E(late ? k('reports') : k('four'), 0.2, 0.8), 203);
        const ks = k('score');
        txt('996 of 1000', RX + 52, 262 + 3 * 112 + 54, { size: 54, color: C.blue, p: L(ks, 0, 0.6) });
        tick(RX + 52 + tw('996 of 1000', 54) + 44, 262 + 3 * 112 + 34, 22, L(ks, 0.5, 0.9), 431);
      }
    },
  },

  others: {
    draw(t, d, k) {
      title('The other hunts, same steps', t);
      // The four hunts that are named come up as they are said; the other three follow while the runs are counted.
      const list = [['particle-find', 2, 160], ['patch-unetched', 3, 0], ['pad-crack', 3, 190], ['track-crack', 7, 80], ['particle-size', 5, 0], ['patch-etched', 3, 0], ['gap-particle', 11, 70]];
      const kp = k.t('patches'), ks = k.t('slot'), kl = k.t('line'), kr = k.t('ran');
      let i, lt;
      if (kr > 1e8) [i, lt] = flip(list.length, t, 0.25, d - 0.8);             // a timing without these cues: evenly
      else if (t < kp) { i = 0; lt = t - 0.25; }
      else if (t < ks) { i = 1; lt = t - kp; }
      else if (t < kl) { i = 2; lt = t - ks; }
      else if (t < kr) { i = 3; lt = t - kl; }
      else { const [j, l] = flip(3, t, kr, Math.max(kr + 2.4, Math.min(k.t('all') + 0.8, d - 0.8))); i = 4 + j; lt = l; }
      const [task, fi, ring] = list[i];
      showFrame(task, fi);
      if (ring) markRing(task, fi, ring, E(lt, 0.2, 0.6), 210 + i);
      taskCaption(task, lt);
      for (let j = 0; j < 9; j++) {                        // nine hunts; the first was walked through, the ninth comes next
        const x = RX + j * 62, y = 560;
        sk(rectPts(x, y, 44, 44), { seed: 440 + j, w: 3, amp: 1.2, double: false, color: C.gray });
        if (j === 0 || j - 1 < i) tick(x + 22, y + 24, 14, 1, 450 + j, C.aqua, 5);
        else if (j - 1 === i) tick(x + 22, y + 24, 14, L(lt, 0.3, 0.6), 450 + j, C.aqua, 5);
      }
      txt('27 of 27 answers accepted', RX, 672, { size: 44, color: C.aqua, p: L(k('all'), 0, 0.8) });
    },
  },

  cone: {
    draw(t, d, k) {
      title('The odd one out: a sidewall angle', t);
      showFrame('cone-angle', 8);
      // one pillar from the side
      const ps = E(t, 0.5, 1.3);
      sk([[RX - 6, 430], [RX + 300, 430]], { seed: 402, p: ps, w: 4, color: C.gray });
      sk([[RX + 24, 430], [RX + 66, 270], [RX + 222, 270], [RX + 264, 430]], { seed: 401, p: ps, w: 5 });
      sk([[RX + 264, 430], [RX + 264, 290]], { seed: 403, p: E(t, 1.2, 1.7), w: 3, color: C.orange, double: false });
      sk(arcPts(RX + 264, 430, 104, 104, -Math.PI / 2 - 0.257, -Math.PI / 2, 8), { seed: 404, p: E(t, 1.5, 1.9), color: C.orange, w: 4 });
      txt('wall', RX + 282, 322, { size: 36, color: C.orange, p: L(t, 1.6, 2.0) });
      txt('angle', RX + 282, 362, { size: 36, color: C.orange, p: L(t, 1.8, 2.2) });
      txt('one pillar, from the side', RX + 4, 478, { size: 30, color: C.gray, p: L(t, 1.0, 1.8) });
      // the same pillar from above: the slanted wall is the ring between two circles
      const cx = RX + 560, cy = 344, pr = k('ring');
      hatchRing(cx, cy, 74, 100, { seed: 405, color: C.orange, gap: 8, p: E(pr, 0.5, 1.1), alpha: 0.8 });
      sk(ringPts(cx, cy, 100), { seed: 406, p: E(pr, 0, 0.6), w: 5 });
      sk(ringPts(cx, cy, 74), { seed: 407, p: E(pr, 0.2, 0.8), w: 5 });
      txt('from above: a thin ring', cx, 478, { size: 30, color: C.gray, align: 'center', p: L(pr, 0.3, 1.0) });
      // every pillar in the frame, folded into one profile
      const pf = k('fold');
      for (let j = 0; j < 6; j++) sk(ringPts(RX + 34 + (j % 3) * 62, 544 + Math.floor(j / 3) * 62, 22), { seed: 410 + j, p: E(pf, j * 0.08, 0.4 + j * 0.08), w: 3, double: false });
      arrow([[RX + 206, 576], [RX + 290, 576]], { seed: 417, p: E(pf, 0.6, 1.0), w: 5, head: 18 });
      const ox = RX + 320, oy = 644, prof = (wd) => [[0, 112], [118, 112], [126, 108], [126 + wd * 0.5, 66], [126 + wd, 22], [134 + wd, 14], [330, 14]].map(([x, y]) => [ox + x, oy - y]);
      sk([[ox, oy], [ox, oy - 130]], { seed: 418, p: E(pf, 0.8, 1.2), w: 3, double: false });
      sk([[ox, oy], [ox + 345, oy]], { seed: 419, p: E(pf, 0.8, 1.2), w: 3, double: false });
      const pm = k('match');
      [26, 46, 92, 116].forEach((wd, j) => sk(prof(wd), { seed: 420 + j, p: E(pm, j * 0.12, 0.5 + j * 0.12), w: 3, color: C.light, double: false }));
      sk(prof(70), { seed: 425, p: E(pf, 1.0, 1.8), w: 5, color: C.blue });
      txt('one profile', ox + 150, oy - 124, { size: 30, color: C.blue, p: L(pf, 1.2, 1.8) });
      txt('551 practice specimens', ox + 345, oy + 40, { size: 30, color: C.gray, align: 'right', p: L(pm, 0.4, 1.1) });
      txt('answer: 9.2°', RX, 800, { size: 60, color: C.blue, p: L(pm, 1.4, 2.0) });
      tick(RX + tw('answer: 9.2°', 60) + 40, 780, 22, L(pm, 1.9, 2.3), 426);
    },
  },

  reader: {
    draw(t, d, k) {
      title('Which protocol? Read the description', t);
      const cx = 70, cy = 196, cw = 770, ch = 256;
      sk(rectPts(cx, cy, cw, ch), { seed: 501, p: E(t, 0.3, 1.0), w: 5 });
      para(DATA.reader.example, cx + 30, cy + 64, cw - 60, { size: 34, lh: 46, p: L(t, 0.6, 3.2) });
      txt(`one of ${DATA.reader.n} reworded or translated descriptions`, cx, cy + ch + 46, { size: 30, color: C.gray, p: L(t, 1.0, 2.0) });
      const pr = k('reader');
      arrow([[cx + cw + 20, 330], [930, 330]], { seed: 502, p: E(pr, 0, 0.5), w: 5, head: 20 });
      sk(rectPts(950, 214, 330, 96), { seed: 503, p: E(pr, 0.2, 0.8), w: 5 });
      txt('word rules', 1115, 276, { size: 44, align: 'center', p: L(pr, 0.4, 0.9) });
      sk(rectPts(950, 372, 400, 140), { seed: 504, p: E(pr, 0.8, 1.4), w: 5 });
      txt('or one call to Claude,', 972, 432, { size: 36, p: L(pr, 1.0, 1.6) });
      txt('before the clock starts', 972, 480, { size: 36, p: L(pr, 1.4, 2.0) });
      arrow([[1372, 350], [1450, 350]], { seed: 505, p: E(pr, 1.6, 2.0), w: 5, head: 20 });
      txt('protocol:', 1474, 322, { size: 36, color: C.gray, p: L(pr, 1.8, 2.2) });
      txt('particle-find', 1474, 384, { size: 54, color: C.blue, p: L(pr, 2.0, 2.6) });
      // the tally: one square per description
      const kr = k('right'), kf = k('refused'), n = DATA.reader.n, good = 81;
      for (let i = 0; i < n; i++) {
        const x = 70 + (i % 19) * 46, y = 640 + Math.floor(i / 19) * 46;
        sk(rectPts(x, y, 36, 36), { seed: 520 + i, w: 2.5, amp: 1, double: false, color: C.light, p: L(kr, -0.6 + i * 0.004, -0.2 + i * 0.004) });
        if (i < good) tick(x + 18, y + 20, 11, L(kr, i * 0.02, 0.15 + i * 0.02), 620 + i, C.blue, 4);
        else cross(x + 18, y + 18, 9, L(kf, (i - good) * 0.05, 0.2 + (i - good) * 0.05), 720 + i, C.orange, 4);
      }
      txt('81 right', 990, 706, { size: 54, color: C.blue, p: L(kr, 0.6, 1.4) });
      txt('14 refused', 990, 796, { size: 54, color: C.orange, p: L(kf, 0.2, 0.8) });
      txt('not one of the nine tasks', 990, 838, { size: 30, color: C.gray, p: L(kf, 0.5, 1.2) });
      txt('0 wrong', 990, 922, { size: 54, p: L(kf, 0.8, 1.2) });
    },
  },

  close: {
    draw(t, d, k) {
      txt('Tested without the simulator\'s shortcuts', 120, 150, { size: 62, p: L(t, 0.3, 1.0) });
      sk([[120, 172], [120 + tw('Tested without the simulator\'s shortcuts', 62), 165]], { seed: 801, p: E(t, 0.8, 1.4), color: C.orange, w: 6 });
      txt('such as three answers rounded to its parameter grid', 124, 222, { size: 40, color: C.gray, p: L(k('grid'), 0, 0.9) });
      const ko = k('off'), S = 0.1;
      txt('expected score, 288 fresh local runs', 360, 296, { size: 32, color: C.gray, p: L(ko, 0, 0.8) });
      txt('as scored', 340, 352, { size: 40, align: 'right', p: L(ko, 0.2, 0.7) });
      bar(360, 320, 8941 * S, 40, C.blue, L(ko, 0.4, 1.2), 810);
      txt('8941', 360 + 8941 * S + 16, 352, { size: 40, color: C.blue, p: L(ko, 1.1, 1.4) });
      txt('shortcuts off', 340, 416, { size: 40, align: 'right', p: L(ko, 0.9, 1.4) });
      bar(360, 384, 8888 * S, 40, C.orange, L(ko, 1.2, 2.0), 812);
      txt('8888', 360 + 8888 * S + 16, 416, { size: 40, color: C.orange, p: L(ko, 1.9, 2.2) });
      txt('of 9000', 360 + 8941 * S + 120, 384, { size: 32, color: C.gray, p: L(ko, 2.0, 2.4) });
      txt('288 of 288 still accepted', 360, 486, { size: 46, color: C.aqua, p: L(k('accepted'), 0, 0.8) });
      tick(360 + tw('288 of 288 still accepted', 46) + 40, 468, 20, L(k('accepted'), 0.7, 1.1), 814);
      txt('The model plans and rehearses.', 120, 640, { size: 78, p: L(k('carry'), 0.2, 1.2) });
      txt('It stays off the clock.', 120, 742, { size: 78, color: C.blue, p: L(k('clock'), 0, 0.8) });
      sk([[120, 768], [120 + tw('It stays off the clock.', 78), 760]], { seed: 815, p: E(k('clock'), 0.7, 1.3), color: C.orange, w: 7 });
      txt('a chip fab already runs its microscopes on fixed recipes', 124, 880, { size: 44, color: C.gray, p: L(k('recipe'), 0, 0.9) });
      txt('here an AI agent wrote the recipes, in two days', 124, 950, { size: 50, color: C.blue, p: L(k('agent'), 0, 0.9) });
    },
  },
  next: { draw(t, d, k) { nextShot(t, k); } },
};

// ---------------------------------------------------------------- scenes, challenge 3.3
const METRO = {
  hook: {
    draw(t, d, k) {
      title('Universal SEM Metrology', t + 0.6, 'challenge 3.3');
      showFrame('lens-diameter', 2);
      const c = DATA.lens, y = F.y + c.cy - 0.42 * c.r, h = Math.sqrt(1 - 0.42 * 0.42) * c.r, x0 = F.x + c.cx - c.r, x1 = F.x + c.cx + c.r;
      const kl = k('lens');
      sk(ringPts(F.x + c.cx, F.y + c.cy, c.r + 12), { seed: 211, p: E(kl, 0, 0.9), color: C.blue, w: 6 });
      txt('measure this lens', RX, 262, { size: 48, p: L(kl, 0.1, 0.7) });
      const kf = k('found'), yd = F.y + c.cy + c.r + 44;
      arrow([[F.x + c.cx, yd], [x0 + 6, yd]], { seed: 212, p: E(kf, 0, 0.6), color: C.blue, w: 5, head: 22 });
      arrow([[F.x + c.cx, yd], [x1 - 6, yd]], { seed: 215, p: E(kf, 0, 0.6), color: C.blue, w: 5, head: 22 });
      txt('428 µm', RX, 396, { size: 110, color: C.blue, p: L(kf, 0.3, 0.8) });
      stopwatch(RX + 42, 470, 34, C.orange, E(k('fast'), 0, 0.5), t * 5);
      txt('in about 2 s', RX + 100, 486, { size: 44, color: C.orange, p: L(k('fast'), 0.1, 0.7) });
      txt('all sixteen quantities', RX, 542, { size: 40, color: C.gray, p: L(k('score'), 0, 0.6) });
      txt('15,916', RX, 652, { size: 134, color: C.blue, p: L(k('points'), 0, 0.5) });
      txt('of 16,000', RX + tw('15,916', 134) + 22, 652, { size: 48, color: C.gray, p: L(k('points'), 0.5, 1.0) });
      txt('only entry with all 16', RX, 742, { size: 40, color: C.orange, p: L(k('rank'), 0, 0.7) });
      noModel(k('nomodel'));
      void y; void h;
    },
  },

  edge: {
    draw(t, d, k) {
      title('One or two frames per measurement', t);
      showFrame('mems-pitch', 2);
      txt('1  align from the read-outs', RX, 244, { size: 40, p: L(k('align'), 0, 0.7) });
      txt('2  take one or two frames', RX, 296, { size: 40, p: L(k('frames'), 0, 0.7) });
      // a pixel grid and one edge: along a row, then at a slant
      const gx = RX + 6, gy = 372, cs = 56, nx = 11, ny = 4, kr = k('row'), kt = k('turn'), ka = k('avg');
      for (let i = 0; i <= nx; i++) sk([[gx + i * cs, gy], [gx + i * cs, gy + ny * cs]], { seed: 630 + i, p: E(kr, i * 0.03, 0.4 + i * 0.03), w: 2, color: C.light, double: false, amp: 1 });
      for (let j = 0; j <= ny; j++) sk([[gx, gy + j * cs], [gx + nx * cs, gy + j * cs]], { seed: 650 + j, p: E(kr, 0.2 + j * 0.05, 0.7 + j * 0.05), w: 2, color: C.light, double: false, amp: 1 });
      const a = 0.105 * E(kt, 0, 1.2), mx = gx + nx * cs / 2, my = gy + 2 * cs, hx = nx * cs / 2 + 14;
      const ey = (x) => my - Math.tan(a) * (x - mx);
      sk([[mx - hx, ey(mx - hx)], [mx + hx, ey(mx + hx)]], { seed: 660, p: E(kr, 0.6, 1.3), color: C.orange, w: 7, amp: 1.2 });
      for (let i = 0; i < nx; i++) dot(gx + (i + 0.5) * cs, ey(gx + (i + 0.5) * cs), 8, C.blue, L(ka, i * 0.06, 0.2 + i * 0.06));
      const note = ka >= 0 ? ['edge placed to a fraction of a pixel', C.blue, ka] : kt >= 0 ? ['scan turned by two or three degrees', C.ink, kt] : ['an edge drawn along a pixel row', C.ink, kr - 0.6];
      txt(note[0], RX, 662, { size: 40, color: note[1], p: L(note[2], 0, 0.7) });
      txt('(slant exaggerated)', gx + nx * cs, gy - 16, { size: 28, color: C.gray, align: 'right', p: L(kt, 0.6, 1.2) });
      // on the frame: one pixel row, to show how far the edges are turned
      if (kt >= 0) {
        const y = F.y + 316;
        sk([[F.x + 24, y], [F.x + F.w - 24, y]], { seed: 661, p: E(kt, 0.2, 1.0), color: C.blue, w: 4, amp: 0.8 });
        card(F.x + 690, F.y + 212, 300, 70, 662, L(kt, 0.6, 0.9));
        txt('one pixel row', F.x + 712, F.y + 262, { size: 38, color: C.blue, p: L(kt, 0.8, 1.3) });
      }
    },
  },

  buried: {
    draw(t, d, k) {
      title('Sixteen quantities on four chips', t);
      const quick = [['lens-period', 2], ['lens-pillar-diameter', 6], ['mems-gap', 5], ['pic-grating-duty', 4], ['asic-m1-width', 5], ['asic-m4-width', 5]];
      let task, fi, lt, deep = k('buried') >= 0;
      if (!deep) { const [i, l] = flip(quick.length, t, 0.25, k.t('buried')); [task, fi] = quick[i]; lt = l; }
      else if (k('pad') < 0) { task = 'pic-spiral-pitch'; fi = 1; lt = k('buried'); }
      else { task = 'asic-pad'; fi = 2; lt = k('pad'); }
      showFrame(task, fi);
      const y = taskCaption(task, lt);
      if (deep) {
        txt('30 kV, backscatter detector', RX, y + 86, { size: 44, color: C.orange, p: L(k('buried'), 0.8, 1.5) });
        txt('seen through the layer on top', RX, y + 136, { size: 36, color: C.gray, p: L(k('buried'), 1.3, 2.0) });
      }
    },
  },

  stripes: {
    draw(t, d, k) {
      title('A height, seen at a tilt', t);
      const P = DATA.stripes, kc = k('contours'), two = E(kc, -0.4, 0.1);
      if (two < 1) {                                       // the same wall on the public page and on the server
        const kp = k('page'), ks = k('server'), nm = 500, px = nm / P.pix_wall_nm * 1.25;
        // what is asked: the height of a step, looked at from a tilt
        sk([[150, 350], [620, 350], [620, 610], [1200, 610]], { seed: 703, p: E(t, 0.4, 1.6), w: 6 });
        txt('top face', 300, 326, { size: 36, color: C.gray, p: L(t, 0.8, 1.4) });
        txt('floor', 900, 656, { size: 36, color: C.gray, p: L(t, 1.2, 1.7) });
        arrow([[560, 480], [560, 366]], { seed: 704, p: E(t, 1.4, 1.9), color: C.blue, w: 5, head: 20 });
        arrow([[560, 480], [560, 596]], { seed: 706, p: E(t, 1.4, 1.9), color: C.blue, w: 5, head: 20 });
        txt('height?', 360, 496, { size: 58, color: C.blue, p: L(t, 1.6, 2.2) });
        arrow([[1130, 250], [800, 560]], { seed: 708, p: E(t, 2.3, 3.0), color: C.orange, w: 6, head: 26 });
        txt('seen at a tilt', 860, 236, { size: 48, color: C.orange, p: L(t, 2.5, 3.2) });
        veil(60, 180, 1270, 520, L(kp, -0.4, -0.05));
        pic('stripes/a', 70, 190, 600, 500, { alpha: L(kp, 0, 0.3), frame: E(kp, 0, 0.6) });
        txt('public simulator page', 70, 768, { size: 42, p: L(kp, 0.1, 0.8) });
        txt('a tilted wall is smooth', 70, 814, { size: 34, color: C.gray, p: L(k('smooth'), 0, 0.7) });
        if (kp >= 0) scaleBar(70, 716, px, '500 nm', L(kp, 0.3, 0.8));
        pic('stripes/b', 710, 190, 600, 500, { alpha: L(ks, 0, 0.3), frame: E(ks, 0, 0.6), seed: 78 });
        txt('the server, same settings', 710, 768, { size: 42, p: L(ks, 0.1, 0.8) });
        txt('the same wall is striped', 710, 814, { size: 34, color: C.orange, p: L(k('striped'), 0, 0.7) });
        const X = 1390, Y = 560;
        // why the server differs: depth kept in steps
        const kd = k('steps');
        sk([[X, Y], [X + 420, Y - 280]], { seed: 701, p: E(kd, 0, 0.6), w: 3, color: C.gray, double: false });
        const st = [];
        for (let i = 0; i < 7; i++) { st.push([X + i * 60, Y - i * 40], [X + (i + 1) * 60, Y - i * 40], [X + (i + 1) * 60, Y - (i + 1) * 40]); }
        sk(st, { seed: 702, p: E(kd, 0.4, 1.6), w: 5 });
        txt('depth kept in steps', X - 20, 628, { size: 40, color: C.orange, p: L(kd, 0.8, 1.5) });
        txt('of 1/16 µm', X - 20, 676, { size: 40, color: C.orange, p: L(kd, 1.2, 1.8) });
        veil(0, 150, W, 700, two);
      }
      if (two > 0) {                                       // a trench: two parallel faces, a wall between them
        const s = 1.25, IX = 250, IY = 190, IW = P.size[0] * s, IH = P.size[1] * s, half = P.size[0] / 2;
        const yl = (row) => IY + (row - P.slope * half) * s, yr = (row) => IY + (row + P.slope * half) * s;
        pic('stripes/c', IX, IY, IW, IH, { alpha: two, frame: E(kc, 0, 0.6), seed: 79 });
        scaleBar(IX, IY + IH + 34, 1000 / P.pix_trench_nm * s, '1 µm', L(kc, 0.2, 0.8));
        txt('a trench on the server, tilted 20°', IX + IW, IY + IH + 45, { size: 32, color: C.gray, align: 'right', p: L(kc, 0.3, 1.0) });
        const kf = k('faces');
        [[P.top, 'top', 'face', C.blue, 0], [P.floor, 'trench', 'floor', C.orange, 0.5]].forEach(([r, a, b, col, dl], i) => {
          sk([[IX - 16, yl(r[0])], [IX - 16, yl(r[1])]], { seed: 710 + i, p: E(kf, dl, dl + 0.5), color: col, w: 6 });
          txt(a, IX - 34, (yl(r[0]) + yl(r[1])) / 2 - 6, { size: 36, color: col, align: 'right', p: L(kf, dl, dl + 0.4) });
          txt(b, IX - 34, (yl(r[0]) + yl(r[1])) / 2 + 34, { size: 36, color: col, align: 'right', p: L(kf, dl + 0.2, dl + 0.6) });
        });
        txt('wall', IX - 34, (yl(P.wall[0]) + yl(P.wall[1])) / 2 + 12, { size: 32, color: C.gray, align: 'right', p: L(kf, 0.3, 0.7) });
        // the stripes of the top face, carried on down, against the stripes of the floor
        const ksh = k('shifted'), X1 = IX + IW + 14;
        const inside = (r) => yr(r) > IY + 6 && yr(r) < IY + IH - 6;
        P.ticks_top.filter(inside).forEach((r, i) => sk([[X1, yr(r)], [X1 + 34, yr(r) + 34 * P.slope]], { seed: 720 + i, p: L(ksh, i * 0.04, 0.2 + i * 0.04), color: C.blue, w: 3.5, amp: 0.5, double: false }));
        P.ticks_cont.forEach((r, i) => sk([[X1, yr(r)], [X1 + 34, yr(r) + 34 * P.slope]], { seed: 740 + i, p: L(ksh, 0.5 + i * 0.04, 0.7 + i * 0.04), color: C.blue, w: 3.5, amp: 0.5, double: false, alpha: 0.45 }));
        P.ticks_floor.forEach((r, i) => sk([[X1 + 42, yr(r)], [X1 + 76, yr(r) + 34 * P.slope]], { seed: 760 + i, p: L(ksh, 0.9 + i * 0.04, 1.1 + i * 0.04), color: C.orange, w: 3.5, amp: 0.5, double: false }));
        // the same comparison, enlarged
        const X = 1210, Y = 350, G = 66, sh = P.shift * G;
        txt('stripes: contours of depth', 1180, 240, { size: 44, p: L(kc, 0.3, 1.1) });
        txt('same stripes, shifted', 1180, 300, { size: 44, color: C.orange, p: L(ksh, 0, 0.7) });
        for (let i = 0; i < 4; i++) {
          sk([[X, Y + i * G], [X + 130, Y + i * G]], { seed: 780 + i, p: L(ksh, 0.6 + i * 0.08, 0.9 + i * 0.08), color: C.blue, w: 5, amp: 1 });
          sk([[X + 150, Y + sh + i * G], [X + 280, Y + sh + i * G]], { seed: 790 + i, p: L(ksh, 1.0 + i * 0.08, 1.3 + i * 0.08), color: C.orange, w: 5, amp: 1 });
        }
        txt('top face', X + 65, Y + 3 * G + 50, { size: 30, color: C.blue, align: 'center', p: L(ksh, 0.9, 1.3) });
        txt('floor', X + 215, Y + 3 * G + 50 + sh, { size: 30, color: C.orange, align: 'center', p: L(ksh, 1.3, 1.7) });
        const kr = k('ruler');
        sk([[X + 300, Y], [X + 300, Y + sh]], { seed: 795, p: E(kr, 0, 0.4), color: C.red, w: 6, amp: 0.6 });
        sk([[X + 288, Y], [X + 312, Y]], { seed: 796, p: E(kr, 0, 0.3), color: C.red, w: 4, amp: 0.4, double: false });
        sk([[X + 288, Y + sh], [X + 312, Y + sh]], { seed: 797, p: E(kr, 0.2, 0.5), color: C.red, w: 4, amp: 0.4, double: false });
        txt('the shift', X + 326, Y + sh / 2 + 4, { size: 36, color: C.red, p: L(kr, 0.2, 0.7) });
        txt('is a ruler', X + 326, Y + sh / 2 + 46, { size: 36, color: C.red, p: L(kr, 0.5, 1.0) });
        txt('true height matched', 1180, 716, { size: 38, p: L(k('two'), -0.6, 0.2) });
        txt('to about 2 nm', 1180, 764, { size: 38, color: C.blue, p: L(k('two'), 0, 0.6) });
      }
    },
  },

  grid: {
    draw(t, d, k) {
      title('One more finding for the organizers', t);
      const X0 = 220, n = 6, st = 190, Y = 400, ks = k('step'), kr = k('rounded');
      sk([[X0 - 50, Y], [X0 + n * st + 50, Y]], { seed: 601, p: E(t, 0.5, 1.3), w: 5 });
      for (let i = 0; i <= n; i++) sk([[X0 + i * st, Y - 24], [X0 + i * st, Y + 24]], { seed: 602 + i, p: L(t, 0.9 + i * 0.08, 1.1 + i * 0.08), w: 4, double: false, amp: 0.8 });
      txt("steps of the simulator's parameters", X0 - 50, Y + 122, { size: 36, color: C.gray, p: L(t, 1.0, 1.9) });
      const xt = X0 + 3 * st, xm = xt + 0.24 * st * (1 - E(kr, 0.3, 1.0));
      dot(xt, Y, 15, C.red, L(ks, 0.9, 1.1));
      txt('true value', xt, Y - 52, { size: 42, color: C.red, align: 'center', p: L(ks, 0.9, 1.5) });
      dot(xm, Y, 11, C.blue, L(k('answer'), 0, 0.2));
      txt('my answer', xm + 16, Y + 68, { size: 42, color: C.blue, p: L(k('answer'), 0, 0.5), alpha: 1 - L(kr, 0.2, 0.5) });
      txt('rounded to the step: no error', xt - 40, Y + 68, { size: 42, color: C.blue, p: L(kr, 0.7, 1.5) });
      // with rounding off
      const ko = k('off'), BX = 220, BY = 720, BW = 1000;
      txt('rounding off, 518 sandbox sessions', BX, BY - 80, { size: 44, p: L(ko, 0, 0.9) });
      hatch(BX, BY, BW, 52, { seed: 611, color: C.light, gap: 13, p: E(ko, 0.5, 1.2) });
      sk(rectPts(BX, BY, BW, 52), { seed: 612, p: E(ko, 0.3, 1.0), w: 4, color: C.gray });
      txt('the tolerance', BX + BW, BY + 96, { size: 34, color: C.gray, align: 'right', p: L(ko, 0.8, 1.4) });
      bar(BX, BY, BW / 4, 52, C.blue, L(k('quarter'), 0, 0.8), 613);
      txt('largest error: a quarter of it', BX, BY + 96, { size: 40, color: C.blue, p: L(k('quarter'), 0.4, 1.2) });
    },
  },

  close: {
    draw(t, d, k) {
      txt('Carries over to a real microscope', 120, 150, { size: 62, p: L(t, 0.2, 1.0) });
      sk([[120, 172], [120 + tw('Carries over to a real microscope', 62), 165]], { seed: 821, p: E(t, 0.8, 1.4), color: C.orange, w: 6 });
      [['turn', 'turn the scan so edges cross the pixel rows'], ['average', 'average along the edge'], ['deep', 'high voltage and backscatter for buried layers']].forEach(([c, s], i) => {
        const y = 250 + i * 76;
        tick(150, y - 14, 18, L(k(c), 0, 0.3), 822 + i);
        txt(s, 200, y, { size: 46, p: L(k(c), 0.1, 0.9) });
      });
      const kn = k('not');
      txt('Does not carry over', 120, 560, { size: 62, p: L(kn, 0, 0.7) });
      [['the stripe ruler', 0.3], ['rounding to the parameter steps', 0.7]].forEach(([s, dl], i) => {
        const y = 650 + i * 76;
        cross(150, y - 16, 16, L(kn, dl, dl + 0.3), 830 + i * 2, C.red, 6);
        txt(s, 200, y, { size: 46, p: L(kn, dl + 0.1, dl + 0.8) });
      });
      txt('both depend on how this renderer works', 200, 782, { size: 34, color: C.gray, p: L(k('renderer'), 0, 0.9) });
      tick(150, 886, 18, L(k('recipe'), 0, 0.3), 840);
      txt('the split: fixed recipes, as a chip fab runs its microscopes', 200, 900, { size: 46, p: L(k('recipe'), 0.1, 0.9) });
      txt('here an AI agent wrote sixteen of them, in two days', 200, 970, { size: 46, color: C.blue, p: L(k('agent'), 0, 0.9) });
    },
  },
  next: { draw(t, d, k) { nextShot(t, k); } },
};
const SCENES = { '3.2': HUNT, '3.3': METRO };

// ---------------------------------------------------------------- timeline
function shotAt(T) {
  const S = TIMING.shots;
  for (let i = S.length - 1; i >= 0; i--) if (T >= S[i].start) return S[i];
  return S[0];
}
function renderAt(T) {
  const s = shotAt(T), sc = SCENES[DATA.which][s.id], t = clamp(T - s.start, 0, s.dur), cu = s.cues || {};
  const k = (name) => (name in cu ? t - cu[name] : -1e9);     // seconds since a cue's phrase was spoken
  k.t = (name) => (name in cu ? cu[name] : 1e9);              // when it is spoken, in seconds from the shot's start
  BOIL = Math.floor(T * 6) % 3;
  ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.globalAlpha = 1;
  paper();
  sc.draw(t, s.dur, k);
  camRing();
  const fade = Math.max(1 - t / 0.25, 1 - (s.dur - t) / 0.25, 0);       // fade through paper between shots
  if (fade > 0 && !(s === TIMING.shots[0] && t < 0.25)) { ctx.save(); ctx.globalAlpha = clamp(fade); ctx.drawImage(paperTex, 0, 0); ctx.restore(); camRing(); }
}

async function exportFrames() {
  document.body.classList.add('export');
  const N = Math.ceil(TIMING.total * FPS), from = +(q.get('from') || 0), to = q.get('to') ? Math.min(N, +q.get('to')) : N, step = +(q.get('step') || 1);
  const tag = q.get('tag') || 'frame';
  window.__total = N; window.__progress = from;
  for (let i = from; i < to; i += step) {
    renderAt(i / FPS);
    const blob = await new Promise((r) => canvas.toBlob(r, 'image/jpeg', 0.95));
    for (let n = 0; ; n++) {                                // a dropped connection must not end the export
      const ok = await fetch(`/${tag}/${String(i).padStart(5, '0')}.jpg`, { method: 'POST', body: blob }).then((r) => r.ok, () => false);
      if (ok || n >= 8) break;
      await new Promise((r) => setTimeout(r, 250));
    }
    window.__progress = i;
  }
  window.__done = true;
}

function livePlayer() {
  const audio = document.getElementById('audio'), seek = document.getElementById('seek'), clock = document.getElementById('clock');
  const line = document.getElementById('line'), btn = document.getElementById('play');
  audio.src = '/build/' + TIMING.audio;
  let T = 0, playing = false, t0 = 0;
  const fmt = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
  function show() {
    renderAt(T);
    seek.value = Math.round(1000 * T / TIMING.total); clock.textContent = `${fmt(T)} / ${fmt(TIMING.total)}`;
    const s = shotAt(T), sh = SCRIPT.shots.find((x) => x.id === s.id);
    line.innerHTML = `<span class="shot">shot ${TIMING.shots.indexOf(s) + 1} of ${TIMING.shots.length} · ${s.dur.toFixed(1)} s</span>${sh.narration}`;
  }
  function tick() {
    if (!playing) return;
    T = audio.paused ? (performance.now() - t0) / 1000 : audio.currentTime;
    if (T >= TIMING.total) { T = TIMING.total; playing = false; btn.textContent = 'Play'; }
    show(); requestAnimationFrame(tick);
  }
  function toggle() {
    playing = !playing; btn.textContent = playing ? 'Pause' : 'Play';
    if (playing) { if (T >= TIMING.total - 0.05) T = 0; audio.currentTime = T; t0 = performance.now() - T * 1000; audio.play().catch(() => {}); requestAnimationFrame(tick); }
    else audio.pause();
  }
  btn.onclick = toggle;

  // ---- record a take on this page: one shot at a time, a key press between shots
  const recBtn = document.getElementById('rec'), cam = document.getElementById('cam'), count = document.getElementById('count'), hint = document.getElementById('hint');
  const IDLE_HINT = 'Space plays the draft. Record uses your camera and microphone here, one shot at a time, and then builds the final video.';
  const REC_HINT = 'Space: done with this shot, go to the next  ·  R: say this shot again  ·  ←: back one shot  ·  Esc: cancel';
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  let rec = null;
  hint.textContent = IDLE_HINT;
  const recNow = () => (performance.now() - rec.t0) / 1000;
  function recLoop() {
    if (!rec || rec.state !== 'shot') return;
    const s = TIMING.shots[rec.i], el = (performance.now() - rec.shotT0) / 1000;
    T = s.start + Math.min(el, s.dur - 0.3);                    // the shot's pictures play once as a guide, then hold
    renderAt(T); requestAnimationFrame(recLoop);
  }
  function beginShot(i, t) {
    rec.i = i; rec.segs.length = i; rec.segs[i] = { start: t }; rec.shotT0 = performance.now(); rec.state = 'shot';
    line.innerHTML = `<span class="shot"><b class="dot">●</b> recording · shot ${i + 1} of ${SCRIPT.shots.length}</span>${SCRIPT.shots[i].narration}`;
    requestAnimationFrame(recLoop);
  }
  function recCleanup() {
    if (rec) { rec.stream.getTracks().forEach((t) => t.stop()); }
    cam.srcObject = null; count.textContent = ''; document.body.classList.remove('rec'); recBtn.classList.remove('on'); recBtn.textContent = 'Record';
    rec = null;
    meterOff();
  }
  // Camera and microphone. The browser's default microphone is often the laptop's, so a plugged-in one is preferred:
  // a USB microphone by its name, or any microphone whose name contains ?mic=<text>.
  const micEl = document.getElementById('mic'), micBtn = document.getElementById('micbtn');
  let meterOn = null;
  async function openMedia() {
    const V = { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } };
    // No browser processing: automatic gain pumps between sentences and noise suppression dulls a good microphone.
    // The build levels the voice afterward (high-pass, then loudness to -16 LUFS).
    const A = { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: { ideal: 1 }, sampleRate: { ideal: 48000 } };
    const stream = await navigator.mediaDevices.getUserMedia({ video: V, audio: A });
    const want = (q.get('mic') || '').toLowerCase();
    const ins = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'audioinput' && d.deviceId !== 'default' && d.deviceId !== 'communications');
    const pick = want ? ins.find((d) => d.label.toLowerCase().includes(want))
      : ins.find((d) => /usb|atr|yeti|rode|shure|scarlett|samson|podcast/i.test(d.label) && !/iphone|ipad|teams|zoom|virtual|blackhole|loopback|aggregate/i.test(d.label));
    const cur = stream.getAudioTracks()[0];
    if (pick && cur.getSettings().deviceId !== pick.deviceId) {
      try {
        const a = await navigator.mediaDevices.getUserMedia({ audio: { ...A, deviceId: { exact: pick.deviceId } } });
        stream.removeTrack(cur); cur.stop(); stream.addTrack(a.getAudioTracks()[0]);
      } catch (e) { /* keep the default microphone */ }
    }
    return stream;
  }
  function meter(stream) {                                         // microphone name and a live level, so a dead input shows before a take
    const ac = new AudioContext(), an = ac.createAnalyser(); an.fftSize = 1024;
    ac.createMediaStreamSource(stream).connect(an);
    const buf = new Float32Array(an.fftSize), name = stream.getAudioTracks()[0].label.replace(/\s*\([0-9a-f]{4}:[0-9a-f]{4}\)/i, '');
    const dB = (x) => 20 * Math.log10(Math.max(x, 1e-5));
    let hold = 0, peak = 0; const quiet = []; meterOn = stream;
    const tick = () => {
      if (meterOn !== stream) { ac.close(); return; }
      an.getFloatTimeDomainData(buf); let p = 0, e = 0; for (const v of buf) { p = Math.max(p, Math.abs(v)); e += v * v; }
      hold = Math.max(p, hold * 0.92); peak = Math.max(peak, p);
      quiet.push(dB(Math.sqrt(e / buf.length))); if (quiet.length > 600) quiet.shift();
      const floor = [...quiet].sort((a, b) => a - b)[Math.floor(quiet.length * 0.1)];           // the room, between words
      const n = Math.max(0, Math.min(12, Math.round((dB(hold) + 48) / 4)));
      const verdict = peak >= 0.94 ? 'too loud: back off a little' : dB(peak) < -24 ? 'quiet: move closer to the mic' : floor > -45 ? 'level good, room is noisy' : 'good';
      micEl.textContent = `mic: ${name}  ${'▮'.repeat(n)}${'▯'.repeat(12 - n)}  loudest ${dB(peak).toFixed(0)} dB · room ${floor.toFixed(0)} dB · ${verdict}`;
      requestAnimationFrame(tick);
    };
    tick();
  }
  function meterOff() { meterOn = null; micEl.textContent = ''; }
  // text size: A- and A+ (or the - and + keys), remembered between visits
  const setFs = (px) => { const v = Math.max(24, Math.min(72, px)); document.documentElement.style.setProperty('--fs', v + 'px'); localStorage.setItem('semhunt_fs', v); };
  const getFs = () => parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--fs')) || 40;
  if (localStorage.getItem('semhunt_fs')) setFs(+localStorage.getItem('semhunt_fs'));
  document.getElementById('fsdown').onclick = (e) => { e.target.blur(); setFs(getFs() - 4); };
  document.getElementById('fsup').onclick = (e) => { e.target.blur(); setFs(getFs() + 4); };
  document.addEventListener('keydown', (e) => { if (e.key === '+' || e.key === '=') setFs(getFs() + 4); else if (e.key === '-' || e.key === '_') setFs(getFs() - 4); });
  let check = null;
  function micCheckStop() {
    if (!check) return;
    check.getTracks().forEach((t) => t.stop()); check = null; meterOff();
    cam.srcObject = null; document.body.classList.remove('check'); micBtn.textContent = 'Mic check'; hint.textContent = IDLE_HINT;
  }
  micBtn.onclick = async () => {
    micBtn.blur();
    if (check) { micCheckStop(); return; }
    if (rec) return;
    try { check = await openMedia(); } catch (e) { hint.textContent = `Could not open the camera and microphone (${e.message}). Allow them for this page and try again.`; return; }
    cam.srcObject = check; cam.play().catch(() => {}); document.body.classList.add('check'); micBtn.textContent = 'Stop check';
    hint.textContent = 'Nothing is being recorded. Read a sentence at the volume you will use: the loudest level should land between -18 and -6 dB. Stay quiet for a few seconds to read the room. Check that you are framed in the circle.';
    meter(check);
  };
  async function recStart() {
    if (playing) toggle();
    micCheckStop();
    let stream;
    try { stream = await openMedia(); }
    catch (e) { hint.textContent = `Could not open the camera and microphone (${e.message}). Allow them for this page and press Record again.`; return; }
    const mime = ['video/webm;codecs=vp9,opus', 'video/webm;codecs=vp8,opus', 'video/webm', 'video/mp4'].find((m) => MediaRecorder.isTypeSupported(m)) || '';
    const mr = new MediaRecorder(stream, mime ? { mimeType: mime, videoBitsPerSecond: 5e6, audioBitsPerSecond: 128000 } : {});
    rec = { stream, mr, chunks: [], i: 0, segs: [], state: 'countdown' };
    rec.ext = (mr.mimeType || mime).includes('mp4') ? 'mp4' : 'webm';
    mr.ondataavailable = (e) => { if (e.data.size) rec.chunks.push(e.data); };
    cam.srcObject = stream; cam.play().catch(() => {}); meter(stream);
    document.body.classList.add('rec'); recBtn.classList.add('on'); recBtn.textContent = 'Cancel'; hint.textContent = REC_HINT;
    line.innerHTML = `<span class="shot">get ready · shot 1 of ${SCRIPT.shots.length}</span>${SCRIPT.shots[0].narration}`;
    T = 0; renderAt(0);
    const me = rec;
    await new Promise((r) => { mr.onstart = r; mr.start(1000); });
    me.t0 = performance.now();
    for (const n of [3, 2, 1]) { count.textContent = n; await sleep(800); if (rec !== me) return; }
    count.textContent = '';
    beginShot(0, recNow());
  }
  function recNext() {
    if (!rec || rec.state !== 'shot') return;
    const t = recNow();
    if (t - rec.segs[rec.i].start < 1.0) return;                 // a double press
    rec.segs[rec.i].end = t;
    if (rec.i < SCRIPT.shots.length - 1) beginShot(rec.i + 1, t); else recFinish();
  }
  async function recFinish() {
    const me = rec; me.state = 'saving'; hint.textContent = 'Saving the recording…';
    await sleep(700);
    const blob = await new Promise((r) => { me.mr.onstop = () => r(new Blob(me.chunks, { type: me.mr.mimeType })); me.mr.stop(); });
    const segs = me.segs, ext = me.ext;
    recCleanup();
    const dt = new Date(), p2 = (n) => String(n).padStart(2, '0');
    const id = `${dt.getFullYear()}${p2(dt.getMonth() + 1)}${p2(dt.getDate())}_${p2(dt.getHours())}${p2(dt.getMinutes())}${p2(dt.getSeconds())}`;
    line.innerHTML = '<span class="shot">take saved</span>Building the video with your voice and camera. This takes a few minutes.';
    try {
      let r = await fetch(`/take/${id}.${ext}`, { method: 'POST', body: blob }); if (!r.ok) throw new Error('upload ' + r.status);
      r = await fetch(`/take/${id}.json`, { method: 'POST', body: JSON.stringify({ id, ext, shots: SCRIPT.shots.map((s, i) => ({ id: s.id, start: segs[i].start, end: segs[i].end })) }) });
      if (!r.ok) throw new Error('upload ' + r.status);
    } catch (e) { hint.textContent = `Could not hand the recording to the build (${e.message}). Is build.py --serve still running?`; return; }
    for (;;) {
      await sleep(1500);
      const st = await fetch('/take-status', { cache: 'no-store' }).then((x) => x.json()).catch(() => ({ state: 'building', msg: 'waiting for the build' }));
      if (st.state === 'building') { hint.textContent = 'Building: ' + st.msg; continue; }
      if (st.state === 'done') {
        line.innerHTML = `<span class="shot">done</span>${st.path}`;
        hint.innerHTML = `${st.msg} <a href="/out/${st.out}" target="_blank">Play it</a> <button id="reveal">Show in Finder</button> Not happy with it? Press Record for another take; every take is kept.`;
        document.getElementById('reveal').onclick = () => fetch('/reveal', { method: 'POST' });
      } else { line.innerHTML = '<span class="shot">the build failed</span>' + st.msg; hint.textContent = IDLE_HINT; }
      return;
    }
  }
  function recCancel() {
    if (!rec) return;
    const me = rec; try { me.mr.stop(); } catch (e) { /* not started yet */ }
    recCleanup(); hint.textContent = 'Recording canceled; nothing was saved. ' + IDLE_HINT; show();
  }
  recBtn.onclick = () => { recBtn.blur(); if (rec) recCancel(); else recStart(); };
  document.addEventListener('keydown', (e) => {
    if (rec) {
      if (e.code === 'Space' || e.code === 'ArrowRight' || e.code === 'Enter') { e.preventDefault(); recNext(); }
      else if (e.code === 'KeyR' && rec.state === 'shot') { beginShot(rec.i, recNow()); }
      else if (e.code === 'ArrowLeft' && rec.state === 'shot' && rec.i > 0) { beginShot(rec.i - 1, recNow()); }
      else if (e.code === 'Escape') recCancel();
      return;
    }
    if (e.code === 'Space') { e.preventDefault(); toggle(); }
  });
  seek.oninput = () => { T = seek.value / 1000 * TIMING.total; audio.currentTime = T; t0 = performance.now() - T * 1000; show(); };
  T = +(q.get('t') || 0); show(); setTimeout(show, 400);
}

(async function main() {
  const j = (u) => fetch(u, { cache: 'no-store' }).then((r) => r.json());
  [DATA, TIMING, SCRIPT] = await Promise.all([j('/build/data.json'), j('/build/timing.json'), j('/script.json')]);
  document.title = `Challenge ${DATA.which}: submission video`;
  await Promise.all([document.fonts.load(`bold 40px ${FONT}`), ...Object.entries(DATA.images).map(([key, url]) => loadImage(key, url))]);
  window.__missing = [...IMG].filter(([, rec]) => !rec.ok).map(([key]) => key);    // build.py refuses an export with any of these
  if (q.get('export')) exportFrames(); else livePlayer();
})();
