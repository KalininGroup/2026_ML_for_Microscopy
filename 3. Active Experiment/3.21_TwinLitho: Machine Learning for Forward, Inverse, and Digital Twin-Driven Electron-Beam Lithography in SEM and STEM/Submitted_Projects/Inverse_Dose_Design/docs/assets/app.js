/* Page behaviour: beam animation, model strip, playground, result charts, video. */
(function () {
  'use strict';
  const N = 80, CAP = 4;
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));

  // ---------------------------------------------------------------- colours
  const STOPS = [[0, [2, 5, 10]], [0.2, [15, 58, 102]], [0.45, [29, 143, 214]], [0.65, [92, 210, 255]], [0.85, [255, 176, 32]], [1, [255, 244, 214]]];
  function cmap(v) {
    v = Math.max(0, Math.min(1, v));
    for (let i = 1; i < STOPS.length; i++) {
      if (v <= STOPS[i][0]) {
        const [a, ca] = STOPS[i - 1], [b, cb] = STOPS[i], t = (v - a) / (b - a);
        return [0, 1, 2].map(k => Math.round(ca[k] + t * (cb[k] - ca[k])));
      }
    }
    return STOPS[STOPS.length - 1][1];
  }
  const LUT = Array.from({ length: 256 }, (_, i) => cmap(i / 255));
  const C = { ok: [92, 210, 255], miss: [255, 176, 32], extra: [255, 90, 95], bg: [2, 5, 10], ink: [238, 243, 248], grid: [13, 20, 30] };

  // Render an 80x80 field into a canvas scaled by s, then optionally outline the target.
  function paint(canvas, colorAt, outline) {
    const s = canvas.width / N, ctx = canvas.getContext('2d');
    const img = ctx.createImageData(N, N);
    for (let i = 0; i < N * N; i++) { const c = colorAt(i); img.data[4 * i] = c[0]; img.data[4 * i + 1] = c[1]; img.data[4 * i + 2] = c[2]; img.data[4 * i + 3] = 255; }
    if (s === 1) { ctx.putImageData(img, 0, 0); return; }
    const off = paint.off || (paint.off = Object.assign(document.createElement('canvas'), { width: N, height: N }));
    off.getContext('2d').putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
    if (outline) {
      ctx.strokeStyle = 'rgba(238,243,248,0.85)'; ctx.lineWidth = Math.max(1, s / 3); ctx.beginPath();
      for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
        const v = outline[y * N + x] > 0.5;
        if (x < N - 1 && v !== (outline[y * N + x + 1] > 0.5)) { ctx.moveTo((x + 1) * s, y * s); ctx.lineTo((x + 1) * s, (y + 1) * s); }
        if (y < N - 1 && v !== (outline[(y + 1) * N + x] > 0.5)) { ctx.moveTo(x * s, (y + 1) * s); ctx.lineTo((x + 1) * s, (y + 1) * s); }
      }
      ctx.stroke();
    }
  }
  const drawDose = (cv, dose, outline) => paint(cv, i => LUT[Math.min(255, Math.round(dose[i] / CAP * 255))], outline);
  const drawExposure = (cv, e) => paint(cv, i => LUT[Math.min(255, Math.round(Math.min(e[i], 2) / 2 * 255))]);
  const drawTarget = (cv, t) => paint(cv, i => t[i] > 0.5 ? C.ink : C.bg);
  function drawPrint(cv, print, target, withOutline = true) {
    paint(cv, i => {
      const p = print[i] > 0.5, t = target[i] > 0.5;
      return p && t ? C.ok : t ? C.miss : p ? C.extra : C.bg;
    }, withOutline ? target : null);
  }

  // ---------------------------------------------------------------- planner
  // Two workers: one for the page's demo shapes, one for the playground, so the
  // playground never waits behind the demos. A playground job still running when
  // a newer one arrives is stopped (worker terminated), not finished for nothing.
  const pending = new Map();
  let seq = 0;
  function makeWorker() {
    try { const w = new Worker('assets/worker.js'); w.onmessage = ev => deliver(ev.data); return w; } catch (e) { return null; }
  }
  const workers = { demo: makeWorker(), pad: makeWorker() };
  let padBusy = null;   // id of the playground job the pad worker is on
  function plan(job, onMsg, lane = 'demo') {
    const id = ++seq;
    pending.set(id, onMsg);
    if (lane === 'pad' && workers.pad) {
      if (padBusy !== null) { workers.pad.terminate(); pending.delete(padBusy); workers.pad = makeWorker(); }
      padBusy = id;
    }
    const w = workers[lane];
    if (w) { w.postMessage(Object.assign({ id }, job)); return id; }
    // Fallback (for example when opened from file://): run on the main thread.
    setTimeout(() => runInline(Object.assign({ id }, job)), 20);
    return id;
  }
  function runInline({ id, target, preset, err }) {
    const p = TL.PRESETS[preset], sim = new TL.Twin(p);
    const lab = new TL.Twin(Object.assign({}, p, { gain: p.gain * (1 + (err.gain || 0)), core: p.core * (1 + (err.blur || 0)), dx: p.dx + (err.dx || 0), dy: p.dy + (err.dy || 0) }));
    const t = Float64Array.from(target);
    const ev = (dose, ms) => { const e = lab.forward(dose), pr = lab.develop(e); let s = 0; for (const v of dose) s += v; return { dose, exposure: e, print: pr, iou: TL.iou(pr, t), meanDose: s / dose.length, ms }; };
    let t0 = performance.now();
    const h = TL.hostPhysics(sim, t); deliver({ id, kind: 'host', ...ev(h, performance.now() - t0) });
    t0 = performance.now();
    const r = TL.marginSolve(sim, t); deliver({ id, kind: 'ours', iterations: r.iterations, ...ev(r.dose, performance.now() - t0) });
  }
  function deliver(m) {
    const cb = pending.get(m.id); if (cb) cb(m);
    if (m.kind === 'ours') { pending.delete(m.id); if (m.id === padBusy) padBusy = null; }
  }

  // ---------------------------------------------------------------- model strip
  (function heroStrip() {
    const cvs = $$('.steps canvas');
    const btns = $$('.strip .toggle button');
    const target = TL.geometry('bowtie', 11);
    const plans = {};
    let shown = 'ours';
    cvs.forEach(c => { c.width = c.height = 240; });
    drawTarget(cvs[0], target);
    [1, 2, 3].forEach(i => paint(cvs[i], () => C.bg));
    function show(which) {
      shown = which;
      btns.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.plan === which)));
      const m = plans[which];
      if (!m) return;
      drawDose(cvs[1], m.dose);
      drawExposure(cvs[2], m.exposure);
      drawPrint(cvs[3], m.print, target);
    }
    btns.forEach(b => b.addEventListener('click', () => show(b.dataset.plan)));
    plan({ target: Array.from(target), preset: 'SEM PMMA/Si', err: {} }, m => {
      if (m.kind === 'progress') { if (shown === 'ours') drawDose(cvs[1], m.dose); return; }
      plans[m.kind] = m;
      $(m.kind === 'host' ? '#v-host' : '#v-ours').firstChild.textContent = m.iou.toFixed(3);
      if (m.kind === shown) show(shown);
    });
  })();

  // ---------------------------------------------------------------- playground
  const pad = $('#pad'), padCtx = pad.getContext('2d');
  pad.width = pad.height = 400;
  let target = new Float64Array(N * N);
  const history = [];
  let tool = 'draw';
  const brush = $('#brush');
  brush.addEventListener('input', () => { $('#brush-out').textContent = brush.value; });

  function renderPad() {
    paint(pad, i => target[i] > 0.5 ? C.ink : ((i % N) % 20 === 0 || Math.floor(i / N) % 20 === 0) ? C.grid : C.bg);
    let c = 0; for (const v of target) c += v > 0.5; $('#px-count').textContent = `${c} px exposed`;
  }
  function pushHistory() { history.push(target.slice()); if (history.length > 40) history.shift(); }
  function setTarget(t, record = true) { if (record) pushHistory(); target = Float64Array.from(t); renderPad(); schedule(0); }

  function stamp(cx, cy) {
    const r = brush.value / 2, v = tool === 'draw' ? 1 : 0;
    for (let y = Math.floor(cy - r); y <= Math.ceil(cy + r); y++) for (let x = Math.floor(cx - r); x <= Math.ceil(cx + r); x++) {
      if (x < 0 || y < 0 || x >= N || y >= N) continue;
      if ((x + 0.5 - cx) ** 2 + (y + 0.5 - cy) ** 2 <= r * r + 0.25) target[y * N + x] = v;
    }
  }
  let drawing = false, last = null;
  function cell(ev) { const b = pad.getBoundingClientRect(); return [(ev.clientX - b.left) / b.width * N, (ev.clientY - b.top) / b.height * N]; }
  pad.addEventListener('pointerdown', ev => { drawing = true; pad.setPointerCapture(ev.pointerId); pushHistory(); last = cell(ev); stamp(...last); renderPad(); });
  pad.addEventListener('pointermove', ev => {
    if (!drawing) return;
    const p = cell(ev), d = Math.hypot(p[0] - last[0], p[1] - last[1]), steps = Math.max(1, Math.ceil(d * 2));
    for (let s = 1; s <= steps; s++) stamp(last[0] + (p[0] - last[0]) * s / steps, last[1] + (p[1] - last[1]) * s / steps);
    last = p; renderPad();
  });
  const end = () => { if (drawing) { drawing = false; schedule(150); } };
  pad.addEventListener('pointerup', end); pad.addEventListener('pointercancel', end);

  $$('[data-tool]').forEach(b => b.addEventListener('click', () => { tool = b.dataset.tool; $$('[data-tool]').forEach(x => x.setAttribute('aria-pressed', String(x === b))); }));
  $('#clear').addEventListener('click', () => setTarget(new Float64Array(N * N)));
  $('#invert').addEventListener('click', () => setTarget(target.map(v => 1 - v)));
  $('#undo').addEventListener('click', () => { if (history.length) setTarget(history.pop(), false); });

  function extraShape(kind, seed) {
    const R = (() => { let s = seed * 2654435761 >>> 0 || 1; return () => (s = (s * 1664525 + 1013904223) >>> 0) / 4294967296; })();
    const m = new Float64Array(N * N), pitch = 0.5;
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
      const x = (i - (N - 1) / 2) * pitch, y = (j - (N - 1) / 2) * pitch;
      let on = false;
      if (kind === 'spiral') {
        const r = Math.hypot(x, y), a = Math.atan2(y, x), pitchR = 4.2 + R() * 0;
        const turn = (r - 1.2 - pitchR * (a + Math.PI) / (2 * Math.PI)) / pitchR;
        on = r > 1.2 && r < 15 && Math.abs(turn - Math.round(turn)) < 0.28;
      } else if (kind === 'cross') {
        const P = 10, gx = Math.abs(x - P * Math.round(x / P)), gy = Math.abs(y - P * Math.round(y / P));
        on = (gx < 1.1 && gy < 3.6) || (gy < 1.1 && gx < 3.6);
        on = on && Math.abs(x) < 15.6 && Math.abs(y) < 15.6;
      }
      m[j * N + i] = on ? 1 : 0;
    }
    return m;
  }
  let presetSeed = 1;
  $$('#presets [data-preset]').forEach(b => b.addEventListener('click', () => {
    const k = b.dataset.preset; presetSeed++;
    setTarget(k === 'spiral' || k === 'cross' ? extraShape(k, presetSeed) : TL.geometry(k, presetSeed));
  }));

  function fromCanvas(src, invertIfMostlyWhite) {
    const ctx = src.getContext('2d'), d = ctx.getImageData(0, 0, N, N).data, t = new Float64Array(N * N);
    let on = 0;
    for (let i = 0; i < N * N; i++) { const a = d[4 * i + 3] / 255, l = (0.299 * d[4 * i] + 0.587 * d[4 * i + 1] + 0.114 * d[4 * i + 2]) * a; t[i] = l > 128 ? 1 : 0; on += t[i]; }
    if (invertIfMostlyWhite && on > N * N / 2) for (let i = 0; i < t.length; i++) t[i] = 1 - t[i];
    return t;
  }
  function textShape(str) {
    const c = Object.assign(document.createElement('canvas'), { width: N, height: N }), ctx = c.getContext('2d');
    ctx.fillStyle = '#000'; ctx.fillRect(0, 0, N, N);
    let size = 40;
    ctx.font = `700 ${size}px Manrope, Inter, sans-serif`;
    const w = ctx.measureText(str).width;
    size = Math.min(40, Math.floor(size * 64 / Math.max(w, 1)));
    ctx.font = `700 ${size}px Manrope, Inter, sans-serif`;
    ctx.fillStyle = '#fff'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText(str, N / 2, N / 2 + 1);
    return fromCanvas(c, false);
  }
  const textGo = () => { const s = $('#text').value.trim(); if (s) setTarget(textShape(s)); };
  $('#text-go').addEventListener('click', textGo);
  $('#text').addEventListener('keydown', e => { if (e.key === 'Enter') textGo(); });
  $('#upload').addEventListener('change', e => {
    const f = e.target.files[0]; if (!f) return;
    const img = new Image();
    img.onload = () => {
      const c = Object.assign(document.createElement('canvas'), { width: N, height: N }), ctx = c.getContext('2d');
      ctx.fillStyle = '#000'; ctx.fillRect(0, 0, N, N);
      const s = Math.min(N / img.width, N / img.height), w = img.width * s, h = img.height * s;
      ctx.drawImage(img, (N - w) / 2, (N - h) / 2, w, h);
      setTarget(fromCanvas(c, true));
      URL.revokeObjectURL(img.src);
    };
    img.src = URL.createObjectURL(f);
    e.target.value = '';
  });

  // lab errors
  const errInputs = { gain: $('#e-gain'), blur: $('#e-blur'), dx: $('#e-dx') };
  function errs() { return { gain: errInputs.gain.value / 100, blur: errInputs.blur.value / 100, dx: +errInputs.dx.value, dy: 0 }; }
  function errLabels() {
    const g = +errInputs.gain.value, b = +errInputs.blur.value, d = +errInputs.dx.value;
    errInputs.gain.nextElementSibling.textContent = `${g > 0 ? '+' : ''}${g} %`;
    errInputs.blur.nextElementSibling.textContent = `+${b} %`;
    errInputs.dx.nextElementSibling.textContent = `${d > 0 ? '+' : ''}${d} px`;
  }
  Object.values(errInputs).forEach(el => { el.addEventListener('input', errLabels); el.addEventListener('change', () => schedule(0)); });
  $('#e-reset').addEventListener('click', () => { errInputs.gain.value = 0; errInputs.blur.value = 0; errInputs.dx.value = 0; errLabels(); schedule(0); });
  $('#process').addEventListener('change', () => schedule(0));

  // results panels
  const panels = { host: $('#res-host'), ours: $('#res-ours') };
  Object.values(panels).forEach(p => $$('canvas', p).forEach(c => { c.width = c.height = 320; }));
  let lastOurs = null, currentId = 0, timer = null;
  function schedule(delay) { clearTimeout(timer); timer = setTimeout(run, delay); }
  function anyOn() { for (const v of target) if (v > 0.5) return true; return false; }
  function run() {
    if (!anyOn()) {
      Object.values(panels).forEach(p => { $$('canvas', p).forEach(c => paint(c, () => C.bg)); $('.iou', p).firstChild.textContent = '–'; $('.meta', p).textContent = 'Draw something to plan a dose.'; });
      return;
    }
    const t = target.slice(), err = errs(), lab = err.gain || err.blur || err.dx;
    Object.values(panels).forEach(p => p.classList.add('working'));
    currentId = plan({ target: Array.from(t), preset: $('#process').value, err }, m => {
      if (m.id !== currentId) return;
      const p = m.kind === 'progress' ? panels.ours : panels[m.kind];
      const [doseCv, printCv] = $$('canvas', p);
      drawDose(doseCv, m.dose, t);
      drawPrint(printCv, m.print, t);
      if (m.kind === 'progress') {
        $('.iou', p).firstChild.textContent = m.iou.toFixed(3);
        $('.meta', p).innerHTML = `mean dose ${m.meanDose.toFixed(2)}<br>refining… iteration ${m.it} of up to 200`;
        return;
      }
      p.classList.remove('working');
      $('.iou', p).firstChild.textContent = m.iou.toFixed(3);
      $('.meta', p).innerHTML = `mean dose ${m.meanDose.toFixed(2)}<br>${m.ms < 1000 ? Math.round(m.ms) + ' ms' : (m.ms / 1000).toFixed(1) + ' s'} in your browser${m.iterations ? ` · ${m.iterations} iterations` : ''}${lab ? '<br>printed with lab errors' : ''}`;
      if (m.kind === 'ours') lastOurs = m.dose;
    }, 'pad');
  }
  errLabels();
  setTarget(textShape('MIC'), false);

  function download(name, blob) { const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: name }); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000); }
  $('#dl-csv').addEventListener('click', () => {
    if (!lastOurs) return;
    const rows = []; for (let y = 0; y < N; y++) rows.push(Array.from(lastOurs.slice(y * N, y * N + N), v => v.toFixed(4)).join(','));
    download('twinlitho_dose.csv', new Blob([rows.join('\n') + '\n'], { type: 'text/csv' }));
  });
  $('#dl-png').addEventListener('click', () => {
    const c = Object.assign(document.createElement('canvas'), { width: N, height: N });
    paint(c, i => target[i] > 0.5 ? [255, 255, 255] : [0, 0, 0]);
    c.toBlob(b => download('my_shape.png', b));
  });


  // ---------------------------------------------------------------- hero: the beam writes
  (function beamWriter() {
    const cv = $('#beam'), ctx = cv.getContext('2d');
    const W = 960, S = W / N;
    cv.width = cv.height = W;
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const SHAPES = [
      ['bowtie', TL.geometry('bowtie', 11)],
      ['letters "MIC"', textShape('MIC')],
      ['spiral', extraShape('spiral', 3)],
      ['rings', TL.geometry('rings', 5)],
    ];
    const plans = SHAPES.map(() => ({}));
    let which = 'ours', idx = 0, t0 = performance.now(), visible = true;
    const D = [2600, 1300, 1200, 2400]; // write, blur, develop, hold
    const btns = $$('.field .toggle button');
    btns.forEach(b => b.addEventListener('click', () => {
      which = b.dataset.plan;
      btns.forEach(x => x.setAttribute('aria-pressed', String(x === b)));
      t0 = performance.now();
    }));
    SHAPES.forEach(([, t], k) => plan({ target: Array.from(t), preset: 'SEM PMMA/Si', err: {} }, m => {
      if (m.kind === 'progress') return;
      plans[k][m.kind] = { dose: m.dose, exposure: m.exposure, print: m.print, iou: m.iou, doseImg: img80(i => LUT[Math.min(255, Math.round(m.dose[i] / CAP * 255))]), expImg: img80(i => LUT[Math.min(255, Math.round(Math.min(m.exposure[i], 2) / 2 * 255))]) };
    }));
    function img80(colorAt) {
      const c = Object.assign(document.createElement('canvas'), { width: N, height: N }), x = c.getContext('2d'), im = x.createImageData(N, N);
      for (let i = 0; i < N * N; i++) { const k = colorAt(i); im.data[4 * i] = k[0]; im.data[4 * i + 1] = k[1]; im.data[4 * i + 2] = k[2]; im.data[4 * i + 3] = 255; }
      x.putImageData(im, 0, 0); return c;
    }
    const devCanvas = Object.assign(document.createElement('canvas'), { width: N, height: N });
    const devCtx = devCanvas.getContext('2d'), devIm = devCtx.createImageData(N, N);
    function outline(t, alpha) {
      ctx.strokeStyle = `rgba(238,243,248,${alpha})`; ctx.lineWidth = 2; ctx.beginPath();
      for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
        const v = t[y * N + x] > 0.5;
        if (x < N - 1 && v !== (t[y * N + x + 1] > 0.5)) { ctx.moveTo((x + 1) * S, y * S); ctx.lineTo((x + 1) * S, (y + 1) * S); }
        if (y < N - 1 && v !== (t[(y + 1) * N + x] > 0.5)) { ctx.moveTo(x * S, (y + 1) * S); ctx.lineTo((x + 1) * S, (y + 1) * S); }
      }
      ctx.stroke();
    }
    function grid() {
      ctx.fillStyle = '#02050a'; ctx.fillRect(0, 0, W, W);
      ctx.strokeStyle = 'rgba(255,255,255,0.045)'; ctx.lineWidth = 1; ctx.beginPath();
      for (let k = 0; k <= N; k += 10) { ctx.moveTo(k * S + .5, 0); ctx.lineTo(k * S + .5, W); ctx.moveTo(0, k * S + .5); ctx.lineTo(W, k * S + .5); }
      ctx.stroke();
    }
    function beamAt(x, y) {
      const g = ctx.createRadialGradient(x, y, 0, x, y, 70);
      g.addColorStop(0, 'rgba(220,245,255,0.95)'); g.addColorStop(0.08, 'rgba(92,210,255,0.8)'); g.addColorStop(0.35, 'rgba(29,143,214,0.25)'); g.addColorStop(1, 'rgba(29,143,214,0)');
      ctx.fillStyle = g; ctx.fillRect(x - 70, y - 70, 140, 140);
      const col = ctx.createLinearGradient(0, 0, 0, y);
      col.addColorStop(0, 'rgba(92,210,255,0)'); col.addColorStop(1, 'rgba(92,210,255,0.35)');
      ctx.fillStyle = col; ctx.fillRect(x - 1.5, 0, 3, y);
    }
    function phaseUI(ph) { $$('.phases span').forEach((e, i) => { e.classList.toggle('on', i === ph); e.classList.toggle('done', i < ph || ph === 3); }); }
    let lastPh = -1;
    function frame(now) {
      requestAnimationFrame(frame);
      if (!visible || document.hidden) { t0 += 16; return; }
      const target = SHAPES[idx][1], P = plans[idx][which];
      grid();
      if (!P) { outline(target, 0.5); beamAt(W / 2, W / 2); $('#beam-shape').textContent = SHAPES[idx][0]; $('#beam-iou').textContent = 'planning…'; t0 = now; return; }
      let el = now - t0, ph = 0;
      if (reduce) { el = D[0] + D[1] + D[2] + 1; }
      while (ph < 4 && el > D[ph]) { el -= D[ph]; ph++; }
      if (ph >= 4) { idx = (idx + 1) % SHAPES.length; t0 = now; return; }
      const q = el / D[ph];
      if (ph !== lastPh) { phaseUI(ph); lastPh = ph; $('#beam-shape').textContent = SHAPES[idx][0]; }
      ctx.imageSmoothingEnabled = false;
      if (ph === 0) {
        const rowsF = q * N, r = Math.floor(rowsF), frac = rowsF - r;
        if (r > 0) ctx.drawImage(P.doseImg, 0, 0, N, r, 0, 0, W, r * S);
        const forward = r % 2 === 0, cols = Math.max(1, Math.round(frac * N));
        if (r < N) {
          if (forward) ctx.drawImage(P.doseImg, 0, r, cols, 1, 0, r * S, cols * S, S);
          else ctx.drawImage(P.doseImg, N - cols, r, cols, 1, (N - cols) * S, r * S, cols * S, S);
        }
        outline(target, 0.28);
        const bx = (forward ? cols : N - cols) * S, by = (r + 0.5) * S;
        beamAt(bx, by);
        $('#beam-iou').textContent = `writing ${Math.round(q * 100)} %`;
      } else if (ph === 1) {
        ctx.globalAlpha = 1 - q; ctx.drawImage(P.doseImg, 0, 0, W, W);
        ctx.globalAlpha = q; ctx.imageSmoothingEnabled = true; ctx.drawImage(P.expImg, 0, 0, W, W);
        ctx.globalAlpha = 1; outline(target, 0.28);
        $('#beam-iou').textContent = 'exposure';
      } else {
        const thr = ph === 2 ? 2 - q : 1, d = devIm.data;
        for (let i = 0; i < N * N; i++) {
          const e = P.exposure[i], t = target[i] > 0.5, on = e > thr;
          let c;
          if (on && t) c = C.ok; else if (on) c = C.extra; else if (t && thr <= 1.0001) c = C.miss;
          else { const k = LUT[Math.min(255, Math.round(Math.min(e, 2) / 2 * 255))]; c = [k[0] * 0.35, k[1] * 0.35, k[2] * 0.35]; }
          d[4 * i] = c[0]; d[4 * i + 1] = c[1]; d[4 * i + 2] = c[2]; d[4 * i + 3] = 255;
        }
        devCtx.putImageData(devIm, 0, 0);
        ctx.imageSmoothingEnabled = false; ctx.drawImage(devCanvas, 0, 0, W, W);
        outline(target, 0.7);
        if (ph === 2) {
          ctx.shadowColor = '#5cd2ff'; ctx.shadowBlur = 24 * (1 - q);
          $('#beam-iou').textContent = `developing · E > ${thr.toFixed(2)}`;
          ctx.shadowBlur = 0;
        } else {
          $('#beam-iou').textContent = `IoU ${P.iou.toFixed(3)}`;
        }
      }
    }
    new IntersectionObserver(es => { visible = es[0].isIntersecting; }).observe(cv);
    requestAnimationFrame(frame);
  })();

  // ---------------------------------------------------------------- result charts
  // Mean IoU from results/benchmark.csv (Python, host protocol).
  const METHODS = [
    ['Uniform dose', 'host', [0.129, 0.652, 0.003]],
    ['Physics, 35 steps', 'host', [0.320, 0.795, 0.082]],
    ['Ridge ML', 'host', [0.207, 0.794, 0.097]],
    ['Ridge ML + 5 steps', 'host', [0.240, 0.762, 0.069]],
    ['Margin solver', 'ours', [0.928, 0.979, 0.198]],
    ['Physics-loss U-Net', 'ours', [0.949, 0.935, 0.222]],
    ['U-Net + 20 solver steps', 'ours', [0.954, 0.985, 0.223]],
    ['Solver + 1 calibration print', 'extra', [null, null, 0.818]],
    ['Oracle: true process known', 'extra', [null, null, 0.830]],
  ];
  const SPLITS = [
    ['Held-out layouts', '12 lines, dots and rings layouts. The host physics baseline misses 4 contours entirely; ours miss none.'],
    ['Unseen bowties', '8 layouts of a family absent from training and tuning.'],
    ['Process shift', 'Held-out layouts printed with drift, lower gain and a wider core, while planners see the nominal beam.'],
  ];
  const GROUPS = { host: 'Host', ours: 'Ours', extra: 'Ours, one extra exposure' };
  $('#multiples').innerHTML = SPLITS.map(([title, sub], k) => {
    let last = '';
    const rows = METHODS.filter(m => m[2][k] !== null).map(([name, who, v]) => {
      const head = who !== last ? `<div class="group">${GROUPS[who]}</div>` : '';
      last = who;
      return `${head}<div class="bar ${who}"><div class="name"><span>${name}</span><b>${v[k].toFixed(3)}</b></div><div class="track"><div class="fill" style="--v:${(v[k] * 100).toFixed(1)}%"></div></div></div>`;
    }).join('');
    return `<div class="chart"><h3>${title}</h3><p class="sub">${sub}</p>${rows}</div>`;
  }).join('');

  // ---------------------------------------------------------------- tabs
  $$('[data-tabs]').forEach(group => {
    const tabs = $$('[role="tab"]', group);
    function select(tab) {
      tabs.forEach(t => { const on = t === tab; t.setAttribute('aria-selected', String(on)); t.tabIndex = on ? 0 : -1; $('#' + t.getAttribute('aria-controls')).hidden = !on; });
    }
    tabs.forEach((t, i) => {
      t.addEventListener('click', () => select(t));
      t.addEventListener('keydown', e => {
        const d = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key];
        if (d) { e.preventDefault(); const n = tabs[(i + d + tabs.length) % tabs.length]; n.focus(); select(n); }
      });
    });
  });
  $$('.copy').forEach(b => b.addEventListener('click', async () => {
    const pre = b.closest('.code').querySelector('pre');
    const text = pre.innerText.split('\n').map(l => l.replace(/\s+#.*$/, '')).join('\n').trim();
    try { await navigator.clipboard.writeText(text); b.textContent = 'Copied'; } catch (e) { b.textContent = 'Select and copy'; }
    setTimeout(() => { b.textContent = 'Copy'; }, 1500);
  }));

  // ---------------------------------------------------------------- video
  const vid = $('#vid'), player = $('#player');
  const src = vid.querySelector('source');
  const missing = () => { player.classList.add('missing'); const d = $('#dl-video'); if (d) d.hidden = true; };
  src.addEventListener('error', missing);
  vid.addEventListener('error', missing);
  // The source may have failed before this script ran.
  if (vid.networkState === HTMLMediaElement.NETWORK_NO_SOURCE || vid.error) missing();
  $$('#chapters button').forEach(b => b.addEventListener('click', () => {
    if (player.classList.contains('missing')) return;
    vid.currentTime = +b.dataset.t; vid.play();
  }));
  vid.addEventListener('timeupdate', () => {
    const t = vid.currentTime, bs = $$('#chapters button');
    bs.forEach((b, i) => {
      const a = +b.dataset.t, z = i + 1 < bs.length ? +bs[i + 1].dataset.t : (vid.duration || 120);
      b.style.setProperty('--p', `${Math.max(0, Math.min(1, (t - a) / (z - a))) * 100}%`);
    });
  });

  // ---------------------------------------------------------------- nav highlight
  const links = $$('.top nav a');
  const io = new IntersectionObserver(entries => {
    entries.forEach(e => { if (e.isIntersecting) links.forEach(a => a.classList.toggle('on', a.getAttribute('href') === '#' + e.target.id)); });
  }, { rootMargin: '-40% 0px -55% 0px' });
  $$('main section[id]').forEach(s => io.observe(s));
})();
