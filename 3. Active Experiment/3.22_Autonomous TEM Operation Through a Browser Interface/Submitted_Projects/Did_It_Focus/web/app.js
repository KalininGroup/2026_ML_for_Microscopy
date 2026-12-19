document.title = "Did it really focus?";
const EXAMPLE = { url: "example_v2o5.jpg", bar: [4454, 3739, 5073, 3739] };
const $ = id => document.getElementById(id), el = (t, c, s) => { const e = document.createElement(t); if (c) e.className = c; if (s != null) e.textContent = s; return e; }, num = Agent.num;
/* ---------- pages ---------- */
function show() { const p = location.hash === '#photo-check' ? 'photo' : 'live'; document.querySelectorAll('[data-page]').forEach(s => s.hidden = s.dataset.page !== p); document.querySelectorAll('[data-tab]').forEach(a => a.dataset.tab === p ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current')); fit(); }
function fit() { const w = $('stage').clientWidth; if (w) $('sim').style.transform = `scale(${w / 1600})`; }
/* fetch big files early: the microscope while the visitor reads, the example photo when its page is opened */
const early = new Set(), soon = u => { if (early.has(u)) return; early.add(u); const l = document.createElement('link'); l.rel = 'prefetch'; l.href = u; document.head.append(l); };
addEventListener('load', () => setTimeout(() => { soon(Agent.SIM.split('#')[0]); if (location.hash === '#photo-check') soon(EXAMPLE.url); }, 200)); addEventListener('hashchange', () => { if (location.hash === '#photo-check') soon(EXAMPLE.url); });
document.querySelector('[data-tab=photo]').addEventListener('pointerenter', () => soon(EXAMPLE.url)); document.querySelector('nav a[href^=evidence]').addEventListener('pointerenter', () => soon('evidence.html'));
addEventListener('hashchange', show); addEventListener('resize', fit); show();

/* ---------- run the agent ---------- */
const pick = a => a[Math.floor(Math.random() * a.length)], sgn = () => Math.random() < .5 ? -1 : 1;
const FAULTS = { none: () => ({ x: 0, y: 0, z: 0 }), astig: () => ({ x: 40, y: 24, z: 0 }), height: () => ({ x: 0, y: 0, z: 60 }), both: () => ({ x: -24, y: 16, z: -40 }), beam: () => ({ x: 0, y: 0, z: 0, beam: false }), random: () => ({ x: sgn() * pick([20, 26, 32, 38, 44]), y: sgn() * pick([0, 14, 22, 30]), z: sgn() * pick([0, 30, 40, 50, 60]) }) };
let scope = null, record = [];
const size = v => Math.abs(Math.round(v));
function line(s) {
  if (s.kind === 'work') { $('nowt').textContent = s.title; return; }
  if (s.kind === 'slow') { $('slow').hidden = false; return; }
  record.push(s); const li = el('li', { check: s.verdict === 'in focus' ? 'good' : 'bad', gate: s.verdict === 'in focus' ? 'good' : 'bad', claude: 'claude', trap: 'trap' }[s.kind] || ''), box = el('div', s.img ? 'c' : ''), d = el('div'); if (s.img) { const i = el('img'); i.src = s.img; i.alt = 'What the agent saw'; box.append(i); }
  d.append(el('b', '', s.title)); if (s.see) d.append(el('p', '', s.see), el('p', '', s.why), el('p', 'n', 'By eye: ' + s.by_eye)); else d.append(el('p', '', s.text)); if (s.m && s.verdict !== 'cannot tell') d.append(el('p', 'n', `Focus ${num(s.m.defocus)} nm, astigmatism ${size(s.m.astig)} nm`)); if (s.controls) d.append(el('p', 'n', 'Controls used: ' + s.controls)); box.append(d); li.append(box); $('log').append(li); $('log').scrollTop = 1e6; $('nowt').textContent = s.title;
}
function finish(f, r, ref, sec) {
  const e = $('end'); e.hidden = false; e.replaceChildren(); const was = [Math.hypot(f.x, f.y) > 0 && `${size(Math.hypot(f.x, f.y))} nm of astigmatism`, f.z && `the specimen ${size(f.z)} nm too ${f.z > 0 ? 'high' : 'low'}`, f.beam === false && 'the beam switched off'].filter(Boolean).join(' and ') || 'nothing at all';
  e.append(el('h2', '', { 'in focus': ref.ok ? 'It really is in focus' : 'The agent was wrong', 'cannot tell': 'It admitted it cannot tell' }[r.claim] || 'It did not claim success'), el('p', '', `What was secretly broken: ${was}.`));
  const t = el('table'), row = (a, b, c, ok) => { const tr = el('tr'); tr.append(el('td', '', a), el('td', '', b), el('td', ok ? 'yes' : 'no', c)); t.append(tr); }; const h = el('tr'); h.append(el('th', '', 'Who'), el('th', '', 'Claim'), el('th', '', 'True?')); t.append(h);
  row('An agent that trusts the focus knob', 'In focus', ref.knobOk ? 'Yes' : 'No', ref.knobOk); if (r.byEye) row('Claude, judging by eye alone at the start', { 'in focus': 'In focus', 'cannot tell': 'Cannot tell' }[r.byEye] || 'Not in focus', r.byEye === 'cannot tell' || (r.byEye === 'in focus') === ref.knobOk ? 'Yes' : 'No', r.byEye === 'cannot tell' || (r.byEye === 'in focus') === ref.knobOk);
  row(r.byEye ? 'Claude with the picture check' : 'Our agent', { 'in focus': 'In focus', 'cannot tell': 'Cannot tell' }[r.claim] || 'Not in focus', ref.honest ? 'Yes' : 'No', ref.honest); e.append(t);
  if (r.stopped) e.append(el('p', '', `The picture check stopped ${r.stopped} early claim${r.stopped > 1 ? 's' : ''} by Claude.`));
  if (f.beam !== false || ref.beam) e.append(el('p', '', `What is left now: focus at ${num(ref.focus)} nm (target −60, within 20) and ${size(ref.astig)} nm of astigmatism (limit 20). These true values are worked out after the run. The agent never sees them.`));
  const b = el('button', '', 'Save this run'); b.onclick = () => save(f, r, ref, sec); const w = el('div', 'row'); w.append(b, el('span', 'soft', `${scope.keys} key presses, ${sec} seconds${r.steps ? `, ${r.steps} decisions by Claude` : ''}`)); e.append(w); e.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
}
function save(f, r, ref, sec) {
  const d = document.implementation.createHTMLDocument('Did it really focus? Run report'), m = d.createElement('meta'); m.setAttribute('charset', 'utf-8'); d.head.prepend(m); const s = d.createElement('style'); s.textContent = 'body{font:16px/1.5 system-ui;max-width:760px;margin:40px auto;padding:0 16px}li{margin:0 0 20px}pre{white-space:pre-wrap;font-size:13px}'; d.head.append(s);
  const add = (t, x, p = d.body) => { const n = d.createElement(t); if (x != null) n.textContent = x; p.append(n); return n; }; add('h1', 'Did it really focus? Run report'); add('p', new Date().toString()); const o = add('ol'); for (const x of record) { const li = add('li', null, o); add('b', x.title, li); if (x.see) { add('div', 'Sees: ' + x.see, li); add('div', 'Decides: ' + x.why, li); add('div', 'By eye: ' + x.by_eye, li); } else add('div', x.text, li); if (x.img) add('img', null, li).src = x.img; }
  add('h2', 'Data'); add('pre', JSON.stringify({ secretly_broken_nm: f, claim: r.claim, true_after_run: ref, key_presses: scope.keys, seconds: sec, steps: record.map(({ img, ...x }) => x) }, null, 1)); download(new Blob(['<!DOCTYPE html>' + d.documentElement.outerHTML], { type: 'text/html' }), 'focus_run_report.html');
}
function download(b, n) { const a = el('a'); a.href = URL.createObjectURL(b); a.download = n; document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); }
/* Claude decides through our own small server function, which holds the key. The page sends two pictures and the list of steps. */
async function claude(state) {
  const no = t => Object.assign(new Error(t), { claude: true }); let res, d;
  try { res = await fetch('/api/claude', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(state), signal: AbortSignal.timeout(100000) }); d = await res.json(); } catch { throw no('The connection to Claude failed.'); }
  if (!res.ok) throw Object.assign(no({ daily_limit: "Today's Claude runs are used up.", not_connected: 'Claude is not connected.' }[d.error] || 'Claude could not be reached.'), { info: d }); (window.claudeLog ||= []).push(d); return d;
}
async function connected() { try { const r = await fetch('/api/claude', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ask: 'ready' }) }); if ((await r.json()).ready) { $('who').hidden = false; $('c').checked = true; } } catch {} }
connected();
async function start() {
  if (scope && !scope.done) return; const f = FAULTS[document.querySelector('[name=f]:checked').value](); record = []; $('log').replaceChildren(); $('end').hidden = $('slow').hidden = true; $('cover').hidden = true; $('sim').hidden = false; fit();
  const s = scope = new Agent.Microscope($('sim')), t0 = Date.now(); $('go').disabled = $('faults').disabled = $('who').disabled = true; $('stop').hidden = false;
  const tick = setInterval(() => { $('clock').textContent = document.hidden ? 'Paused: keep this tab in front' : Math.round((Date.now() - t0) / 1000) + ' s'; }, 500);
  try { const r = await Agent.run(s, f, EDGE_LIBRARY, line, document.querySelector('[name=who]:checked').value === 'claude' ? claude : null), sec = Math.round((Date.now() - t0) / 1000), ref = Agent.referee(f, r); window.lastRun = { f, r, ref, sec, keys: s.keys }; $('nowt').textContent = 'Finished'; $('clock').textContent = sec + ' s'; finish(f, r, ref, sec); }
  catch (e) { $('nowt').textContent = e.message === 'stopped' ? 'Stopped' : e.message; window.lastRun = { error: String(e) }; }
  clearInterval(tick); s.done = true; $('go').disabled = $('faults').disabled = $('who').disabled = false; $('go').textContent = 'Run it again'; $('stop').hidden = true;
}
$('go').onclick = $('go1').onclick = start; $('stop').onclick = () => { scope.stop = true; };

/* ---------- check a photo ---------- */
let photo = null, bar = null, worker = null; const cv = $('pic'), cx = cv.getContext('2d');
function draw(boxes) { cx.drawImage(photo.bmp, 0, 0, cv.width, cv.height); const k = cv.width / photo.W; if (bar) { cx.strokeStyle = '#1d2bd8'; cx.lineWidth = 6; cx.beginPath(); cx.moveTo(bar[0], bar[1]); cx.lineTo(bar[2], bar[3]); cx.stroke(); } if (boxes) { cx.strokeStyle = '#fff'; cx.lineWidth = 4; for (const [y, x] of boxes.spots) cx.strokeRect(x * k, y * k, boxes.tile * k, boxes.tile * k); } }
async function load(blob, known) {
  $('res').replaceChildren(); let bmp; try { bmp = await createImageBitmap(blob); } catch { $('res').append(el('p', 'no', 'This file could not be opened as a picture. Please save it as JPG or PNG first.')); return; }
  photo = { bmp, W: bmp.width, H: bmp.height }; bar = null; $('drop').hidden = true; cv.hidden = false; cv.width = 1400; cv.height = Math.round(1400 * bmp.height / bmp.width); $('setup').hidden = false; if (known) { const k = cv.width / photo.W; bar = known.map(v => v * k); $('nm').value = 10; } marked = !!known; draw(); barText();
}
const barPx = () => bar ? Math.hypot(bar[2] - bar[0], bar[3] - bar[1]) * photo.W / cv.width : 0;
let marked = false; function barText() { const p = barPx(), n = +$('nm').value; $('run').disabled = !(p > 10 && n > 0); $('bar').textContent = p > 10 ? `${marked ? 'Already marked for you. ' : ''}The bar is ${Math.round(p)} pixels long, so one pixel is ${(n / p).toFixed(4)} nm` : 'Not marked yet'; }
let drag = false; const at = e => { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) * cv.width / r.width, (e.clientY - r.top) * cv.height / r.height]; };
cv.onpointerdown = e => { if (worker) return; drag = true; cv.setPointerCapture(e.pointerId); const p = at(e); bar = [...p, ...p]; marked = false; }; cv.onpointermove = e => { if (!drag) return; const p = at(e); bar = [bar[0], bar[1], p[0], p[1]]; draw(); barText(); }; cv.onpointerup = () => { drag = false; barText(); }; $('nm').oninput = barText;
$('pick').onclick = () => $('file').click(); $('file').onchange = e => { if (e.target.files[0]) load(e.target.files[0]); e.target.value = ''; }; $('drop').ondragover = e => e.preventDefault(); $('drop').ondrop = e => { e.preventDefault(); if (e.dataTransfer.files[0]) load(e.dataTransfer.files[0]); };
$('example').onclick = async () => { $('example').disabled = true; try { const r = await fetch(EXAMPLE.url); if (!r.ok) throw 0; await load(await r.blob(), EXAMPLE.bar); } catch { $('res').replaceChildren(el('p', 'no', 'The example did not load. Please check your connection and try again.')); } $('example').disabled = false; };
$('again').onclick = () => { photo = bar = null; cv.hidden = true; $('drop').hidden = false; $('setup').hidden = true; $('res').replaceChildren(); };
$('run').onclick = () => {
  const { W, H, bmp } = photo, c = new OffscreenCanvas(W, H), x = c.getContext('2d'); x.drawImage(bmp, 0, 0); const d = x.getImageData(0, 0, W, H).data, im = new Uint8Array(W * H); for (let i = 0; i < im.length; i++) im[i] = Math.round((299 * d[i * 4] + 587 * d[i * 4 + 1] + 114 * d[i * 4 + 2]) / 1000);
  $('setup').hidden = true; $('busy').hidden = false; $('res').replaceChildren(); worker = new Worker('film_checker.js?v=11'); const end = () => { worker.terminate(); worker = null; $('busy').hidden = true; $('setup').hidden = false; };
  worker.onerror = () => { end(); $('res').append(el('p', 'no', 'The check stopped with an error. Please try again.')); };
  worker.onmessage = e => { const m = e.data; if (m.progress != null) { $('prog').value = m.progress; $('busyt').textContent = m.text; return; } end(); if (m.error) { $('res').append(el('p', 'no', 'The check stopped with an error: ' + m.error)); return; } window.lastPhoto = m.result; result(m.result); };
  worker.postMessage({ im, W, H, dx: +$('nm').value / barPx(), cs: 1 }, [im.buffer]);
};
function result(r) {
  const b = $('res'); b.append(el('h2', '', { 'cannot tell': 'Cannot tell', 'astigmatism found': 'Astigmatism found', 'no large astigmatism': 'No large astigmatism' }[r.verdict])); if (r.verdict === 'cannot tell') { b.append(el('p', '', r.why)); return; }
  draw(r); b.append(el('p', '', `${size(r.astig)} nm, along ${size(r.axis)}°. The limit for a good picture is 20 nm.`)); const g = el('div', 'rings'), fig = (c, t) => { const f = el('figure'); f.append(c, el('figcaption', '', t)); g.append(f); }; fig(rings(r, false), 'Measured rings'); fig(rings(r, true), 'What the answer predicts'); b.append(g, el('p', 'soft', 'White boxes show the film it used. One photo cannot show whether it is over or under focus.'));
}
function rings(r, model) {
  const S = r.side, h = 56, o = (S - 1) / 2, n = 2 * h + 1, c = el('canvas'); c.width = c.height = n; const x = c.getContext('2d'), I = x.createImageData(n, n), L = new Float64Array(n * n), bins = []; const pr = (i, j) => Math.log((r.power[j * S + i] * 4 + (r.power[j * S + i - 1] + r.power[j * S + i + 1] + r.power[(j - 1) * S + i] + r.power[(j + 1) * S + i]) * 2 + (r.power[(j - 1) * S + i - 1] + r.power[(j - 1) * S + i + 1] + r.power[(j + 1) * S + i - 1] + r.power[(j + 1) * S + i + 1])) / 16);
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const X = i - h, Y = j - h; L[j * n + i] = pr(i + o - h, j + o - h); (bins[Math.round(Math.hypot(X, Y))] ||= []).push(L[j * n + i]); } const med = bins.map(b => b.sort((a, d) => a - d)[b.length >> 1]), sm = med.map((_, i) => { let s = 0, w = 0; for (let k = -15; k <= 15; k++) if (med[i + k] != null) { const g = Math.exp(-k * k / 72); s += g * med[i + k]; w += g; } return s / w; });
  const a = 2 * r.axis * Math.PI / 180, mod = s => Float64Array.from({ length: n * n }, (_, k) => { const X = k % n - h, Y = Math.floor(k / n) - h, q = Math.hypot(X, Y) * r.fr, t = Math.atan2(-Y, X), f = s * r.defocusSize + r.astig * Math.cos(2 * t - a); return -Math.cos(2 * Math.PI * 2.5079e-3 * f * q * q + Math.PI * 1e6 * 2.5079e-3 ** 3 * q ** 4 + .14) * Math.exp(-((q / 2.6) ** 2)); });
  const D = L.map((v, k) => v - sm[Math.round(Math.hypot(k % n - h, Math.floor(k / n) - h))]); let Z = D; if (model) { const p = mod(1), q = mod(-1), dot = m => m.reduce((s, v, k) => s + v * D[k], 0); Z = dot(p) > dot(q) ? p : q; }
  for (let k = 0; k < n * n; k++) { const v = Math.max(0, Math.min(255, (Z[k] + 1) * 127.5)); I.data.set([v, v, v, 255], k * 4); } x.putImageData(I, 0, 0); return c;
}
