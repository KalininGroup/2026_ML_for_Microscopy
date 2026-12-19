// One overview for images that look the same, at #/series/IMAGE: it opens by itself after the person accepted that image. The tool says which ones belong to it
// (upnext.py), and takes them only together with it. Each is shown with its best mask and a tick, and only what was on the screen is accepted
const AT_ONCE = 5;  // beside the accepted one. So each mask is large enough to judge on a laptop. The next ones come after the button
const LATER = 'N';  // not a letter that answers or decides anywhere (test_app.py)
let beside = null;  // the images on the screen, as they were when it was drawn: {lead, all: [{c, files, judge, on, drawn}]}

const offer = () => { const s = RUN?.series; return s && CASES[s.case] && s.like.every((id) => CASES[id]) ? s : null; };
// "Not now" holds for the scene: no other image of it opens this screen again. A line in the inbox still leads to it
const opens = (c) => { const s = offer(); return s?.case === c.id && !s.later; };
const same = (n) => (n === 1 ? '1 more image looks the same' : `${n} more images look the same`);
const seriesLink = (id) => `#/series/${encodeURIComponent(id)}`;
// Something about them is not as it was on the screen: then it is drawn again
const moved = () => !beside || said(beside.lead).outcome !== 'accept' || beside.all.some((x) => x.files !== x.c.files || x.judge !== x.c.judge || said(x.c).outcome);

function seriesView(lead) {
  press.shown = performance.now();
  const s = offer(), go = () => { const next = !tour.on && nextUp(); location.hash = next ? `#/case/${encodeURIComponent(next.id)}/check` : '#/'; };
  if (!lead || s?.case !== lead.id) { beside = null; return location.replace('#/'); }
  const off = new Set((beside?.lead === lead ? beside.all : []).filter((x) => !x.on).map((x) => x.c.id));
  const all = s.like.slice(0, AT_ONCE).map((id) => CASES[id]).map((c) => ({ c, files: c.files, judge: c.judge, on: !off.has(c.id), drawn: false })), mine = beside = { lead, all };
  const tiles = all.length + 1, cols = tiles === 4 ? 2 : Math.min(tiles, 3);
  const colours = `<div class="colours">${lead.classes.slice(1).map((n, i) => `<span class="key" style="--c:var(--class-${lead.classes.length > 2 ? i + 1 : 'single'})">${esc(n)}</span>`).join('')}</div>`;
  const tile = (c, i) => `<li data-n="${i}"><button class="enlarge" aria-label="Enlarge ${esc(c.id)}"><canvas width="${c.size[0]}" height="${c.size[1]}" style="aspect-ratio:${c.size[0]} / ${c.size[1]}"></canvas></button>
    ${i < 0 ? `<p><b>${named(c.id)}</b><span>Accepted</span></p>` : `<label><input type="checkbox" ${all[i].on ? 'checked' : ''} disabled><b>${named(c.id)}</b><span></span></label>`}</li>`;
  $('#app').innerHTML = `${notice()}
  <header class="top">${brand()}<a class="btn quiet" href="#/">${icon('back')}All images</a><span class="grow">${noteHtml()}</span><span class="hide-small">${docsLink('#checking-images/images-that-look-the-same')}</span></header>
  <main class="series" style="--cols:${cols};--rows:${Math.ceil(tiles / cols)};--ar:${lead.size[0] / lead.size[1]}">
    <div class="queue-head"><div><h1>${same(s.like.length)}</h1><p>Untick ${s.like.length === 1 ? 'it if the mask looks' : 'the masks that look'} wrong. You check ${s.like.length === 1 ? 'it' : 'those'} later.${s.like.length > all.length ? ` These are the first ${all.length}.` : ''}</p></div>${colours}</div>
    <ol>${[lead, ...all.map((x) => x.c)].map((c, i) => tile(c, i - 1)).join('')}</ol>
    <div class="series-foot"><button class="btn main big" id="take" disabled></button><button class="btn big" id="bare">Hold for the plain images <kbd>P</kbd></button><button class="btn quiet big" id="not-now">Not now <kbd>N</kbd></button></div>
  </main><dialog id="large"><canvas></canvas><div><label><input type="checkbox"><b></b><span></span></label><p></p>${colours}<button class="btn" id="smaller">Close <kbd>Esc</kbd></button></div></dialog>`;
  let seen = false;  // all of them are on the screen
  const large = $('#large'), kept = new Map(), here = () => beside === mine && $('#take'), box = (i) => $(`[data-n="${i}"] input`);
  const says = (x) => (x.bad ? 'Could not be loaded' : x.on ? '' : 'Check it later');
  function ticks() {
    const n = all.filter((x) => x.on).length;
    all.forEach((x, i) => { box(i).checked = x.on; box(i).disabled = !x.drawn || !seen; $(`[data-n="${i}"] label > span`).textContent = says(x); });
    $('#take').textContent = n ? `Accept ${n === 1 ? 'this one' : `these ${n}`}` : 'Check them one by one'; $('#take').disabled = !seen;
    const x = all[large.dataset.n]; if (x) { $('input', large).checked = x.on; $('label > span', large).textContent = says(x); }
  }
  const paint = (canvas, { c, img, data }, plain) => {
    const [W, H] = c.size, g = canvas.getContext('2d'); g.drawImage(img, 0, 0, W, H); if (plain) return;
    const px = new ImageData(W, H), v = data[c.order[0]], k = (i) => v[i] & 15;
    for (let i = 0; i < W * H; i++) {
      const n = k(i); if (!n) continue;
      [px.data[i * 4], px.data[i * 4 + 1], px.data[i * 4 + 2]] = c.classes.length > 2 ? CLASS_RGB[n] : SINGLE;
      px.data[i * 4 + 3] = (i % W < W - 1 && k(i + 1) !== n) || (i + W < W * H && k(i + W) !== n) ? 255 : dotted(c, n, i % W, Math.floor(i / W)) ? 210 : 96;
    }
    const t = new OffscreenCanvas(W, H); t.getContext('2d').putImageData(px, 0, 0); g.drawImage(t, 0, 0);
  };
  const bare = (plain) => { kept.forEach((k, i) => paint($(`[data-n="${i}"] canvas`), k, plain)); if (large.open) paint($('canvas', large), kept.get(+large.dataset.n), plain); };
  Promise.all([lead, ...all.map((x) => x.c)].map(async (c, n) => {
    const i = n - 1, x = all[i], img = new Image(); img.src = picture(c, 'webp');
    try { const [data] = await Promise.all([maskData(c), img.decode()]); if (!here()) return; kept.set(i, { c, img, data }); paint($(`[data-n="${i}"] canvas`), kept.get(i)); if (x) x.drawn = true; }
    catch { if (!here()) return; if (x) { x.bad = true; x.on = false; } }  // nobody saw it, so it waits
    ticks();
  })).then(() => requestAnimationFrame(() => requestAnimationFrame(() => {  // the second one comes when the first picture of it all is on the screen. On a slow computer that can be long after the drawing
    if (here()) { seen = true; press.shown = performance.now(); ticks(); if (document.activeElement === document.body) box(0)?.focus({ preventScroll: true }); }  // so the keyboard begins here, and not at the top of the page
  })));
  all.forEach((x, i) => (box(i).onchange = (e) => { if (meant()) x.on = e.target.checked; ticks(); }));
  document.querySelectorAll('.enlarge').forEach((b) => (b.onclick = () => {
    const i = +b.closest('li').dataset.n, k = kept.get(i); if (!k || !seen || !meant()) return;  // the second click of a double click on Accept lands here
    large.dataset.n = i; Object.assign($('canvas', large), { width: k.c.size[0], height: k.c.size[1] }).style.setProperty('--ar', k.c.size[0] / k.c.size[1]); paint($('canvas', large), k);
    $('b', large).innerHTML = named(k.c.id); $('label', large).hidden = i < 0; $('p', large).innerHTML = i < 0 ? `<b>${named(k.c.id)}</b> Accepted` : ''; ticks(); large.showModal();
  }));
  $('input', large).onchange = (e) => { all[large.dataset.n].on = e.target.checked; ticks(); };
  large.onclick = (e) => { if (e.target === large || e.target.closest('canvas, #smaller')) large.close(); };
  $('#not-now').onclick = async () => { if (meant() && await tell([{ kind: 'later', cases: [lead.id, ...s.like] }])) go(); };
  Object.assign($('#bare'), { onpointerdown: () => bare(true), onpointerup: () => bare(false), onpointerleave: () => bare(false) });
  // No key accepts here: whoever goes through the images with Y, Y, Y would take a whole series unseen
  keys = (e) => { const k = e.key.toUpperCase(); if (e.repeat || e.metaKey || e.ctrlKey || e.altKey) return; if (k === ANSWERS.plain) bare(true); else if (k === LATER && !large.open) $('#not-now').click(); };
  ups = (e) => { if (e.key.toUpperCase() === ANSWERS.plain) bare(false); };
  $('#take').onclick = async () => {
    if (!meant() || moved()) return;
    const line = (x, more) => ({ kind: 'decision', case: x.c.id, files: x.files, judge: x.judge, outcome: null, mask: null, next_step: '', saw: null, ...more }), yes = all.filter((x) => x.on && x.drawn);
    if (!await tell(all.map((x) => line(x, { like: lead.id, ...(yes.includes(x) && { outcome: 'accept', mask: x.c.order[0] + 1 }) })))) return here() && render();
    note = yes.length ? { text: `${plural(yes.length, 'mask')} accepted.`, label: 'Undo', act: async () => { if (await tell(yes.map((x) => line(x, { saw: 'accept' })))) render(); } } : null;
    beside = null;
    if (offer()?.case === lead.id) render(); else go();
  };
  ticks(); wireNote();
}
