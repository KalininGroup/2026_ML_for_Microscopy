// The public demo: the app's own page, with this script in the place of the tool. It runs before app.js and answers every call the page
// would make to server.py, from files that build.py made beforehand. What the visitor says stays in their browser.
// said(), heard() and tables() do the same as Store in mask_inbox/results.py. test_app.py ("demo") compares the two.
window.DEMO ??= (() => {  // own.js is first, when somebody opens their own folder
  const KINDS = ['lamella', 'vesicle', 'placenta'], STEP = { lamella: 300, vesicle: 1500, placenta: 1500 };  // how long one image takes in the replay
  const asked = location.search.slice(1).split('&')[0], KIND = KINDS.includes(asked) ? asked : 'lamella';
  const COPY = location.search.endsWith('&tour');  // the tour of somebody who has answers already: it runs on a set of its own, so theirs stay as they are

  /* Where things are kept. With storage blocked, the name of the window does it: that lasts as long as the tab */
  const spare = () => { try { return JSON.parse(window.name) || {}; } catch { return {}; } };
  const tab_ = { getItem: (k) => spare()[k] ?? null, setItem: (k, v) => { window.name = JSON.stringify({ ...spare(), [k]: String(v) }); }, removeItem: (k) => { const all = spare(); delete all[k]; window.name = JSON.stringify(all); } };
  const works = (name) => { try { const s = window[name]; s.setItem('demo-test', '1'); s.removeItem('demo-test'); return s; } catch { Object.defineProperty(window, name, { value: tab_, configurable: true }); return tab_; } };
  const store = works('localStorage'); works('sessionStorage');  // app.js uses this one, to start the tour after a reload
  if (KIND !== 'lamella') sessionStorage.removeItem('tour');  // it is about images that only that set has
  const key = (kind) => `demo-${kind === KIND && COPY ? 'tour' : kind}`;
  // t: when the replay began, 0 for not yet. held: how far it was when it was paused, in ms. lines: what they said, oldest first
  const fresh = () => ({ build: '', t: 0, held: null, mode: 'balanced', lines: [] });
  const load = (kind) => { try { return { ...fresh(), ...JSON.parse(store.getItem(key(kind))) }; } catch { return fresh(); } };
  const save = (kind = KIND, what = S) => { try { store.setItem(key(kind), JSON.stringify(what)); } catch { /* full: it still works until they reload */ } };
  let S = load(KIND), rev = 0, boot = Math.random().toString(36).slice(2);
  const revs = {};

  const real = window.fetch.bind(window);
  let D = null;  // the prepared results of this kind, once they are here
  const ready = real(`demo/${KIND}.json`).then((r) => { if (!r.ok) throw r; return r.json(); }).then((d) => {
    D = d;
    if (S.build !== d.build) S = { ...fresh(), build: d.build };  // answers about other results mean nothing for these
    if (/^#\/case\//.test(location.hash) && !S.t) S.t = 1;  // a link to one image: no replay first
    return d;
  });
  ready.catch(() => { document.getElementById('app').innerHTML = '<main class="start"><div><h1>The demo could not be loaded</h1><p class="lead">Check your connection and reload this page.</p></div></main>'; });

  /* The replay: the images arrive one by one, as they do when the tool runs */
  const landing = () => /^#\/start/.test(location.hash), elapsed = () => (S.held ?? (S.t ? Date.now() - S.t : 0));
  const arrived = () => Math.min(D.cases.length, Math.floor(elapsed() / STEP[KIND]));
  const going = () => D && S.held == null && arrived() < D.cases.length;
  function state(since, theirs) {
    if (!S.t && !landing()) { S.t = Date.now(); save(); }
    const n = arrived(), all = D.cases.length, here = D.cases.slice(0, n), words = said();
    here.forEach((c) => { revs[c.id] ??= ++rev; });
    const series = alike(here, words);
    if (theirs !== boot) since = 0;
    bar_();
    return { ...D.state, open: true, boot, rev, mode: S.mode,
      run: { ...D.state.run, mine: true, series, total: all, done: n, status: S.held != null && n < all ? 'paused' : n < all ? 'running' : 'finished', current: n < all && S.t ? [D.cases[n].id] : [], seconds_left: n < all ? Math.ceil((all - n) * STEP[KIND] / 1000) : null },
      cases: here.filter((c) => revs[c.id] > since).map((c) => ({ ...c, said: words[c.id] || {} })) };
  }

  // The image they accepted last, and those of the same scene that nobody has begun with: series() in results.py and leads() in upnext.py. Which ones look the same was worked out beforehand
  const decided = (c, s) => (s.outcome ? s.outcome : s.held ? 'review' : c.verdict[S.mode]);
  function alike(here, words) {
    const l = S.lines.findLast((x) => x.kind === 'decision' && x.outcome && !x.like), c = l && here.find((x) => x.id === l.case), s = c && words[c.id];
    if (!c || s.outcome !== 'accept' || s.corrected || s.like || s.mask !== c.order[0]) return null;
    const begun = new Set(S.lines.map((x) => x.case)), like = here.filter((x) => D.like[c.id]?.includes(x.id) && !begun.has(x.id) && decided(x, words[x.id] || {}) === 'review').sort((a, b) => a.masks[a.order[0]].rank_score - b.masks[b.order[0]].rank_score);
    return like.length ? { case: c.id, like: like.map((x) => x.id), later: [c, ...like].some((x) => S.later?.includes(x.id)) } : null;
  }

  /* What the person said, as Store.said() in results.py. Simpler, as the files and the judge never change here */
  const called = (c, k) => c.classes[k];
  const inWords = (c, m, p, says) => {
    const f = c.masks[m].flags[p], here = called(c, f.says), there = f.others == null ? '' : called(c, f.others), [step, deep] = c.step;
    return { slice: f.z * deep + 1, box: boxed(c, f), here, there, person: typeof says === 'number' ? called(c, says) : { mask: here, others: there || `not ${here}`, else: 'a mix, or something else', unsure: 'not sure' }[says] };
  };
  const boxed = (c, f) => f.box.map((v, i) => Math.min(v * c.step[0], c.raw[i % 2]));
  const content = (c, m) => c.files.split('-')[1].split('.')[m].slice(0, 12);  // two sources may have sent the same mask
  function said() {
    const out = {}, found = {};
    for (const l of S.lines) {
      const c = D.cases.find((x) => x.id === l.case); if (!c) continue;
      const s = (out[c.id] ??= { flags: {} });
      if (l.kind === 'answer') {
        const at = `${l.mask - 1}:${l.place - 1}`;
        delete s.flags[at]; if (l.says != null) s.flags[at] = l.says;
        (found[c.id] ??= {})[at] = ['others', 'else'].includes(l.says) || (typeof l.says === 'number' && l.says !== c.masks[l.mask - 1].flags[l.place - 1].says);
      } else if (l.kind === 'spot') { s.spots ??= {}; delete s.spots[l.spot]; if (l.says != null) s.spots[l.spot] = { ...l.shape, says: l.says }; } else s.last = l;
    }
    for (const [id, s] of Object.entries(out)) {
      const c = D.cases.find((x) => x.id === id), first = c.order?.[0], { last } = s; delete s.last;
      if (s.spots && !Object.keys(s.spots).length) delete s.spots;
      if (last?.outcome) {
        Object.assign(s, { outcome: last.outcome, next: last.next_step || '' }, last.mask == null ? {} : { mask: last.mask - 1 }, last.like ? { like: last.like } : {});
        if (last.corrected) s.corrected = { file: `corrected/${c.masks[last.mask - 1].source}/${id}.tif`, places: last.corrected.split(';').length, key: last.corrected };
      } else if (Object.entries(found[id] || {}).some(([at, wrong]) => wrong && content(c, +at.split(':')[0]) === content(c, first)) || Object.values(s.spots || {}).some((f) => f.by[first] !== f.says)) s.held = 'mistake';
    }
    return out;
  }
  async function heard(lines) {
    const done = [], open = {}, words = said();
    for (const l of lines) {
      if (l.kind === 'mode') { S.mode = l.mode; done.push({ kind: 'mode', mode: l.mode }); continue; }
      if (l.kind === 'later') { S.later = [...(S.later || []), ...l.cases]; continue; }
      const c = D.cases.find((x) => x.id === l.case);
      if (!c) return { error: 'This image is not in the demo.' };
      if (l.kind === 'decision') open[c.id] = !l.outcome;
      else if (!(open[c.id] ?? !words[c.id]?.outcome)) return { error: 'You decided about this image. Undo that first, then change your answers.' };
      if (l.kind === 'spot' && l.says != null) {
        const shape = await outline(c, l.path, l.says); if (shape.error) return shape;
        done.push({ kind: 'spot', case: c.id, says: l.says, shape, path: l.path, spot: l.spot ?? 1 + Math.max(0, ...S.lines.filter((x) => x.kind === 'spot' && x.case === c.id).map((x) => x.spot)) });
      } else if (l.kind === 'spot' || l.kind === 'answer' || l.kind === 'decision') { const { kind, mask, place, spot, says, outcome, next_step, corrected, like } = l; done.push({ kind, case: c.id, mask, place, spot, says, outcome, next_step, corrected, like }); } else return { error: 'The demo does not know this.' };
    }
    S.lines.push(...done.map((l) => ({ ...l, t: Date.now() }))); save();
    done.forEach((l) => { if (l.case) revs[l.case] = ++rev; else rev += 1; });
    return { ok: true };
  }
  // A mistake they drew around: a mask matches only when under 2% of pixels inside disagree; otherwise record its main wrong class. As look() in correct.py
  async function outline(c, path, says) {
    const [W, H] = c.size, f = c.step[0], line = path.map(([x, y]) => [x / f - .5, y / f - .5]), inside = [];
    for (let y = 0; y < H; y++) {
      const cuts = line.flatMap(([x0, y0], i) => { const [x1, y1] = line[(i + 1) % line.length]; return y0 <= y !== y1 <= y ? [x0 + (y - y0) * (x1 - x0) / (y1 - y0)] : []; }).sort((a, b) => a - b);
      for (let i = 0; i < cuts.length; i += 2) for (let x = Math.max(0, Math.ceil(cuts[i])); x <= Math.min(W - 1, cuts[i + 1]); x++) inside.push(y * W + x);
    }
    if (inside.length < 4) return { error: 'That is too small. Zoom in and draw it again.' };
    let all; try { all = new Uint16Array(await new Response((await masks(c.file)).body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()); } catch { return { error: 'The masks of this image could not be loaded. Try again.' }; }
    const by = c.masks.map((_, m) => {
      const n = new Array(16).fill(0); inside.forEach((i) => { n[all[m * W * H + i] & 15] += 1; });
      if (says != null) { if (inside.length - n[says] >= Math.max(1, Math.ceil(0.02 * inside.length))) { n[says] = 0; return n.indexOf(Math.max(...n)); } return says; }
      return n.indexOf(Math.max(...n));
    });
    const ys = inside.map((i) => Math.floor(i / W)), xs = inside.map((i) => i % W), least = (a) => a.reduce((x, y) => Math.min(x, y)), most = (a) => a.reduce((x, y) => Math.max(x, y));
    return { z: 0, box: [least(xs), least(ys), most(xs) + 1, most(ys) + 1], size: inside.length, path: `M${path.map(([x, y]) => `${(x / f).toFixed(1)} ${(y / f).toFixed(1)}`).join('L')}Z`, by };
  }
  // Under another name than in a results folder: some web hosts unpack a file that ends in .gz on the way
  const masks = async (file) => { const r = await real(`results/cases/${file}.masks.bin`); if (!r.ok) throw r; return r; };

  /* The files under Export, as Store.table() in results.py. The scores never change, so they were made beforehand */
  function table(name) {
    const words = said(), yes = (x) => (x ? 'True' : 'False');
    let rows = [];
    if (name === 'decisions') {
      rows = [['case', 'outcome', 'decided_by', 'mask', 'next_step', 'tool_said', 'mode', 'placeholder_scores', 'source', 'corrected', 'looks_like']];
      for (const c of D.cases.slice(0, arrived())) {
        const s = words[c.id] || {}, tool = c.verdict[S.mode];
        const what = s.outcome ? [s.outcome, 'person', s.mask == null ? '' : s.mask + 1, s.next, tool] : s.held && tool === 'accept' ? ['review', '', '', '', tool] : [tool, tool === 'review' ? '' : 'tool', tool === 'accept' ? c.order[0] + 1 : '', '', tool];
        rows.push([c.id, ...what, S.mode, yes(c.placeholder_scores), what[2] && c.masks.length ? c.masks[what[2] - 1].source : '', s.corrected?.file || '', s.like || '']);
      }
    } else {
      rows = [['case', 'mask', 'place', 'slice', 'box_x0_y0_x1_y1', 'mask_says', 'others_say', 'person_says', 'placeholder_scores']];
      for (const [id, s] of Object.entries(words)) {
        const c = D.cases.find((x) => x.id === id);
        for (const [at, says] of Object.entries(s.flags)) { const [m, p] = at.split(':').map(Number), w = inWords(c, m, p, says); rows.push([id, m + 1, p + 1, w.slice, w.box.join(' '), w.here, w.there, w.person, yes(c.placeholder_scores)]); }
        for (const [n, f] of Object.entries(s.spots || {})) rows.push([id, '', `drawn ${n}`, 1, boxed(c, f).join(' '), '', '', called(c, f.says), yes(c.placeholder_scores)]);
      }
    }
    return `${rows.map((r) => r.map((v) => (/[",\n]/.test(v) ? `"${String(v).replace(/"/g, '""')}"` : v)).join(',')).join('\n')}\n`;
  }

  /* The page Export. The tool's own Python writes the files, in a worker (own.js). It comes the first time somebody opens that page, and hears what they said here */
  let writer = null;
  function writing() {  // on that page, until it has its numbers: how far it is. Something moves all the time
    const el = document.getElementById('ex-now'); if (!el || !writer || document.getElementById('ex-go')) return;
    if (!document.getElementById('ex-wait')) el.innerHTML = '<div class="working" id="ex-wait" role="status"><i class="spin" aria-hidden="true"></i><div><b></b><p></p></div><progress max="1"></progress></div>';
    const [b, p, bar] = document.querySelectorAll('#ex-wait b, #ex-wait p, #ex-wait progress'), come = loading(writer);
    b.textContent = come ? 'Getting the part that writes the files' : writer.doing; p.textContent = come ? [soFar(writer), 'Only the first time.'].filter(Boolean).join('. ') : 'Only the first time.'; bar.value = come ? .7 * writer.got / (writer.all || 1) : Math.min(.98, .7 + .05 * writer.steps);
  }
  const begin = () => { if (!writer) { const w = insideTool(() => writing()); writer = w; w.heard = real(`demo/export/${KIND}.json`).then((r) => { if (!r.ok) throw r; return r.json(); }).then(({ files, ...data }) => w.call({ samples: KIND, data: JSON.stringify(data), files })); w.heard.catch(() => {}); } return writer; };
  // 25 MB, so never on the first page. Quietly once the tour is over, as Export is the next thing then, and when the pointer comes near the button. Not where data is saved, and not after the tour on a phone
  const early = () => { if (!navigator.connection?.saveData) begin(); };
  for (const x of ['pointerover', 'focusin']) addEventListener(x, (e) => { if (D && e.target.closest?.('#export')) early(); });
  async function write(method, path, body) {
    S.t = 1; S.held = null; save();  // an export is about all of them, so the replay ends here
    const w = begin(); writing();
    w.heard = w.heard.then((was) => {
      const lines = S.lines.slice(w.sent); w.sent = S.lines.length;
      return lines.length && !was.broken ? w.call({ said: JSON.stringify(lines) }) : was;
    });
    const was = await w.heard.catch(() => ({ broken: true })), r = was.broken ? was : await w.call({ method, path: `/${path}`, body });
    if (r.broken && writer === w) { writer = null; document.getElementById('ex-wait')?.remove(); }  // the next try begins anew
    return r;
  }
  savesFiles(async (path) => { const r = await write('GET', path); return r.status === 200 ? r : {}; });

  /* Every call the page makes. test_app.py stops with an error when app.js learns a call that is not here */
  const OWN = 'This needs the installed tool: see Docs, Quick start.';
  const CALLS = {
    state: (body, ask) => state(+ask.get('since') || 0, ask.get('boot')),
    say: (body) => heard(body.lines),
    pause: () => { S.held = elapsed(); save(); return { ok: true }; },
    continue: () => { S.t = Date.now() - S.held; S.held = null; save(); return { ok: true }; },
    models: () => D.models,  // worked out beforehand, so answers do not change it. The page says so
    // The tour: the lamella images from the start, as its questions are about those. The page reloads right after this
    sample: () => {
      const theirs = COPY || load('lamella').lines.length;
      try { store.setItem(theirs ? 'demo-tour' : 'demo-lamella', JSON.stringify(fresh())); } catch { /* full */ }
      history.pushState(null, '', `?lamella${theirs ? '&tour' : ''}#/`); return { ok: true };
    },
  };
  for (const x of ['look', 'folders', 'numbers', 'open', 'choose', 'lab', 'connect', 'address', 'secret', 'test', 'folder', 'leave', 'send-sample', 'loop', 'go-on', 'prompt', 'handback', 'show']) CALLS[x] = () => ({ error: OWN });  // not in a demo
  window.fetch = async (what, how) => {
    const [path, ask] = String(what).split('?');
    if (path.startsWith('api/')) {
      await ready;
      if (path === 'api/export') { const r = await write(how?.method || 'GET', String(what), how?.body); return r.broken ? Response.json({ error: 'The export could not be loaded. Reload this page and try again.' }) : new Response(r.out, { headers: { 'Content-Type': r.type } }); }
      const call = CALLS[path.slice(4)];
      return Response.json(call ? await call(how?.body ? JSON.parse(how.body) : {}, new URLSearchParams(ask)) : { error: OWN });
    }
    const csv = path.match(/^results\/(decisions|scores|answers)\.csv$/), packed = path.match(/^results\/cases\/([\w-]+)\.masks\.gz$/);
    if (csv) { await ready; return new Response(`﻿${csv[1] === 'scores' ? D.scores : table(csv[1])}`, { headers: { 'Content-Type': 'text/csv; charset=utf-8' } }); }
    return packed ? masks(packed[1]) : real(what, how);
  };
  addEventListener('storage', (e) => { if (e.key === key(KIND)) { S = load(KIND); writer = null; boot = Math.random().toString(36).slice(2); } });  // they answered in another tab

  /* What only the demo shows: a strip above the inbox, the first page, and where the images come from */
  const NAMES = (k) => D.state.objects[k], WHAT_IS = { lamella: 'thin slice of a cell', vesicle: 'tiny bubbles in cells', placenta: 'human tissue in 3D' };  // words of the trade, for somebody who comes from a link
  const have = () => KINDS.filter((k) => D.counts[k]);
  const bar = () => (D && !landing() && !/^#\/(case|series)\//.test(location.hash) ? `<div class="notice sample demo" id="demo-bar">${inside()}</div>` : '');
  const inside = () => (COPY ? '<span>The tour runs on a copy of the images. Your own answers are kept.</span><a href="?lamella#/">Back to them</a>' : `<nav aria-label="What is in the images">${have().map((k) => `<a href="?${k}#/" ${k === KIND ? 'aria-current="page"' : ''}><b>${NAMES(k)}</b><small>${WHAT_IS[k]}</small></a>`).join('')}</nav>
    ${going() ? '<span>A replay of a real run, faster.</span><button class="link" data-demo="skip">Skip to the end</button>' : '<span>Demo. Answers stay in this browser.</span><span><button class="link" data-demo="again">Start again</button> <a href="#/start">Start page</a></span>'}`);
  function bar_() { const el = document.getElementById('demo-bar'), now = going(); if (el && el.dataset.going !== String(now)) { el.dataset.going = now; el.innerHTML = inside(); } }
  const link = (to, text) => `<a href="${to}" target="_blank" rel="noopener">${text}</a>`;
  const whole = (s) => s.replace(/ /g, '&nbsp;');  // a line must not break inside "CC0 1.0"
  const credit = () => `<p class="small subtle">${D.credits[KIND].text} ${link(D.credits[KIND].url, whole(D.credits[KIND].where))}, ${link(D.credits[KIND].terms, whole(D.credits[KIND].licence))}. We made them smaller.</p>`;
  function start() {
    if (!D) return;  // the page asks again once the results are here
    const begun = KINDS.find((k) => load(k).lines.some((l) => l.case));
    firstPage('<div class="notice sample demo"><span>Demo in your browser. Nothing is uploaded.</span></div>', begun && [NAMES(begun), 'Your answers are still here', `?${begun}#/`], `data-demo="tour" ${begun ? '' : 'data-blue'}`);
  }
  addEventListener('click', async (e) => {
    if (e.target.closest?.('#demo-bar a[href^="?"]')) memory('tour', false);  // to another set, or from the copy back to their own answers
    const b = e.target.closest?.('[data-demo]'); if (!b) return;
    const what = b.dataset.demo;
    if (what === 'skip') { S.t = 1; S.held = null; save(); poll(); }
    if (what === 'again' && (!S.lines.length || confirm('Forget your answers about these images and start again?'))) { S = { ...fresh(), build: D.build, t: Date.now() }; save(); history.replaceState(null, '', `?${KIND}#/`); location.reload(); }
    if (what === 'tour') { b.disabled = true; trySample(); }
  });
  const at = location.search; addEventListener('popstate', () => { if (location.search !== at) { memory('tour', false); location.reload(); } });  // back from the tour to the first page, or to another set. That ends the tour
  addEventListener('hashchange', () => { if (D) poll(); });  // from the first page into the inbox: the replay starts now
  if (!location.hash && !location.search) history.replaceState(null, '', '#/start');  // bare address always opens the start page
  const tourEnd = () => { if (COPY) { location.assign('?lamella#/'); return true; } if (matchMedia('(hover: hover)').matches) early(); return false; };
  const without = () => D.without, left = () => (D.without.length ? `<p class="small subtle">The ${D.without.join(' and the ')} of these volumes are too large for this demo.</p>` : '');
  return { bar, credit, start, tourEnd, without, left, calls: [...Object.keys(CALLS), 'export'] };
})();
