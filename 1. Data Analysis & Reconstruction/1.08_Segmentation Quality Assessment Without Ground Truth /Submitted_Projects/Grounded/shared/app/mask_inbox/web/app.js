// Rune Icons 0.1.0, outline style (https://runeicons.com, Apache 2.0), copied in so the page needs no build step or network.
const ICONS = {
  back: "<g fill=\"none\"><path d=\"M12 5L5 12L12 19M5 12H19\" stroke=\"currentColor\" stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/></g>",
  next: "<g fill=\"none\"><path d=\"M9 18L15 12L9 6\" stroke=\"currentColor\" stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/></g>",
  prev: "<g fill=\"none\"><path d=\"M15 18L9 12L15 6\" stroke=\"currentColor\" stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/></g>",
  pencil: "<g fill=\"none\"><path d=\"M4 20L5 15.5L15.5 5C16.3 4.2 17.7 4.2 18.5 5L19 5.5C19.8 6.3 19.8 7.7 19 8.5L8.5 19L4 20ZM13.5 7L17 10.5\" stroke=\"currentColor\" stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/></g>",
  accept: "<g fill=\"none\"><path d=\"M20 6L9 17L4 12\" stroke=\"currentColor\" stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/></g>",
  review: "<g fill=\"none\"><path d=\"M2.06202 12.3481C1.97868 12.1236 1.97868 11.8766 2.06202 11.6521C2.87372 9.68397 4.25153 8.00116 6.02079 6.81701C7.79004 5.63287 9.87106 5.00073 12 5.00073C14.129 5.00073 16.21 5.63287 17.9792 6.81701C19.7485 8.00116 21.1263 9.68397 21.938 11.6521C22.0214 11.8766 22.0214 12.1236 21.938 12.3481C21.1263 14.3163 19.7485 15.9991 17.9792 17.1832C16.21 18.3674 14.129 18.9995 12 18.9995C9.87106 18.9995 7.79004 18.3674 6.02079 17.1832C4.25153 15.9991 2.87372 14.3163 2.06202 12.3481Z\" stroke=\"currentColor\" stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>\r\n<path d=\"M12 15C13.6569 15 15 13.6569 15 12C15 10.3431 13.6569 9 12 9C10.3431 9 9 10.3431 9 12C9 13.6569 10.3431 15 12 15Z\" stroke=\"currentColor\" stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/></g>",
  reject: "<g fill=\"none\"><path d=\"M3 12C3 9.61305 3.94821 7.32387 5.63604 5.63604C7.32387 3.94821 9.61305 3 12 3C14.516 3.00947 16.931 3.99122 18.74 5.74L21 8M16 8H21V3M21 12C21 14.3869 20.0518 16.6761 18.364 18.364C16.6761 20.0518 14.3869 21 12 21C9.48395 20.9905 7.06897 20.0088 5.26 18.26L3 16M3 21V16H8\" stroke=\"currentColor\" stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/></g>",
  flag: "<g fill=\"none\"><path d=\"M4 22V4C4 3.84475 4.03614 3.69164 4.10557 3.55279C4.175 3.41393 4.2758 3.29315 4.4 3.2C5.43858 2.42107 6.70178 2 8 2C11 2 13 4 15.333 4C16.6663 4 17.6887 3.73333 18.4 3.2C18.5486 3.08857 18.7252 3.02072 18.9102 3.00404C19.0952 2.98736 19.2811 3.02252 19.4472 3.10557C19.6133 3.18863 19.753 3.31629 19.8507 3.47427C19.9483 3.63224 20 3.81429 20 4V14C20 14.1552 19.9639 14.3084 19.8944 14.4472C19.825 14.5861 19.7242 14.7069 19.6 14.8C18.5614 15.5789 17.2982 16 16 16C13 16 11 14 8 14C6.52412 14 5.10002 14.544 4 15.528\" stroke=\"currentColor\" stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/></g>",
  layers: "<g fill=\"none\"><g clip-path=\"url(#layouts-layers-2--clip0_1_3467)\">\r\n<path d=\"M20 14.2849L21.5 15.1299C21.6539 15.2171 21.7819 15.3436 21.871 15.4965C21.96 15.6493 22.0069 15.823 22.0069 15.9999C22.0069 16.1768 21.96 16.3505 21.871 16.5034C21.7819 16.6562 21.6539 16.7827 21.5 16.8699L13 21.7399C12.696 21.9154 12.3511 22.0079 12 22.0079C11.6489 22.0079 11.304 21.9154 11 21.7399L2.49999 16.8699C2.34609 16.7827 2.21808 16.6562 2.12902 16.5034C2.03997 16.3505 1.99304 16.1768 1.99304 15.9999C1.99304 15.823 2.03997 15.6493 2.12902 15.4965C2.21808 15.3436 2.34609 15.2171 2.49999 15.1299L3.99999 14.2849M13 13.7399C12.696 13.9154 12.3511 14.0078 12 14.0078C11.6489 14.0078 11.304 13.9154 11 13.7399L2.49999 8.86989C2.34609 8.78267 2.21808 8.65619 2.12902 8.50335C2.03997 8.35051 1.99304 8.17679 1.99304 7.99989C1.99304 7.823 2.03997 7.64927 2.12902 7.49643C2.21808 7.34359 2.34609 7.21711 2.49999 7.12989L11 2.25989C11.304 2.08436 11.6489 1.99194 12 1.99194C12.3511 1.99194 12.696 2.08436 13 2.25989L21.5 7.12989C21.6539 7.21711 21.7819 7.34359 21.871 7.49643C21.96 7.64927 22.0069 7.823 22.0069 7.99989C22.0069 8.17679 21.96 8.35051 21.871 8.50335C21.7819 8.65619 21.6539 8.78267 21.5 8.86989L13 13.7399Z\" stroke=\"currentColor\" stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>\r\n</g>\r\n<defs>\r\n<clipPath id=\"layouts-layers-2--clip0_1_3467\">\r\n<rect width=\"24\" height=\"24\" fill=\"white\"/>\r\n</clipPath>\r\n</defs></g>",
  alert: "<g fill=\"none\"><path d=\"M12 9V13M12 17H12.01M21.7301 18.0002L13.7301 4.00022C13.5556 3.69243 13.3027 3.43641 12.997 3.25829C12.6913 3.08017 12.3438 2.98633 11.9901 2.98633C11.6363 2.98633 11.2888 3.08017 10.9831 3.25829C10.6774 3.43641 10.4245 3.69243 10.2501 4.00022L2.25005 18.0002C2.07373 18.3056 1.98128 18.6521 1.98206 19.0047C1.98284 19.3573 2.07683 19.7035 2.2545 20.008C2.43217 20.3126 2.6872 20.5648 2.99375 20.7391C3.30029 20.9133 3.64746 21.0034 4.00005 21.0002H20.0001C20.351 20.9999 20.6956 20.9072 20.9993 20.7315C21.3031 20.5558 21.5553 20.3033 21.7306 19.9993C21.9059 19.6954 21.9981 19.3506 21.998 18.9997C21.9979 18.6488 21.9055 18.3041 21.7301 18.0002Z\" stroke=\"currentColor\" stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/></g>",
  info: "<g fill=\"none\"><path d=\"M12 16V12M12 8H12.01M22 12C22 17.5228 17.5228 22 12 22C6.47715 22 2 17.5228 2 12C2 6.47715 6.47715 2 12 2C17.5228 2 22 6.47715 22 12Z\" stroke=\"currentColor\" stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/></g>",
  export: "<g fill=\"none\"><path d=\"M12 17V3M18 11L12 17L6 11M19 21H5\" stroke=\"currentColor\" stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/></g>",
  camera: "<g fill=\"none\"><path d=\"M13.997 4C14.3578 3.99999 14.7119 4.09759 15.0217 4.28244C15.3316 4.46729 15.5856 4.73251 15.757 5.05L16.243 5.95C16.4144 6.26749 16.6684 6.53271 16.9783 6.71756C17.2881 6.90241 17.6422 7.00001 18.003 7H20C20.5304 7 21.0391 7.21071 21.4142 7.58579C21.7893 7.96086 22 8.46957 22 9V18C22 18.5304 21.7893 19.0391 21.4142 19.4142C21.0391 19.7893 20.5304 20 20 20H4C3.46957 20 2.96086 19.7893 2.58579 19.4142C2.21071 19.0391 2 18.5304 2 18V9C2 8.46957 2.21071 7.96086 2.58579 7.58579C2.96086 7.21071 3.46957 7 4 7H5.997C6.35742 7.00002 6.71115 6.90264 7.02078 6.71817C7.33041 6.53369 7.58444 6.26897 7.756 5.952L8.245 5.048C8.41656 4.73103 8.67059 4.46631 8.98022 4.28183C9.28985 4.09736 9.64358 3.99998 10.004 4H13.997Z\" stroke=\"currentColor\" stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>\r\n<path d=\"M12 16C13.6569 16 15 14.6569 15 13C15 11.3431 13.6569 10 12 10C10.3431 10 9 11.3431 9 13C9 14.6569 10.3431 16 12 16Z\" stroke=\"currentColor\" stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/></g>",
  x: "<g fill=\"none\"><path d=\"M18 6L6 18M6 6L18 18\" stroke=\"currentColor\" stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/></g>",
  down: "<g fill=\"none\"><path d=\"M6 9L12 15L18 9\" stroke=\"currentColor\" stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/></g>",
};

// The page: #/ (inbox), #/case/<id>, #/start and #/open (start.js), #/models (models.js). It shows what is in the results folder and works out no score.
// The same page under /sample/ is about the sample images: its own run and its own answers, apart from what the person has open.
// No framework and no build step.
const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const icon = (n, size = 16) => `<svg class="icon" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" aria-hidden="true">${ICONS[n]}</svg>`;
const ROUTES = {
  review: { name: 'Needs you', formal: 'Review', icon: 'review' },
  accept: { name: 'Accepted', icon: 'accept' },
  reject: { name: 'Sent back', formal: 'Rejected', icon: 'x' },
};
const MODES = {  // how often the tool asks a person
  cautious: ['Cautious', ''], balanced: ['Balanced', ''], lenient: ['Lenient', 'More mistakes can slip through.'],
};
const CLASS_NOTE = { Lamella: 'the thin slab', Platinum: 'protective layer on its edge', Crack: 'a crack or hole', Vacuum: 'empty space', Background: 'what surrounds it', Vesicle: 'a small round bubble', Tissue: 'part of the placenta tree' };
const DEMO = window.DEMO;  // the public demo, shared/app/demo: this same page with finished results, and a script in the place of the tool. DEMO.own: with a visitor's own folder, and the tool itself in their browser
const SAMPLE = (DEMO && !DEMO.own) || location.pathname.startsWith('/sample/');
const CLASS_RGB = [null, ...COLOURS.classes], SINGLE = COLOURS.one;  // colours.js
// To a colour-blind person a crack looks like the lamella, and platinum like vacuum. So a crack also has dots, and platinum has level lines. Wherever a whole mask is drawn
const signed = (c) => CLASSES[c.object]?.length > 2;  // our own materials. Those a person named have better colours
const dotted = (c, k, x, y) => { const fat = Math.max(1, Math.round(c.size[0] / 500)); return signed(c) && (k === 3 ? x % (4 * fat) < fat && y % (4 * fat) < fat : k === 1 && y % (5 * fat) < fat); };
// The doubt of a pixel: 0, or 1 to 63 for a value from 0.5 to 1 (judging.py). Light is little, dark is much, so nobody needs to see that it is red
const DOUBT = Array.from({ length: 64 }, (_, n) => { const at = Math.max(0, (n - 1) / 62) * (COLOURS.doubt.length - 1), k = Math.min(COLOURS.doubt.length - 2, Math.floor(at)); return COLOURS.doubt[k].map((a, i) => Math.round(a + (at - k) * (COLOURS.doubt[k + 1][i] - a))); });
const worth = (n) => .5 + n / 126, share = (x) => String(+x.toFixed(2));
const KEY = 'image';  // where the key of the colours is: 'image' (on its corner, like the scale bar of a microscope), 'under' (below the image) or 'panel' (above the text)


/* Talking to the tool. It holds the truth: this page asks for news and sends what the person says. Nothing is kept here. */
let RECENT = [];  // the last folders they opened, for the first page
let RUN = null, OBJECT = {}, CASES = {}, ALL = [], mode = 'balanced', down = false;  // ALL: the judged cases, in the order they arrived
const sync = { boot: '', rev: 0, timer: 0, sending: false, watched: false };  // watched: this page saw the run going
const isJudged = (c) => c.status === 'done' || c.status === 'failed';
async function ask(what, body) {  // what the tool answers, or { error } in words for the person
  let r;
  try { r = await fetch(`api/${what}`, body && { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }); } catch { connection(false); return { error: 'The tool is not answering.' }; }
  connection(true);
  try { return await r.json(); } catch { return { error: 'Something went wrong. Reload the page.' }; }
}
function connection(up) {
  if (down === !up) return;
  down = !up; $('.off')?.remove();
  if (down) $('.notice')?.insertAdjacentHTML('afterend', offline());
  if ($('#live')) strip();
  waiting();
}
const offline = () => (down && !handed() ? `<div class="notice off" role="alert">${icon('alert')} The tool has stopped, so nothing you do now is saved. Start it again and open the same folder.</div>` : '');
// grounded FOLDER --wait: a coding agent or a script started this page and goes on when the person is done
const handed = () => { const w = RUN?.wait; return !!w && (w.over || (down && w.left != null)); };
const waitLine = () => {
  const w = RUN?.wait; if (!w) return '';
  const button = (now, name) => `<button class="link" data-hand="${now}">${name}</button>`;
  return `<div class="notice sample">${handed() ? '<span>Done. You can close this tab.</span>'
    : w.left != null ? `<span>Done. Your agent carries on in ${plural(w.left, 'second')}.</span>${button('', 'Not yet')}`
    : `<span>${w.stay ? 'Your agent waits until you hand back.' : 'Your agent waits for you.'}</span>${button('now', 'Hand back now')}`}</div>`;
};
function waiting() {
  const el = $('#wait'), html = waitLine();
  if (el && el.dataset.now !== html) el.innerHTML = el.dataset.now = html;
  if (handed() && note) { note = null; showNote(); }  // it is too late to undo here
}
addEventListener('click', async (e) => {
  const b = e.target.closest?.('[data-hand]'); if (!b) return;
  const x = await ask('handback', { now: !!b.dataset.hand }); if (x.error) { note = { text: x.error, label: '', act: () => {}, bad: true }; showNote(); }
  poll();
});
// The lab's own address, which hears each decision. Only there while something is wrong with it
const labLine = () => { const l = RUN?.lab; return l?.trouble ? `<div class="notice lab">${icon('alert')} <span>${esc(l.to)} ${esc(l.trouble)}. ${l.waiting === 1 ? '1 message waits' : `${l.waiting} messages wait`}. <a href="#/connect">See why</a></span></div>` : ''; };
async function poll() {
  clearTimeout(sync.timer);
  const s = await ask(`state?since=${sync.rev}&boot=${sync.boot}`);
  if (!s.error) take(s);
  clearTimeout(sync.timer); sync.timer = setTimeout(poll, RUN?.status === 'running' || RUN?.wait?.left != null ? 700 : 2000);
}
function take(s) {
  OBJECT = kindsFrom(s); RECENT = s.recent || [];
  if (SAMPLE && !s.open) return location.replace('/');  // the tool was started again, so this sample is gone
  if (!s.open) { if (!sync.ready && /^(#\/)?$/.test(location.hash)) asked = s.asks || ''; const had = RUN; RUN = null; CASES = {}; ALL = []; sync.boot = ''; sync.rev = 0; if (had || !sync.ready) { sync.ready = true; render(); } return; }
  const fresh = s.boot !== sync.boot || !sync.ready;  // another folder, or the tool was started again
  if (!fresh && s.rev < sync.rev) return;             // an older answer that arrived late
  if (fresh) { CASES = {}; ALL = []; }
  const was = RUN?.status, changed = [], again = [];
  for (const c of s.cases) {
    const old = CASES[c.id], redone = old && (old.files !== c.files || old.judge !== c.judge || old.status !== c.status);
    const elsewhere = old && !sync.sending && old.said?.outcome !== c.said?.outcome;  // decided in another window
    if (old) { for (const k in old) delete old[k]; Object.assign(old, c); } else CASES[c.id] = c;  // the same object, as an open case holds on to it
    const now = CASES[c.id], at = ALL.indexOf(now);
    if (isJudged(now) && at < 0) ALL.push(now); else if (!isJudged(now) && at >= 0) ALL.splice(at, 1);
    changed.push(now); if (redone || elsewhere) again.push(now);
  }
  Object.assign(sync, { boot: s.boot, rev: s.rev, ready: true }); RUN = s.run; RUN.place = RUN.queue && new Map(RUN.queue.map((id, i) => [id, i])); waiting();
  if ($('#lab') && $('#lab').dataset.says !== labLine()) $('#lab').innerHTML = $('#lab').dataset.says = labLine();
  if (RUN.status === 'running') sync.watched = true;
  if (tour.asked) { const from = tour.asked; tour.asked = false; mode = s.mode; return tourStart(from === true ? null : from); }  // only when they asked for it, with the button at the top
  const other = mode !== s.mode; mode = s.mode;
  const [, page, id] = location.hash.split('/');
  if (fresh || (page === 'case' && (!shown || again.includes(shown)))) { if (!/^(start|open)$/.test(page) || !$('#app').firstChild) render(); return; }
  if (page === 'case') { stale?.(); if ($('#left')) $('#left').textContent = `${inRoute('review').length} left`; return; }
  if (page === 'series' && !sync.sending && moved()) return render();
  if (page === 'export' && ex.rev !== sync.rev) return exportNews();
  if (!$('#list')) return;
  if (other) return queue();
  changed.forEach(patch);
  if (!$('#list li') && inRoute(tab).length) return queue();  // a list holds still while somebody reads it, but an empty one has nothing to hold
  if (changed.length || was !== RUN.status) { if (!$('#list li')) $('#list').innerHTML = empty(); counts(); }
  strip(); approved(); fresh_(); dropped();
}
// Write down what the person said. True only once it is on disk.
async function tell(lines) {
  if (sync.sending) return false;
  sync.sending = true;
  const r = await ask('say', { lines });
  if (!r.error) { const s = await ask(`state?since=${sync.rev}&boot=${sync.boot}`); if (!s.error) take(s); }
  sync.sending = false;
  if (r.error) { note = { text: `Not saved. ${r.error}`, label: '', act: () => {}, bad: true }; showNote(); } else if (note?.bad) { note = null; showNote(); }
  return !r.error;
}
const about = (c) => ({ case: c.id, files: c.files, judge: c.judge });
const answerLines = (c, flags) => Object.entries(flags).map(([k, says]) => { const [m, i] = k.split(':').map(Number); return { kind: 'answer', ...about(c), mask: m + 1, place: i + 1, says }; });
const decisionLine = (c, d) => ({ kind: 'decision', ...about(c), outcome: d.outcome || null, mask: d.outcome === 'accept' ? d.mask + 1 : null, next_step: d.outcome === 'reject' ? d.next : '', saw: said(c).outcome || null, corrected: (d.outcome === 'accept' && d.corrected?.key) || null });

// What the person said is kept apart from what the tool said. The person always wins.
const said = (c) => c.said || {};
// Does mask j agree with what the person said about place f? null: cannot tell.
const agrees = (f, v, j) => { const k = means(f, v); return k != null ? f.by[j] === k : v === 'others' ? f.by[j] !== f.says : null; };
// The class they named. null: "not sure", or only what it is not
const means = (f, v) => (typeof v === 'number' ? v : v === 'mask' ? f.says : v === 'others' ? f.others ?? (f.by.two ? 1 - f.says : null) : null);
// Their answers about places, and the spots they drew around themselves (m: 's')
const told = (c) => [...Object.entries(said(c).flags || {}).map(([k, v]) => { const [m, i] = k.split(':').map(Number), f = c.masks[m].flags[i]; f.by.two = c.classes.length === 2; return { m, i, v, f }; }),
  ...Object.entries(said(c).spots || {}).map(([i, f]) => ({ m: 's', i: +i, v: f.says, f }))];
// What mask j must get to fit what they said: the same list as fixes() in correct.py, and the same word for it. Flat images only
const fixes = (c, j) => (c.slices > 1 ? [] : told(c).filter(({ f, v }) => means(f, v) != null && f.by[j] !== means(f, v)).map((t) => ({ ...t, to: means(t.f, t.v) })));
const fixKey = (c, j) => fixes(c, j).map((t) => `${t.m}:${t.i}=${t.to}`).join(';');
const tally = (c, j) => told(c).reduce((t, { f, v }) => { const a = agrees(f, v, j); if (a != null) t[a ? 'right' : 'wrong'] += 1; return t; }, { right: 0, wrong: 0 });
// Why the tool may not accept this one by itself, whatever its score. The server works it out from everything the person ever said
const WHY = { answers: () => 'You changed your answers after you accepted this mask. Decide again.', kind: (c) => `You ${said(c).earlier === 'accept' ? 'accepted a mask' : 'sent this back'} before. Now you have said something else about what is in the images, so decide again.`, changed: (c) => `You ${said(c).earlier === 'accept' ? 'accepted a mask' : 'sent this back'} before. Its files have changed since, so decide again.`, 'sent back': () => 'You sent this same image back before.',
  'turned down': () => 'The best mask is one you turned down before.', mistake: (c) => `You found ${mistakes(tally(c, c.order[0]).wrong)} in the mask the tool ranks first.`, 'old masks': () => 'The image changed after its masks came, so they may not belong to it.' };
const held = (c, m = mode) => { const h = said(c).held; return h && (h === 'changed' || h === 'kind' || h === 'answers' || c.verdict[m] === 'accept') ? WHY[h](c) : ''; };
const ruling = (c, m = mode) => (held(c, m) ? 'review' : c.verdict[m]);
const route = (c) => said(c).outcome || ruling(c);
const STEP = { 'image again': 'Retake the image', 'segment again': 'Redo the masks' };  // the words on the buttons. The files keep the others
const AGAIN = 'The same files came again';
const mistakes = (n) => (n < 2 ? 'a mistake' : `${n} mistakes`);
const best = (c) => c.masks[c.order[0]];
// How many places of a mask the tool asks about by itself. They are the first in its list: the sure ones, where most other masks say
// something else. With fewer than two others nothing can be sure, and it asks about the biggest.
const ROUND = 6, MOST = 24,  // MOST: the tool keeps no more than these (judging.py)
  compared = (c) => c.masks.length > 2,
  byOverlap = (c) => c.verdict[mode] === 'review' && !c.cuts && /Below .* the tool asks you/.test(c.limit),  // a volume: its limit is on the overlap, and the score can be 100 there. So the page says that limit, and no score
  even = (c) => c.masks.length > 1 && c.masks.every((m) => m.rank_score === c.masks[0].rank_score);  // the judge puts none of them first
const first = (c, m) => Math.min(ROUND, compared(c) ? m.flags.filter((f) => f.sure).length : m.flags.length);
// For the order of the list: the area of the sure places, and after those the images without any
const toCheck = (c) => {
  if (c.status === 'failed') return -1;
  const area = (l) => l.reduce((n, f) => n + f.size, 0) / (c.size[0] * c.size[1] * c.slices), sure = area(best(c).flags.filter((f) => f.sure));
  return sure ? 1 + sure : area(best(c).flags);
};
const judged = () => ALL, running = () => RUN?.status === 'running';
// Among the accepted and the sent back, new ones go to the end while a run goes on, so nothing moves under the pointer
let arrival = false;
// What needs the person is in the order that the tool gives (upnext.py), the next one first. The demo has no tool, and sorts by what there is to check.
// What the tool settled by itself starts with the one it was least sure of.
const inRoute = (r) => { const l = judged().filter((c) => route(c) === r), q = (c) => (r === 'review' || c.status === 'failed' ? 0 : best(c).quality ?? 0); if (r === 'review' && RUN?.place) return l.sort((a, b) => (RUN.place.get(a.id) ?? 1e9) - (RUN.place.get(b.id) ?? 1e9)); return arrival ? l : l.sort((a, b) => q(a) - q(b) || toCheck(b) - toCheck(a)); };
// After a decision comes the first one in the list of that moment, as images may have come in. Not one they just saw and left: they went on from it
const left = new Set();
const nextUp = (but) => { const l = inRoute('review').filter((c) => c !== but); return l.find((c) => !left.has(c.id)) || l[0]; };
// Why this one comes next, in a few words. Only for the first, and the tool only says what is true
const reason = (c) => (c.id === RUN.queue?.[0] ? RUN.why : '');
let opened = {};  // the reason as it was when they opened the image. It stays while they look
// A name of a file can be hundreds of letters long, and names often differ only at the end. So both ends show, and the whole name on pointing at it
const named = (id) => { const l = [...id], k = l.length > 24 ? l.length - 10 : l.length; return `<span class="called" title="${esc(id)}"><span>${esc(l.slice(0, k).join(''))}</span>${k < l.length ? `<span>${esc(l.slice(k).join(''))}</span>` : ''}</span>`; };
const short = (id) => (id.length > 48 ? `${id.slice(0, 30)}…${id.slice(-10)}` : id);  // where there is only text
const plural = (n, w) => `${n} ${w}${n === 1 ? '' : 's'}`;

const notice = () => (RUN?.placeholder ? `<div class="notice">${icon('info')} Placeholder scores. Do not use them.</div>` : '<div class="notice" hidden></div>') + offline() + `<div id="wait" role="status">${waitLine()}</div>` + `<div id="lab" role="status">${labLine()}</div>`
  + (DEMO ? DEMO.bar() : SAMPLE ? `<div class="notice sample"><span>Sample. Nothing you do is kept.</span><a href="${home()}">${memory('own') ? 'Back to your images' : 'Open your own folder'}</a></div>` : '');
// The name leads to the first page, from everywhere. What is open stays open, and "Go on" there leads back to it
const brand = () => `<a class="brand" href="${SAMPLE && !DEMO ? '/' : ''}#/start" title="To the first page"><img src="logo.svg" width="124.75" height="24" alt="Grounded"></a>`;
// In a tab of its own, so whatever they have open here stays as it is
const docsLink = (page = '') => `<a class="btn quiet" href="docs/${page}" target="_blank" title="Opens in a new tab">Docs</a>`;
const routeChip = (r) => `<span class="route ${r}">${icon(ROUTES[r].icon, 14)}${ROUTES[r].name}</span>`;
const picture = (c, ending) => DEMO?.picture?.(c, ending) ?? `results/cases/${encodeURIComponent(c.file)}.${ending}?v=${c.files}-${c.judge}`;  // a new result is a new address
const thumb = (c) => {
  const f = c.masks.length ? best(c).flags : [];
  const z = f[0]?.z;
  return `<span class="thumb">${c.status === 'failed' ? icon('alert', 24) : `<img src="${picture(c, 'thumb.webp')}" alt="" loading="lazy"><svg viewBox="${c.thumb.join(' ')}" preserveAspectRatio="none">${f.filter((x) => x.z === z).map((x) => `<path class="wrong-area ${compared(c) && !x.sure ? 'less' : ''}" d="${x.path}"/>`).join('')}</svg>`}</span>`;
};

/* Inbox: the home screen. A run is the inbox filling up. */
let tab = 'review';
const asks = (m) => judged().filter((c) => !said(c).outcome && ruling(c, m) === 'review').length;
function queue() {
  left.clear(); opened = {}; arrival = running(); if (!arrival) sync.watched = false;  // "Finished" has been read once they go on. It does not go by itself, as that would move the list
  $('#app').innerHTML = `${notice()}
  <header class="top">${brand()}<span class="grow">${noteHtml()}</span><div class="acts">
    <button class="btn ${judged().some((c) => said(c).outcome) ? 'quiet' : ''}" id="tour-again" aria-label="Take the tour">${icon('info')}Tour</button>
    ${docsLink()}
    <details class="menu modes"><summary class="btn quiet"><span>${MODES[mode][0]}<span class="hide-small"> mode</span></span>${icon('down')}</summary>
      <div class="sheet"><h2 id="mode-h">How often should it ask you?</h2>
        <div role="radiogroup" aria-labelledby="mode-h">${Object.entries(MODES).map(([k, [n, what]]) => `<button role="radio" data-mode="${k}" aria-checked="${k === mode}"><span><b>${n}</b>${what}</span><span class="num"></span></button>`).join('')}</div>
        <p class="small subtle" id="alike"></p></div></details>
    <a class="btn quiet" id="export" href="#/export">${icon('export')}<span>Export</span></a></div></header>
  <main class="queue">
    <div class="queue-head" id="head"></div>
    <div id="live"></div>
    <div id="notes"></div>
    <div class="routes" role="tablist" aria-label="Where images went">${Object.entries(ROUTES).map(([k, r]) => `
      <button role="tab" aria-controls="list" data-tab="${k}" aria-selected="${k === tab}"><b><span class="sr"></span></b><span class="name">${icon(r.icon, 18)}${r.name}${r.formal ? ` <span class="formal">(${r.formal})</span>` : ''}</span></button>`).join('')}</div>
    <p class="small" id="caution"></p>
    <p class="small" id="drop" role="status"></p>
    <p class="small" id="same"></p>
    <p class="small" id="fresh" role="status"></p>
    <div id="list" role="tabpanel" aria-label="${ROUTES[tab].name}">${listing()}</div>
    ${RUN.open && !SAMPLE ? '<p class="small also"><a href="#/connect">Other computers can send images</a></p>' : ''}
    ${DEMO ? DEMO.credit() : SAMPLE ? `<p class="small subtle">Images and masks: <a href="https://doi.org/10.5281/zenodo.24786597" target="_blank" rel="noopener">Berger and Darrow</a>, <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener">CC BY 4.0</a>, made smaller</p>` : ''}
  </main>`;
  document.querySelectorAll('[data-tab]').forEach((b) => (b.onclick = () => { tab = b.dataset.tab; queue(); $(`[data-tab="${tab}"]`).focus(); }));
  document.querySelectorAll('[data-mode]').forEach((b) => (b.onclick = async () => { await tell([{ kind: 'mode', mode: b.dataset.mode }]); queue(); $('.menu.modes').open = true; $(`[data-mode="${mode}"]`).focus(); }));
  document.querySelectorAll('[data-export]').forEach((b) => (b.onclick = () => download(b.dataset.export)));
  $('#tour-again').onclick = async (e) => { e.currentTarget.disabled = true; const x = await trySample(); if (x) { note = { text: x, label: '', act: () => {}, bad: true }; queue(); } };
  counts(); strip(); approved(); wireNote();
}
function counts() {
  const n = (r) => judged().filter((c) => route(c) === r).length, need = inRoute('review'), mine = judged().filter((c) => said(c).outcome).length;
  document.querySelectorAll('[data-tab]').forEach((b) => { const k = n(b.dataset.tab); $('.sr', b).textContent = k; $('b', b).style.setProperty('--n', k); });
  document.querySelectorAll('[data-mode]').forEach((b) => { $('.num', b).textContent = `${plural(asks(b.dataset.mode), 'image')}${running() ? ' so far' : ''}`; });
  $('#alike').textContent = !running() && ALL.length && ALL.every((c) => new Set(Object.values(c.verdict)).size < 2) ? 'All three give the same result here.' : '';
  const begun = mine || need.some((c) => Object.keys(said(c).flags || {}).length);
  $('#head').innerHTML = `<div><h1>${need.length ? `${plural(need.length, 'image')} need${need.length === 1 ? 's' : ''} you` : RUN.done < RUN.total || !RUN.total ? 'Nothing needs you yet' : 'Nothing needs you'}</h1>
      <p>${window.modelsLink?.() ?? ''}</p></div>
    ${need.length ? `<a class="btn main big" href="#/case/${encodeURIComponent(need[0].id)}/check">${begun ? 'Continue' : 'Start checking'}${icon('next')}</a>` : ''}`;
  // In our tests the limits did not hold for masks from other models. So before they trust the accepted ones, they look at some
  const sure = tab === 'accept' && RUN.other_models && inRoute('accept').filter((c) => !said(c).outcome).sort((a, b) => best(a).quality - best(b).quality)[0];  // the least certain one
  const s = tab === 'review' && offer();
  dropped();
  $('#same').innerHTML = s ? `${plural(s.like.length, 'image')} look${s.like.length === 1 ? 's' : ''} like ${esc(short(s.case))}. <a class="btn" href="${seriesLink(s.case)}">See ${s.like.length === 1 ? 'its mask' : 'their masks'}</a>` : '';
  $('#caution').innerHTML = sure ? `The limits were set on other models' masks. <a href="#/case/${encodeURIComponent(sure.id)}">Look through some of these first.</a>` : '';
  $('#notes').innerHTML = [...RUN.notes, RUN.warning].filter(Boolean).map((t) => `<p class="small subtle">${esc(t)}</p>`).join('');
}

/* The run. Each line says what is true now, from what the tool reports */
const lasting = (s) => (s < 90 ? plural(Math.max(1, Math.round(s)), 'second') : s < 5400 ? plural(Math.round(s / 60), 'minute') : plural(Math.round(s / 3600), 'hour'));
function strip() {
  const el = $('#live'), r = RUN; if (!el || !r) return;
  const at = `${r.done} of ${r.total}`, now = r.current[0] && short(r.current[0]), on = r.current.length > 1 ? `${now} and ${r.current.length - 1} more` : now;
  const bad = ALL.filter((c) => c.status === 'failed').length;
  const [look, title, text, act, name] =
    handed() ? []
    : down ? []  // the line at the top says it
    : r.status === 'running' && r.quiet ? ['still', `No progress for ${lasting(r.quiet)}`, `Still on ${on || 'the first image'}. Large images can take this long.`, 'pause', 'Pause']
    : r.status === 'running' ? ['spin', `Judging image ${Math.min(r.done + 1, r.total)} of ${r.total}`, r.seconds_left ? `About ${lasting(r.seconds_left)} left` : '', 'pause', 'Pause']
    : r.status === 'watching' ? ['still', 'Waiting for new images', '']
    : r.status === 'paused' ? ['still', `Paused at ${at}`, '', 'continue', 'Continue']
    : r.status === 'failed' ? ['alert', `Stopped at ${at}`, r.error, 'continue', 'Try again']
    : r.status === 'stopped' ? ['alert', `Stopped at ${at}`, '', 'continue', 'Continue']
    : sync.watched ? bad ? ['alert', `${bad} of ${plural(r.total, 'image')} could not be judged`, ''] : [] : [];
  if (!title) { el.innerHTML = ''; return; }
  if (el.dataset.look !== `${look}${act}` || !$('.working')) {
    el.dataset.look = `${look}${act}`;
    el.innerHTML = `<section class="working ${look}" aria-label="Run">${look === 'spin' ? '<i class="spin" aria-hidden="true"></i>' : icon({ still: 'info' }[look] || look, 20)}<div><b></b><p class="small"></p></div>
      ${act && (r.mine || act !== 'pause') ? `<button class="btn quiet" id="run-do">${name}</button>` : ''}${act === 'pause' ? '<progress max="1" aria-label="Images judged"></progress>' : ''}</section>`;
    if ($('#run-do')) $('#run-do').onclick = async (e) => {
      e.target.disabled = true;
      const x = await ask(act, {}); if (x.error) { note = { text: x.error, label: '', act: () => {} }; showNote(); }
      el.dataset.look = ''; await poll();
    };
  }
  $('.working b').textContent = title; $('.working p').textContent = text; if ($('.working progress')) $('.working progress').value = r.total ? r.done / r.total : 0;
}
function patch(c) {  // one case changed: put its row where it belongs and leave the other rows alone
  const li = [...document.querySelectorAll('#list li')].find((x) => x.dataset.id === c.id), here = isJudged(c) && route(c) === tab;
  if (li && here) li.outerHTML = row(c); else if (li) li.remove();
  else if (here && !(tab === 'review' && RUN.place)) { const ol = $('#list ol'); ol ? ol.insertAdjacentHTML('beforeend', row(c)) : ($('#list').innerHTML = `${columns()}<ol class="list">${row(c)}</ol>`); }
}
// For a lab, where nobody may be looking at that moment: a microscope that lost its focus shows here first
function dropped() {
  const el = $('#drop'), id = CASES[RUN.drop] ? RUN.drop : ''; if (!el || el.dataset.now === id) return;
  el.dataset.now = id;
  el.innerHTML = id ? `New images look worse. <a href="#/case/${encodeURIComponent(id)}/check">Check the first</a> <button class="link" id="drop-x">Close</button>` : '';
  if (id) $('#drop-x').onclick = () => tell([{ kind: 'drop' }]);
}
// New images that need the person do not push the others down while they read. The list stays as it is, with a line above it. A list that has only just begun
// fills up by itself
function fresh_() {
  const el = $('#fresh'); if (!el) return;
  const rows = new Map([...document.querySelectorAll('#list li')].map((x) => [x.dataset.id, x])), more = tab === 'review' && RUN.place ? inRoute('review').filter((c) => !rows.has(c.id)).length : 0;
  if (more && rows.size < 6 && !$('#list:hover, #list :focus')) { $('#list').innerHTML = listing(); return fresh_(); }
  el.innerHTML = more ? `${plural(more, 'new image')}. <button class="link" id="update">Update the list</button>` : '';
  if (more) $('#update').onclick = () => { $('#list').innerHTML = listing(); fresh_(); $('#list .row[href]').focus({ preventScroll: true }); };
  rows.forEach((li, id) => { const w = $('.why', li), says = tab === 'review' ? reason(CASES[id]) : ''; if (w.textContent !== says) w.textContent = says; });  // another one may be the next by now
}
const listing = () => { const list = inRoute(tab); return list.length ? `${columns()}<ol class="list">${list.map(row).join('')}</ol>` : empty(); };
const row = (c) => {
  const a = said(c), m = c.masks.length && best(c), f = m ? first(c, m) : 0, r = route(c), q = m && !byOverlap(c) ? m.quality : null;
  const line = a.outcome === 'accept' ? `You: mask ${a.mask + 1}${a.like ? `, like ${short(a.like)}` : ''}${a.corrected ? `, corrected in ${plural(a.corrected.places, 'place')}` : ''}` : a.outcome === 'reject' ? `You: ${STEP[a.next].toLowerCase()}${a.again ? `. ${AGAIN}` : ''}`
    : held(c) || (r !== 'review' ? '' : c.why === c.limit ? 'Look for yourself' : c.why.replace(/^(The masks disagree\. )?Is it /, '').replace(/(No clear mistake)\. .*/, '$1').replace(/\.$/, '').replace(/^\w/, (x) => x.toUpperCase()));  // the judge's own long sentence is under "What the tool checked"
  const done = Object.keys(a.flags || {}).filter((k) => k.startsWith(`${c.order[0]}:`) && +k.split(':')[1] < f).length, top = c.order.slice(0, 3).map((i) => i + 1).join(', ');
  return `<li data-id="${esc(c.id)}"><a class="row" href="#/case/${encodeURIComponent(c.id)}">${thumb(c)}
    <div><span class="first"><span class="id">${named(c.id)}</span> ${c.slices > 1 ? `<span class="subtle small">${c.raw[2]} slices</span>` : ''} <span class="subtle small why">${r === 'review' ? reason(c) : ''}</span></span>${line ? `<p>${esc(line)}</p>` : ''}</div>
    <span class="cell"><small>Places to check</small>${f ? (done ? `${done} of ${f} done` : f) : m ? `<i>${m.blind ? 'cannot tell' : m.flags.length ? 'none clear' : 'none'}</i>` : ''}</span>
    <span class="cell"><small>Best to worst</small>${!m ? '' : c.masks.length === 1 ? '<i>one mask</i>' : even(c) ? `<i>${{ 2: 'two', 3: 'three' }[c.masks.length] ?? c.masks.length} masks</i>` : `${top}${c.order.length > 3 ? ` <i>+${c.order.length - 3}</i>` : ''}`}</span>
    <span class="cell big-n"><small>Best mask's score</small>${q != null ? Math.round(q * 100) : m ? '<i>none</i>' : ''}</span>
    ${icon('next', 18)}</a></li>`;
};
const columns = () => `<div class="row heads" aria-hidden="true"><span>Error map</span><span>Image</span><span>Places to check</span><span>Best to worst</span><span>Best mask's score</span><span></span></div>`;
const empty = () => {
  const early = RUN.done < RUN.total || !RUN.total, done = tab === 'review' && !early;
  return `<div class="list empty"><h2>${early ? 'Nothing here yet' : done ? `<span id="ready">${howMany()}</span>` : 'No images here'}</h2>${done ? '<p id="late"></p>' : ''}
  ${!done || RUN.wait ? '' : RUN.approved && inRoute('accept').length ? `<button class="btn main big" data-approved>${RUN.approved.open ? `Open the approved masks${icon('next')}` : `${icon('export')}Download the approved masks`}</button>` : `<button class="btn main big" data-export="decisions">${icon('export')}Export decisions</button>`}</div>`;
};

// The way out: the folder with one mask for each accepted image, which the tool keeps up to date. A zip file where no window can open. Not in the demo
// How many files are really there. An accepted mask is held back when its files changed, so that count can be lower than the number under Accepted
const there = () => Math.min(RUN.approved?.ready ?? Infinity, inRoute('accept').length);
const howMany = () => `${plural(there(), 'mask')} ${there() === 1 ? 'is' : 'are'} approved`;
const onTheWay = () => { const a = RUN.approved, n = inRoute('accept').length - there(); return n ? `${n} more ${a.left ? `held back. ${a.why}` : 'on the way'}` : ''; };
function approved() {
  if ($('#ready')) { $('#ready').textContent = howMany(); $('#late').textContent = onTheWay(); }
  const a = RUN.approved; if (!a) return;
  document.querySelectorAll('[data-approved]').forEach((b) => (b.onclick = async () => {
    if (!a.open) { const l = document.createElement('a'); l.href = 'results/approved.zip'; l.download = 'approved.zip'; l.click(); }
    const x = a.open ? await ask('folder', {}) : {};
    note = { text: x.error || (a.open ? 'The folder is open.' : 'Download started.'), label: '', act: () => {}, bad: !!x.error }; showNote();
  }));
}

const pc = (x) => (x == null ? '' : Math.round(x * 100));
async function download(name) {  // the tool makes these files, so the page and the command line can never disagree
  let text = '';
  try { const r = await fetch(`results/${name}.csv`); if (!r.ok) throw r; const a = document.createElement('a'); a.href = URL.createObjectURL(await r.blob()); a.download = `${name}.csv`; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000); text = `Saved ${name}.csv to your downloads.`; }
  catch { text = `${name}.csv could not be saved. Is the tool still running?`; }
  note = { text, label: '', act: () => {} }; showNote();  // not the whole page again: the menu stays open, and the keyboard where it was
}

/* Case */
// An answer or a decision counts only if the question or result it is about has been on the screen for a moment, and the press began on
// it. Else a double click or a held key also settles the next image, which nobody has seen. The one rule for mouse, touch and keys
const press = { at: 0, held: false, shown: 0, twice: false };  // shown: when the panel last changed.
addEventListener('pointerdown', () => { press.at = performance.now(); press.held = press.twice = false; }, true);
addEventListener('mousedown', (e) => { press.twice = e.detail > 1; }, true);  // the second of a double click, however slow the person has set it
addEventListener('keydown', (e) => { press.held = e.repeat; press.twice = false; if (!e.repeat) press.at = performance.now(); }, true);
addEventListener('keyup', (e) => { press.held = false; ups?.(e); }, true);
addEventListener('blur', () => ups?.({ key: 'P' }));
const meant = () => { const t = performance.now(), from = t - press.at < 1000 ? press.at : t; return !press.held && !press.twice && from - press.shown > 400; };  // a click without a press comes from a screen reader
let shown = null, loaded = {};  // loaded: the masks of the case on screen. One case at a time, as a volume takes tens of megabytes here
const maskData = (c) => fetch(picture(c, 'masks.gz')).then((r) => { if (!r.ok) throw r; return new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer(); }).then((b) => {
  const n = c.size[0] * c.size[1] * c.slices; return c.masks.map((m, i) => new Uint16Array(b, i * n * 2, n));  // what is in the bits: judge_arrays() in judging.py
});
function unpack(c) {
  const from = picture(c, 'masks.gz');
  if (!loaded[from]) loaded = { [from]: maskData(c) };
  return loaded[from];
}
const LOOKS = { mask: 'Mask', before: 'Before', error: 'Error map', none: 'Image' };
// A key that answers a question never decides about an image: who taps through the questions would accept the last one unseen. So these two
// have no letter in common, and no digit decides, as digits name a material. test_app.py holds them against each other
const ANSWERS = { A: 'A', B: 'B', name: 'E', more: 'E', less: 'E', pair: 'E', else: 'X', unsure: 'U', draw: 'D', plain: 'P' };
const DECIDES = { accept: 'Y', 'image again': 'I', 'segment again': 'M' };
let keys = null, ups = null;  // what the screen does when a key goes down, and up
let stale = null;  // draws the open image again if what is on the screen is not what holds now: another window answered, or chose another mode
const norm = (v) => (/.[A-Z]/.test(v) ? v : v.toLowerCase());  // a name like DNA stays as it is
function caseView(c, checking) {
  shown = c; if (opened.id !== c.id) opened = { id: c.id, why: reason(c) };
  let r = route(c), drawnFor = JSON.stringify(said(c));
  const link = (x) => `#/case/${encodeURIComponent(x.id)}${route(x) === 'review' ? '/check' : ''}`;  // a new image opens on its first question
  const st = { mask: said(c).mask ?? c.order[0] ?? 0, z: 0, flag: -1, step: 'result', view: null, pick: null, open: false, last: null, glow: 180, round: {}, lit: null, doubts: false, naming: false, plain: false, line: null, data: null, img: null, k: 1, x: 0, y: 0 };
  const flags = () => c.masks[st.mask]?.flags || [];
  const here_ = () => $('.frame') === frame;  // they may have left while something was being saved
  const answers = () => said(c).flags || {};
  const fkey = (i) => `${st.mask}:${i}`, got = (i) => answers()[fkey(i)];
  // Still to ask about mask j: not answered yet, and not the same disagreement that the person already answered for another mask.
  const apart = (f, g) => f.z !== g.z || f.box[0] > g.box[2] || g.box[0] > f.box[2] || f.box[1] > g.box[3] || g.box[1] > f.box[3];
  const unseen = (j) => c.masks[j].flags.map((f, i) => i).filter((i) => answers()[`${j}:${i}`] == null && told(c).every((t) => t.m === j || t.m === 's' || t.f.by.join() !== c.masks[j].flags[i].by.join() || apart(t.f, c.masks[j].flags[i])));
  // Of those, the ones to ask about now. The rest waits behind a quiet button, which adds ROUND more
  const due = (j) => unseen(j).filter((i) => i < (st.round[j] ?? first(c, c.masks[j])));
  const open = () => due(st.mask)[0] ?? -1;

  const top = () => { const queueNow = inRoute(r), at = queueNow.indexOf(c), go = (k) => queueNow[k] && link(queueNow[k]); return `<header class="top">${brand()}<a class="btn quiet" href="#/">${icon('back')}All images</a>
    <h1 class="strong">${named(c.id)}</h1>${routeChip(r)}<span class="grow">${noteHtml()}</span><span class="hide-small late">${docsLink('#checking-images')}</span>
    ${at >= 0 ? `${r === 'review' && opened.why ? `<span class="small hide-small" id="why">${opened.why}</span>` : ''}<span class="subtle small num hide-small" ${r === 'review' ? 'id="left"' : ''}>${r === 'review' ? `${queueNow.length} left` : `${at + 1} of ${queueNow.length}`}</span>
    <a class="btn quiet icon-only" aria-label="Previous image" ${go(at - 1) ? `href="${go(at - 1)}"` : 'aria-disabled="true" style="opacity:.4"'}>${icon('prev')}</a>
    <a class="btn quiet icon-only" aria-label="Next image" ${go(at + 1) ? `href="${go(at + 1)}"` : 'aria-disabled="true" style="opacity:.4"'}>${icon('next')}</a>` : ''}</header>`; };
  $('#app').innerHTML = `${notice()}
  ${top()}
  <main class="case"><section class="stage on-stage" aria-label="Image"><div class="view"></div><div class="under"></div></section><aside class="panel"></aside></main>`;

  /* Decide: three ways out, each says what happens next */
  async function settle(what) {
    if (!meant()) return;
    const before = { ...said(c) }, { files } = c, list = inRoute('review'), at = list.indexOf(c), yes = what === 'accept' || what === 'corrected', m = yes ? sel() : 0;
    if (!await tell([decisionLine(c, yes ? { outcome: 'accept', mask: m, corrected: what === 'corrected' && { key: fixKey(c, m) } } : { outcome: 'reject', next: what })])) return;
    note = { of: c.id, text: yes ? `mask ${m + 1} accepted${what === 'corrected' ? ', with your corrections' : ''}` : `sent back. Next: ${STEP[what].toLowerCase()}`, label: 'Undo decision', act: async () => {
      if (!await tell([{ ...decisionLine(c, before), files }])) return;  // refused if a lab has sent new files since
      const back = `#/case/${encodeURIComponent(c.id)}`; location.hash === back ? render() : (location.hash = back);
    } };
    const next = nextUp(c);
    if (at >= 0 && opens(c)) { location.hash = seriesLink(c.id); return; }
    if (tour.on) { location.hash = c.id === tour.id && tour.like ? caseAt(tour.like) : '#/'; return; }
    location.hash = at >= 0 && next ? link(next) : '#/';
  }
  const back = `<div class="back"><button class="btn" data-do="image again">${icon('camera')}Retake the image</button>
    <button class="btn" data-do="segment again">${icon('reject')}Redo the masks</button></div>`;
  const wire = () => { document.querySelectorAll('[data-do]').forEach((b) => (b.onclick = () => settle(b.dataset.do))); wireNote(); };

  stale = () => {
    if (sync.sending || drawnFor === JSON.stringify(said(c)) && route(c) === r) return;
    if (c.status === 'failed' || (JSON.parse(drawnFor).outcome || null) !== (said(c).outcome || null)) return render();
    panel(); draw();
  };
  if (c.status === 'failed') {
    $('.view').innerHTML = `<p class="nothing">${icon('alert', 32)}</p>`; $('.under').remove();
    $('.panel').innerHTML = `<div class="scroll"><div class="part"><h2 tabindex="-1">${esc(c.why)}</h2><p>${esc(c.error)}</p><p>${esc(c.fix)}</p></div></div><div class="foot">${back}</div>`;
    press.shown = performance.now();
    keys = (e) => { const what = Object.keys(STEP).find((k) => DECIDES[k] === e.key.toUpperCase()); if (what && !e.metaKey && !e.ctrlKey && !e.altKey) settle(what); };
    return wire();
  }

  const [W, H] = c.size;
  $('.view').style.setProperty('--ar', W / H);
  $('.view').innerHTML = `<div class="frame waiting" style="--ar:${W / H}"><div class="zoom"><canvas role="img" width="${W}" height="${H}"></canvas><svg viewBox="0 0 ${W} ${H}"></svg></div><div class="pins"></div></div>
    <div class="pair" hidden>${['A', 'B'].map((n) => `<figure><canvas role="img" aria-label="Picture ${n}"></canvas><figcaption>${n}</figcaption></figure>`).join('')}</div>
    <div class="map" style="--ar:${W / H}" hidden><canvas width="${W}" height="${H}"></canvas><svg viewBox="0 0 ${W} ${H}"></svg></div><output id="value" hidden></output>`;
  $('.under').innerHTML = `${c.slices > 1 ? `<div class="jump"><span><span class="num" id="z-now"></span></span><div class="track"><div class="bars">${'<i></i>'.repeat(c.slices)}</div><input type="range" min="0" max="${c.slices - 1}" aria-label="Slice"></div><button class="btn" id="back-z" hidden></button></div>` : ''}
    <div class="choice looks" role="radiogroup" aria-label="What to show">${Object.entries(LOOKS).map(([k, n]) => `<button role="radio" data-look="${k}">${n}</button>`).join('')}</div>
    <span class="zoomer"><button class="btn icon-only" id="out" aria-label="Zoom out">−</button><button class="btn icon-only" id="in" aria-label="Zoom in">+</button><button class="btn" id="whole">Whole image</button></span>
    <button class="btn" id="plain" aria-pressed="false" hidden>Hold for the plain image <kbd>P</kbd></button>
    <div class="keys">${c.classes.slice(1).map((n, i) => `<span class="key" style="--c:var(--class-${c.classes.length > 2 ? i + 1 : 'single'})">${esc(n)}</span>`).join('')}</div>`;
  const legend = [...$('.keys').children].map((e) => e.outerHTML), inIt = {};
  const has = (k) => (inIt[`${sel()}:${k}`] ??= st.data[sel()].some((v) => (v & 15) === k)) || told(c).some((t) => means(t.f, t.v) === k);  // the key names only what is in the mask
  const frame = $('.frame'), zoom = $('.zoom');
  const others = c.masks.length - 1;  // with two others or more, the value is the share of them that disagree. With fewer it is what the judge thinks
  const steps = others > 1 ? Array.from({ length: others }, (_, k) => (k + 1) / others).filter((x) => x >= .5) : [];
  const shade = (x) => `rgb(${DOUBT[Math.min(63, Math.max(1, Math.round(126 * (x - .5))))].join(' ')})`;
  const scaleBar = () => `<div class="doubt"><b>${others > 1 ? 'Other masks that disagree' : 'Doubt of the tool'}</b><div class="bar" role="img" aria-label="From light red for 0.5 to dark red for 1. Less than 0.5 has no colour"><i></i>${steps.length ? steps.map((x) => `<i style="background:${shade(x)}"></i>`).join('') : `<i style="background:linear-gradient(90deg, ${[.5, .75, 1].map(shade).join(', ')})"></i>`}</div><div class="ticks"><span>0</span><span>0.5</span><span>1</span></div></div>`;
  function keyAt() {  // never on A, as it would hide a part of A and not of B. And not on a numbered place
    const at = KEY === 'image' && ab() ? 'under' : KEY, el = $('.keys'), to = { image: $('.view'), under: $('.under'), panel: $('.case') }[at];
    if (el.parentNode !== to) to.append(el);
    el.className = `keys at-${at}`;
    const b = el.getBoundingClientRect(); if (at === 'image' && [...document.querySelectorAll('.pins .pin')].some((p) => { const q = p.getBoundingClientRect(); return q.right > b.left && q.left < b.right && q.bottom > b.top; })) el.classList.add('right');
  }
  // The value under the pointer, on the error map
  frame.addEventListener('pointermove', (e) => {
    const [x, y] = at01(e), n = st.value?.(Math.min(W - 1, Math.max(0, Math.floor((st.x + x / st.k) * W))), Math.min(H - 1, Math.max(0, Math.floor((st.y + y / st.k) * H)))), el = $('#value');
    el.hidden = !n; if (!n) return;
    const k = Math.round(worth(n) * others); el.textContent = others > 1 ? `${share(k / others)} (${k} of ${others} masks)` : share(worth(n));
    const b = $('.view').getBoundingClientRect(); el.style.transform = `translate(${Math.min(b.width - el.offsetWidth - 4, e.clientX - b.left + 14)}px, ${Math.max(4, e.clientY - b.top - 34)}px)`;
  });
  frame.addEventListener('pointerleave', () => { $('#value').hidden = true; });
  // The value of each place: the mean of its pixels
  const values = {};
  function worths() {
    const j = sel(); if (!st.data || !$('[data-worth]')) return;
    if (!values[j]) { const sum = new Float64Array(64), many = new Float64Array(64); for (const n of st.data[j]) { const p = n >> 4 & 63; if (p) { sum[p] += worth(n >> 10); many[p] += 1; } } values[j] = [...sum].map((s, p) => s / many[p]); }
    document.querySelectorAll('[data-worth]').forEach((el) => { const x = values[j][+el.dataset.worth + 1]; el.textContent = x ? String(+x.toFixed(1)) : ''; });
    const all = [...document.querySelectorAll('[data-worth]')]; if (others < 2 && all.every((x) => x.textContent === all[0].textContent)) document.querySelectorAll('.worth, .worth-head').forEach((x) => x.remove());  // the same number everywhere says nothing
  }

  /* A or B: the place twice, as this mask has it and as the others have it. Which is which is never said, and nothing in the page tells it.
     The order comes from the place itself, so it is the same when they come back. */
  const views = [...document.querySelectorAll('.pair canvas')], eye = { x: 0, y: 0, s: 1 };  // eye: the point in the middle of both pictures, and their scale
  const pairs = (f) => compared(c) && f.sure && f.others != null;
  const ab = () => st.step === 'check' && !st.naming && pairs(flags()[st.flag]);
  const mineIsA = (f) => { let h = 2166136261; for (const ch of `${c.id}|${c.masks[st.mask].source}|${f.z}|${f.box}`) h = Math.imul(h ^ ch.charCodeAt(0), 16777619); return (h >>> 15 & 1) === 1; };
  const signs = signed(c), word_ = (k) => c.classes[k].toLowerCase();  // signs: our own materials, which need more than a colour. Those a person named have better colours
  const sizeOf = () => [views[0].clientWidth, views[0].clientHeight];
  function near(f) {  // the place fills both pictures, with some of what is around it
    const [w, h] = sizeOf(), room = 36, [x, y] = [f.box[2] - f.box[0], f.box[3] - f.box[1]], all = Math.min(w / (x + room), h / (y + room)), thin = 14 / (f.size / Math.max(x, y));
    // A sliver gets closer, so that it is at least 14 pixels wide on the screen, even if its ends are then outside
    Object.assign(eye, { x: (f.box[0] + f.box[2]) / 2, y: (f.box[1] + f.box[3]) / 2, s: Math.max(Math.min(w / W, h / H), Math.min(9, Math.max(all, Math.min(thin, all * 1.8)))) });
  }
  function closer(by, px, py) {  // px, py: the point under the pointer, from the middle, in pixels of the screen
    const [w, h] = sizeOf(), s = Math.min(20, Math.max(Math.min(w / W, h / H), eye.s * by));
    eye.x += px / eye.s - px / s; eye.y += py / eye.s - py / s; eye.s = s; drawPair();
  }
  function drawPair() {
    const [w, h] = sizeOf(), f = flags()[st.flag], o = st.z * W * H, v = st.data?.[st.mask], d = devicePixelRatio || 1, many = c.classes.length > 2, half = [w / 2 / eye.s, h / 2 / eye.s];
    if (!w) return;
    const hold = (x, r, n) => (r * 2 >= n ? n / 2 : Math.min(n - r, Math.max(r, x)));
    eye.x = hold(eye.x, half[0], W); eye.y = hold(eye.y, half[1], H);
    const x0 = Math.max(0, Math.floor(eye.x - half[0])), y0 = Math.max(0, Math.floor(eye.y - half[1])), x1 = Math.min(W, Math.ceil(eye.x + half[0])), y1 = Math.min(H, Math.ceil(eye.y + half[1]));
    views.forEach((canvas, n) => {
      if (canvas.width !== Math.round(w * d) || canvas.height !== Math.round(h * d)) { canvas.width = Math.round(w * d); canvas.height = Math.round(h * d); }
      const g = canvas.getContext('2d'), s = eye.s * d, theirs = (n === 0) !== mineIsA(f);
      g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, canvas.width, canvas.height);
      g.setTransform(s, 0, 0, s, w * d / 2 - eye.x * s, h * d / 2 - eye.y * s); g.imageSmoothingEnabled = true;
      if (st.img) g.drawImage(st.img, c.slices > 1 ? st.z % 8 * W : 0, c.slices > 1 ? Math.floor(st.z / 8) * H : 0, W, H, 0, 0, W, H);
      if (v && !st.plain) {
        const at = (x, y) => { if (x < 0 || y < 0 || x >= W || y >= H) return -1; const q = v[o + y * W + x]; return theirs && (q >> 4 & 63) === st.flag + 1 && x >= f.box[0] && x < f.box[2] && y >= f.box[1] && y < f.box[3] ? f.others : q & 15; };  // only between the corners, as a place in a volume goes on elsewhere
        const px = new ImageData(x1 - x0, y1 - y0), lines = {}, side = [[1, 0], [-1, 0], [0, 1], [0, -1]], dark = side.map(() => new Path2D()), dash = Math.max(1, Math.round(5 / eye.s));
        for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
          const k = at(x, y); if (!k) continue;
          px.data.set([...(many ? CLASS_RGB[k] : SINGLE), 40], ((y - y0) * (x1 - x0) + x - x0) * 4);
          side.forEach(([a, b], j) => { const q = at(x + a, y + b); if (q === k || q < 0) return; const line = (p) => { if (a) { const e = x + (a > 0); p.moveTo(e, y); p.lineTo(e, y + 1); } else { const e = y + (b > 0); p.moveTo(x, e); p.lineTo(x + 1, e); } };
            line(dark[j]); if (!signs || (k !== 3 || (x + y) % (2 * dash) < dash) && (k !== 1 || (x + y) % (5 * dash) >= dash)) line((lines[k] ??= side.map(() => new Path2D()))[j]); });  // a crack has a broken border, and platinum one with small gaps
        }
        const t = new OffscreenCanvas(x1 - x0, y1 - y0); t.getContext('2d').putImageData(px, 0, 0); g.imageSmoothingEnabled = false; g.drawImage(t, x0, y0);
        // Each material has its own border, drawn on its own side
        const wide = 2.5 / eye.s, stroke = (l, colour, width, cap) => { g.strokeStyle = colour; g.lineWidth = width; g.lineCap = cap; l.forEach((p, j) => { const [a, b] = side[j]; g.save(); g.translate(-a * wide / 2, -b * wide / 2); g.stroke(p); g.restore(); }); };
        stroke(dark, 'rgb(0 0 0 / .55)', wide + 2 / eye.s, 'square');  // so that a border also shows on a grey as light as itself
        for (const [k, l] of Object.entries(lines)) stroke(l, `rgb(${many ? CLASS_RGB[k] : SINGLE})`, wide, signs && (k === '1' || k === '3') ? 'butt' : 'square');
      }
      canvas.setAttribute('aria-label', `Picture ${'AB'[n]}: ${word_(theirs ? f.others : f.says)} inside the corners`);
      // Corners around the place, the same in both, as the two differ only inside them
      if (f.z === st.z) {
        const m = 7 / eye.s, in_ = 5 / eye.s, [a, e] = [f.box[0] - m, f.box[2] + m].map((x) => Math.min(eye.x + half[0] - in_, W - in_, Math.max(eye.x - half[0] + in_, in_, x))), [b, q] = [f.box[1] - m, f.box[3] + m].map((y) => Math.min(eye.y + half[1] - in_, H - in_, Math.max(eye.y - half[1] + in_, in_, y))), l = Math.min(14 / eye.s, (e - a) / 3, (q - b) / 3), p = new Path2D();
        for (const [x, y, i, j] of [[a, b, 1, 1], [e, b, -1, 1], [a, q, 1, -1], [e, q, -1, -1]]) { p.moveTo(x + i * l, y); p.lineTo(x, y); p.lineTo(x, y + j * l); }
        g.lineCap = 'butt'; g.lineWidth = 5 / eye.s; g.strokeStyle = 'rgb(0 0 0 / .6)'; g.stroke(p); g.lineWidth = 2 / eye.s; g.strokeStyle = '#fff'; g.stroke(p);
      }
    });
    const m = $('.map rect'); if (m) Object.entries({ x: eye.x - half[0], y: eye.y - half[1], width: half[0] * 2, height: half[1] * 2 }).forEach(([k, x]) => m.setAttribute(k, x));
  }
  views.forEach((canvas) => {
    let from = null; const mid = (e) => { const b = canvas.getBoundingClientRect(); return [e.clientX - b.left - b.width / 2, e.clientY - b.top - b.height / 2]; };
    canvas.onpointerdown = (e) => { from = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); };
    canvas.onpointermove = (e) => { if (!from) return; eye.x -= (e.clientX - from[0]) / eye.s; eye.y -= (e.clientY - from[1]) / eye.s; from = [e.clientX, e.clientY]; drawPair(); };
    canvas.onpointerup = canvas.onpointercancel = () => { from = null; };
    canvas.addEventListener('wheel', (e) => { e.preventDefault(); e.stopPropagation(); closer(Math.exp(-e.deltaY * (e.ctrlKey ? .01 : .002)), ...mid(e)); }, { passive: false });
  });
  new ResizeObserver(() => { if (ab()) drawPair(); }).observe($('.pair'));
  const plain = (on) => { if (st.plain === on) return; st.plain = on; $('#plain').setAttribute('aria-pressed', on); if (ab()) drawPair(); };
  $('#plain').onpointerdown = () => plain(true); $('#plain').onpointerup = $('#plain').onpointerleave = $('#plain').onpointercancel = () => plain(false);
  $('#plain').onclick = (e) => { if (!e.detail) plain(!st.plain); };  // with the keyboard or a screen reader: on, and off again
  $('#plain').oncontextmenu = (e) => e.preventDefault();

  /* Looking around: drag, scroll, pinch on a trackpad, or the buttons */
  const look = (k, cx = .5, cy = .5) => {
    k = Math.min(10, Math.max(1, k));
    st.x += cx * (1 / st.k - 1 / k); st.y += cy * (1 / st.k - 1 / k); st.k = k; place();
  };
  const at01 = (e) => { const b = frame.getBoundingClientRect(); return [(e.clientX - b.left) / b.width, (e.clientY - b.top) / b.height]; };
  $('.view').addEventListener('wheel', (e) => { e.preventDefault(); still(); look(st.k * Math.exp(-e.deltaY * (e.ctrlKey ? .01 : .002)), ...at01(e)); }, { passive: false });
  let grab = null;
  const spotAt = (e) => { const [x, y] = at01(e); return [Math.min(W, Math.max(0, (st.x + x / st.k) * W)), Math.min(H, Math.max(0, (st.y + y / st.k) * H))]; };
  const hint = () => (st.line?.from ? `<path class="halo" d="${c.masks[st.line.from.m].flags[st.line.from.i].path}"/><path class="outline away" d="${c.masks[st.line.from.m].flags[st.line.from.i].path}"/>` : '');  // the place they were asked about, faint
  const trail = () => { $('.zoom svg').innerHTML = `${hint()}<path class="halo" d="M${st.line.points.map((p) => p.map((v) => v.toFixed(1)).join(' ')).join('L')}"/><path class="outline lit" d="M${st.line.points.map((p) => p.map((v) => v.toFixed(1)).join(' ')).join('L')}"/>`; };
  frame.onpointerdown = (e) => {
    if (st.step === 'draw') { if (e.button) return; e.preventDefault(); frame.setPointerCapture(e.pointerId); st.line.points = [spotAt(e)]; st.line.on = true; return; }
    if (e.target.closest('.pin') || st.k === 1) return; grab = [e.clientX, e.clientY]; frame.setPointerCapture(e.pointerId); still(); };
  frame.onpointermove = (e) => {
    if (st.step === 'draw') {
      if (!st.line.on) return;
      for (const x of e.getCoalescedEvents?.().length ? e.getCoalescedEvents() : [e]) { const p = spotAt(x), q = st.line.points.at(-1); if (Math.hypot(p[0] - q[0], p[1] - q[1]) * st.k > 1.5) st.line.points.push(p); }
      return trail();
    }
    if (!grab) return; const b = frame.getBoundingClientRect(); st.x -= (e.clientX - grab[0]) / b.width / st.k; st.y -= (e.clientY - grab[1]) / b.height / st.k; grab = [e.clientX, e.clientY]; place(); };
  frame.onpointerup = frame.onpointercancel = (e) => {
    grab = null;
    if (st.step !== 'draw' || !st.line.on) return;
    st.line.on = false;
    const p = st.line.points, area = Math.abs(p.reduce((a, [x, y], i) => { const [u, v] = p[(i + 1) % p.length]; return a + x * v - u * y; }, 0)) / 2;
    if (e.type === 'pointercancel' || p.length < 4 || area < 6) { st.line.points = null; return draw(); }  // a click, not an outline
    while (st.line.points.length > 2000) st.line.points = st.line.points.filter((_, i) => i % 2 === 0);
    st.step = 'name'; panel(); draw();
  };
  const still = () => { zoom.style.transition = 'none'; }, glide = () => { zoom.style.transition = ''; };
  $('#in').onclick = () => { if (ab()) return closer(1.6, 0, 0); glide(); look(st.k * 1.6); }; $('#out').onclick = () => { if (ab()) return closer(1 / 1.6, 0, 0); glide(); look(st.k / 1.6); };
  $('#whole').onclick = () => { if (ab()) return closer(0, 0, 0); glide(); st.k = 1; place(); };
  document.querySelectorAll('[data-look]').forEach((b) => (b.onclick = () => { st.view = b.dataset.look; draw(); }));
  if (c.slices > 1) { $('.jump input').oninput = (e) => { st.z = +e.target.value; draw(); }; $('#back-z').onclick = () => { st.z = flags()[st.flag].z; draw(); };
    $('.bars').onclick = (e) => { const b = $('.bars').getBoundingClientRect(); st.z = Math.min(c.slices - 1, Math.max(0, Math.floor((e.clientX - b.left) / b.width * c.slices))); draw(); }; }

  const tip = (f) => f.path.slice(1, -1).split('L').map((p) => p.split(' ').map(Number)).reduce((a, b) => (b[1] < a[1] ? b : a));
  // Which mask the result is about: the one chosen in the list, else the one that fits the answers best, else the tool's best.
  const locked = () => !!said(c).outcome;  // once they have decided, their answers stay as they were decided on. Undoing that opens them again
  const asked = () => told(c).filter((t) => t.v !== 'unsure' && !(t.v === 'else' && !drawn(t.f))).length;
  const ranked = () => (asked() ? [...c.order].sort((a, b) => { const x = tally(c, a), y = tally(c, b); return (y.right - y.wrong) - (x.right - x.wrong); }) : c.order);
  const sel = () => st.pick ?? (st.step === 'check' ? st.mask : said(c).outcome === 'accept' ? said(c).mask : ranked()[0]);
  // The places on screen: while checking, those of the mask being asked about. In the result, also every place already answered.
  const places = () => (st.step === 'check' ? flags().map((f, i) => ({ m: st.mask, i, f })).filter(({ i }) => got(i) != null || i === st.flag || due(st.mask).includes(i))
    : [...shown1(), ...(asked() ? [] : doubts(sel()).map(({ f, i }) => ({ m: sel(), i, f })).filter((x) => answers()[`${x.m}:${x.i}`] == null))]);
  const shown1 = () => told(c).filter((x) => x.v !== 'else' || !drawn(x.f));  // a place they drew themselves is there once, as their drawing
  // The places that the result names: what the tool asks about, or else the less clear ones
  const doubts = (j) => c.masks[j].flags.map((f, i) => ({ f, i })).slice(0, first(c, c.masks[j]) || ROUND);
  // Places on this slice. The one being asked about stays visible on every slice, dashed, so the eye keeps its spot.
  // The other places wait in the panel, so only one thing on the image asks for attention.
  const here = () => (st.step === 'result' && !asked() && look_() !== 'error' ? [] : places().filter(({ f, i }) => (st.step === 'check' ? i === st.flag : f.z === st.z)));
  const verdict = ({ m, i, f }) => { const v = m === 's' ? f.says : answers()[`${m}:${i}`]; if (v == null) return ''; const a = agrees(f, v, sel()); return a == null ? 'unsure' : a ? 'right' : look_() === 'mask' && fixed().some((x) => x.m === m && x.i === i) ? 'fixed' : 'wrong'; };
  const VERDICT = { right: 'the mask is right', wrong: 'the mask is wrong', fixed: 'corrected', unsure: 'not sure' }, SIGN = { right: 'accept', wrong: 'x', fixed: 'pencil' };
  // The corrected mask, as the page shows it: [its pixels, which of them changed]. Worked out once for each set of answers
  let made = {};
  function corrected(j) {
    const key = `${j}|${fixKey(c, j)}`;
    if (made.key !== key) {
      const out = st.data[j].slice(), changed = new Uint8Array(W * H);
      for (const { m, i, f, to } of fixes(c, j)) {
        const region = m === 's' ? within(f.path) : null;
        for (let y = f.box[1]; y < f.box[3]; y++) for (let x = f.box[0]; x < f.box[2]; x++) {
          const n = y * W + x;
          if (region ? region[n] : (st.data[m][n] >> 4 & 63) === i + 1) { if ((out[n] & 15) !== to) changed[n] = 1; out[n] = to; }
        }
      }
      made = { key, out, changed };
    }
    return made;
  }
  const within = (path) => {  // the pixels with their middle inside an outline. The same sum as inside() in correct.py, or the file would not be what they saw
    const p = path.slice(1, -1).split('L').map((q) => q.split(' ').map(Number)), turn = new Int16Array(W * H);
    p.forEach(([x0, y0], i) => {
      const [x1, y1] = p[(i + 1) % p.length], down = y1 > y0, [a, b, e, d] = down ? [x0, y0, x1, y1] : [x1, y1, x0, y0];
      for (let y = Math.max(0, Math.ceil(b - .5)); y < Math.min(H, Math.ceil(d - .5)); y++) { const x = Math.max(0, Math.ceil(a + (y + .5 - b) / (d - b) * (e - a) - .5)); if (x < W) turn[y * W + x] += down ? 1 : -1; }
    });
    for (let y = 0; y < H; y++) for (let x = 1; x < W; x++) turn[y * W + x] += turn[y * W + x - 1];
    return turn;
  };
  const mark = (x) => { const v = st.step === 'check' ? '' : verdict(x); return SIGN[v] ? icon(SIGN[v], 14) : v ? '?' : count_(x); };
  const count_ = (x) => places().findIndex((y) => y.m === x.m && y.i === x.i) + 1;
  const fixed = () => (st.step === 'check' ? [] : fixes(c, sel()));
  const asking = () => st.step === 'check';  // who draws has left A and B, and must see the mask to go round what is wrong in it
  const look_ = () => (asking() ? 'none' : st.view === 'before' && !fixed().length ? null : st.view) ?? (st.step === 'draw' || st.step === 'name' ? 'mask' : null) ?? (asked() || !(st.doubts || r !== 'accept' && first(c, c.masks[sel()])) ? 'mask' : 'error');

  function place() {  // where the picture sits; cheap, so it can run on every drag step
    st.x = Math.min(1 - 1 / st.k, Math.max(0, st.x)); st.y = Math.min(1 - 1 / st.k, Math.max(0, st.y));
    zoom.style.transform = `scale(${st.k}) translate(${-st.x * 100}%, ${-st.y * 100}%)`;
    frame.style.setProperty('--k', st.k); frame.style.cursor = st.step === 'draw' ? 'crosshair' : st.k > 1 ? 'grab' : ''; frame.style.touchAction = st.k > 1 || st.step === 'draw' ? 'none' : '';
    if (ab()) { $('.map').hidden = false; $('#whole').disabled = $('#out').disabled = false; $('.pins').innerHTML = ''; return drawPair(); }
    $('.map').hidden = st.k < 1.05;
    const box = $('.map rect'); if (box) { box.setAttribute('x', st.x * W); box.setAttribute('y', st.y * H); box.setAttribute('width', W / st.k); box.setAttribute('height', H / st.k); }
    $('#whole').disabled = $('#out').disabled = st.k === 1;
    const taken = [], box_ = frame.getBoundingClientRect();
    $('.pins').innerHTML = (st.step === 'draw' || st.step === 'name' ? [] : here()).map((q) => {
      const { f, i, m } = q, spot = ([px, py]) => [(px / W - st.x) * st.k, (py / H - st.y) * st.k], seen = ([x, y]) => x >= 0 && x <= 1 && y >= 0 && y <= 1;
      const line = f.path.slice(1, -1).split('L').map((p) => spot(p.split(' ').map(Number))).filter(seen), gap = ([x, y]) => Math.min(99, ...taken.map(([a, b]) => Math.hypot((a - x) * box_.width, (b - y) * box_.height)));
      if (!line.length) return '';
      // At the top of its place, or where another pin is: at the point of its own outline that is free
      const top = spot(tip(f)), [x, y] = seen(top) && gap(top) > 23 ? top : line.reduce((a, b) => (gap(b) > gap(a) ? b : a));
      taken.push([x, y]);
      const v = st.step === 'check' ? '' : verdict(q);
      return `<button class="pin ${v}" aria-label="Place ${count_(q)}${v ? `, ${VERDICT[v]}` : ''}" aria-current="${st.step === 'check' && i === st.flag}" data-pin="${m}:${i}" style="left:${Math.min(.97, Math.max(.03, x)) * 100}%;top:${Math.min(.96, Math.max(.04, y)) * 100}%">${mark(q)}</button>`;
    }).join('');
    document.querySelectorAll('[data-pin]').forEach((b) => (b.onclick = () => { const [m, i] = b.dataset.pin.split(':'); const f = m === 's' ? said(c).spots[i] : c.masks[m].flags[i]; if (locked() || m !== 's' && answers()[`${m}:${i}`] == null && st.step === 'result') return aim(f); if (m === 's') return name_(+i); st.mask = +m; pick(+i); }));
  }
  function draw() {
    const g = $('.zoom canvas').getContext('2d');
    if (st.img) c.slices > 1 ? g.drawImage(st.img, st.z % 8 * W, Math.floor(st.z / 8) * H, W, H, 0, 0, W, H) : g.drawImage(st.img, 0, 0, W, H);
    const view = look_(), two_ = ab(); st.value = null;
    frame.hidden = two_; $('.pair').hidden = $('#plain').hidden = !two_; $('.view').classList.toggle('both', two_);
    (two_ ? $('.under') : $('.view')).append($('.map'));  // beside the pictures it would hide a part of one of them
    if (st.data && view !== 'none') {
      const fix = view !== 'before' && fixed().length ? corrected(sel()) : null, v = fix ? fix.out : st.data[sel()], o = st.z * W * H, px = new ImageData(W, H), many = c.classes.length > 2;
      const error = view === 'error', checked = c.masks[sel()].flags.map((f, i) => answers()[`${sel()}:${i}`] != null);  // they looked there, so it is not in doubt any more
      if (error) st.value = (x, y) => { const n = v[o + y * W + x]; return checked[(n >> 4 & 63) - 1] ? 0 : n >> 10; };
      const put = (i, [r, g, b], a) => { px.data[i * 4] = r; px.data[i * 4 + 1] = g; px.data[i * 4 + 2] = b; px.data[i * 4 + 3] = a; };
      for (let i = 0; i < W * H; i++) {
        const k = v[o + i] & 15, doubt = error && !checked[(v[o + i] >> 4 & 63) - 1] ? v[o + i] >> 10 : 0;
        if (doubt) { put(i, DOUBT[doubt], 225); continue; }
        if (!k) continue;
        const edge = (i % W < W - 1 && (v[o + i + 1] & 15) !== k) || (i + W < W * H && (v[o + i + W] & 15) !== k);
        if (error) { if (edge) put(i, [215, 215, 215], 150); continue; }  // only where the mask has its borders. Red is the one colour here, or a crack would look like a mistake
        put(i, many ? CLASS_RGB[k] : SINGLE, edge ? 255 : dotted(c, k, i % W, Math.floor(i / W)) ? 210 : fix?.changed[i] ? st.glow : 96);
      }
      const t = new OffscreenCanvas(W, H); t.getContext('2d').putImageData(px, 0, 0); g.drawImage(t, 0, 0);
    }
    $('.zoom canvas').setAttribute('aria-label', view === 'none' ? 'The image' : view === 'error' ? `The image, with where mask ${sel() + 1} is likely wrong` : `The image with mask ${sel() + 1}${fixed().length && view !== 'before' ? ', corrected' : ''}`);
    outlines();
    $('.map canvas').getContext('2d').drawImage($('.zoom canvas'), 0, 0);
    document.querySelectorAll('[data-look]').forEach((b) => { const k = b.dataset.look; b.setAttribute('aria-checked', k === view); b.hidden = k === 'before' ? !fixed().length : k === 'error' && (st.step !== 'result' || c.masks[sel()].blind); if (k === 'mask') b.textContent = fixed().length ? 'Corrected' : 'Mask'; });
    $('.looks').hidden = asking();  // while asking there is the plain image: it says nothing about any mask
    $('.keys').innerHTML = view === 'none' && !two_ ? '' : (view === 'error' ? [scaleBar()] : st.data ? legend.filter((_, k) => has(k + 1)) : legend).join('');
    if (c.slices > 1) {
      const p = c.masks[sel()].profile, most = Math.max(...p, 1), f = flags()[st.flag];
      $('.bars').style.visibility = p.some(Boolean) ? '' : 'hidden'; $('.track').title = p.some(Boolean) ? 'Tall bars have more to check' : '';
      document.querySelectorAll('.bars i').forEach((el, i) => { el.style.height = `${100 * p[i] / most}%`; el.className = i === st.z ? 'on' : ''; });
      $('.jump input').value = st.z; $('#z-now').textContent = `Slice ${slice(st.z)} of ${c.raw[2]}`;
      $('#back-z').hidden = !(st.step === 'check' && f && f.z !== st.z); if (f) $('#back-z').textContent = `Back to place ${nth(st.flag)}`;
    }
    place(); keyAt();
  }
  function outlines() {  // apart from draw(), as pointing at a place in the list only changes these
    const own = st.step === 'name' && st.line.points && { path: `M${st.line.points.map((q) => q.map((v) => v.toFixed(1)).join(' ')).join('L')}Z` }, lit = own || (st.step === 'check' ? flags()[st.flag] : st.lit);
    // After their answers only what is wrong in the mask has an outline, so the eye goes there. The others keep their pin
    const shown_ = here().filter((x) => st.step !== 'result' || x.f === st.lit || !asked() || ['wrong', 'fixed'].includes(verdict(x)));
    const lines = (lit ? `<path class="dark" fill-rule="evenodd" d="M0 0H${W}V${H}H0Z${lit.path}"/>` : '')
      + (own ? [{ f: { ...own, z: st.z } }] : st.step === 'draw' ? [] : shown_).map(({ f }) => `<path class="halo" d="${f.path}"/><path class="outline ${lit && (own || st.step === 'check' || f === lit) ? 'lit' : ''} ${lit && st.arrived ? 'arrive' : ''} ${f.z === st.z ? '' : 'away'}" d="${f.path}"/>`).join('');
    st.arrived = false;
    $('.zoom svg').innerHTML = (st.step === 'draw' ? hint() : '') + lines; $('.map svg').innerHTML = `${lines}<rect/>`;
  }
  function aim(f) {  // go to a place
    st.z = f.z; glide();
    const w = (f.box[2] - f.box[0]) / W, h = (f.box[3] - f.box[1]) / H;
    st.k = Math.min(2.5, Math.max(1, .3 / Math.max(w, h))); st.x = (f.box[0] + f.box[2]) / 2 / W - .5 / st.k; st.y = (f.box[1] + f.box[3]) / 2 / H - .5 / st.k;
    draw();
  }
  function pick(i) {
    const f = flags()[i];
    Object.assign(st, { step: 'check', more: false, arrived: true, flag: i, pick: null, view: null, lit: null, line: null, plain: false, naming: typeof got(i) === 'number' || got(i) === 'else' && !drawn(f) });
    panel(); aim(f); if (ab()) { near(f); drawPair(); }
  }
  function result(_, keep = null) {
    if (st.k > 1) { const pins = $('.pins'); pins.classList.add('late'); setTimeout(() => pins.classList.remove('late'), 260); }  // the image zooms out under them
    Object.assign(st, { step: 'result', pick: keep, view: null, lit: null, k: 1 }); glide(); const p = places()[0]; if (p) st.z = p.f.z; panel(); draw(); glow(); }
  // What was corrected lights up and settles, so the eye finds it
  function glow() {
    if (!fixed().length) return;
    const from = performance.now(), still_ = matchMedia('(prefers-reduced-motion: reduce)').matches;
    const step = (t) => { const x = still_ ? 1 : Math.min(1, (t - from) / 900); st.glow = Math.round(240 - 60 * x * x); if ($('.frame') !== frame || st.step !== 'result') return; draw(); if (x < 1) requestAnimationFrame(step); };
    requestAnimationFrame(step);
  }

  /* Check: one place, one question, answered by looking */
  // Offered are all the materials that any mask has there, always in the same order, so the buttons do not tell which mask says what.
  // Where that is only one, all there are: one alone would give the mask's answer away
  const two = (f) => (c.classes.length < 3 ? [[c.classes[1], 1], [c.classes[1] === 'Vesicle' ? 'Not a vesicle' : `Not ${norm(c.classes[1])}`, 0]]
    : all_().filter(([, k]) => one(f) || f.by.includes(k)).sort((a, b) => !a[1] - !b[1]));
  const one = (f) => f.by.every((k) => k === f.by[0]);
  // Every material there is, for "something else" and for a spot they drew
  const all_ = (but = []) => c.classes.map((n, k) => [n, k]).filter(([, k]) => !but.includes(k));
  const choices = (f) => (pairs(f) ? [...all_().sort((a, b) => !a[1] - !b[1]), ['A mix', 'else']] : st.more ? [...all_(f.by), ['A mix', 'else']] : two(f));
  const answerButtons = (list, now) => list.map(([name, v]) => `<button class="answer" data-say="${v}" aria-pressed="${now === v}">${swatch(name)}<span><b>${esc(name)}</b>${Object.hasOwn(CLASS_NOTE, name) ? CLASS_NOTE[name] : ''}</span><kbd>${keyOf(name, v)}</kbd></button>`).join('');
  const value = (v) => (/^\d+$/.test(v) ? +v : v);
  // The same key always means the same thing, whatever order the answers are in.
  const keyOf = (name, v) => (ANSWERS[v] || Math.max(0, c.classes.indexOf(name)));
  const swatch = (name) => { const k = c.classes.indexOf(name); return `<i class="swatch" style="${k > 0 ? `background:var(--class-${c.classes.length > 2 ? k : 'single'})` : ''}"></i>`; };
  const extra = (f) => [...(pairs(f) ? [['Back', 'pair']] : st.more ? [['Back', 'less']] : c.classes.length < 3 ? [] : one(f) ? [['A mix', 'else']] : [['Something else', 'more']]), ['Not sure', 'unsure']];
  const same = (i) => due(st.mask).filter((j) => j !== i && flags()[j].by.join() === flags()[i].by.join());
  const word = (f, v) => { const k = means(f, v); return v === 'unsure' ? 'not sure' : k == null ? 'a mix' : norm(!k && c.classes.length < 3 ? two(f)[1][0] : c.classes[k]); };
  const letter = (f, v) => (!pairs(f) || v !== 'mask' && v !== 'others' ? '' : (v === 'mask') === mineIsA(f) ? 'A' : 'B');
  async function answer(list, v) {
    if (v === 'more' || v === 'less') { st.more = v === 'more'; return panel(); }
    if (v === 'pair' || v === 'name') { st.naming = v === 'name'; panel(); aim(flags()[st.flag]); if (ab()) { near(flags()[st.flag]); drawPair(); } return; }
    if (!meant()) return;
    if (v === 'A' || v === 'B') v = (v === 'A') === mineIsA(flags()[st.flag]) ? 'mask' : 'others';
    if (typeof v === 'number') v = v === flags()[list[0]].says ? 'mask' : v === flags()[list[0]].others ? 'others' : v;
    const before = Object.fromEntries(list.map((i) => [fkey(i), got(i) ?? null]));
    if (!await tell(answerLines(c, Object.fromEntries(list.map((i) => [fkey(i), v])))) || !here_()) return;
    st.last = { list, v, before, by: st.naming ? '' : letter(flags()[list[0]], v) };
    open() >= 0 ? pick(open()) : result();
  }
  /* A mistake the tool did not ask about: draw around it, say what it is */
  const spotLine = (id, path, says) => ({ kind: 'spot', ...about(c), spot: id ?? null, path: path || null, says });
  const raw = ([x, y]) => [Math.min(c.raw[0], x * c.step[0]), Math.min(c.raw[1], y * c.step[0])];
  // From a question, it is their answer about that place: the drawing, and "a mix, or something else" for the place, so that it asks no more
  const drawn = (f) => Object.values(said(c).spots || {}).some((x) => !apart(x, f));
  const vague_ = (x) => x.v === 'unsure' || x.v === 'else' && !drawn(x.f);  // still open
  function drawing() { const from = st.step === 'check' ? { m: st.mask, i: st.flag } : st.line?.from; st.line = { on_: sel(), from }; Object.assign(st, { step: 'draw', last: null, view: null, pick: st.line.on_ }); panel(); draw(); }
  const leave = () => { const { from, on_ } = st.line; if (!from) return result(null, on_); st.mask = from.m; pick(from.i); };
  function name_(id) { const f = said(c).spots[id]; st.step = 'name'; st.line = { id, on_: sel(), says: f.says, points: f.path.slice(1, -1).split('L').map((p) => p.split(' ').map(Number)) }; panel(); draw(); }
  async function spotIs(k) {
    if (!meant()) return;
    const { id, points, on_, from } = st.line, old = id && said(c).spots?.[id], before = new Set(Object.keys(said(c).spots || {}));
    const key = from && `${from.m}:${from.i}`, was_ = from && (answers()[key] ?? null), spot_ = from && c.masks[from.m].flags[from.i];
    const xs = points?.map((p) => p[0]), ys = points?.map((p) => p[1]), far = !!from && apart({ z: spot_.z, box: [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)] }, spot_);  // they drew, but not at this place: so it stays open
    if (!await tell([spotLine(id, points?.map(raw), k), ...(from && !far ? answerLines(c, { [key]: 'else' }) : [])]) || !here_()) return;
    const now_ = id ?? +Object.keys(said(c).spots || {}).find((x) => !before.has(x));
    st.last = { spot: now_, was: old ? { path: old.path.slice(1, -1).split('L').map((p) => raw(p.split(' ').map(Number))), says: old.says } : null };
    if (from) { Object.assign(st, { mask: from.m, flag: from.i }); Object.assign(st.last, { list: [from.i], v: 'else', on: from.m, far, before: far ? {} : { [key]: was_ } }); return far ? pick(from.i) : open() >= 0 ? pick(open()) : result(); }
    result(null, on_);  // they drew on this mask, so this is the one they want to see
  }
  const nth = (i) => places().findIndex((x) => x.i === i) + 1;
  const listed = (l) => l.map((j) => places().findIndex((x) => x.i === j) + 1).join(', ').replace(/, (\d+)$/, ' and $1');
  function lastLine() {
    if (!st.last) return '';
    const { list, v } = st.last, i = list[0], more = v === 'unsure' || v === 'else' || pairs(flags()[i]) ? [] : same(i), n = list.length, say = esc(word(flags()[i], v));
    return `<div class="last" role="status"><p>${st.last.far ? 'You drew somewhere else. This place is still open.' : `${n > 1 ? `${n} places: you` : 'You'} ${st.last.spot ? 'drew it yourself' : st.last.by ? `chose ${st.last.by}` : `said ${say}`}`}</p><button class="link" id="undo">Undo answer</button>${more.length ? `<button class="link" id="more">Answer ${say} for ${more.length === 1 ? 'place' : 'places'} ${listed(more)} too</button>` : ''}</div>`;
  }
  /* Result: what the tool found, changed by what the person said. One conclusion, then the ranking it rests on */
  function conclusion() {  // what is still open is on the blue button under it, which stays blue until nothing is
    const t = asked(), top = t ? sel() : ranked()[0], w = tally(c, top), n = w.right + w.wrong, one = c.masks.length === 1, name = `Mask ${top + 1}`, lead = ranked()[0], moved = t && top === lead && top !== c.order[0];
    const vague = told(c).filter(vague_).length, fx = fixes(c, top);
    const why = `${moved ? `It fits your answers better than mask ${c.order[0] + 1}. ` : ''}${top !== lead && !tally(c, lead).wrong ? `Mask ${lead + 1} fits without changes.` : ''}`;
    if (said(c).outcome === 'accept') return [`You accepted mask ${said(c).mask + 1}${said(c).corrected ? ', with your corrections' : ''}`, ''];
    if (said(c).outcome) return ['You sent this back', `Next: ${STEP[said(c).next].toLowerCase()}${said(c).again ? `. ${AGAIN}.` : ''}`];
    if (t && fx.length && fx.length === w.wrong) return [`${name}, with your corrections`, `${plural(fx.length, 'place')} changed. ${why}`];
    if (t && !w.right) return [one || top !== lead ? 'This mask does not fit what you saw' : 'No mask fits what you saw', why];
    if (t && !w.wrong) return [`${name} fits what you saw`, why];
    if (t && one) return [`${name} is wrong in ${w.wrong} of the ${n} places you checked`, ''];
    if (t) return [top === lead ? `${name} comes closest to what you saw` : `${name} fits part of what you saw`, why];
    if (vague) return ['You were not sure', 'Look at the whole image and decide.'];
    if (held(c)) return [said(c).held === 'changed' ? 'This image or its masks changed' : said(c).held === 'kind' ? 'Another object, or other numbers' : said(c).held === 'answers' ? 'Your answers changed' : 'The tool leaves this one to you', held(c)];
    if (r === 'accept') return [`The tool accepted mask ${top + 1}`, ''];
    if (r === 'reject') return ['The tool sent this back', 'No mask is good enough.'];
    if (best(c).blind) return ['Look for yourself', c.why.replace(/ Look for yourself\.$/, '')];
    const places_ = first(c, best(c)), more = c.limit && (c.problem || !places_ && !compared(c)) ? c.limit : '';  // else it stands with the checks
    const shy = compared(c) && !places_ && unseen(top).length;  // "nothing stands out" alone led a person in a hurry to accept (design-critics/round-two-first-time.md)
    if (shy) return [`No clear mistake, but ${plural(shy, 'place')} to check`, more];
    if (compared(c) && !places_) return ['Nothing stands out, so look for yourself', `All masks can share a mistake. ${more}`];
    if (!places_) return ['The tool is not sure. You decide.', more];
    return [`${one ? 'This mask' : `${name} looks best, but`} ${compared(c) ? 'is likely' : 'may be'} wrong in ${plural(places_, 'place')}`, more];
  }
  const scale = () => {  // one line from 0 to 100 with the limits of this mode, if the judge says where they are
    if (!c.cuts?.[mode]) return '';
    const [yes, no] = c.cuts[mode].map((x) => Math.round(x * 100)), q = pc(best(c).quality), zone = c.verdict[mode];
    return `<div class="scale" role="img" aria-label="Best mask's score ${q} out of 100. Below ${no} is sent back, from ${no} the tool asks you, from ${yes} it accepts.">
      <div class="zones"><span style="width:${no}%">Send back</span><span style="width:${yes - no}%">Ask you</span><span style="width:${100 - yes}%">Accept</span></div>
      <div class="line" style="--no:${no}%;--yes:${yes}%"><i style="left:${no}%"></i><i style="left:${yes}%"></i><u class="on ${zone}" style="left:${q}%"></u></div></div>`;
  };
  const ranking = () => {
    const t = asked(), on = sel(), lies = byOverlap(c), why = `${on === c.order[0] && c.limit && !c.problem && !best(c).blind && !lies ? `<p class="small">${esc(c.limit)}</p>` : ''}${checks(c.masks[on])}`;
    const q = best(c).quality;
    return `${ranked()[0] !== c.order[0] || q == null ? '' : lies ? `<h3>Why it asks you</h3><p class="small because">${esc(c.limit)}</p>` : `<h3>Best mask's score</h3><p class="one-score"><b class="num">${pc(q)}</b> out of 100</p>${scale()}`}
      ${c.masks.length > 1 ? `<h3 id="rank-h">${t ? 'Ranking by your answers' : even(c) ? 'Masks, in no order' : 'Ranking'}</h3><div class="rank" role="radiogroup" aria-labelledby="rank-h">
      ${ranked().map((j) => { const x = c.masks[j], w = tally(c, j); return `<button role="radio" aria-checked="${j === on}" data-mask="${j}"><b>Mask ${j + 1}</b>${x.source ? `<small>from ${esc(x.source)}</small>` : ''}${t ? `<small>fits ${w.right} of ${w.right + w.wrong}</small>` : ''}</button>`; }).join('')}</div>` : ''}
      ${why ? `<details ${st.open ? 'open' : ''} id="checks"><summary>What it checked${icon('down')}</summary>${why}</details>` : ''}`;
  };
  // What is wrong there, in words: what this mask says against what each of the others says
  function against(f, j) {
    const n = c.masks.length - 1, count = {}, name = (k) => `<span class="named">${swatch(c.classes[k])}${esc(c.classes[k])}</span>`;
    f.by.forEach((k, m) => { if (m !== j && k !== f.by[j]) count[k] = (count[k] || 0) + 1; });
    const l = Object.entries(count).sort((a, b) => b[1] - a[1]), it = `${c.slices > 1 ? `Slice ${slice(f.z)}: ` : ''}${name(f.by[j])}`;
    if (!n) return it;
    if (!l.length) return `${it}. ${n === 1 ? 'The other one draws' : 'The others draw'} it a little differently`;
    return `${it}, ${n === 1 ? 'the other' : n > 2 ? 'others' : l.length > 1 || l[0][1] > 1 ? 'the others' : 'one other'} ${l.map(([k]) => name(k)).join(' or ')}`;  // how many is the number beside it, and a second count would differ, as that one goes over every pixel
  }
  const slice = (z) => Math.min(c.raw[2], z * c.step[1] + 1);
  const spotRow = (m, i, pin, text, back_ = '') => `<div class="spot"><button data-at="${m}:${i}">${pin}<span>${text}</span></button>${back_}</div>`;
  function spots() {  // the places of the result, one sentence each. Pointing at one lights it up in the image
    const j = sel(), n = c.masks[j].flags.length;
    if (told(c).length) return `<div class="part"><h3>Your answers</h3>${shown1().map((x) => { const v = verdict(x), here_ = c.classes[x.f.by[j]]; return spotRow(x.m, x.i, `<span class="pin ${v}">${mark(x)}</span>`, (c.slices > 1 ? `Slice ${slice(x.f.z)}: ` : '') + (v === 'fixed' ? `Was ${esc(norm(here_))}, now ${esc(word(x.f, x.v))}` : v === 'unsure' ? 'Not sure' : `You said ${esc(word(x.f, x.v))}${v === 'wrong' ? `, mask ${j + 1} ${esc(norm(here_))}` : ''}`), locked() ? '' : `<button class="link" data-back="${x.m}:${x.i}" aria-label="${v === 'fixed' ? `Put place ${count_(x)} back as it was` : `Undo the answer about place ${count_(x)}`}">${v === 'fixed' ? 'Put back' : 'Undo'}</button>`); }).join('')}</div>`;
    if (!n) return '';
    const many = (k, w) => (n < MOST ? plural(k, w) : `${k} or more ${w}s`), rows = doubts(j).map(({ f, i }, k) => spotRow(j, i, `<span class="pin">${k + 1}</span>`, against(f, j), `<span class="worth num" data-worth="${i}"></span>`)).join('');
    if (r !== 'accept' && first(c, c.masks[j])) return `<div class="part"><h3>${compared(c) ? 'Likely' : 'May be'} wrong</h3><span class="worth-head">${others > 1 ? 'Disagree' : 'Doubt'}</span>${rows}</div>`;
    // Of an accepted image: what they are, and not how many, as that reads like a reason against it. The number is inside
    const what = r !== 'accept' ? many(n, 'less clear place') : others > 1 ? 'Where other masks differ' : others ? 'Where the other mask differs' : 'Where the tool has some doubt', all = doubts(j).length;
    return `<div class="part"><details id="doubts" ${st.doubts ? 'open' : ''}><summary>${what}${icon('down')}</summary>${r === 'accept' && n > all ? `<p class="small">The first ${all} of ${many(n, 'place')}.</p>` : ''}${rows}</details></div>`;
  }
  function panel() {
    drawnFor = JSON.stringify(said(c));
    if (route(c) !== r) { r = route(c); $('.top').outerHTML = top(); }  // an answer can take the Accept of the tool away
    const had = document.activeElement?.closest('.panel'), n = flags().length;
    let main, foot;
    if (st.step === 'check') {
      const f = flags()[st.flag];
      main = `<div class="part">
        <div class="spots">${places().map((x) => `<button class="pin ${got(x.i) != null ? 'done' : ''}" data-pick="${x.i}" aria-current="${x.i === st.flag}" aria-label="Place ${count_(x)}, ${got(x.i) != null ? 'answered' : 'not answered yet'}">${mark(x)}</button>`).join('')}</div>
        ${ab() ? `<h2 class="question" tabindex="-1">Which one fits the image better?</h2><p>${c.slices > 1 ? 'Your answer ranks the masks. It does not correct what is between the corners.' : 'Your answer corrects what is between the corners.'}</p>
        <div class="answers pick">${['A', 'B'].map((n) => `<button class="answer" data-ab="${n}" aria-pressed="${letter(f, got(st.flag)) === n}"><b>${n}</b><kbd>${n}</kbd></button>`).join('')}</div>
        <div class="others finer">${c.classes.length > 2 ? '<button class="btn quiet" data-say="name">Neither fits, name the material <kbd>E</kbd></button>' : ''}${c.slices > 1 ? '' : '<button class="btn quiet" id="own">Neither fits, draw the edge <kbd>D</kbd></button>'}<button class="btn quiet" data-say="unsure" aria-pressed="${got(st.flag) === 'unsure'}">${c.slices > 1 ? 'Not sure, or both are wrong' : 'Not sure'} <kbd>U</kbd></button></div>` : `<h2 class="question" tabindex="-1">What is inside the outline?</h2>${c.slices > 1 ? `<p>${c.masks.length > 1 ? 'Your answer ranks the masks. It does not correct them.' : 'Your answer does not correct the mask.'}</p>` : ''}
        <div class="answers">${answerButtons(choices(f), got(st.flag) == null ? null : means(f, got(st.flag)))}</div>
        <div class="others">${extra(f).map(([name, v]) => `<button class="btn quiet" data-say="${v}" aria-pressed="${got(st.flag) === v}">${name} <kbd>${keyOf(name, v)}</kbd></button>`).join('')}</div>`}
        ${lastLine()}</div>`;
      foot = `<button class="btn quiet" id="now">See the result</button>`;
    } else if (st.step === 'draw') {
      main = `<div class="part"><h2 class="question" tabindex="-1">Draw around the mistake</h2><p>Hold and follow its edge.</p></div>`;
      foot = `<button class="btn quiet" id="stop">Cancel</button>`;
    } else if (st.step === 'name') {
      main = `<div class="part"><h2 class="question" tabindex="-1">What is inside the outline?</h2><div class="answers">${answerButtons(all_().sort((a, b) => !a[1] - !b[1]), st.line.says)}</div>
        <div class="others"><button class="btn quiet" id="redraw">Draw it again</button>${st.line.id ? '<button class="btn quiet" id="remove">Remove it</button>' : ''}</div></div>`;
      foot = `<button class="btn quiet" id="stop">Cancel</button>`;
    } else {
      const [head, text] = conclusion(), scores = ranking().trim(), t = asked(), on = sel(), w = tally(c, on), left = due(on).length, rest = unseen(on).length - left;
      const open_ = r === 'review', again_ = told(c).filter((x) => vague_(x) && (x.f.sure || !compared(c))), vague = again_.length, fx = fixes(c, on), stuck = w.wrong - fx.length;  // stuck: wrong, and they could not say what it is
      const same_ = r === 'accept' && on === (said(c).mask ?? c.order[0]), kept = same_ && !said(c).corrected, keptFix = same_ && said(c).corrected?.key === fixKey(c, on);
      const fix = fx.length && !keptFix ? `<button class="btn tall ${!stuck && !vague && (!left || !open_) ? 'main' : ''}" data-do="corrected">${icon('accept')}Accept with my corrections<kbd>${DECIDES.accept}</kbd></button>` : '';
      // One filled button: the next sensible step. Accept only earns it from the person's own answers.
      const accept = kept ? '' : fx.length ? `<button class="link plain" data-do="accept">Accept without my corrections</button>` : `<button class="btn tall ${open_ && t && !w.wrong && !left && !vague ? 'main' : ''}" data-do="accept">${icon('accept')}Accept mask ${on + 1}${w.wrong ? ' anyway' : ''}<kbd>${DECIDES.accept}</kbd></button>`;
      const check = open_ && left ? `<button class="btn tall ${!stuck ? 'main' : ''}" id="again">${icon('flag')}Check ${plural(left, t ? 'more place' : 'place')}<kbd>C</kbd></button>` : '';
      const reask = open_ && !left && vague ? `<button class="btn tall main" id="reask">${icon('flag')}Look again at ${vague === 1 ? 'the open place' : `the ${vague} open places`}<kbd>C</kbd></button>` : '';
      // Asking about these gained little in our test, and cost something when the person was wrong. So it is there, and quiet
      const n = open_ || !left ? Math.min(ROUND, rest) : left, all = open_ || !left ? rest : left, sure = n && c.masks[on].flags[unseen(on)[0]].sure;
      const nudge = open_ && compared(c) && !told(c).length && !reask;  // no clear place and no answer yet: then looking at the others is the next step, and not Accept
      const calm = !check && n && !locked() ? `<button class="btn ${nudge ? 'tall main' : 'quiet'}" id="again">${icon('flag')}Check ${all > n ? `the next ${n} of ${all}` : nudge ? plural(n, 'place') : `${n} ${sure ? (t ? 'more ' : '') : 'less clear '}${n === 1 ? 'place' : 'places'}`}${reask ? '' : '<kbd>C</kbd>'}</button>` : '';
      main = `<div class="part"><h2 class="head" tabindex="-1">${head}</h2><p>${esc(text.trim())}</p>${st.last ? '<button class="link" id="undo">Undo answer</button>' : ''}${said(c).outcome ? '<button class="link" id="reopen">Undo decision</button>' : ''}${c.slices > 1 || check || locked() ? '' : `<button class="link" id="missed">${c.masks[sel()].blind ? "Mark a mistake" : "Mark a mistake it missed"}</button>`}</div>${scores ? `<div class="part" id="scores">${scores}</div>` : ''}${spots()}`;
      foot = `${open_ && t && stuck ? '<p class="small">This mask is wrong in places you checked.</p>' : ''}${check}${reask}${nudge ? calm : ''}${fix}${accept}${nudge ? '' : calm}<p class="small subtle or">${r === 'reject' ? 'What should happen next?' : 'Or send it back'}</p>${back}`;
    }
    $('.panel').innerHTML = `<div class="scroll">${main}</div><div class="foot">${foot}</div>`;
    document.querySelectorAll('[data-pick]').forEach((b) => (b.onclick = () => pick(+b.dataset.pick)));
    document.querySelectorAll('[data-say]').forEach((b) => (b.onclick = () => (st.step === 'name' ? spotIs(+b.dataset.say) : answer([st.flag], value(b.dataset.say)))));
    document.querySelectorAll('[data-mask]').forEach((b) => (b.onclick = () => { st.pick = +b.dataset.mask; panel(); draw(); $(`[data-mask="${st.pick}"]`).focus(); }));
    if ($('#checks')) $('#checks').ontoggle = (e) => { st.open = e.target.open; };
    if ($('#doubts')) $('#doubts').ontoggle = (e) => { if (st.doubts === e.target.open) return; st.doubts = e.target.open; st.view = null; const f = st.doubts && doubts(sel())[0]?.f; if (f) st.z = f.z; draw(); };
    document.querySelectorAll('[data-at]').forEach((b) => {
      const [m, i] = b.dataset.at.split(':'), f = m === 's' ? said(c).spots[i] : c.masks[m].flags[i];
      const light = (on) => { if (st.lit === (on ? f : null)) return; const z = st.z; st.lit = on ? f : null; if (on) st.z = f.z; z === st.z ? outlines() : draw(); };
      b.onpointerenter = b.onfocus = () => light(true); b.onpointerleave = b.onblur = () => light(false);
      b.onclick = () => aim(f);
    });
    if ($('#now')) $('#now').onclick = result;
    if ($('#again')) $('#again').onclick = () => { const j = sel(); st.mask = j; st.last = null; if (!due(j).length) st.round[j] = unseen(j).slice(0, ROUND).at(-1) + 1; pick(due(j)[0]); };
    if ($('#reask')) $('#reask').onclick = () => { const x = told(c).filter((x) => vague_(x) && (x.f.sure || !compared(c)))[0]; st.mask = x.m; st.last = null; pick(x.i); };
    if ($('#missed')) $('#missed').onclick = drawing;
    if ($('#own')) $('#own').onclick = drawing;
    document.querySelectorAll('[data-ab]').forEach((b) => (b.onclick = () => answer([st.flag], b.dataset.ab)));
    if ($('#reopen')) $('#reopen').onclick = async () => { if (await tell([decisionLine(c, {})]) && here_()) { note = null; render(); } };
    document.querySelectorAll('[data-back]').forEach((b) => (b.onclick = async () => {
      if (!meant()) return;  // the list has just moved up, so another answer lies under the pointer now
      b.disabled = true;
      while (sync.sending) await new Promise((r) => setTimeout(r, 30));  // they pressed two, one after the other: each is taken back, in its turn
      const [m, i] = b.dataset.back.split(':'); if (!here_() || !(m === 's' ? said(c).spots?.[i] : answers()[`${m}:${i}`] != null)) return;
      st.last = null; const from = m !== 's' ? [`${m}:${i}`] : told(c).filter((x) => x.m !== 's' && x.v === 'else' && !apart(x.f, said(c).spots[i])).map((x) => `${x.m}:${x.i}`);  // drawn from a question: the answer "a mix" that came with it goes too
      if (await tell([...(m === 's' ? [spotLine(+i, null, null)] : []), ...answerLines(c, Object.fromEntries(from.map((k) => [k, null])))]) && here_()) result(null, st.pick); else b.disabled = false; }));
    if ($('#stop')) $('#stop').onclick = leave;
    if ($('#redraw')) $('#redraw').onclick = () => { const { id } = st.line; drawing(); st.line.id = id; };
    if ($('#remove')) $('#remove').onclick = () => spotIs(null);
    if ($('#undo')) $('#undo').onclick = async () => { if (st.last.spot) { const { spot, was } = st.last; const { before, list, on } = st.last; if (await tell([spotLine(spot, was?.path, was?.says ?? null), ...(before ? answerLines(c, before) : [])]) && here_()) { st.last = null; if (before) { st.mask = on; pick(list[0]); } else result(); } return; } if (!await tell(answerLines(c, st.last.before)) || !here_()) return; const i = st.last.list[0]; st.mask = +Object.keys(st.last.before)[0].split(':')[0]; st.last = null; pick(i); };
    if ($('#more')) $('#more').onclick = () => answer([...same(st.last.list[0])], st.last.v);
    wire(); worths();
    press.shown = performance.now();
    if (had) $('.panel h2').focus({ preventScroll: true });  // a keyboard user carries on where they were
  }
  keys = (e) => {
    if (tour.on && tour.info) return;  // a tip is open and covers the screen
    if (e.metaKey || e.ctrlKey || e.altKey || e.repeat && !/^Arrow|^[+=-]$/.test(e.key)) return;  // a key that is held down counts once
    const way_ = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (way_ && (c.slices < 2 || e.shiftKey) && (ab() || st.k > 1) && !e.target.matches('input')) {  // move the image, an eighth of what is seen. In a volume with Shift, as there the arrows go through the slices
      e.preventDefault();
      if (ab()) { eye.x += way_[0] * sizeOf()[0] / 8 / eye.s; eye.y += way_[1] * sizeOf()[1] / 8 / eye.s; return drawPair(); }
      st.x += way_[0] / 8 / st.k; st.y += way_[1] / 8 / st.k; return place();
    }
    const k = e.key.toUpperCase(), digit = /^\d$/.test(k) && c.classes.length > 2 && +k < c.classes.length ? +k : null;
    if (st.step === 'draw' || st.step === 'name') { if (k === 'ESCAPE') { e.preventDefault(); leave(); } else if (st.step === 'name' && digit != null) { e.preventDefault(); spotIs(digit); } else if (e.key === '+' || e.key === '=') $('#in').click(); else if (e.key === '-') $('#out').click(); return; }
    // A number always works, also for a material that is not among the two
    if (ab() && k === ANSWERS.plain) { plain(true); return e.preventDefault(); }
    if (ab() && k === ANSWERS.draw && $('#own')) { drawing(); return e.preventDefault(); }
    const say = ab() ? ['A', 'B', 'unsure', ...(c.classes.length > 2 ? ['name'] : [])].find((v) => ANSWERS[v] === k) ?? null : st.step === 'check' ? digit ?? [...choices(flags()[st.flag]), ...extra(flags()[st.flag])].find(([n, v]) => String(keyOf(n, v)) === k)?.[1] : null;
    const way = st.step === 'result' && { [DECIDES.accept]: $('[data-do="corrected"]') ? '[data-do="corrected"]' : '[data-do="accept"]', C: $('#reask') ? '#reask' : '#again', D: '#missed', [DECIDES['image again']]: '[data-do="image again"]', [DECIDES['segment again']]: '[data-do="segment again"]' }[k];
    if (say != null) answer([st.flag], say).then(() => $('.panel h2')?.focus({ preventScroll: true }));
    else if (way && $(way)) $(way).click();
    else if (e.key === '+' || e.key === '=') $('#in').click(); else if (e.key === '-') $('#out').click();
    else if (c.slices > 1 && /^Arrow(Left|Right)$/.test(e.key) && !e.target.matches('input')) { st.z = Math.min(c.slices - 1, Math.max(0, st.z + (e.key === 'ArrowLeft' ? -1 : 1))); draw(); }
    else return;
    e.preventDefault();
  };
  ups = (e) => { if (e.key.toUpperCase() === ANSWERS.plain) plain(false); };
  st.z = flags()[0]?.z ?? c.start ?? Math.floor(c.slices / 2);
  checking && r === 'review' && open() >= 0 ? pick(open()) : result();
  const img = new Image(); img.onload = () => { st.img = img; frame.classList.remove('waiting'); if ($('.frame') === frame) draw(); }; img.onerror = () => { frame.classList.remove('waiting'); if ($('.frame') === frame) $('.under').insertAdjacentHTML('afterbegin', '<span>The image could not be loaded. Reload the page.</span>'); }; img.src = picture(c, 'webp');
  unpack(c).then((d) => { st.data = d; if ($('.frame') === frame) { draw(); worths(); } }, () => { if ($('.frame') === frame) $('.under').insertAdjacentHTML('afterbegin', '<span>The masks could not be loaded. Reload the page.</span>'); });
}
// What the judge says about a mask, in its order: any number of checks, any names. One that is the same for every image tells nothing
const dull = (key) => { const l = ALL.filter((c) => c.masks.length).map((c) => best(c).reasons.find((r) => r.key === key)?.reason); return l.length > 5 && l.every((x) => x === l[0]); };
const checks = (m) => { const l = m.reasons.filter((r) => !dull(r.key)); return l.length ? `<dl class="reasons">${l.map((r) => `<div><dt>${esc(r.name)}</dt><dd>${esc(r.reason.replace(/\b([1-9]\d*)\.\d+%/g, '$1%'))}</dd></div>`).join('')}</dl>` : ''; };

// The last decision, with its undo. It sits in the header, so it covers nothing and needs no timer.
let note = null;
const noteHtml = () => (note ? `<span class="note" role="status"><span>${note.of ? `${named(note.of)}: ` : ''}${esc(note.text)}</span><button class="link" id="note-do">${note.label}</button><button class="btn quiet icon-only" id="note-x" aria-label="Close this message">${icon('x')}</button></span>` : '');
function wireNote() {
  if ($('#note-do')) $('#note-do').onclick = () => { const f = note.act; note = null; $('.note').remove(); f(); };
  if ($('#note-x')) $('#note-x').onclick = () => { note = null; $('.note').remove(); };
}
function showNote() { const el = $('.top .grow'); if (el) { el.innerHTML = noteHtml(); wireNote(); } }

/* Sample: a page of its own, so leaving it brings back what the person had open. This tab remembers where that was */
function memory(k, v) { try { if (v === undefined) return JSON.parse(sessionStorage.getItem(k)); sessionStorage.setItem(k, JSON.stringify(v)); } catch { return null; } }
const home = () => (memory('own') ? `/${(memory('was')?.hash || '').replace(/^#\/(start|open).*/, '') || '#/'}` : '/#/open');
async function trySample(stay = false) {  // stay: they had no images of their own open, so skipping the tour leaves them on the sample
  const r = await ask('sample', {}); if (r.error) return r.error;
  memory('tour', true);
  if (SAMPLE) return location.reload();
  memory('own', !!RUN); memory('was', { hash: location.hash, tab, stay, y: scrollY, watched: sync.watched });
  location.href = '/sample/';
}
if (!SAMPLE) { const was = memory('was'); if (was) { tab = was.tab; sync.watched = was.watched; sync.y = was.y; memory('was', null); } }

/* Tour: somebody who knows nothing sees what the tool does, does what only a person can do, and sees what it was good for. A tip either explains (it has
   a button) or waits for the person, and then the lit part can be used and the rest cannot. Its words must be true whatever the judge said and whatever the person does. Checked by test_tour.py */
const tour = { on: false, i: 0, id: '', like: '', info: false, asked: SAMPLE && memory('tour') };  // id: the image with questions. like: the first of the series. asked: true to begin, or where a reload broke it off
const caseAt = (id) => `#/case/${encodeURIComponent(id)}`, page_ = () => (location.hash || '#/').replace(/\/check$/, ''), answered = () => told(CASES[tour.id]).length, settled = (id) => !!said(CASES[id]).outcome;
const way_ = () => $('.foot [data-do="corrected"].main, .foot [data-do="accept"].main');  // Accept is the next step: the tool asks nothing more
const one_ = () => /place(?!s)/.test($('.foot .main')?.textContent);  // it asks about one place, and not about several
// The image with the biggest clear place among those that wait: anybody can answer that one
const waits = () => inRoute('review').filter((c) => c.status === 'done' && !told(c).length), clear_ = (c) => (c.masks.length > 1 && first(c, best(c)) ? best(c).flags[0].size : 0);
const tourCase = () => waits().reduce((a, c) => (clear_(c) > (a ? clear_(a) : 0) ? c : a), null);
const TOUR = [  // on: what the tip is about, and more: what is framed with it. lit: what stays light, if that is more. keep: what the tip must not cover. at: the page. until: what ends it. go: what its button does
  { n: 1, at: () => '#/', on: () => $('#live .working') || $('.routes'), text: () => ['The tool judges every mask', 'A mask is what a model marked in an image. No right answer is needed.'], until: () => !running() && performance.now() - tour.since > 3500 },
  { n: 2, at: () => '#/', on: () => $('.routes'), text: () => { const need = inRoute('review').length; return [`${ALL.length - need} of ${plural(ALL.length, 'image')} are done`, `You check only the other ${need}.`]; }, go: () => { location.hash = caseAt(tour.id); } },
  { n: 3, at: () => caseAt(tour.id), on: () => $('.frame:not([hidden]):not(.waiting)'), more: () => '.keys', keep: '.panel .part:first-child', text: () => ['This one needs you', 'Red is where its mask is likely wrong.'], go: () => $('#again')?.click(), until: () => !!$('[data-pick]') || answered() > 0 || settled(tour.id) },
  { n: 4, at: () => caseAt(tour.id), on: () => (!answered() && $('.answers') ? $('.under .keys') || $('.under .zoomer') : null), more: () => '.under .zoomer, .under #plain, .under .map', keep: '.panel .part:not(#scores), .pair, .frame, .keys, .under',
    text: () => ['Legend and viewer controls', 'Colours show each material. Zoom in, hold P for the plain image, or use the map on the right to see where you are.'], go: () => {}, until: () => settled(tour.id) || answered() > 0 },
  { n: 5, at: () => caseAt(tour.id), on: () => (answered() ? null : $('.answers') || $('.foot .main')), more: () => ($('.answers') && $('.others.finer') ? '.others.finer' : ''), lit: '.case', keep: '.panel .part:not(#scores), .pair, .frame, .keys, .under',  // for the first question. Then they know
    text: () => ($('.answers.pick') ? ['Only a person can tell', 'Pick A or B, or try the options below to name the material, draw the edge, or choose Not sure.'] : $('.answers') ? ['Only a person can tell', 'Look, then press your answer.'] : one_() ? ['This place is still open', 'Look at it first.'] : ['These places are still open', 'Look at them first.']), until: () => settled(tour.id) || answered() > 0 && !!$('.panel .head') },
  { n: 6, at: () => caseAt(tour.id), on: () => ($('.panel .head') && !tour.flip ? way_() || $('.foot .btn') : null), more: () => (way_() ? '' : '.foot .btn'), keep: '.frame, .keys, .looks, .foot, .panel .part:not(#scores)',
    text: () => { const b = way_(); return b?.dataset.do === 'corrected' ? ['Your answers corrected the mask', 'Accept it.'] : b ? ['This mask fits your answers', 'Accept it.'] : $('.foot .main') ? [one_() ? 'One place is still open' : 'Some places are still open', `Revisit ${one_() ? 'it' : 'them'}, accept the mask as is, or send the image back.`] : ['No mask is clearly right', 'Accept one anyway, or send the image back.']; }, until: () => settled(tour.id) },
  { n: 7, at: () => caseAt(tour.like), on: () => ($('.panel .head') ? way_() || $('.foot [data-do="accept"]') : null), lit: '.case', keep: '.frame, .keys, .looks, .foot', text: () => ['This image has only one mask', 'With nothing to compare, the tool asks you. If it fits, accept it.'], until: () => !tour.like || settled(tour.like) },
  { n: 7, at: () => seriesLink(tour.like), on: () => $('#take'), lit: '.series', keep: '.series > *', text: () => ['One look for a whole series', 'Then accept them all at once.'], until: () => !tour.like || !opens(CASES[tour.like]) },
  { n: 8, at: () => '#/', on: () => $('#export'), edge: true, text: () => [`${plural(inRoute('accept').length, 'mask')} ${inRoute('accept').length === 1 ? 'is' : 'are'} accepted`, 'Find them under Export. A lab\'s software can send images and collect masks by itself.'], go: () => tourEnd() },
];
const LOST = { text: () => ['The tour is still on', ''], go: () => { location.hash = TOUR[tour.i].at(); } };  // they went to another page: it waits there, and leads back
function tourStart(kept) {  // kept: what it had reached before a reload
  Object.assign(tour, { on: true, i: 0, id: '', like: '', shown: '', since: performance.now() }, kept);
  if (!$('#tour')) document.body.insertAdjacentHTML('beforeend', '<div id="tour" hidden><i></i><i></i><i></i><i></i><i class="cover"></i><div class="ring"></div><div class="tip" role="dialog" aria-labelledby="tour-h" aria-live="polite"></div></div>');
  document.documentElement.dataset.pointer = ''; requestAnimationFrame(tourFrame);
  if (kept) return render();
  tab = 'review'; note = null; memory('tour', { i: 0 });
  if (location.hash && location.hash !== '#/') location.hash = '#/'; else render();
}
function tourEnd(skipped) {
  tour.on = tour.info = $('#app').inert = false; memory('tour', false); $('#tour')?.remove();
  if (DEMO?.tourEnd()) return;
  // Back to their own images if they have any open. If not, they stay on the sample: it is all they have
  if (!down && (skipped ? memory('was')?.stay === false : memory('own'))) return location.assign(home());
  if (page_() === '#/') queue();
}
const around = (el, more) => { const l = [el, ...(more ? document.querySelectorAll(more) : [])].map((x) => x.getBoundingClientRect()).filter((x, i) => !i || x.width), f = (k, g) => g(...l.map((x) => x[k])); return { left: f('left', Math.min), top: f('top', Math.min), right: f('right', Math.max), bottom: f('bottom', Math.max), width: l[0].width }; };
function tourFrame() {  // follows the lit part on every frame, so scrolling, resizing and new rows cannot leave it behind
  if (!tour.on) return;
  requestAnimationFrame(tourFrame);
  if (!RUN) return;
  if (!tour.id && !running()) {  // all are judged: from now on the order holds still
    const one = tourCase(); if (!one) return tourEnd(true);  // the run failed or was stopped
    Object.assign(tour, { id: one.id, like: waits().find((c) => c.masks.length === 1)?.id || '' }); if (page_() === '#/') queue();  // with one mask the tool always asks, and in the sample those are the series
  }
  while (TOUR[tour.i].until?.()) tour.i += 1;
  const at = `${tour.i} ${tour.id}`; if (tour.saved !== at) { tour.saved = at; memory('tour', { i: tour.i, id: tour.id, like: tour.like }); }
  let step = TOUR[tour.i], el = null;
  if (page_() === step.at()) { tour.left = 0; el = step.on(); } else { tour.left ||= performance.now(); if (performance.now() - tour.left > 600) step = LOST; }  // not for the moment between two pages
  const box = $('#tour'), b = el && around(el, step.more?.()), here = !!b?.width, lost = step === LOST;
  // The next picture is on its way: it stays dark for that moment, and does not flash
  if (here || !step.go || lost) tour.wait = 0; else if (page_() === step.at()) tour.wait ||= performance.now();
  const dark = !!tour.wait && performance.now() - tour.wait < 1000;
  if (dark) { box.hidden = false; tour.shown = ''; [...box.children].forEach((x, i) => { x.hidden = i > 0; }); Object.assign(box.children[0].style, { left: 0, top: 0, width: '100%', height: '100%' }); return; }
  box.hidden = !here && !lost; tour.info = here && !!step.go; $('#app').inert = tour.info;  // while a tip only explains, Tab stays in it
  if (box.hidden) { tour.shown = ''; return; }
  const tip = $('.tip', box), ring = $('.ring', box), flip = !lost && !!tour.flip; tip.hidden = false; tip.style.visibility = flip ? 'hidden' : '';
  const W = innerWidth, H = innerHeight, g = 12, words = step.text(), last = step === TOUR.at(-1), says = `${tour.i} ${lost} ${flip} ${words}`, size = `${W} ${H}`;
  if (tour.shown !== says) {
    const same = tour.shown.startsWith(`${tour.i} ${lost} ${flip} `); tour.was = tour.shown.startsWith(`${tour.i} ${lost} true `); tour.shown = says;
    tip.innerHTML = `<p class="small subtle">${TOUR[tour.i].n} of ${TOUR.at(-1).n}</p><h2 id="tour-h">${esc(words[0])}</h2>${words[1] ? `<p>${esc(words[1])}</p>` : ''}<div>${last ? (DEMO ? '<span></span>' : '<button class="link" id="tour-lab">Connect your lab</button>') : '<button class="link" id="tour-x">Skip</button>'}${step.go ? `<button class="btn main" id="tour-n">${lost ? 'Continue' : last ? 'Finish' : 'Next'}</button>` : ''}</div>`;
    if ($('#tour-x')) $('#tour-x').onclick = () => tourEnd(true);
    if ($('#tour-lab')) $('#tour-lab').onclick = () => { memory('tour', false); location.assign('/#/connect'); };
    if (step.go) { $('#tour-n').onclick = () => { step.go(); if (tour.on && !lost) tour.i += 1; }; if (!lost && !flip) $('#tour-n').focus({ preventScroll: true }); }
    if (!same) { tour.size = tour.sign = ''; tour.wide = 0; if (!matchMedia('(prefers-reduced-motion: reduce)').matches) (tour.was ? [tip] : [tip, ring]).forEach((x) => x.animate([{ opacity: 0 }, { opacity: 1 }], 160)); }
  }
  [...box.children].forEach((x) => { if (x !== tip) x.hidden = lost; }); $('.cover', box).hidden = !tour.info;
  let r = { left: 0, top: 0, right: 0, bottom: 0 };
  if (!lost) {
    if (tour.size !== size) { tour.size = size; if (b.top < 12 || b.bottom > H - 12) { el.scrollIntoView({ block: 'center' }); return; } }
    // The ring: at the same distance on all sides, and 12 pixels from the edge of the window. 6 pixels in all, as the buttons stand 8 apart, and it touches none of them
    const p = Math.max(-4, Math.min(2, Math.min(b.left, b.top, W - b.right, H - b.bottom) - 16)), set = (n, x, y, x2, y2) => Object.assign(n.style, { left: `${x}px`, top: `${y}px`, width: `${Math.max(0, x2 - x)}px`, height: `${Math.max(0, y2 - y)}px` });
    r = { left: b.left - p, top: b.top - p, right: b.right + p, bottom: b.bottom + p };
    set(ring, r.left, r.top, r.right, r.bottom); set($('.cover', box), r.left, r.top, r.right, r.bottom); ring.style.borderRadius = `${Math.max(2, (parseFloat(getComputedStyle(el).borderTopLeftRadius) || 4) + p)}px`; ring.style.setProperty('--r', ring.style.borderRadius); const o = p > 0 ? 1 : 0; ring.style.setProperty('--o', `${o}px`);
    // Some steps need more than the thing they point at: to answer a question you must see the image
    const l = step.lit ? $(step.lit).getBoundingClientRect() : { left: r.left + o, top: r.top + o, right: r.right - o, bottom: r.bottom - o }, [a, c, d, e] = box.children, air = step.lit ? 24 : 0;  // where there is room, a pixel under the ring, or the light looks out at its round corners
    set(a, 0, 0, W, l.top); set(c, 0, l.bottom, W, H); set(d, 0, l.top, l.left - air, l.bottom); set(e, l.right + air, l.top, W, l.bottom);
  }
  // The tip covers nothing that they need now, and no line of text in part: that looks broken. On a phone there is no room for both, and the image comes first. On an image it is as wide as the panel beside it
  const side = !lost && W > 900 && $('.case .panel')?.getBoundingClientRect(); const wide = (x) => { tip.style.width = x ? `${x}px` : ''; tip.style.maxWidth = x ? 'none' : ''; };
  wide(side ? side.width - 24 : step.edge && tour.wide);
  let w = tip.offsetWidth, h = tip.offsetHeight; const all = units(), keep = step.keep ? [...document.querySelectorAll(step.keep)].map((x) => x.getBoundingClientRect()).filter((x) => x.width) : [];
  if (step.lit && !side && W > 900) { const x = $(step.lit).getBoundingClientRect(); keep.push({ left: x.left - 21, top: x.top, right: x.right + 21, bottom: x.bottom }); }  // beside what is lit, 5 pixels from its edge: at 1280 there is no more room
  const sign = `${says} ${size} ${[...all, ...keep].map((x) => `${Math.round(x.left - r.left)} ${Math.round(x.top - r.top)}`)}`;
  if (tour.sign !== sign) {
    const same = tour.sign?.startsWith(`${says} ${size} `), meets = (x, y, k, m = 0) => Math.max(0, Math.min(x + w, k.right) - Math.max(x, k.left) + m) * Math.max(0, Math.min(y + h, k.bottom) - Math.max(y, k.top) + m);
    const bad = ([x, y]) => [...keep, r].reduce((n, k) => n + meets(x, y, k, 8), 0) + (W > 900 ? 1e6 : 1) * all.filter((k) => meets(x, y, k) > 1 && (k.left < x - 1 || k.right > x + w + 1 || k.top < y - 1 || k.bottom > y + h + 1)).length + (side ? 10 * all.filter((k) => !meets(x, y, k) && meets(x, y, k, 6)).length : 0);  // and if it can, it does not stand close to one
    const held = same && [r.left + tour.put[0], r.top + tour.put[1]];
    if (!held || bad(held)) {
      const spots = [], fit = ([x, y]) => [Math.min(W - w - 12, Math.max(12, x)), Math.min(H - h - 12, Math.max(12, y))];
      if (side) { const from = r.left > side.left ? r.top - h - g : side.top; for (let y = side.top + 12; y <= side.bottom - h - 12; y += 1) spots.push([side.left + 12, y]); spots.sort((m, n) => Math.abs(m[1] - from) - Math.abs(n[1] - from)); } else {
        const mid = (r.left + r.right - w) / 2, near = []; for (let x = 0; x <= 240; x += 6) for (let y = 0; y <= 48; y += 6) near.push([x, y], [-x, y]); near.sort((m, n) => m[0] ** 2 + m[1] ** 2 - n[0] ** 2 - n[1] ** 2);  // a little to the side, or further away
        const from = lost ? [[(W - w) / 2, H - h - 12, 0, -1]] : [[mid, r.bottom + g, 0, 1], [mid, r.top - g - h, 0, -1], [r.left - g - w, r.bottom - h, -1, -1], [r.right + g, r.top, 1, 1], [W - w - 12, 12, -1, 1], [12, H - h - 12, 1, -1]];
        for (const [x, y, , down] of from) for (const [i, j] of near) spots.push([x + i, y + j * down]);
      }
      let least = Infinity, now = 0; const look = (l) => { for (const s_ of l) { const n = bad(s_); if (n < least) { least = n; tour.wide = now; tour.put = [s_[0] - r.left, s_[1] - r.top]; } if (!n) return true; } };
      if (step.edge && W > 900) {  // it ends where the ring ends. So its width gives way
        for (const x of [0, 320, 360, 400, 440, 480, 520]) { now = x; wide(x); w = tip.offsetWidth; h = tip.offsetHeight; if (look(Array.from({ length: 13 }, (_, i) => fit([r.right + 4 - w, r.bottom + g + 4 * i])))) break; }
        wide(tour.wide); w = tip.offsetWidth; h = tip.offsetHeight;
      } else look(spots.map(fit));
    }
    tour.sign = sign;
  }
  tip.style.transform = `translate(${Math.round(r.left + tour.put[0])}px, ${Math.round(r.top + tour.put[1])}px)`;
}
// What on the page must not be covered in part: each line of text, and what belongs together in the panel
function units() {
  const out = [], words = document.createTreeWalker($('#app'), NodeFilter.SHOW_TEXT), line = document.createRange(), add = (x, node) => {
    const clip = node.closest('.scroll')?.getBoundingClientRect(), top = clip ? Math.max(x.top, clip.top) : x.top, bottom = clip ? Math.min(x.bottom, clip.bottom) : x.bottom;
    if (x.width > 2 && bottom - top > 2 && bottom > 0 && top < innerHeight) out.push({ left: x.left, right: x.right, top, bottom }); };
  while (words.nextNode()) { const n = words.currentNode; if (!n.data.trim() || !n.parentElement.checkVisibility()) continue; line.selectNodeContents(n); for (const x of line.getClientRects()) add(x, n.parentElement); }
  document.querySelectorAll('.panel :is(button, .scale, .pin), .top .note').forEach((x) => add(x.getBoundingClientRect(), x));
  document.querySelectorAll('[data-tab]').forEach((x) => { const from = $('b', x).getBoundingClientRect(), to = $('.name', x).getBoundingClientRect(); add({ left: from.left, right: to.right, top: from.top, bottom: from.bottom, width: to.right - from.left }, x); });  // a number and its name
  return out;
}

function render() {
  keys = ups = stale = null; const from = shown; shown = null;
  const [, page, id, step] = location.hash.split('/');
  let name = ''; try { name = decodeURIComponent(id || ''); } catch { /* a broken link opens the inbox */ }
  const c = page === 'case' && CASES[name];
  if (from && c && from !== c && route(from) === 'review') left.add(from.id);
  c && isJudged(c) ? caseView(c, step === 'check') : page === 'series' && RUN ? seriesView(CASES[name]) : page === 'connect' ? connect() : page === 'open' && name ? (opening(name), look(name)) : page === 'open' || asked ? opening() : page === 'start' || !RUN ? start() : page === 'models' ? modelsPage() : page === 'export' ? exportPage() : queue();
  document.title = `${page === 'case' && shown ? `${name}, ` : page === 'connect' ? 'Connect your lab, ' : page === 'export' ? 'Export, ' : ''}Grounded`;
  const list = $('#list'); scrollTo(0, sync.y || (list ? place : 0)); if (sync.ready) sync.y = 0;
  const row_ = list && from && [...document.querySelectorAll('#list li')].find((x) => x.dataset.id === from.id);  // back from an image: the list is where it was, and so is the keyboard
  if (row_) { $('.row', row_).focus({ preventScroll: true }); row_.scrollIntoView({ block: 'nearest' }); }
  if (document.activeElement === document.body) $('.panel h2')?.focus({ preventScroll: true });  // the next image: the keyboard and a screen reader go on from there
}
let place = 0;  // how far down the list they were
addEventListener('scroll', () => { if ($('#list')) place = scrollY; }, { passive: true });
// Lists and choices with the arrow keys, as a screen reader promises. Not after a click, as then the arrows belong to the image
addEventListener('keydown', (e) => {
  const at = e.target, kind = '[role="radio"], [role="tab"]';
  if (!/^Arrow/.test(e.key) || e.shiftKey || e.metaKey || e.ctrlKey || e.altKey || !at.matches?.(kind) || !at.matches(':focus-visible')) return;
  const all = [...at.closest('[role="radiogroup"], [role="tablist"]').querySelectorAll(kind)].filter((x) => x.getClientRects().length && !x.disabled), to = all[(all.indexOf(at) + (/Right|Down/.test(e.key) ? 1 : -1) + all.length) % all.length], [k, v] = Object.entries(to.dataset)[0];
  e.preventDefault(); e.stopPropagation(); to.focus(); to.click(); $(`[data-${k}="${CSS.escape(v)}"]`)?.focus();  // most are drawn again after a click
}, true);
// The focus ring is for people on a keyboard. A re-drawn button that gets its focus back after a click does not need one.
addEventListener('pointerdown', () => { document.documentElement.dataset.pointer = ''; }, true);
addEventListener('keydown', () => { delete document.documentElement.dataset.pointer; }, true);
addEventListener('hashchange', render);
addEventListener('keydown', (e) => { const m = $('.menu[open]'); if (e.key === 'Escape' && tour.on) tourEnd(true); else if (e.key === 'Escape' && m) { m.open = false; $('summary', m).focus(); } else keys?.(e); });
addEventListener('click', (e) => { if (e.target.isConnected) document.querySelectorAll('.menu[open]').forEach((m) => { if (!m.contains(e.target)) m.open = false; }); });
poll();
