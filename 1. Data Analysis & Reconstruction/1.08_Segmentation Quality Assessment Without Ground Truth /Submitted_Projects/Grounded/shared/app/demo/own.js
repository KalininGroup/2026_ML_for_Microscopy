// The demo with a visitor's own folder (?own). The page is the tool's page with nothing left out, and its calls go to the tool's own Python, which
// runs in a worker of this browser (inside.mjs, inside.py). This file opens the folder, passes the calls on, and says how far the download is.
// demo.js takes the first three things here too: the tool in a worker, files to save, and the first page.

// The tool in a worker. changed() is called when there is something new to say about it. state: coming, ready or broken. got, all: bytes of the download. doing: what it does after that
function insideTool(changed) {
  const worker = new Worker('demo/inside.mjs', { type: 'module' }), waiting = new Map(), tool = { state: 'coming', got: 0, all: 0, doing: 'Starting', steps: 0 }; let n = 0;
  tool.call = (what) => (tool.state === 'broken' ? Promise.resolve({ broken: true }) : new Promise((ok) => { waiting.set(++n, ok); worker.postMessage({ id: n, ...what }); }));
  function broke(why) { console.error(why); tool.state = 'broken'; waiting.forEach((ok) => ok({ broken: true })); waiting.clear(); changed(); }
  worker.onmessage = ({ data }) => {
    if (data.id) { waiting.get(data.id)?.(data.broken ? data : data.r); waiting.delete(data.id); }
    if (data.got) ({ got: tool.got, all: tool.all } = data);
    if (data.doing) { tool.doing = data.doing; tool.steps += 1; }
    if (data.ready) tool.state = 'ready';
    data.broken ? broke(data.broken) : changed();
  };
  worker.onerror = (e) => broke(e.message);
  return tool;
}
const loading = ({ got, all }) => got < all || !all, soFar = ({ got, all }) => (all ? `${(got / 1e6).toFixed(1)} of ${(all / 1e6).toFixed(1)} MB` : '');

// The page makes a link to a file of the tool and clicks it, or a person does. Here no server stands behind it. get(path): { out, type }, or { error }
function savesFiles(get) {
  const click = HTMLAnchorElement.prototype.click, ours = (a) => /^results\/(exports\/)?[\w-]+\.(zip|csv)$/.test(a?.getAttribute('href') || '') && a.getAttribute('href');
  async function save(path) {
    const r = await get(path), a = document.createElement('a'); if (!r.out) return;
    a.href = URL.createObjectURL(new Blob([r.out], { type: r.type })); a.download = path.startsWith('results/exports/') ? 'export.zip' : path.split('/').pop(); click.call(a); setTimeout(() => URL.revokeObjectURL(a.href), 60000);
  }
  HTMLAnchorElement.prototype.click = function () { const to = ours(this); to ? save(to) : click.call(this); };
  addEventListener('click', (e) => { const to = ours(e.target.closest?.('a')); if (to) { e.preventDefault(); save(to); } }, true);
}

// The first page, in the demo and from here: that of the app (start.js), with what the web can offer. on: what they have begun with, [name, line, address]
function firstPage(bar, on, samples) {
  const link = (to, text) => `<a href="${to}" target="_blank" rel="noopener">${text}</a>`;
  document.getElementById('app').innerHTML = `${bar}
    <header class="top"><span class="grow"></span><div class="acts">${docsLink()}</div></header>
    <main class="welcome">
      ${WHAT}
      ${on ? `<div class="go-on"><div><b>${esc(on[0])}</b><span>${on[1]}</span></div><a class="btn main big" href="${on[2]}">Continue${icon('next')}</a></div>` : ''}
      <nav class="ways" aria-label="Start">${way('play', 'Try it on sample images', 'With a short tour', samples)}
        ${way('folder', 'Open your own folder', 'Your images stay on this computer', 'href="?own#/open"')}
        ${window.NOT_PUBLIC ? way('link', 'Read the docs', NOT_PUBLIC, 'href="docs/" target="_blank"') : way('link', 'Install the tool', 'For large volumes and your lab', 'href="docs/#quick-start" target="_blank"')}</nav>
      <footer><p>Picture: ${link('https://doi.org/10.5281/zenodo.24786597', 'Berger and Darrow')}, ${link('https://creativecommons.org/licenses/by/4.0/', 'CC BY 4.0')}, red added</p></footer>
    </main>`;
}

if (location.search === '?own') window.DEMO = (() => {
  const real = window.fetch.bind(window), inside_ = insideTool(() => line()), { call } = inside_, pictures = new Map();
  document.documentElement.classList.add('own');
  let last = '', taken = true;  // taken: what they decided is in a file they have

  /* One line at the top: that nothing leaves this computer, and how far the download is */
  const doing = () => (loading(inside_) ? ['Getting the judge', soFar(inside_)].filter(Boolean).join(', ') : `Starting the judge, step ${Math.max(1, inside_.steps)} of 3`);
  const says = () => (inside_.state === 'broken' ? `<span>${loading(inside_) ? 'The judge could not be loaded. Reload this page.' : 'The judge stopped. Most often this browser ran out of memory. Reload this page, and open fewer or smaller images.'}</span>`
    : `<span>Your images stay on this computer. Nothing is uploaded.</span>${inside_.state === 'coming' ? `<span role="status" class="now"><i class="spin" aria-hidden="true"></i><span id="own-now">${doing()}</span></span>` : ''}`) + '<a href="./#/start">Back to the demo</a>';
  const bar = () => { last = says(); return `<div class="notice sample demo" id="own-bar">${last}</div>`; };
  function line() {
    const el = document.getElementById('own-bar'), text = document.getElementById('own-now'), now = says(); if (!el || now === last) return;
    if (text && inside_.state === 'coming') { text.textContent = doing(); last = now; } else el.innerHTML = last = now;  // only the words, so that the wheel beside them turns on
  }

  /* Their folder: by the browser's window, or dropped on the page. Only names and sizes are read here */
  const keep = (path) => !path.split('/').some((x) => x.startsWith('.') || x === '__MACOSX');
  async function walk(dir, at = '', out = []) {  // a folder from showDirectoryPicker
    for await (const x of dir.values()) if (keep(x.name)) x.kind === 'file' ? out.push([at + x.name, await x.getFile()]) : await walk(x, `${at}${x.name}/`, out);
    return out;
  }
  async function dig(entry, at = '', out = []) {  // a folder that was dropped
    if (!keep(entry.name)) return out;
    if (entry.isFile) { out.push([at + entry.name, await new Promise((ok, no) => entry.file(ok, no))]); return out; }
    for (const from = entry.createReader(); ;) { const some = await new Promise((ok, no) => from.readEntries(ok, no)); if (!some.length) return out; for (const x of some) await dig(x, `${at}${entry.name}/`, out); }
  }
  const inside = (files) => files.map(([path, f]) => [path.slice(path.indexOf('/') + 1), f]);  // without the name of the folder itself
  const pick = () => new Promise((ok) => {  // for browsers without showDirectoryPicker
    const el = Object.assign(document.createElement('input'), { type: 'file', webkitdirectory: true, multiple: true, hidden: true, id: 'own-files' });
    document.getElementById('own-files')?.remove(); document.body.append(el);
    el.onchange = () => { const files = [...el.files].map((f) => [f.webkitRelativePath, f]).filter(([p]) => keep(p)); ok({ name: files[0]?.[0].split('/')[0] || 'folder', files: inside(files) }); };  // an empty one too: the tool says what is missing
    el.oncancel = () => ok(null); el.click();
  });
  async function choose() {
    let folder = null;
    if (window.showDirectoryPicker) {
      try { const dir = await showDirectoryPicker(); folder = { name: dir.name, files: await walk(dir) }; } catch (e) { if (e.name !== 'AbortError') return { error: 'This folder could not be read. Drop it on this page instead.' }; }
    } else folder = await pick();
    return folder ? put(folder) : { closed: true };
  }
  async function put({ name, files }) {
    const r = await call({ name: name.replace(/[/\\]/g, '-') || 'folder', files });
    return r.broken ? { error: 'The judge is not there. Reload this page.' } : r;
  }
  addEventListener('dragover', (e) => e.preventDefault());
  addEventListener('drop', async (e) => {
    e.preventDefault();
    const dropped = [...e.dataTransfer.items].map((x) => x.webkitGetAsEntry?.()).filter(Boolean), one = dropped.length === 1 && dropped[0].isDirectory;
    if (!dropped.length) return;
    location.hash = '#/open';
    const files = []; for (const x of dropped) await dig(x, '', files);
    const r = await put({ name: one ? dropped[0].name : 'Dropped', files: one ? inside(files) : files });
    r.folder ? look(r.folder) : warn(r.error);
  });

  /* The page's calls */
  async function tool(method, path, body) {
    const r = await call({ method, path: `/${path}`, body });
    if (r.broken) throw TypeError('The judge is gone');
    return r;
  }
  const picture = (c, ending) => pictures.get(`${c.file}.${ending}?${c.files}-${c.judge}`);
  async function show(s) {  // the pictures of new results, before the page hears about them
    for (const c of s.cases || []) if (c.status === 'done') for (const ending of ['thumb.webp', 'webp']) {
      const name = `${c.file}.${ending}`, key = `${name}?${c.files}-${c.judge}`;
      if (!pictures.has(key)) { const r = await tool('GET', `results/cases/${name}`); pictures.set(key, URL.createObjectURL(new Blob([r.out], { type: 'image/webp' }))); }
    }
  }
  const NOTHING = { name: '', open: false, objects: {}, classes: {} };
  window.fetch = async (what, how) => {
    const path = String(what);
    if (path === 'api/choose') return Response.json(await choose());
    if (path === 'api/folders') return Response.json({ names: [] });
    if (!/^(api|results)\//.test(path)) return real(what, how);
    if (inside_.state === 'coming' && path.startsWith('api/state')) return Response.json(NOTHING);  // the page is there at once
    const r = await tool(how?.method || 'GET', path, how?.body);
    if (path === 'api/say') taken = false;
    if (path === 'api/look') await poll();  // the question about what is in the images needs the names from the tool
    if (path.startsWith('api/state')) { const s = JSON.parse(new TextDecoder().decode(r.out)); await show(s); return Response.json(s); }
    return new Response(r.out, { status: r.status, headers: { 'Content-Type': r.type } });
  };
  savesFiles(async (path) => { const r = await tool('GET', path); taken = true; return r; });
  addEventListener('beforeunload', (e) => { if (!taken) e.preventDefault(); });  // what they decided is only in this page
  if (!location.hash) history.replaceState(null, '', '#/open');
  function start() {
    if (!/^#\/start/.test(location.hash)) return;  // at #/ the images are about to come: the page asks a moment before they are known
    if (!RUN) return location.replace('./#/start');
    const need = inRoute('review').length;
    firstPage(bar(), [folderName(RUN.folder), running() ? `${RUN.done} of ${plural(RUN.total, 'image')} judged` : need ? `${plural(need, 'image')} need${need === 1 ? 's' : ''} you` : 'Nothing needs you', '#/'], 'href="./?lamella#/"');
  }
  return { own: true, bar, picture, credit: () => '', start, tourEnd: () => false, hint: '<p>Or drop it on this page.</p><p class="small subtle">Volumes up to about 500 x 500 x 130. For larger ones, '
    + `${window.NOT_PUBLIC ? `you need the installed tool. ${NOT_PUBLIC}` : '<a href="docs/#quick-start" target="_blank">install the tool</a>'}.</p>` };
})();
