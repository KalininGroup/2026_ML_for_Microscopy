// Runs the tool's own Python (inside.py) in a worker, so that a visitor's folder is judged on their own computer. Nothing leaves this page.
import { loadPyodide } from './inside/pyodide.mjs';
const here = (f) => new URL(`./inside/${f}`, import.meta.url);
let py, tool, quiet = 0, busy = false;

// The files, with a count of what has come so far. Nothing is loaded twice, see below
async function get(sizes) {
  const all = Object.values(sizes).reduce((a, b) => a + b, 0); let got = 0;
  return Object.fromEntries(await Promise.all(Object.keys(sizes).map(async (f) => {
    const r = await fetch(here(f), { cache: 'no-cache' }); if (!r.ok) throw Error(`${f} did not come`);
    const parts = []; for (const from = r.body.getReader(); ;) { const { done, value } = await from.read(); if (done) break; parts.push(value); got += value.length; postMessage({ got, all }); }
    return [f, new Blob(parts, { type: r.headers.get('Content-Type') || '' })];
  })));
}
const doing = (text) => postMessage({ doing: text });  // after the download it works for some seconds, longer on a busy computer. The page says at what
const ready = (async () => {
  const sizes = await (await fetch(here('sizes.json'), { cache: 'no-cache' })).json(), files = await get(sizes), bytes = (f) => files[f].arrayBuffer();
  const real = fetch; self.fetch = (what, how) => { const f = files[String(what.url ?? what).split('/').pop()]; return f ? Promise.resolve(new Response(f)) : real(what, how); };  // Pyodide asks for its files by itself. The largest one, 10 MB, would come twice
  doing('Starting Python');
  py = await loadPyodide({ indexURL: here('').href, stdout() {}, stderr: (s) => console.warn(s) });
  doing('Unpacking');
  py.unpackArchive(await bytes('packages.zip'), 'zip', { extractDir: py.runPython('import site; site.getsitepackages()[0]') });
  py.unpackArchive(await bytes('tool.zip'), 'zip', { extractDir: '/tool' });
  py.runPython('import sys; sys.path.insert(0, "/tool")');
  doing('Loading the tool'); py.FS.mkdirTree('/in'); tool = py.pyimport('inside');
  postMessage({ ready: true });
})();
ready.catch((e) => postMessage({ broken: String(e) }));

function open({ name, files }) {  // files: [path inside the folder, File]. They stay where they are and are read when they are needed
  const at = `/in/${name}`;
  py.FS.mkdirTree(at); try { py.FS.unmount(at); } catch { /* not opened before */ }
  py.FS.mount(py.FS.filesystems.WORKERFS, { blobs: files.map(([path, data]) => ({ name: path, data })) }, at);
  tool.opened(name);
  return { folder: at };
}
// Our samples, for the page Export. Their files come from the website when Python reads them for the first time. An address of null: too large for the demo, so it only looks as if it were there
function samples({ samples: name, data, files }) {
  const lazy = (url, size) => ({ size, slice(a, b) { this.all ??= bring(url); return this.all.slice(a, b); } });
  const at = `/in/${name}`; py.FS.mkdirTree(at); try { py.FS.unmount(at); } catch { /* not opened before */ }
  py.FS.mount(py.FS.filesystems.WORKERFS, { blobs: files.map(([path, url, size]) => ({ name: path, data: lazy(url, size) })) }, at);
  doing('Reading the results'); tool.samples(name, data); doing('Counting');
  return {};
}
function bring(url) {  // Python cannot wait, so this call does
  const r = new XMLHttpRequest(); r.open('GET', new URL(`../${url}`, import.meta.url), false); r.responseType = 'blob';
  try { r.send(); } catch { /* no network: the status is 0 */ }
  if (r.status !== 200) throw new py.FS.ErrnoError(29);  // "I/O error"
  return r.response;
}
function call({ method, path, body }) {
  const r = tool.ask(method, path, body || ''), [status, type, out] = r.toJs(); r.destroy();
  return { status, type, out };
}
// One image after the other, with room for the page in between. While somebody answers, the judge waits a moment
async function work() {
  if (busy) return; busy = true;
  try {
    while (tool.step()) {
      do { await new Promise((ok) => setTimeout(ok, Math.max(0, Math.min(200, quiet - Date.now())))); } while (Date.now() < quiet);
    }
  } catch (e) { postMessage({ broken: String(e) }); }
  busy = false;
}
onmessage = async ({ data: { id, ...what } }) => {
  await ready;
  try {
    const r = what.samples ? samples(what) : what.said ? (tool.told(what.said), {}) : what.files ? open(what) : call(what);
    postMessage({ id, r }, r.out ? [r.out.buffer] : []);
  } catch (e) { postMessage({ id, broken: String(e) }); }
  if (/^\/api\/say|masks\.gz/.test(what.path)) quiet = Date.now() + 1200;
  work();
};
