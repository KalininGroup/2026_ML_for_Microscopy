/* Small helpers for the page. Text always goes in with textContent, because names come from files. */
(function (KV) {
  'use strict';
  const MINUS = '\u2212';
  const HEADER = 'X-Kikuchi-Workbench';

  const $ = (id) => document.getElementById(id);
  const radio = (name) => document.querySelector(`input[name="${name}"]:checked`).value;
  const setRadio = (name, value) => { document.querySelector(`input[name="${name}"][value="${value}"]`).checked = true; };
  const rows = (table, list) => table.tBodies[0].replaceChildren(...list);

  /** Element with attributes ("text" and "class" are shortcuts, on... are listeners) and children. */
  function el(tag, attrs = {}, children = []) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined || v === false) continue;
      if (k === 'class') node.className = v;
      else if (k === 'text') node.textContent = v;
      else if (k.startsWith('on')) node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v === true ? '' : v);
    }
    for (const c of [].concat(children)) if (c !== null && c !== undefined) node.append(c instanceof Node ? c : document.createTextNode(String(c)));
    return node;
  }

  const isZero = (v, digits) => Number(Math.abs(v).toFixed(digits)) === 0;
  const number = (v, digits = 2) => (v < 0 && !isZero(v, digits) ? MINUS : '') + Math.abs(v).toFixed(digits);
  const signed = (v, digits = 3) => (v < 0 && !isZero(v, digits) ? MINUS : '+') + Math.abs(v).toFixed(digits);

  /** [1 -1 0] with overlined negative indices. */
  function indices(hkl, open = '[', close = ']') {
    const span = el('span', { class: 'idx' }, [open]);
    hkl.forEach((v, i) => {
      if (i) span.append(' ');
      span.append(v < 0 ? el('span', { class: 'bar', text: String(-v) }) : String(v));
    });
    span.append(close);
    return span;
  }
  const plane = (hkl) => indices(hkl, '(', ')');

  /** The main numbers of a result, one line each: [name, value, remarks, tag]. Every remark gets its own line.
   *  Uncertain numbers are shown in the warning colour.
   */
  const big = (lines, uncertain = false) => el('div', { class: uncertain ? 'big uncertain' : 'big' }, lines.flatMap(([name, value, remarks, tag]) => [
    el('span', { class: 'name' }, tag ? [name, ' ', tag] : [name]), el('span', { class: 'value', text: value }),
    el('span', { class: 'spread' }, [].concat(remarks || []).flatMap((remark, i) => (i ? [el('br'), remark] : [remark])))]));

  /** Definition list entries from [name, value] pairs; empty values are left out. */
  const pairs = (list) => list.filter(([, v]) => v !== null && v !== undefined && v !== false && v !== '').flatMap(([k, v]) => [el('dt', {}, k), el('dd', {}, v)]);

  const OFFLINE = 'The local server cannot be reached. Start it again with “Start Kikuchi Workbench.bat”.';

  /** POST to the local server. Always resolves: {error, offline} on failure.
   *  KV.ui.session is the digest of the program files that this page was loaded with; a server with other files refuses it.
   */
  async function post(url, body, headers = {}) {
    let response;
    try {
      response = await fetch(url, { method: 'POST', body: body instanceof Blob ? body : JSON.stringify(body),
        headers: Object.assign({ [HEADER]: KV.ui.session, 'Content-Type': body instanceof Blob ? 'application/octet-stream' : 'application/json' }, headers) });
    } catch { return { error: OFFLINE, offline: true }; }
    try {
      const data = await response.json();
      return response.ok || data.error ? data : { error: `The server answered ${response.status}.` };
    } catch { return { error: `The server answered ${response.status} without a readable message.` }; }
  }

  function loadImage(src) {
    return new Promise((resolve) => {
      if (!src) { resolve(null); return; }
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => resolve(null);
      image.src = src;
    });
  }

  function download(name, blob) {
    const url = URL.createObjectURL(blob), a = el('a', { href: url, download: name });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  /** Names come from files: text that a spreadsheet would run as a formula gets a leading apostrophe. */
  function csvCell(v) {
    let s = String(v === null || v === undefined ? '' : v);
    if (/^[=+\-@]/.test(s) && Number.isNaN(Number(s))) s = `'${s}`;
    return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  }
  const saveCsv = (name, lines) => download(name, new Blob(['\ufeff' + lines.map((row) => row.map(csvCell).join(',')).join('\r\n') + '\r\n'], { type: 'text/csv' }));
  /** A name that is safe in a file name; stem also drops the extension. */
  const safe = (name) => String(name || '').replace(/[^\w+\-. ]+/g, '_').trim().slice(0, 80) || 'pattern';
  const stem = (name) => safe(String(name || '').replace(/\.[^.]*$/, ''));

  /** Run f after the calls have paused for `wait` ms. */
  function debounce(f, wait) {
    let timer = 0;
    return (...args) => { clearTimeout(timer); timer = setTimeout(() => f(...args), wait); };
  }

  /** Number typed by the user (decimal point, or the minus sign U+2212), or NaN. */
  const typed = (text) => (String(text).trim() === '' ? NaN : Number(String(text).trim().replace(MINUS, '-')));

  /** Accept files by click and by drop on `zone`. An image and a CIF dropped together are both taken. */
  function dropZone(zone, input, take) {
    const isCif = (file) => /\.cif$/i.test(file.name);
    if (input) {
      input.addEventListener('change', () => { const file = input.files[0]; input.value = ''; if (file) take(file); }); // cleared, so the same file can be chosen again
    }
    zone.addEventListener('dragover', (e) => { e.preventDefault(); zone.classList.add('over'); });
    zone.addEventListener('dragleave', () => zone.classList.remove('over'));
    zone.addEventListener('drop', (e) => {
      e.preventDefault();
      zone.classList.remove('over');
      const files = [...e.dataTransfer.files];
      for (const file of [files.find((f) => !isCif(f)), files.find(isCif)]) if (file) take(file);
    });
  }

  KV.ui = { $, radio, setRadio, rows, el, number, signed, indices, plane, big, pairs, post, loadImage, download, saveCsv, safe, stem, debounce, typed, dropZone, HEADER, MINUS, session: '1' };
})(window.KV = window.KV || {});
