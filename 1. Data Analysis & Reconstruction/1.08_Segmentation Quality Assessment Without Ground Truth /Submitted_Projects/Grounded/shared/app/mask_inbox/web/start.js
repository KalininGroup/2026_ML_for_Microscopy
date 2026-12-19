// The first page, #/start: what the tool is, and the three ways in. And #/open, where a person opens a folder of their own, one step at a time: which one, then #/open/<folder>.
// It uses $, esc, icon, ask and others from app.js. The demo (shared/app/demo) shows WHAT on its own first page.
const ONE_LINE = 'Models draw masks on microscope images. This tool accepts the good ones, sends back the bad ones and asks you about the rest.';
const WHAT = `<div class="hero"><div><h1><img src="logo.svg" width="249.5" height="48" alt="Grounded"></h1><p>${ONE_LINE}</p><p>No right answer needed.</p></div>
    <figure><div><img src="start-image.webp" width="520" height="390" alt="A microscope image of a thin slab. There is a small dark hole in it."></div>
      <div><img src="start-mask.webp" width="520" height="390" alt="The same image with the mask on it. The slab is green, also over the hole. The hole is marked red."><span>Mask</span><em>Likely wrong</em></div></figure></div>`;
const SIGN = { play: '<path d="M7 5L18 12L7 19Z"/>', folder: '<path d="M3 7C3 5.9 3.9 5 5 5H9L11.5 7.5H19C20.1 7.5 21 8.4 21 9.5V17C21 18.1 20.1 19 19 19H5C3.9 19 3 18.1 3 17Z"/>', link: '<path d="M8 8L4 12L8 16M16 8L20 12L16 16M13.5 6L10.5 18"/>' };
const way = (sign, title, line, rest) => `<${/href/.test(rest) ? 'a' : 'button'} class="way ${/data-blue/.test(rest) ? 'main' : ''}" ${rest}><svg viewBox="0 0 24 24" width="32" height="32" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${SIGN[sign]}</svg><b>${title}</b><span>${line}</span></${/href/.test(rest) ? 'a' : 'button'}>`;
const folderName = (path) => path.split(/[\\/]/).filter(Boolean).at(-1) || path;

function start() {
  if (DEMO) return DEMO.start();
  const need = RUN ? inRoute('review').length : 0, last = !RUN && RECENT[0];
  $('#app').innerHTML = `${notice()}
  <header class="top"><span class="grow"></span><div class="acts">${docsLink()}</div></header>
  <main class="welcome">
    ${WHAT}
    ${RUN ? `<div class="go-on"><div><b>${esc(folderName(RUN.folder))}</b><span>${running() ? `${RUN.done} of ${plural(RUN.total, 'image')} judged` : need ? `${plural(need, 'image')} need${need === 1 ? 's' : ''} you` : 'Nothing needs you'}</span></div><a class="btn main big" href="#/">Continue${icon('next')}</a></div>` : last ? `<div class="go-on"><div><b>${esc(folderName(last))}</b><span>${esc(last)}</span></div><button class="btn main big" id="last">Continue${icon('next')}</button></div>` : ''}
    <nav class="ways" aria-label="Start">${way('play', 'Try it on sample images', 'With a short tour', `id="try" ${RUN || last ? '' : 'data-blue'}`)}
      ${way('folder', 'Open your own folder', 'Your images stay on this computer', 'href="#/open"')}
      ${way('link', 'Connect your lab', 'New images come in by themselves', 'href="#/connect"')}</nav>
    <p class="warn" role="alert" id="oops" hidden></p>
    <footer><p>Picture: <a href="https://doi.org/10.5281/zenodo.24786597" target="_blank" rel="noopener">Berger and Darrow</a>, <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener">CC BY 4.0</a>, red added</p></footer>
  </main>`;
  if (RUN?.serves || !RUN) ask('lab').then((x) => {  // a lab that is connected, or was before the tool was closed
    const b = $('.ways [href="#/connect"]'); if (!b || x.error || !x.on && !x.was) return;
    $('span', b).textContent = x.on ? (x.theirs ? 'Connected' : 'Waits for the first image') : 'Was connected. Go on';
    if (!x.on && (!last || last === x.was.folder)) { $('.go-on')?.remove(); b.classList.add('main'); $('#try').classList.remove('main'); }  // blue is the next step: the lab, if that was the last thing open
    if (!x.on) b.onclick = async (e) => { e.preventDefault(); const r = await ask('go-on', {}); if (r.error) return warn(r.error); await poll(); location.hash = '#/connect'; };
  });
  $('#try').onclick = async (e) => { const b = e.currentTarget; b.disabled = true; const x = await trySample(true); if (x && b.isConnected) { b.disabled = false; warn(x); } };
  if (last) $('#last').onclick = async (e) => { const b = e.currentTarget, was = b.innerHTML; b.disabled = true; b.innerHTML = `<i class="spin" aria-hidden="true"></i>Opening`; const x = await ask('open', { folder: last }); if (!x.error) return enter(); if (b.isConnected) { b.disabled = false; b.innerHTML = was; warn(x.error); } };
}
async function enter() { tab = 'review'; note = null; sync.watched = true; await poll(); location.hash = '#/'; }  // into the folder that was opened. First the news, or the first page shows for a moment

/* Opening a folder: first which one, then what is in it. Each is a page of its own, so nothing appears below what can be seen */
let asked = '';  // grounded FOLDER: the folder that came with the command. Only what is in the images is still to say
const warn = (text) => { const el = $('#oops'); if (!el) return; el.hidden = !text; el.innerHTML = text ? `${icon('alert')}<span>${esc(text)}</span>` : ''; };
const frameOf = (inside) => { $('#app').innerHTML = `${notice()}
  <header class="top">${brand()}<span class="grow"></span><div class="acts">${docsLink('#your-folder')}</div></header><main class="opening">${inside}</main>`; };

function opening(typed = '', oops = '') {  // which folder
  if (DEMO && !DEMO.own) return location.replace('?own#/open');
  if (asked) { const f = asked; asked = ''; document.documentElement.dataset.pointer = ''; return look(f); }
  const last = RECENT;
  frameOf(`<h1>Open your own folder</h1>
    <div class="halves"><div>
      <button class="btn main big large" id="choose">Choose a folder${icon('next')}</button>${DEMO?.hint || ''}
      ${last.length ? `<h2>Used before</h2><div class="folders">${last.map((f) => `<button data-used="${esc(f)}"><b>${esc(folderName(f))}</b><span><bdi>${esc(f)}</bdi></span>${icon('next', 18)}</button>`).join('')}</div>` : ''}
      <h2><label for="folder">Or type its path</label></h2>
      <form class="typing"><input class="field" id="folder" autocomplete="off" spellcheck="false" placeholder="/" value="${esc(typed)}"><button class="btn big" id="look">Open</button></form>
      <p class="warn" role="alert" id="oops" hidden></p>
      <div class="folders" id="there" hidden></div></div>
    <aside><h2>What it needs</h2><pre>my-folder
  images       <span>a.tif  b.tif</span>
  masks
    model_1    <span>a.tif  b.tif</span>
    model_2    <span>a.tif  b.tif</span></pre>
      <p>A mask has the name of its image.</p></aside></div>`);
  warn(oops);
  const field = $('#folder'); let at = 0;
  async function there() {  // the folders that begin with what was typed. Names only, from this computer
    const mine = ++at, r = await ask('folders', { folder: field.value }), el = $('#there');
    if (mine !== at || !el) return;
    const names = r.names || [], join = (n) => `${r.at}${/[\\/]$/.test(r.at) ? '' : r.sep}${n}`;
    el.hidden = !names.length;
    const fits = ['images', 'masks'].every((n) => names.includes(n)); $('#look').classList.toggle('main', fits); $('#choose').classList.toggle('main', !fits);  // this is one: blue is the next step
    el.innerHTML = names.slice(0, 8).map((n) => `<button type="button" data-into="${esc(join(n))}${esc(r.sep)}"><b>${esc(n)}</b>${icon('next', 18)}</button>`).join('') + (names.length > 8 ? `<p>${names.length - 8}${r.more ? ' or more' : ''} others. Type the first letters.</p>` : '');
    el.querySelectorAll('[data-into]').forEach((b) => (b.onclick = () => { field.value = b.dataset.into; field.focus(); there(); }));
  }
  field.oninput = () => { warn(''); there(); };
  field.onfocus = there;
  field.onkeydown = (e) => { if (e.key === 'ArrowDown' && $('#there button')) { e.preventDefault(); $('#there button').focus(); } };
  $('#there').onkeydown = (e) => { const all = [...$('#there').querySelectorAll('button')], i = all.indexOf(document.activeElement); if (e.key === 'ArrowDown') { e.preventDefault(); all[i + 1]?.focus(); } else if (e.key === 'ArrowUp') { e.preventDefault(); (all[i - 1] || field).focus(); } };
  $('.typing').onsubmit = (e) => { e.preventDefault(); look(field.value); };
  document.querySelectorAll('[data-used]').forEach((b) => (b.onclick = () => look(b.dataset.used)));
  $('#choose').onclick = async (e) => {
    const b = e.currentTarget, was = b.innerHTML; b.disabled = true; b.textContent = 'Waiting for the folder window'; warn('');
    const r = await ask('choose', {});
    if (!b.isConnected) return;
    b.disabled = false; b.innerHTML = was;
    if (r.folder) look(r.folder); else if (r.none) { warn('This computer cannot open a folder window. Type the path.'); field.focus(); } else if (r.error) warn(r.error);
  };
}

const step2 = (folder) => `#/open/${encodeURIComponent(folder)}`;
async function look(folder) {  // what is in it
  if (!folder.trim()) return warn('Choose a folder, or type its path.');
  const b1 = $('#look'), from = location.hash; if (b1) { b1.disabled = true; b1.textContent = 'Opening'; }  // a network drive can take seconds
  const f = await ask('look', { folder });
  if (location.hash !== from) return;  // they went on
  if (b1) { b1.disabled = false; b1.textContent = 'Open'; }
  if (f.error) return $('#folder') ? warn(f.error) : opening(folder, f.error);
  if (!DEMO && from !== step2(f.folder)) history[from.startsWith('#/open/') ? 'replaceState' : 'pushState'](null, '', step2(f.folder));  // so a reload stays here, and Back leads to the first step
  const last = f.sources.length - 1, by = f.sources.length > f.most ? '' : f.sources.length > 4 ? `${f.sources.length} models` : f.sources.map((s, i) => `${i ? (i === last ? ' and ' : ', ') : ''}${s}`).join('');
  const inside = ['/', '\\'].some((s) => f.results.startsWith(f.folder + s));
  frameOf(`<h1 tabindex="-1" title="${esc(f.folder)}">${plural(f.images, 'image')} in ${esc(folderName(f.folder))}</h1>
    <p>${!f.sources.length ? 'No masks.' : by ? `Masks from ${esc(by)}.` : `Up to ${plural(f.most, 'mask')} each.`}${f.bare ? ` ${plural(f.bare, 'image')} without a mask will need you.` : ''}${f.notes.map((n) => ` ${esc(n)}`).join('')}</p>
    <div id="kind"></div>
    <details class="where" id="place"><summary>Results go into ${inside ? `its folder ${esc(folderName(f.results))}` : esc(f.results)}${icon('down')}</summary><input class="field" id="results" aria-label="Where results go" autocomplete="off" spellcheck="false" value="${esc(f.results)}"></details>
    ${RUN && RUN.status === 'running' && RUN.mine ? `<p class="warn">${icon('alert')}<span>The images that are being judged now will wait. Open their folder again to carry on.</span></p>` : ''}
    <p class="warn" role="alert" id="oops" hidden></p>
    <div class="end"><button class="btn big large" id="begin" disabled></button><button class="btn quiet big" id="another">Another folder</button></div>`);
  const b = $('#begin'), judge = `Judge ${plural(f.images, 'image')}${icon('next')}`; let what = null, label = judge;
  const asBefore = (x) => x && f.before && x.object === (CLASSES[f.before.object]?.length ? f.before.object : `${f.before.object}:${f.before.called}`) && JSON.stringify(x.numbers) === JSON.stringify(f.before.numbers);  // then only what is new is judged
  b.innerHTML = label;
  kindAsk($('#kind'), { ...f, read: () => ask('numbers', { folder: f.folder }), say: (x, reading) => {  // reading: some seconds, if the masks are large
    what = x; label = asBefore(x) ? `Open${icon('next')}` : judge; b.disabled = !x; b.classList.toggle('main', !!x); b.innerHTML = reading ? '<i class="spin" aria-hidden="true"></i>Reading the first masks' : label;
  } });
  $('.opening h1').focus({ preventScroll: true });
  $('#another').onclick = () => (location.hash === '#/open' ? opening() : (location.hash = '#/open'));
  b.onclick = async () => {
    b.disabled = true; b.innerHTML = '<i class="spin" aria-hidden="true"></i>Reading the files'; warn('');  // half a minute for 10 GB
    const x = await ask('open', { folder: f.folder, ...what, results: $('#results').value });
    if (x.error) {
      b.disabled = false; b.innerHTML = label; warn(x.error); $('#oops').scrollIntoView({ block: 'nearest' });
      if (/another place/.test(x.error)) { $('#place').open = true; $('#results').focus(); }
      return;
    }
    await enter();
  };
}
