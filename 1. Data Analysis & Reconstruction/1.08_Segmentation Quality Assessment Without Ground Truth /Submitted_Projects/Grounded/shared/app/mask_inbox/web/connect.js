// The page "Connect your lab", #/connect: a picture of the loop with a light on each arrow, and three steps, one open at a time.
// Once the lab's own software has sent an image and got a decision, the page says how it goes, and the steps are behind "Set-up". It uses $, esc, icon, ask
// and others from app.js. The tool never sends the lab's whole address here, only its start, as the rest may hold a password. The signing secret and the key
// for other computers come once, when somebody asks for them, and are gone when they leave.
const lab = { timer: 0, says: null, moving: false, open: 0, how: 'curl', place: '', get: '', key: '', changing: false, tested: null, secret: '', renewed: false, setup: false, copy: 0, given: null };  // copy: when they asked for the prompt, as they are connected first and the page is drawn anew. given: what was said then

async function connect() {
  if (DEMO || SAMPLE) return location.replace(DEMO ? '#/start' : '/#/connect');  // the sample has nothing to connect. In the demo, the first page says what to do instead
  Object.assign(lab, { says: null, moving: false, open: 0, changing: false, tested: null, secret: '', key: '', setup: false, given: null });
  $('#app').innerHTML = `${notice()}
  <header class="top">${brand()}${RUN ? `<a class="btn quiet" href="#/">${icon('back')}All images</a>` : ''}<span class="grow"></span>${docsLink('#sending-images')}</header>
  <main class="connect"><h1>Connect your lab</h1>
    <div class="flow" role="group" aria-label="The loop"><div><b>Your software</b><span>makes the masks</span></div>${arrow('in', 'Images')}<div class="us"><b>Grounded</b><span>judges them, or asks you</span></div>${arrow('out', 'Decisions')}<div><b>Your software</b><span>goes on</span></div></div>
    <div id="no" role="status"></div><div id="ends"></div></main>`;
  await labNews();
}
const arrow = (k, name) => `<div class="thru" id="light-${k}"><b>${name}</b><i aria-hidden="true"></i><span></span></div>`;
async function labNews() {
  clearTimeout(lab.timer);
  const main = $('.connect'), x = await ask('lab');
  if (!main || !main.isConnected) return;  // they have left the page
  lab.timer = setTimeout(labNews, 1500);
  if (x.error) { if (!down) $('#ends').innerHTML = oopsLine(x.error); lab.says = null; return; }
  const was = lab.says; lab.says = x;
  if (was?.on !== x.on) labDraw(x);
  labLive(x, was);
}
const oopsLine = (text) => `<p class="warn" role="alert">${icon('alert')}<span>${esc(text)}</span></p>`;
const clock = (t) => { const d = new Date(t), old = d.toDateString() !== new Date().toDateString(); return `${old ? `${d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short' })}, ` : ''}${d.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' })}`; };
const copies = (id) => (navigator.clipboard ? `<button type="button" class="btn" data-copy="${id}">Copy</button>` : '');
const code = (id, text = '') => `<div class="copy"><pre id="${id}" tabindex="0" aria-label="Example">${esc(text)}</pre>${copies(id)}</div>`;
const fold = (title, inside, id = '') => `<details class="where" ${id && `id="${id}"`}><summary>${title}${icon('down')}</summary><div>${inside}</div></details>`;
const SENT = { accept: 'accepted', reject: 'sent back', review: 'needs a person' };

const PLACES = { here: 'On this computer', network: 'In our network', else: 'Somewhere else, like a cluster' };
const where = (x) => lab.place || x.outside?.where || 'here';
const getting = (x) => lab.get || (x.to ? 'call' : 'ask');
const ready = (x) => x.on && (where(x) === 'here' || !!x.outside);  // without a way in, an example would not work
const picks = (name, all, on, label) => `<div class="choice" role="radiogroup" aria-label="${label}">${all.map(([k, n]) => `<button type="button" role="radio" data-${name}="${k}" aria-checked="${k === on}">${n}</button>`).join('')}</div>`;

/* The three steps. Only the open one is drawn. What is live has an id, and labLive fills it, so nothing moves while somebody types */
const STEPS = ['Where does your software run?', 'Send one image', 'Hear the decision'];
const steps = (x) => [ready(x), !!x.theirs, !!x.told], allDone = (x) => x.on && steps(x).every(Boolean);
function labDraw(x) {
  if (lab.moving) return labMove(x);
  drawn(x);
  const done = steps(x), card = allDone(x) ? connected(x) : !x.on && x.was ? wasConnected(x) : '';
  lab.open ||= card && x.on ? -1 : !ready(x) ? 1 : !x.arrived ? 2 : 3;
  const setUp = `<ol class="steps">${STEPS.map((name, i) => { const n = i + 1, open = lab.open === n; return `<li class="${open ? 'open' : ''}"><h2><button type="button" data-step="${n}" aria-expanded="${open}" ${n > 1 && !x.on ? 'disabled' : ''}>
      <span class="n" data-done="${done[i]}">${done[i] ? icon('accept') : n}</span><span>${name}</span><span class="state" id="state-${n}">${n > 1 && !x.on ? 'First connect' : ''}</span>${icon('down')}</button></h2>${open ? `<div class="in" id="step">${[stepOne, stepTwo, stepThree][i](x)}</div>` : ''}</li>`; }).join('')}</ol>
    <section class="agent"><div><h2>Or let a coding agent set this up</h2><p id="agent-said" role="status">${lab.given?.said || 'Paste the prompt into Claude Code, Cursor or a similar program, in the folder of your code.'}</p></div><button type="button" class="btn big" id="agent">${x.on ? 'Copy the prompt' : 'Connect and copy the prompt'}</button><div id="agent-text">${lab.given?.text ? code('prompt', lab.given.text) : ''}</div></section>`;
  $('#ends').innerHTML = `${card ? `${card}<details class="where" id="set-up" ${lab.setup ? 'open' : ''}><summary>Set-up${icon('down')}</summary><div>${setUp}</div></details>` : setUp}
    <div class="more">${x.on ? fold('What went through', '<ol class="went" id="log"></ol>') + fold('As a command, for next time', code('again', x.command)) : ''}
      ${x.loop ? '<p><button type="button" class="link" id="watch">Watch the loop</button></p>' : ''}</div>`;
  if (card) $('#set-up').ontoggle = (e) => { lab.setup = e.currentTarget.open; };
  const redraw = () => { labDraw(lab.says); labLive(lab.says); };
  const pick = (name, act) => document.querySelectorAll(`[data-${name}]`).forEach((b) => (b.onclick = () => { act(b.dataset[name]); redraw(); $(`[data-${name}="${b.dataset[name]}"]`)?.focus(); }));
  pick('step', (k) => { if (+k > 1 && !ready(lab.says)) lab.place = '';  // they only looked at another place, and let nobody in from there
    lab.open = lab.open === +k ? -1 : +k; lab.changing = false; }); pick('how', (k) => { lab.how = k; }); pick('get', (k) => { lab.get = k; lab.changing = false; });
  if (x.on) pick('place', (k) => { lab.place = k; });
  $('.connect').onclick = async (e) => {
    const b = e.target.closest('[data-copy]'); if (!b) return;
    await copyTo(b, $(`#${b.dataset.copy}`).textContent);
  };
  $('#agent').onclick = () => { if (x.on) return copyPrompt(); lab.copy = Date.now(); if (!$('#turn-on')) { lab.open = 1; redraw(); } $('#turn-on').requestSubmit(); };  // first connected, as the prompt says to which folder and address
  if ($('#go-on')) $('#go-on').onclick = async (e) => { const b = e.currentTarget; b.disabled = true; const r = await ask('go-on', {}); if (r.error) { if (b.isConnected) { b.disabled = false; $('#go-oops').innerHTML = oopsLine(r.error); } return; } await again(); };
  if ($('#lab-move')) $('#lab-move').onclick = () => labMove(lab.says);
  if ($('#watch')) $('#watch').onclick = async (e) => {  // the tab opens with the click, as a browser blocks one that comes later
    const b = e.currentTarget, tab = window.open('about:blank'); b.disabled = true; b.textContent = 'Starting the loop'; const r = await ask('loop', {}); if (!b.isConnected) return tab?.close();
    b.disabled = false; b.textContent = 'Watch the loop'; if (r.error) { tab?.close(); b.parentNode.insertAdjacentHTML('afterend', oopsLine(r.error)); } else if (tab) tab.location = r.address;
  };
  if (lab.copy && x.on) { const just = Date.now() - lab.copy < 30000; lab.copy = 0; if (just) copyPrompt(); }
  if (lab.open === 1) x.on ? wayIn(x) : turnOn(x);
  if (lab.open === 2 && $('#send-sample')) $('#send-sample').onclick = async (e) => {
    const b = e.currentTarget; b.disabled = true; b.textContent = 'Sending'; const r = await ask('send-sample', {}); if (!b.isConnected) return;
    if (r.error) { b.disabled = false; b.textContent = 'Send a sample image for me'; $('#send-said').innerHTML = oopsLine(r.error); return; }
    lab.open = 3; await labNews(); redraw();  // so they see the decision come
  };
  if (lab.open === 3 && getting(x) === 'call') labOut(x);
}
async function copyTo(b, text) { const was = b.textContent; try { await navigator.clipboard.writeText(text); b.textContent = 'Copied'; } catch { b.textContent = 'Not copied'; } setTimeout(() => { b.textContent = was; }, 2000); }
async function copyPrompt() {
  const r = await ask('prompt', { where: where(lab.says) }), said = (words, text) => { lab.given = { said: esc(words), text }; if ($('#agent-said')) { $('#agent-said').textContent = words; $('#agent-text').innerHTML = text ? code('prompt', text) : ''; } };
  if (r.error) { if (lab.open !== 1) { lab.open = 1; labDraw(lab.says); labLive(lab.says); } return said(r.error); }
  const key = where(lab.says) === 'here' ? '' : ' Put the key into the environment yourself: the prompt names the variable.';
  try { await navigator.clipboard.writeText(r.prompt); said(`Copied. Paste it into your agent. While it works, the steps get their ticks here.${key}`); }
  catch { said(`Copy this into your agent. While it works, the steps get their ticks here.${key}`, r.prompt); }
}
const again = async () => { await poll(); if ($('.connect')) { Object.assign(lab, { says: null, open: 0, setup: false }); await labNews(); } };  // poll draws the page anew, if another folder is open now

/* How it goes, once it goes */
const line = (name, id, text = '') => `<dt>${name}</dt><dd id="${id}">${text}</dd>`;
const keptIn = (x) => `<b class="strong">${esc(x.folder)}</b>, ${esc(x.called || x.object)}. ${x.fixed ? '' : '<button type="button" class="link" id="lab-move">Change or disconnect</button>'}`;
const connected = (x) => `<section class="card how"><div class="pair"><h2>Connected</h2><span>since ${clock(x.since)}</span><span class="grow"></span><span id="to-you"></span></div>
    <dl>${line('Last image', 'last-in')}${line('Last decision', 'last-out')}${line('Your software got last', 'last-told')}${line('Waits for you', 'waits')}${line('Last call of your software', 'last-call')}${line('Images are kept in', 'kept', keptIn(x))}</dl><div id="how-oops"></div></section>`;
const wasConnected = (x) => `<section class="card how"><div class="pair"><h2>Was connected</h2><span class="grow"></span><button type="button" class="btn main big" id="go-on">Go on</button></div>
    <dl>${x.was.contact ? line('Last call of your software', 'was-call', clock(x.was.contact)) : ''}${line('Images are kept in', 'was-in', `<b class="strong">${esc(x.was.folder)}</b>, ${esc(x.was.called)}`)}</dl><div id="go-oops"></div></section>`;

const question = (x) => `<div class="picks" role="radiogroup" aria-label="${STEPS[0]}">${Object.entries(PLACES).map(([k, n]) => `<button type="button" role="radio" data-place="${k}" aria-checked="${k === where(x)}"><b>${n}</b></button>`).join('')}</div>`;
const folderForm = (x) => `<div class="path"><label for="lab-folder">Folder on this computer</label><div><input class="field" id="lab-folder" autocomplete="off" spellcheck="false" value="${esc(x.folder || x.suggest || '')}"><button type="button" class="btn big" id="lab-choose">Choose</button></div></div>`;
const stepOne = (x) => `${question(x)}${x.on ? `<div id="way-in"></div>${allDone(x) ? '' : `<p class="small kept">${keptIn(x)}</p>`}`
  : `<form id="turn-on"><div id="kind"></div>${fold('Where the images are kept', folderForm(x), 'kept-in')}<div id="lab-oops"></div><button class="btn main big">Connect</button></form>`}`;
const stepTwo = (x) => `<div class="two"><div><button type="button" class="btn main big" id="send-sample">Send a sample image for me</button><p class="small">A real upload. The image stays in your list.</p><div id="send-said"></div></div>
    <div><p>Or from your software:</p>${code('send')}</div></div>
  ${fold('In Python', code('send-python'))}${where(x) === 'here' ? fold('Without a web call', `<p>Save the files in ${esc(x.folder)}. The tool finds them.</p>`) : ''}`;
const stepThree = (x) => `<div class="heard"><p id="heard-line"></p>${fold('Show the message', '<pre id="heard"></pre>', 'message')}</div>
  <p>How should your software get this?</p>${picks('get', [['ask', 'It asks this tool'], ['call', 'This tool calls it']], getting(x), 'How your software hears of a decision')}
  ${getting(x) === 'ask' ? `${code('ask-all')}${fold('In Python: send, wait and go on', code('ask-python'))}` : '<div id="out"></div>'}`;

/* Folder and kind of object: to connect, or to change them later */
function wireFolder(x, done) {
  const oops = (text) => { if (text) lab.copy = 0; $('#lab-oops').innerHTML = text ? oopsLine(text) : ''; }, at = () => $('#lab-folder').value.trim();
  let what = null, reading = false, sent = false, typed = 0;
  const sorted = (n) => JSON.stringify(Object.entries(n || {}).sort()), other = () => !!x.kind && !!what && at() === x.folder && (what.object.toLowerCase() !== x.kind.toLowerCase() || sorted(what.numbers) !== sorted(x.numbers));
  const kinds = () => { const folder = at(); kindAsk($('#kind'), { guess: $('[data-kind][aria-checked="true"]')?.dataset.kind || x.object, name: $('#kind-name')?.value, before: folder === x.folder && x.kind ? x : null, read: () => (folder ? ask('numbers', { folder }) : Promise.resolve({})), say: (y, busy) => { what = y; reading = busy; if ($('#again-note')) $('#again-note').hidden = !other(); if (sent && !busy) { sent = false; $('#turn-on').requestSubmit(); } } }); };
  kinds(); $('#lab-folder').oninput = () => { what = null; reading = true; clearTimeout(typed); typed = setTimeout(() => $('#kind') && kinds(), 300); };  // another folder may hold other numbers. Not when they leave the field: the button would move away under their click
  $('#lab-choose').onclick = async (e) => {
    const b = e.currentTarget; b.disabled = true; oops(''); const r = await ask('choose', {}); if (!b.isConnected) return;
    b.disabled = false; if (r.folder) { $('#lab-folder').value = r.folder; kinds(); } else if (r.none) oops('This computer has no folder window for the tool to open. Paste where the folder is instead.');
  };
  $('#turn-on').onsubmit = async (e) => {
    e.preventDefault(); const b = $('.main', e.target);
    if (!at()) { if ($('#kept-in')) $('#kept-in').open = true; return oops('Choose a folder, or paste where it is.'); }
    if (reading) { sent = true; return; }  // goes on by itself once the first masks are read
    if (!what) return oops(!$('[data-kind][aria-checked="true"]') ? 'Choose what is in the images.' : $('#kind-name') && !$('#kind-name').value.trim() ? 'Say what is in the images.' : 'Say what each number in the masks means.');
    b.disabled = true; oops('');
    const r = await ask('connect', { folder: at(), ...what });
    if (r.error) { if (b.isConnected) { b.disabled = false; if ($('#kept-in')) $('#kept-in').open = true; oops(r.error); } } else done();
  };
  return oops;
}
function turnOn(x) {
  document.querySelectorAll('[data-place]').forEach((b) => (b.onclick = () => { lab.place = b.dataset.place; document.querySelectorAll('[data-place]').forEach((y) => y.setAttribute('aria-checked', y === b)); }));
  wireFolder(x, async () => { lab.place = where(x); await again(); });
}
function labMove(x) {
  lab.moving = true;
  $('#ends').innerHTML = `<form class="card" id="turn-on"><h2>Change the folder or the object</h2><p>Old images stay where they are. The address and the key stay the same.</p>${folderForm(x)}<div id="kind"></div>
    <p class="small" id="again-note" hidden>All images are judged again. ${x.decided ? `You decided about ${plural(x.decided, 'image')}. ${x.decided === 1 ? 'It comes' : 'They come'} back to you.` : ''}</p>
    <div id="lab-oops"></div><div class="pair"><button class="btn main big">Change</button><button type="button" class="btn quiet big" id="lab-stay">Cancel</button><button type="button" class="btn quiet big" id="lab-leave">Disconnect</button></div></form>`;
  const back = () => { lab.moving = false; return again(); };
  const oops = wireFolder(x, back);
  $('#lab-stay').onclick = () => { lab.moving = false; labDraw(lab.says); labLive(lab.says); };
  $('#lab-leave').onclick = async (e) => { e.currentTarget.disabled = true; const r = await ask('leave', {}); if (r.error) return oops(r.error); back(); };
}

/* Other computers: the key, the address and who called */
const FIREWALL = { darwin: 'If this computer asks about incoming connections, click Allow.', win32: 'If Windows asks whether to allow it, tick private networks and click Allow.' };
function wayIn(x) {
  const at = where(x), o = x.outside, el = $('#way-in'), off = '<button type="button" class="btn quiet" data-way="keep-out">Turn off</button>';
  const next = '<button type="button" class="btn main big" data-step-on>Next</button>';
  if (at === 'here') el.innerHTML = o ? `<p class="small">Other computers can still send images${o.by_command ? '.' : ` with the key. ${off}`}</p>` : '';
  else if (!o && x.boxed) el.innerHTML = `<p>The tool runs in a container. Put a password in <code>${esc(x.boxed)}</code> in its settings and start it again. <a href="docs/#on-a-lab-computer" target="_blank" title="Opens in a new tab">How</a></p>`;
  else if (!o) el.innerHTML = `<button type="button" class="btn main big" data-way="let-in">Let other computers send images</button><p class="small">With a key, they can send images and hear decisions. They never see this page or your images.${at === 'network' && FIREWALL[x.system] ? ` ${FIREWALL[x.system]}` : ''}</p>`;
  else el.innerHTML = `${at === 'else' ? `<p>Run one of these on this computer.</p>${fold('Tailscale, a private network', `<p>It prints the address to use. <a href="https://tailscale.com/docs/reference/tailscale-cli/serve" target="_blank" rel="noopener">More</a></p>${code('ts', `tailscale serve --bg ${o.port}`)}`)}
        ${fold('Caddy, a web server with HTTPS', `<p>With a name that leads to this computer. <a href="https://caddyserver.com/docs/quick-starts/reverse-proxy" target="_blank" rel="noopener">More</a></p>${code('cd', `caddy reverse-proxy --from masks.your-lab.example --to 127.0.0.1:${o.port}`)}`)}
        ${o.by_command ? '' : `<form class="path" id="outer"><label for="outer-to">The address others then use</label><div><input class="field" id="outer-to" autocomplete="off" autocapitalize="off" spellcheck="false" placeholder="https://masks.your-lab.example" value="${esc(o.address || '')}"><button class="btn big">Save</button></div></form>`}` : ''}
      ${lab.key ? `<div class="path"><p><b class="strong">Your key.</b> Copy it now: it is shown only once.</p>${code('key', lab.key)}</div>` : ''}
      <div class="path"><p><b class="strong">Try it there.</b> It must answer: It works.</p>${code('try')}</div><ul class="went" id="knocks" aria-live="polite"></ul>${next}
      ${fold(at === 'network' ? 'No answer, a new key, or turn it off' : 'A new key, or turn it off', `${at !== 'network' ? '' : x.boxed ? '<p>Put the name of the computer that runs the container in place of lab-computer.</p>' : `<p>No answer? Use this computer's name in place of the number: <code id="by-name"></code>. ${FIREWALL[x.system] || ''}</p>`}
        ${o.by_command ? '<p>The command that started the tool let other computers in, with the password you gave it.</p>' : `<p>The key starts with ${esc(o.start)}.</p><div class="pair"><button type="button" class="btn" data-way="new-key">New key</button>${off}</div>`}`)}
      ${at === 'network' ? '<p class="small subtle">Not encrypted: others in your network could read the images and the key.</p>' : ''}`;
  el.insertAdjacentHTML('beforeend', '<div id="way-oops"></div>');
  const act = async (what, body) => { const r = await ask(what, body); if (r.error) return $('#way-oops') && ($('#way-oops').innerHTML = oopsLine(r.error)); if (what !== 'outer') lab.key = r.key || ''; await labNews(); labDraw(lab.says); labLive(lab.says); };
  document.querySelectorAll('[data-way]').forEach((b) => (b.onclick = () => { b.disabled = true; act(b.dataset.way, { where: at }).then(() => { b.disabled = false; }); }));
  document.querySelectorAll('[data-step-on]').forEach((b) => (b.onclick = () => { lab.open = 2; labDraw(lab.says); labLive(lab.says); }));
  if ($('#outer')) $('#outer').onsubmit = (e) => { e.preventDefault(); act('outer', { address: $('#outer-to').value }); };
}
// What other computers did, in words. Times are the first or the last, whichever says more
const KNOCK = { image: (k) => (k.times > 1 ? `${plural(k.times, 'upload')} from ${esc(k.from)}, the last at ${clock(k.last)}` : `First image from ${esc(k.from)}, ${clock(k.first)}`),
  asked: (k) => `${esc(k.from)} got in and asked, ${clock(k.last)}`, refused: (k) => `${esc(k.from)} was refused, ${clock(k.last)}: ${esc(k.why)}` };
const knock = (k) => `<li>${icon(k.what === 'image' || k.what === 'asked' ? 'accept' : 'alert')}<span>${(KNOCK[k.what] || ((y) => `${esc(y.from)} ${esc(y.why)}, ${clock(y.last)}`))(k)}</span></li>`;

const verdict = (m) => `${esc(m.case)} ${m.outcome === 'accept' ? `is accepted. Use the mask of ${esc(m.mask)}` : m.outcome === 'review' ? 'waits for a person' : `is sent back${m.next_step ? `: ${m.next_step}` : ''}`}.`;
function labLive(x, was) {
  const put = (id, html) => { const el = $(id); if (el && el.dataset.was !== html) el.innerHTML = el.dataset.was = html; };
  const light = (k, on, text, fresh) => { const el = $(`#light-${k}`); if (!el) return; el.classList.toggle('on', on); put(`#light-${k} span`, text); if (fresh) { el.classList.remove('now'); void el.offsetWidth; el.classList.add('now'); } };
  const m = x.arrived ? x.heard : null, same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  light('in', !!x.arrived, x.arrived ? `${esc(x.arrived.case)}, ${clock(x.arrived.time)}` : 'Nothing yet', was && x.on && !same(was.arrived, x.arrived));
  light('out', !!m && !x.trouble, x.trouble ? 'Does not arrive' : m ? `${esc(m.case)} ${SENT[m.outcome]}` : 'Nothing yet', was && x.on && m && !x.trouble && !same(was.heard, m));
  put('#no', x.refused ? oopsLine(`An upload was refused, ${clock(x.refused.time)}. ${x.refused.why}`) : '');
  if (!x.on || lab.moving) return;
  const all = x.examples[where(x)] || x.examples.here, fill = (t) => esc(lab.key ? t.replaceAll('YOUR-KEY', lab.key) : t), o = x.outside;
  put('#state-1', PLACES[where(x)]); put('#state-2', x.theirs ? `Your software sent ${esc(x.theirs.case)}, ${clock(x.theirs.time)}` : x.arrived ? 'Sample, sent from here' : ''); put('#state-3', x.trouble ? 'Your address does not take it' : x.told ? `Your software got ${esc(x.told.case)}, ${clock(x.told.time)}` : '');
  if (allDone(x)) {
    const n = inRoute('review').length;
    put('#last-in', `${esc(x.theirs.case)}, ${clock(x.theirs.time)}`); put('#last-out', m ? `${esc(m.case)} ${SENT[m.outcome]}` : 'Being judged'); put('#last-told', `${esc(x.told.case)} ${SENT[x.told.outcome]}, ${clock(x.told.time)}`); put('#last-call', clock(x.contact)); put('#waits', n ? plural(n, 'image') : 'Nothing');
    put('#to-you', n ? `<a class="btn main big" href="#/">Look at ${n === 1 ? 'it' : 'them'}${icon('next')}</a>` : ''); put('#how-oops', x.trouble ? oopsLine(`Your lab's address, ${x.to}, ${x.trouble}. ${x.stopped ? 'The tool has stopped sending. A test message under Set-up starts it again.' : 'The tool keeps trying.'}`) : '');
  }
  put('#send', fill(all.send.curl)); put('#send-python', fill(all.send.python)); put('#ask-all', fill(all.ask.curl.split('\n\n')[1])); put('#ask-python', fill(all.ask.python)); put('#try', fill(all.try));
  if (o) {
    put('#by-name', esc(`${o.name}/cases`));
    put('#knocks', o.shut ? `<li>${icon('alert')}<span>Other computers cannot get in now. ${esc(o.shut)}</span></li>` : o.knocks.map(knock).join('') || '<li class="subtle">No other computer has called yet.</li>');
  }
  const soon = x.arrived && (!m || m.case !== x.arrived.case && x.arrived.case.startsWith('sample-'));
  put('#heard-line', soon ? `<i class="spin" aria-hidden="true"></i>Judging ${esc(x.arrived.case)}` : m ? `<b class="strong">${verdict(m)}</b>` : 'The first decision appears here.');
  put('#heard', soon || !m ? '' : esc(JSON.stringify(m, null, 2))); if ($('#message')) $('#message').hidden = soon || !m;
  const waits = x.waiting ? `${plural(x.waiting, 'message')} ${x.waiting === 1 ? 'waits' : 'wait'}` : '';
  put('#out-state', !x.to ? (waits ? `${waits} for an address.` : '') : x.trouble ? `${icon('alert')}<span>It ${esc(x.trouble)}. ${waits ? `${waits}. ` : ''}${x.stopped ? 'The tool has stopped sending. A test message that arrives starts it again.' : 'The tool keeps trying.'}</span>` : waits ? `${waits} to be sent.` : '');
  put('#log', x.log.map((y) => `<li><span class="num">${clock(y.time)}</span><span>${y.way === 'in' ? `${esc(y.case)} arrived` : `${esc(y.case)}: ${y.outcome === 'review' ? 'message sent, needs a person' : `decision sent, ${SENT[y.outcome]}`}`}</span></li>`).join('') || '<li class="subtle">Nothing yet</li>');
  if (x.sent && !$('#lab-save')) $('#lab-test')?.classList.remove('main');
  const said = $('#lab-said');  // the answer to a test goes when there is newer news, as it hides the live line under it and keeps the page from being drawn
  if (said?.textContent && lab.said && Date.now() - lab.said.at > 5000 && lab.said.then !== newest(x)) said.innerHTML = '';
  const d = lab.drawn;
  if (d && d.kept !== kept(x) && !lab.changing && !said?.textContent && !document.activeElement?.matches('.connect input')) { if (!d.arrived && x.arrived && lab.open === 2) lab.open = 3; if (!d.done && allDone(x)) lab.setup = !!(lab.key || lab.secret); labDraw(x); labLive(x); }  // a step is done, or something was changed in another window
}
// What the page was drawn for. Compared with that and not with the last news, so a change that comes while somebody types is not lost
const kept = (y) => JSON.stringify([y.folder, y.object, y.called, y.to, y.given, y.outside && [y.outside.start, y.outside.address, y.outside.where], !!y.arrived, !!y.theirs, !!y.told]);
const newest = (y) => JSON.stringify([kept(y), y.trouble, y.sent]);
const drawn = (x) => { lab.drawn = x.on ? { kept: kept(x), arrived: x.arrived, done: allDone(x) } : null; };

/* The tool calls the lab's address */
function labOut(x) {
  const asks = !x.given && (!x.to || lab.changing), first = !x.sent && !lab.tested;  // one blue button: save, then try it, then nothing is left to do
  $('#out').innerHTML = `${asks ? `<form class="path" id="lab-save"><label for="lab-to">${x.to ? `New address, in place of ${esc(x.to)}/…` : "Your lab's address"}</label>
      <input class="field" id="lab-to" autocomplete="off" autocapitalize="off" spellcheck="false" placeholder="https://lab.example/decisions">
      <p class="small subtle">${x.to ? 'It gets what still waits, not what the old one already has.' : 'The tool calls it for each decision.'}</p>
      <div class="pair"><button class="btn main big">Save</button>${x.to ? '<button type="button" class="btn quiet big" id="lab-keep">Cancel</button><button type="button" class="btn quiet big" id="lab-clear">Stop sending</button>' : ''}</div></form>`
    : `<p>Decisions go to <b class="strong">${esc(x.to)}/…</b>${x.given ? ' This was set by the command that started the tool, after <code>--notify</code>. Change it there.' : ''}</p>
      ${lab.secret ? `<div class="path"><p><b class="strong">Signing secret</b>, to check that a message is from this tool. Copy it now: it is shown only once.${lab.renewed ? ' The old one works for one more day.' : ''}</p><div class="copy"><code id="secret">${esc(lab.secret)}</code>${copies('secret')}</div></div>` : ''}
      <div class="pair"><button type="button" class="btn big${first ? ' main' : ''}" id="lab-test">Send a test message</button>${x.given ? '' : '<button type="button" class="btn quiet big" id="lab-change">Change address</button>'}${x.secret === 'given' || lab.secret ? '' : `<button type="button" class="btn quiet big" id="lab-sign">${x.secret === 'new' ? 'Show the signing secret' : 'New signing secret'}</button>`}</div>`}
    <div id="lab-said" role="status"></div><p class="small" id="out-state"></p>
    <p class="small"><a href="docs/#receiving-decisions" target="_blank" title="Opens in a new tab">More about messages</a></p>`;
  const said = (html) => { lab.said = { at: Date.now(), then: newest(lab.says) }; if ($('#lab-said')) $('#lab-said').innerHTML = html; }, again = async (changing) => { lab.changing = changing; const y = await ask('lab'); if (!y.error && $('#out')) { drawn(y); labOut(y); labLive(y); lab.says = y; } return y; };
  const sign = async (fresh) => { const r = await ask('secret', { new: fresh }); if (r.error) return said(oopsLine(r.error)); Object.assign(lab, { secret: r.secret, renewed: fresh }); await again(false); };
  const save = async (address) => { const r = await ask('address', { address }); if (r.error) return said(oopsLine(r.error)); Object.assign(lab, { tested: null, secret: '' }); if ((await again(false)).secret === 'new') await sign(false); };
  if (asks) $('#lab-save').onsubmit = (e) => { e.preventDefault(); const to = $('#lab-to').value.trim(); to ? save(to) : said(oopsLine('Type the address first.')); };
  if ($('#lab-keep')) $('#lab-keep').onclick = () => again(false);
  if ($('#lab-clear')) $('#lab-clear').onclick = () => save('');
  if ($('#lab-change')) $('#lab-change').onclick = async () => { await again(true); $('#lab-to')?.focus(); };
  if ($('#lab-sign')) $('#lab-sign').onclick = (e) => { e.currentTarget.disabled = true; sign(x.secret !== 'new'); };
  if ($('#lab-test')) $('#lab-test').onclick = async (e) => {
    const b = e.currentTarget; b.disabled = true; b.textContent = 'Waiting for an answer'; said('');
    const r = await ask('test', {}); if (!b.isConnected) return;
    b.disabled = false; b.textContent = 'Send a test message';
    if (r.error) return said(oopsLine(r.error));
    const took = `${r.seconds < .1 ? 'less than 0.1 seconds' : plural(r.seconds, 'second')}`;
    if (!r.trouble) { lab.tested = true; b.classList.remove('main'); return said(`<p class="warn">${icon('accept')}<span>It arrived. ${esc(r.to)} answered in ${took}.</span></p>`); }
    said(oopsLine(r.status ? `It was not taken. ${r.to} answered with status ${r.status}. ${statusMeans(r.status)}` : `It did not arrive. ${r.to} ${r.trouble}.`));
  };
}
const statusMeans = (s) => (s < 400 ? 'It points to another address, and the tool does not follow that. Use the final address.' : s === 401 || s === 403 ? 'The signing secret there may be wrong, or the password in the address.' : s === 404 ? 'The part after the name may be wrong.' : s === 410 ? 'It wants no more messages from this tool.'
  : s === 405 ? 'It does not take POST calls there.' : s >= 500 ? 'The lab\'s software had an error of its own.' : 'The tool needs a status from 200 to 299.');
