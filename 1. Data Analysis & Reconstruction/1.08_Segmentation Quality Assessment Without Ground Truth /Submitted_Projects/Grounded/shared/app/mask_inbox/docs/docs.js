// Shows the markdown files in this folder. The list of pages is README.md. It needs no server of ours: any website can hold this folder,
// with style.css one folder up. The address is #page or #page/heading.
const $ = (s, el = document) => el.querySelector(s), $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => s.replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);
const slug = (s) => s.toLowerCase().replace(/[^\p{L}\p{N} _-]/gu, '').replace(/ /g, '-');  // as GitHub does it, so a link works in both places
const texts = {};
const load = (name) => (texts[name] ??= fetch(`${name}.md`).then((r) => { if (!r.ok) throw r; return r.text(); }).catch((e) => { delete texts[name]; throw e; }));

/* Markdown, as far as these pages use it: headings, paragraphs, lists of one level, tables, code blocks, quotes, images, links, bold and
   code. test_app.py stops anything else from getting in. Everything is escaped, so a page can never run anything. */
function inline(s) {
  const code = [];
  return esc(s).replace(/`([^`]+)`/g, (_, c) => `\0${code.push(c) - 1}\0`)
    .replace(/!\[([^\]]*)\]\(([^)]+)\)/g, '<a class="shot" href="$2" target="_blank"><img src="$2" alt="$1"></a>')
    .replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, t, to) => { const m = to.match(/^([\w-]+)\.md(?:#(.+))?$/); return m ? `<a href="#${m[1]}${m[2] ? `/${m[2]}` : ''}">${t}</a>` : `<a href="${to}" target="_blank" rel="noopener">${t}</a>`; })
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>').replace(/\0(\d+)\0/g, (_, n) => `<code>${code[n].replace(/[^ ]*-[^ ]*/g, (w) => (w.length < 30 ? `<span>${w}</span>` : w))}</code>`);
}
const STARTS = /^(```|#|\||> |- |\d+\. )/;
function html(md, name) {
  const lines = md.split('\n'), out = []; let i = 0;
  const while_ = (ok) => { const from = i; while (i < lines.length && ok(lines[i])) i += 1; return lines.slice(from, i); };
  while (i < lines.length) {
    const l = lines[i], h = l.match(/^(#+) (.*)/), fence = l.match(/^```(\w*) ?(.*)/);
    if (!l.trim()) i += 1;
    else if (h) { i += 1; out.push(h[1].length === 1 ? `<h1 tabindex="-1">${inline(h[2])}</h1>` : `<h${h[1].length} id="${slug(h[2])}" tabindex="-1"><a href="#${name}/${slug(h[2])}">${inline(h[2])}</a></h${h[1].length}>`); }
    else if (fence) {
      i += 1; const code = while_((x) => !x.startsWith('```')).join('\n'), copy = !['text', 'csv'].includes(fence[1]); i += 1;
      out.push(`<div class="block ${fence[1]}">${fence[2] ? `<p class="small subtle">${esc(fence[2])}</p>` : ''}<pre><code>${esc(code)}</code></pre>${copy ? '<button class="btn" data-copy>Copy</button>' : ''}</div>`);
    } else if (l.startsWith('|')) {
      const [head, , ...rows] = while_((x) => x.startsWith('|')).map((x) => x.trim().slice(1, -1).split('|').map((c) => inline(c.trim())));
      out.push(`<div class="wide"><table><thead><tr>${head.map((c) => (c ? `<th scope="col">${c}</th>` : '<td></td>')).join('')}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`);
    } else if (l.startsWith('> ')) out.push(`<blockquote><p>${inline(while_((x) => x.startsWith('> ')).map((x) => x.slice(2)).join(' '))}</p></blockquote>`);
    else if (/^(- |\d+\. )/.test(l)) { const tag = l[0] === '-' ? 'ul' : 'ol', mark = tag === 'ul' ? /^- / : /^\d+\. /; out.push(`<${tag}>${while_((x) => mark.test(x)).map((x) => `<li>${inline(x.replace(mark, ''))}</li>`).join('')}</${tag}>`); }
    else { i += 1; out.push(`<p>${inline([l, ...while_((x) => x.trim() && !STARTS.test(x))].join(' '))}</p>`); }
  }
  return out.join('\n');
}

/* The list of pages, from README.md */
let PAGES = [];  // { name, title, group }
const list = (md) => { let group = ''; return md.split('\n').flatMap((l) => { const g = l.match(/^## (.*)/), p = l.match(/^- \[(.+?)\]\((.+?)\.md\)/); if (g) [, group] = g; return p ? [{ title: p[1], name: p[2], group }] : []; }); };
const menu = () => { $('#pages').innerHTML = [...new Set(PAGES.map((p) => p.group))].map((g) => `<h2 class="small">${esc(g)}</h2><ul>${PAGES.filter((p) => p.group === g).map((p) => `<li><a href="#${p.name}" ${p.name === shown ? 'aria-current="page"' : ''}>${esc(p.title)}</a></li>`).join('')}</ul>`).join(''); };
const open = (yes) => { $('#side').classList.toggle('open', yes); $('#menu').setAttribute('aria-expanded', yes); };

/* One page */
let shown = null, asked = '';
async function show(moved) {
  const [want, at] = decodeURIComponent(location.hash.slice(1)).split('/'), name = asked = want || PAGES[0].name, page = PAGES.find((p) => p.name === name);
  let md;
  try { if (!page) throw name; md = await load(name); } catch { md = '# This page could not be opened\n\nChoose another one from the list. If none opens, start the tool again and reload this page.'; }
  if (name !== asked) return;  // they have gone on to another page meanwhile
  if (shown !== name) {
    const k = PAGES.indexOf(page), near = (p, word) => (p ? `<a class="btn big" href="#${p.name}"><small>${word}</small>${esc(p.title)}</a>` : '<span></span>');
    shown = name;
    $('#page').innerHTML = `${page && navigator.clipboard ? '<button class="btn" id="copy-page" title="As markdown, for example for an AI agent">Copy page</button>' : ''}${html(md, name)}<nav class="near" aria-label="Previous and next page">${near(PAGES[k - 1], 'Previous')}${near(page ? PAGES[k + 1] : PAGES[0], 'Next')}</nav>`;
    document.title = `${$('#page h1').textContent} · Grounded docs`;
    const heads = $$('#page h2');
    $('#here').innerHTML = heads.length > 1 ? `<h2 class="small">On this page</h2><ul>${heads.map((h) => `<li>${h.innerHTML}</li>`).join('')}</ul>` : '';
    $$('#page pre, #page .wide').forEach((el) => { if (el.scrollWidth > el.clientWidth || el.scrollHeight > el.clientHeight) el.tabIndex = 0; });  // so the arrow keys can scroll it
    $$('#page [data-copy]').forEach((b) => { if (navigator.clipboard) b.onclick = () => copy(b, $('code', b.parentNode).textContent); else b.remove(); });
    if ($('#copy-page')) $('#copy-page').onclick = (e) => copy(e.currentTarget, md);
    await Promise.all($$('#page img').map((i) => i.decode().catch(() => {})));  // or the jump below would miss
    if (name !== asked) return;
    $('#find').value = ''; menu(); open(false);
  }
  jump(at, moved);
}
function jump(at, moved = true) {  // Back and reload return to where they were on the page. A new link starts at its heading, or the top
  const el = at && document.getElementById(at), y = history.state?.y;
  if (moved) (el || $('#page h1')).focus({ preventScroll: true });  // a screen reader starts reading there
  if (y != null) scrollTo(0, y); else if (el) el.scrollIntoView(); else scrollTo(0, 0);
  mark();
}
async function copy(b, text) {
  const was = b.textContent;
  try { await navigator.clipboard.writeText(text); b.textContent = 'Copied'; } catch { b.textContent = 'Not copied'; }
  setTimeout(() => { b.textContent = was; }, 1500);
}
const mark = () => { const on = $$('#page h2').filter((h) => h.getBoundingClientRect().top < 120).at(-1)?.id; $$('#here a').forEach((a) => { a.hash.split('/')[1] === on ? a.setAttribute('aria-current', 'true') : a.removeAttribute('aria-current'); }); };

/* Search: the parts of all pages that hold every word. A heading that holds them comes first */
async function find(words) {
  if (!words.length) { $('#found').textContent = ''; return menu(); }
  const all = (s) => words.every((w) => s.toLowerCase().includes(w)), got = await Promise.all(PAGES.map((p) => load(p.name).catch(() => '')));
  const parts = PAGES.flatMap((p, k) => got[k].replace(/```[^]*?```/g, (c) => c.replace(/^#/gm, ' #')).split(/^(?=#+ )/m).map((t) => { const head = t.match(/^(#+) (.*)/) || ['', '', '']; return { p, t, head: head[2], to: head[1].length > 1 ? `${p.name}/${slug(head[2])}` : p.name }; }));
  const hits = parts.filter((x) => all(x.t)).sort((a, b) => all(b.head) - all(a.head)).slice(0, 12);
  if (words.join() !== typed().join()) return;
  $('#found').textContent = hits.length ? `${hits.length} results` : 'Nothing found';
  $('#pages').innerHTML = hits.length ? `<ul class="hits">${hits.map((x) => `<li><a href="#${x.to}">${esc(x.head.replace(/`/g, ''))}<small>${esc(x.p.title)}</small></a></li>`).join('')}</ul>` : '<p class="small subtle">Nothing found. Try one word.</p>';
}
const typed = () => $('#find').value.toLowerCase().split(/\s+/).filter(Boolean);
$('#find').oninput = () => find(typed());
$('#menu').onclick = () => open(!$('#side').classList.contains('open'));
$('.skip').onclick = (e) => { e.preventDefault(); $('#page h1')?.focus(); };
addEventListener('keydown', (e) => {  // / goes to the search, as on most sites
  if (e.key !== '/' || e.ctrlKey || e.metaKey || e.altKey || e.target.matches('input, textarea, select, [contenteditable]')) return;
  e.preventDefault(); if ($('#menu').offsetParent) open(true); $('#find').focus(); $('#find').select();
});
addEventListener('keydown', (e) => { if (e.key === 'Escape' && $('#side.open')) { open(false); $('#menu').focus(); } });
addEventListener('click', (e) => { const a = e.target.closest('a[href^="#"]:not(.skip)'); if (a && (a.hash || '#') === (location.hash || '#')) { e.preventDefault(); history.replaceState(null, ''); open(false); jump(a.hash.split('/')[1]); } });  // the same link once more
addEventListener('pointerdown', () => { document.documentElement.dataset.pointer = ''; }, true);  // as in app.js: the focus ring is for keyboards
addEventListener('keydown', () => { delete document.documentElement.dataset.pointer; }, true);
let wait = 0;
addEventListener('scroll', () => { mark(); clearTimeout(wait); wait = setTimeout(() => history.replaceState({ y: scrollY }, ''), 80); }, { passive: true });
addEventListener('hashchange', () => { clearTimeout(wait); show(true); });
history.scrollRestoration = 'manual';
load('README').then((md) => { PAGES = list(md); menu(); show(false); }, () => { $('#page').innerHTML = '<h1>The docs could not be loaded</h1><p>Is the tool still running? Start it again and reload this page.</p>'; });
