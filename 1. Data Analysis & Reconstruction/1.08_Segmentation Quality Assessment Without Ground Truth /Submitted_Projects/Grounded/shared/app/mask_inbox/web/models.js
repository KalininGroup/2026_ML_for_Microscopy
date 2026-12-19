// "Where your models go wrong", at #/models: for the person who builds them. models.py works it out, and this only shows it.
// The link to it, in the inbox. Only where models can be compared: their masks carry a name, and there are three, or answers that say who is right
function modelsLink() {
  const named = ALL.filter((c) => c.slices === 1 && c.masks.length > 1 && !c.masks.some((m) => /^pred_\w+$/.test(m.source)));
  const on = !running() && named.length >= 10 && (named.some((c) => c.masks.length > 2) || named.filter((c) => told(c).length).length >= 5);
  return on ? `<a class="btn models-btn" href="#/models">${icon('layers')}<span>Where your models go wrong</span>${icon('next', 14)}</a>` : '';
}
async function modelsPage() {
  const top = `${notice()}<header class="top">${brand()}<a class="btn quiet" href="#/">${icon('back')}All images</a><span class="grow"></span><span class="hide-small">${docsLink('#your-models')}</span></header>`;
  $('#app').innerHTML = `${top}<main class="queue models"><h1>Where your models go wrong</h1><p>Comparing the masks</p></main>`;
  const r = await ask('models');
  if (location.hash !== '#/models') return;  // they went on before it was ready
  if (r.error || r.nothing) { $('.models p').textContent = r.error || r.nothing; return; }
  const list = r.models.some((m) => m.first.length);
  $('.models').innerHTML = `<div class="queue-head"><div><h1>Where your models go wrong</h1>
      <p>Each model against the others${r.answers ? ` and your ${plural(r.answers, 'answer')}` : ''}, the worst first.${list ? ' Correct these images, then retrain.' : ''}</p></div>
      ${list ? `<a class="btn main big" href="results/correct-first.csv" download>${icon('export')}Save this list</a>` : ''}</div>
    ${r.models.map(modelPart).join('')}
    <p class="small subtle">A mistake that all models make does not show here.</p>`;
  document.querySelectorAll('[data-open]').forEach((a) => (a.onclick = (e) => {  // the image opens with the mask of this model on it
    if (!e.metaKey && !e.ctrlKey && !e.shiftKey) addEventListener('hashchange', () => { $(`[data-mask="${a.dataset.open}"]`)?.click(); $('.panel .scroll')?.scrollTo(0, 0); }, { once: true });
  }));
}
const modelPart = (m) => {
  const named = m.says.startsWith('Marks');
  return `<section><h2>${esc(m.model)}${named ? ` marks${esc(m.says.slice(5).replace(/\.$/, ''))}` : ''}</h2><p>${esc(named ? m.more : `${m.says} ${m.more}`)}</p>
    ${m.first.length ? `<ol>${m.first.map((x) => modelImage(x, m)).join('')}</ol>` : ''}</section>`;
};
const modelImage = (x, m) => {
  const c = CASES[x.case]; if (!c || !c.masks[x.mask]) return '';
  return `<li><a href="#/case/${encodeURIComponent(x.case)}" data-open="${x.mask}"><span class="thumb"><img src="${picture(c, 'thumb.webp')}" alt=""><svg viewBox="${c.thumb.join(' ')}" preserveAspectRatio="none">${x.marks.map((d) => `<path class="wrong-area" d="${d}"/>`).join('')}</svg></span>
    <span class="strong">${esc(x.case)}</span></a>${x.like.length ? `<small title="${esc(x.like.join(', '))}">and ${x.like.length} like it</small>` : ''}${m.says.startsWith(x.why) ? '' : `<small>${esc(x.why)}</small>`}</li>`;
};
