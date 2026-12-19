/* METRIX Workbench front-end (vanilla JS, offline, no external dependencies).
 * All scientific values come from the local FastAPI backend, which calls the frozen
 * METRIX v1 engine. The UI never computes predictions or decisions itself. */
'use strict';

const ALL_ROIS_ORDER = [];
const state = {
  health: null,
  meta: null,
  rois: [],
  roi: null,
  sid: null,
  replay: null,
  activeView: null,
  activeMaskView: null,
  // zoom/pan shared by the Observation and Segmentation viewers; tx/ty are fractions of the viewer size
  zoom: { scale: 1, tx: 0, ty: 0 },
  compare: false,
  overlayOpacity: 0.55,
  evalEnabled: false,
  evaluation: null,
  exportIncludeEval: false,
  tab: 'workbench',
  benchmark: null,
  benchPolicy: 'METRIX_adaptive',
  busy: false,
  seq: 0,
  lastObsSrc: '',
  lastSegSrc: '',
  // SUPPLEMENTARY METRIX-U1 (read-only, retrospective; never feeds the v1 replay)
  u1Meta: null,
  u1MetaError: null,
  u1Tau: 5,
  u1Seq: 0,
};
const TABS = ['workbench', 'dataset', 'benchmark', 'about', 'u1'];

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function esc(value) {
  return String(value === null || value === undefined ? '' : value).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
function isNum(x) { return x !== null && x !== undefined && x !== '' && Number.isFinite(Number(x)); }
function fnum(x, d = 4) { return isNum(x) ? Number(x).toFixed(d) : 'N/A'; }
function fpct(x, d = 2) { return isNum(x) ? (100 * Number(x)).toFixed(d) + ' %' : 'N/A'; }
function fpctVal(x, d = 2) { return isNum(x) ? Number(x).toFixed(d) + ' %' : 'N/A'; }
function fcost(x) { return isNum(x) ? Number(x).toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 }) : 'N/A'; }
function fint(x) { return isNum(x) ? Number(x).toLocaleString('en-US', { maximumFractionDigits: 0 }) : 'N/A'; }
function shortSha(s) { return s ? String(s).slice(0, 12) : ''; }
function humanBytes(n) { if (!isNum(n)) return ''; return n > 1048576 ? (n / 1048576).toFixed(2) + ' MB' : (n / 1024).toFixed(1) + ' kB'; }

async function api(path, options = {}) {
  const opts = Object.assign({ headers: { 'Content-Type': 'application/json' } }, options);
  let res;
  try {
    res = await fetch(path, opts);
  } catch (e) {
    throw new Error('Cannot reach the local METRIX Workbench server (' + e.message + '). Is serve.py running?');
  }
  const ct = res.headers.get('content-type') || '';
  let data;
  if (ct.includes('application/json')) data = await res.json(); else data = await res.text();
  if (!res.ok) {
    let msg;
    if (data && typeof data === 'object' && data.detail) {
      msg = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
    } else if (typeof data === 'string' && data) msg = data.slice(0, 400); else msg = res.status + ' ' + res.statusText;
    const err = new Error(msg); err.status = res.status; throw err;
  }
  return data;
}

function showError(msg) {
  const el = $('#global-error');
  if (!msg) { el.classList.add('hidden'); el.textContent = ''; return; }
  el.textContent = msg; el.classList.remove('hidden');
}

function thresholdText() {
  const r = state.replay; if (r && isNum(r.threshold)) return Number(r.threshold).toFixed(2);
  const m = state.meta; if (m && isNum(m.threshold)) return Number(m.threshold).toFixed(2);
  return '—';
}

/* Every benchmark result string/number shown in the UI is derived here from the /api/benchmark payload.
 * No result values are hard-coded in this file or in index.html (guarded by tests). */
function benchFacts(b) {
  const p = b.primary || {};
  const rc = b.random_equal_cost || {};
  const main = {}; (b.main_policies || []).forEach((x) => { main[x.policy] = x; });
  const controls = (b.main_policies || []).filter((x) => !x.is_primary) || [];
  const ctrl = controls[0] || {};
  const pair = main.METRIX_pair || {}; const highPair = main.METRIX_high_pair || {};
  const pct = rc.accepted_mae_macro_pp || {};
  const ts = b.threshold_sensitivity || [];
  const primTp = ts.find((t) => t.primary) || {};
  const tGrid = (b.threshold_grid || []).map((x) => Number(x));
  const tMinV = tGrid.length ? Math.min(...tGrid) : null; const tMaxV = tGrid.length ? Math.max(...tGrid) : null;
  const plateau = ts.filter((t) => primTp && t.accepted_mae_macro_pp === primTp.accepted_mae_macro_pp && t.accepted_mae_pooled_pp === primTp.accepted_mae_pooled_pp && t.escalated_rois === primTp.escalated_rois && t.coverage === primTp.coverage).map((t) => t.threshold);
  const plateauText = plateau.length > 1 ? `T = ${Math.min(...plateau).toFixed(2)}–${Math.max(...plateau).toFixed(2)}` : `T = ${fnum(b.config && b.config.mask_threshold, 2)}`;
  const roiRows = b.primary_roi_rows || [];
  const abst = roiRows.filter((r) => !r.accepted);
  const wrongPooled = roiRows.filter((r) => r.accepted && r.wrong_stop).length;
  const specCounts = (p.per_specimen || []).map((s) => `${s.specimen} ${s.wrong_stop_count_accepted}/${s.n_accepted}`).join(', ');
  const belowCov = (p.per_specimen || []).filter((s) => s.coverage < 1);
  const nRois = isNum(p.n_rois) ? p.n_rois : (((p.per_specimen || [])[0] || {}).n_rois);
  return {
    p, rc, main, mainControls: controls, ctrl, pair, highPair,
    threshold: fnum(b.config && b.config.mask_threshold, 2),
    primMae: fnum(p.accepted_mae_macro_pp, 2), allMae: fnum(p.all_region_mae_macro_pp, 2), poolMae: fnum(p.accepted_mae_pooled_pp, 2), primIou: fnum(p.accepted_iou_macro, 3),
    cov: fnum(p.coverage, 4), covShort: fnum(p.coverage, 2), nAcc: p.n_accepted, nRois,
    nAbst: isNum(p.n_abstained) ? p.n_abstained : Math.max(0, (isNum(nRois) ? nRois : 0) - p.n_accepted),
    wrongAll: fnum(p.wrong_stop_fraction_of_all, 3), wrongAcc: fnum(p.wrong_stop_fraction_of_accepted, 3),
    wrongPooled, specCounts, abst, abstText: abst.length ? abst.map((r) => `${r.roi} (${fpct(r.prediction_fraction)} withheld Stage-2 candidate)`).join('; ') : 'none',
    ctrlCov: fnum(ctrl.coverage, 2), ctrlCov4: fnum(ctrl.coverage, 4), ctrlAcc: ctrl.n_accepted, ctrlRois: ctrl.n_rois,
    pairMae: fnum(pair.accepted_mae_macro_pp, 2), highPairMae: fnum(highPair.accepted_mae_macro_pp, 2),
    randMean: fnum(pct.mean, 2), randSd: fnum(pct.sd, 2), randN: rc.n_seeds, randCovShort: fnum(rc.coverage && rc.coverage.mean, 2),
    randWrongAll: fnum(rc.wrong_stop_fraction_of_all && rc.wrong_stop_fraction_of_all.mean, 3),
    tMin: isNum(tMinV) ? tMinV.toFixed(2) : '—', tMax: isNum(tMaxV) ? tMaxV.toFixed(2) : '—',
    primTp, plateauText, costM: isNum(p.total_cost_proxy_all_rois) ? (p.total_cost_proxy_all_rois / 1e6).toFixed(2) + 'M' : 'N/A',
    belowCov, step: isNum(nRois) ? fnum(100 / nRois, 1) : '—',
  };
}

/* =====================================================================================
 * Boot
 * ===================================================================================== */
async function init() {
  bindStaticEvents();
  let metaError = null;
  try {
    state.health = await api('/api/health');
    renderHealthPill();
  } catch (e) { metaError = e.message; }
  try {
    state.meta = await api('/api/meta');
    renderMetaChrome();
    renderAbout();
  } catch (e) {
    metaError = metaError || e.message;
    renderEngineDown(e.message);
    document.body.dataset.ready = '1';
    return;
  }
  try {
    const r = await api('/api/rois');
    state.rois = r.rois;
    ALL_ROIS_ORDER.push(...r.rois.map((x) => x.roi));
    buildRoiSelect();
    renderDataset();
    renderToolbar();
  } catch (e) { showError('Could not load ROI metadata: ' + e.message); }

  const params = new URLSearchParams(location.search);
  const tabParam = params.get('tab');
  state.tab = TABS.includes(tabParam) ? tabParam : 'workbench';
  if (isNum(params.get('tau'))) state.u1Tau = Number(params.get('tau'));
  setTab(state.tab, false);
  const defaultRoi = 'AsCast_Detail_Vilella';
  const roiParam = params.get('roi');
  const roi = ALL_ROIS_ORDER.includes(roiParam) ? roiParam : defaultRoi;
  const replayMode = params.get('replay') || 'full';
  const evalMode = params.get('eval') === '1';
  await selectRoi(roi, { replay: replayMode, evalMode });
  if (state.tab === 'benchmark' || state.tab === 'about') await ensureBenchmark();
  const section = params.get('section');
  if (section) {
    await new Promise((resolve) => setTimeout(resolve, 350));
    const el = document.getElementById(section) || document.querySelector('[data-section="' + section + '"]');
    if (el) {
      const y = el.getBoundingClientRect().top + window.scrollY - 72;
      window.scrollTo(0, Math.max(0, y));
    }
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
  document.body.dataset.ready = '1';
}

function renderHealthPill() {
  const h = state.health;
  const pill = $('#health-pill');
  if (!h) return;
  if (h.engine_ready) {
    pill.classList.add('ok'); pill.classList.remove('err');
    $('#health-text').textContent = 'Engine ready · offline';
  } else {
    pill.classList.add('err'); pill.classList.remove('ok');
    $('#health-text').textContent = 'Engine unavailable';
  }
}

function renderMetaChrome() {
  const m = state.meta;
  $('#engine-version-pill').textContent = 'Scientific engine: ' + m.engine.package + ' v' + m.engine.package_version + ' · frozen METRIX v1';
  $('#engine-version-pill').title = m.engine.version + ' — frozen, read-only';
  $('#frozen-pill').textContent = 'Frozen v1 · policy ' + m.policy + ' · T = ' + Number(m.threshold).toFixed(2);
  $('#wb-version').textContent = 'Workbench ' + m.workbench_version + ' · ' + m.dataset.data_dir;
  $('#nav-roi-count').textContent = String(m.dataset.n_rois);
  const openLink = $('#engine-version-pill'); openLink.style.cursor = 'default';
}

function renderEngineDown(message) {
  const pill = $('#health-pill');
  pill.classList.add('err');
  $('#health-text').textContent = 'Engine unavailable';
  showError('METRIX engine could not start: ' + message);
  $('#sidebar-state').innerHTML = '<div class="sc-title">Session</div><div class="bad">Engine unavailable.</div><div class="small" style="margin-top:6px;">' + esc(message) + '</div>';
  $('#tab-workbench').innerHTML = '<div class="panel"><h2 class="section-title">Engine unavailable — explicit error state</h2><p class="page-intro">' + esc(message) + '</p><p class="page-intro" style="margin-top:8px;">Set <span class="inline-code">METRIX_DATA_DIR</span> to the processed starter data directory (containing <span class="inline-code">index.json</span>, <span class="inline-code">images/</span>, <span class="inline-code">labels/</span>) and restart <span class="inline-code">workbench/serve.py</span>. The frozen Benchmark tab reads <span class="inline-code">results/v1_outer</span> independently.</p></div>';
  // benchmark still independent of processed data
  api('/api/benchmark').then((b) => { state.benchmark = b; if (state.tab === 'benchmark') renderBenchmark(); }).catch(() => {});
}

/* =====================================================================================
 * Tabs & static events
 * ===================================================================================== */
function setTab(tab, syncUrl = true) {
  state.tab = tab;
  $$('#nav .nav-item').forEach((b) => b.classList.toggle('active', b.dataset.tab === tab));
  TABS.forEach((t) => {
    const el = $('#tab-' + t);
    if (el) el.classList.toggle('hidden', t !== tab);
  });
  if (tab === 'benchmark' || tab === 'about') { ensureBenchmark(); }
  if (tab === 'about') renderAbout();
  if (tab === 'u1') renderU1();
  if (tab === 'workbench') requestAnimationFrame(() => fitViewports());
  if (syncUrl) syncUrlState();
}

async function ensureBenchmark() {
  if (state.benchmark) { renderBenchmark(); return; }
  const host = $('#benchmark-content');
  if (host) host.innerHTML = '<div class="loading-line"><span class="spinner"></span>Loading frozen benchmark artefacts…</div>';
  try {
    state.benchmark = await api('/api/benchmark');
  } catch (e) {
    if (host) host.innerHTML = '<div class="disclosure red"><b>Benchmark could not be loaded:</b> ' + esc(e.message) + '</div>';
    return;
  }
  renderBenchmark();
  if (state.tab === 'about') renderAbout();
}

function syncUrlState() {
  if (!state.roi) return;
  const p = new URLSearchParams();
  if (state.tab !== 'workbench') p.set('tab', state.tab);
  p.set('roi', state.roi);
  const r = state.replay;
  if (!r) p.set('replay', 'full'); else if (r.state === 'decided') p.set('replay', 'full'); else if (r.state === 'ready') p.set('replay', 'ready'); else p.set('replay', String(Math.max(0, (r.history || []).length - 1)));
  if (state.evalEnabled && state.evaluation) p.set('eval', '1');
  if (state.tab === 'u1') p.set('tau', String(state.u1Tau));
  history.replaceState(null, '', location.pathname + '?' + p.toString());
}

function bindStaticEvents() {
  $('#nav').addEventListener('click', (e) => {
    const btn = e.target.closest('.nav-item'); if (!btn) return; setTab(btn.dataset.tab);
  });
  $('#roi-select').addEventListener('change', (e) => { selectRoi(e.target.value, { replay: 'full' }); });
  $('#btn-prev-roi').addEventListener('click', () => jumpRoi(-1));
  $('#btn-next-roi').addEventListener('click', () => jumpRoi(1));
  $('#eval-toggle').addEventListener('change', (e) => toggleEvaluation(e.target.checked));

  // delegated workbench controls
  document.addEventListener('click', (e) => {
    const obsChip = e.target.closest('[data-obs-view]');
    if (obsChip && !obsChip.disabled) { state.activeView = obsChip.dataset.obsView; state.compare = false; renderObservation(); applyZoom(); return; }
    const segChip = e.target.closest('[data-seg-view]');
    if (segChip && !segChip.disabled) { state.activeMaskView = segChip.dataset.segView; renderSegmentation(); applyZoom(); return; }
    const openBtn = e.target.closest('[data-open-roi]');
    if (openBtn) { setTab('workbench'); selectRoi(openBtn.dataset.openRoi, { replay: 'full' }); window.scrollTo({ top: 0, behavior: 'smooth' }); return; }
    const benchBtn = e.target.closest('[data-bench-policy]');
    if (benchBtn) { state.benchPolicy = benchBtn.dataset.benchPolicy; renderBenchmark(); return; }
    const stepBtn = e.target.closest('#btn-step');
    if (stepBtn && !stepBtn.disabled) { stepOnce(); return; }
    const autoBtn = e.target.closest('#btn-auto');
    if (autoBtn && !autoBtn.disabled) { autoRun(); return; }
    const resetBtn = e.target.closest('#btn-reset');
    if (resetBtn && !resetBtn.disabled) { resetReplay(); return; }
  });
  document.addEventListener('change', (e) => {
    if (e.target && e.target.id === 'export-eval-checkbox') { state.exportIncludeEval = e.target.checked; renderExport(); }
    if (e.target && e.target.id === 'u1-tau-select') { state.u1Tau = Number(e.target.value); renderU1(); syncUrlState(); }
    if (e.target && e.target.id === 'u1-roi-select') { selectRoi(e.target.value, { replay: 'full', evalMode: Boolean(state.evalEnabled) }); }
  });
  document.addEventListener('input', (e) => {
    if (e.target && e.target.id === 'overlay-opacity') {
      state.overlayOpacity = Number(e.target.value) / 100;
      $('#overlay-opacity-val').textContent = e.target.value + '%';
      const layer = $('#seg-layer'); if (layer) layer.style.setProperty('--overlay-opacity', String(state.overlayOpacity));
    }
  });
  // zoom controls (synchronized Observation + Segmentation viewers)
  $('#zoom-in').addEventListener('click', () => zoomBy(1.25));
  $('#zoom-out').addEventListener('click', () => zoomBy(0.8));
  $('#zoom-reset').addEventListener('click', () => resetZoom(true));
  $('#btn-compare').addEventListener('click', () => toggleCompare());
  ['obs-viewport', 'seg-viewport'].forEach((id) => {
    const vp = document.getElementById(id);
    vp.addEventListener('wheel', (e) => {
      if (!hasViewerImage()) return;
      e.preventDefault();
      zoomBy(e.deltaY < 0 ? 1.15 : 1 / 1.15, vp, e.clientX, e.clientY);
    }, { passive: false });
    vp.addEventListener('dblclick', () => resetZoom(true));
    vp.addEventListener('pointerdown', (e) => {
      if (!hasViewerImage() || e.button !== 0) return;
      try { vp.setPointerCapture(e.pointerId); } catch (_) { /* synthetic events may have no active pointer */ }
      vp.classList.add('dragging');
      state._drag = { x: e.clientX, y: e.clientY, tx: state.zoom.tx, ty: state.zoom.ty, w: vp.clientWidth || 1, h: vp.clientHeight || 1 };
    });
    vp.addEventListener('pointermove', (e) => {
      if (!state._drag) return;
      state.zoom.tx = state._drag.tx + (e.clientX - state._drag.x) / state._drag.w;
      state.zoom.ty = state._drag.ty + (e.clientY - state._drag.y) / state._drag.h;
      clampPan();
      applyZoom();
    });
    const endDrag = () => { state._drag = null; vp.classList.remove('dragging'); };
    vp.addEventListener('pointerup', endDrag);
    vp.addEventListener('pointercancel', endDrag);
    vp.addEventListener('lostpointercapture', endDrag);
  });
  // keyboard: 1/2/3 select acquired detector view, +/- zoom, F fit, C compare (ignored while typing in a form field)
  document.addEventListener('keydown', (e) => {
    if (state.tab !== 'workbench' || e.ctrlKey || e.metaKey || e.altKey) return;
    const t = e.target; if (t && (t.tagName === 'INPUT' || t.tagName === 'SELECT' || t.tagName === 'TEXTAREA')) return;
    const order = ['bse_low', 'se_low', 'bse_high'];
    if (['1', '2', '3'].includes(e.key)) {
      const v = order[Number(e.key) - 1];
      if (state.replay && (state.replay.acquired || []).includes(v)) { state.activeView = v; state.activeMaskView = v; state.compare = false; renderObservation(); renderSegmentation(); applyZoom(); }
    } else if (e.key === '+' || e.key === '=') zoomBy(1.25);
    else if (e.key === '-' || e.key === '_') zoomBy(0.8);
    else if (e.key === 'f' || e.key === 'F' || e.key === '0') resetZoom(true);
    else if (e.key === 'c' || e.key === 'C') toggleCompare();
  });
  window.addEventListener('resize', () => fitViewports());
}

function hasViewerImage() { return Boolean(state.activeView && state.replay && (state.replay.acquired || []).includes(state.activeView)); }
function resetZoom(render = true) {
  state.zoom = { scale: 1, tx: 0, ty: 0 };
  if (render) applyZoom();
}
function clampPan() {
  // keep the zoomed image covering the viewer (no panning at fit scale)
  const lim = (state.zoom.scale - 1) / 2;
  state.zoom.tx = Math.max(-lim, Math.min(lim, state.zoom.tx));
  state.zoom.ty = Math.max(-lim, Math.min(lim, state.zoom.ty));
}
function zoomBy(factor, vp = null, cx = null, cy = null) {
  const s0 = state.zoom.scale;
  const s1 = Math.min(8, Math.max(1, s0 * factor));
  if (vp && cx !== null && !state.compare) {
    // zoom about the cursor: keep the image point under the pointer fixed
    const rect = vp.getBoundingClientRect();
    const qx = (cx - rect.left) / (rect.width || 1) - 0.5;
    const qy = (cy - rect.top) / (rect.height || 1) - 0.5;
    state.zoom.tx = qx - (s1 / s0) * (qx - state.zoom.tx);
    state.zoom.ty = qy - (s1 / s0) * (qy - state.zoom.ty);
  } else {
    state.zoom.tx *= s1 / s0; state.zoom.ty *= s1 / s0;
  }
  state.zoom.scale = s1;
  clampPan();
  applyZoom();
}
function applyZoom() {
  const { scale, tx, ty } = state.zoom;
  const targets = [];
  const obsLayer = document.getElementById('obs-layer');
  if (obsLayer && !obsLayer.classList.contains('compare')) targets.push(obsLayer);
  $$('#obs-layer .cmp-inner').forEach((el) => targets.push(el));
  const segLayer = document.getElementById('seg-layer'); if (segLayer) targets.push(segLayer);
  targets.forEach((el) => {
    el.style.transform = `translate(${(tx * el.clientWidth).toFixed(2)}px, ${(ty * el.clientHeight).toFixed(2)}px) scale(${scale})`;
  });
  ['obs-viewport', 'seg-viewport'].forEach((id) => { const vp = document.getElementById(id); if (vp) vp.classList.toggle('zoomed', scale > 1.0001); });
  const ro = $('#zoom-readout'); if (ro) ro.textContent = scale.toFixed(2) + '×';
}
function toggleCompare(force) {
  const n = state.replay ? (state.replay.acquired || []).length : 0;
  state.compare = typeof force === 'boolean' ? force : !state.compare;
  if (n < 2) state.compare = false;
  renderObservation();
  applyZoom();
}
/* Size both SEM viewers to the remaining viewport height so the full image is visible without scrolling. */
function fitViewports() {
  const vp = document.getElementById('obs-viewport');
  if (!vp || state.tab !== 'workbench' || !vp.offsetParent) return;
  const top = vp.getBoundingClientRect().top + window.scrollY;
  const h = Math.max(240, Math.floor(window.innerHeight - top - 10));
  document.documentElement.style.setProperty('--vp-max', h + 'px');
  applyZoom();
}

/* =====================================================================================
 * ROI selection & replay actions
 * ===================================================================================== */
function buildRoiSelect() {
  const sel = $('#roi-select');
  const groups = (state.meta.dataset.specimens || []).map((s) => {
    const opts = s.rois.map((roi) => `<option value="${esc(roi)}">${esc(roi.replace(s.specimen + '_', ''))} — ${esc(roi)}</option>`).join('');
    return `<optgroup label="${esc(s.specimen)} (held-out fold when testing this specimen)">${opts}</optgroup>`;
  }).join('');
  sel.innerHTML = groups;
}

function jumpRoi(delta) {
  if (!state.roi || state.busy) return;
  const idx = ALL_ROIS_ORDER.indexOf(state.roi);
  const next = ALL_ROIS_ORDER[(idx + delta + ALL_ROIS_ORDER.length) % ALL_ROIS_ORDER.length];
  selectRoi(next, { replay: 'full' });
}

function setBusy(flag) {
  state.busy = flag;
  ['#btn-prev-roi', '#btn-next-roi', '#roi-select'].forEach((s) => { const el = $(s); if (el) el.disabled = flag; });
  if (state.replay) renderReplay(); else { const b = $('#btn-step'); if (b) b.disabled = flag; }
}

async function selectRoi(roi, opts = {}) {
  const token = ++state.seq;
  state.roi = roi;
  state.evaluation = null; state.evalEnabled = false; state.exportIncludeEval = false;
  state.activeView = null; state.activeMaskView = null;
  state.lastObsSrc = ''; state.lastSegSrc = '';
  state.replay = null; state.sid = null;
  resetZoom(false);
  history.replaceState(null, '', location.pathname + '?' + new URLSearchParams(Object.assign(Object.fromEntries(new URLSearchParams(location.search)), { roi })).toString());
  const sel = $('#roi-select'); if (sel.value !== roi) sel.value = roi;
  showError('');
  setBusy(true);
  renderAll();
  try {
    let r = await api('/api/replay/start', { method: 'POST', body: JSON.stringify({ roi }) });
    if (token !== state.seq) return;
    const mode = String(opts.replay === undefined ? 'full' : opts.replay);
    if (mode === 'full') {
      r = await api(`/api/replay/${r.session_id}/auto`, { method: 'POST' });
    } else if (mode === 'ready') {
      r = await api(`/api/replay/${r.session_id}/reset`, { method: 'POST' });
    } else {
      const n = Math.max(0, parseInt(mode, 10) || 0);
      for (let i = 0; i < n && r.state !== 'decided'; i++) {
        r = await api(`/api/replay/${r.session_id}/step`, { method: 'POST' });
      }
      if (n === 0) r = await api(`/api/replay/${r.session_id}/reset`, { method: 'POST' });
    }
    if (token !== state.seq) return;
    state.sid = r.session_id; state.replay = r;
    afterReplayUpdate(true);
    if (opts.evalMode && r.state === 'decided' && state.meta.evaluation_enabled) {
      await toggleEvaluation(true, true);
    }
  } catch (e) {
    if (token === state.seq) showError('Replay failed: ' + e.message);
  } finally {
    if (token === state.seq) { state.busy = false; renderAll(); syncUrlState(); }
  }
}

function afterReplayUpdate(resetViewSelection = false) {
  const r = state.replay; if (!r) return;
  const acquired = r.acquired || [];
  const pref = r.displayed_mask && r.displayed_mask.view ? r.displayed_mask.view : (acquired.length ? acquired[acquired.length - 1] : null);
  const newest = acquired.length ? acquired[acquired.length - 1] : null;
  if (resetViewSelection || !state.activeView || !acquired.includes(state.activeView)) state.activeView = pref || newest;
  if (resetViewSelection || !state.activeMaskView || !acquired.includes(state.activeMaskView)) state.activeMaskView = pref || newest;
  state.exportIncludeEval = Boolean(state.evalEnabled && state.evaluation && r.state === 'decided') ? state.exportIncludeEval : false;
}

async function stepOnce() {
  if (state.busy || !state.sid || !state.replay) return;
  if (state.replay.state === 'decided') return;
  setBusy(true);
  try {
    const r = await api(`/api/replay/${state.sid}/step`, { method: 'POST' });
    state.replay = r;
    afterReplayUpdate(true);
    if (state.evalEnabled) { if (r.state === 'decided') await fetchEvaluation(); else { state.evalEnabled = false; state.evaluation = null; } }
    showError('');
  } catch (e) { showError('Step failed: ' + e.message); }
  finally { state.busy = false; renderAll(); syncUrlState(); }
}

async function autoRun() {
  if (state.busy || !state.sid || !state.replay) return;
  if (state.replay.state === 'decided') return;
  setBusy(true);
  try {
    const r = await api(`/api/replay/${state.sid}/auto`, { method: 'POST' });
    state.replay = r;
    afterReplayUpdate(true);
    if (state.evalEnabled && r.state === 'decided') await fetchEvaluation();
    showError('');
  } catch (e) { showError('Replay failed: ' + e.message); }
  finally { state.busy = false; renderAll(); syncUrlState(); }
}

async function resetReplay() {
  if (state.busy || !state.sid) return;
  setBusy(true);
  state.evalEnabled = false; state.evaluation = null; state.exportIncludeEval = false;
  try {
    const r = await api(`/api/replay/${state.sid}/reset`, { method: 'POST' });
    state.replay = r;
    state.activeView = null; state.activeMaskView = null;
    state.lastObsSrc = ''; state.lastSegSrc = '';
    resetZoom(false);
    showError('');
  } catch (e) { showError('Reset failed: ' + e.message); }
  finally { state.busy = false; renderAll(); syncUrlState(); }
}

async function fetchEvaluation() {
  if (!state.meta.evaluation_enabled) throw new Error('Evaluation layer is disabled on this server.');
  state.evaluation = await api(`/api/evaluation/session/${state.sid}`);
}

async function toggleEvaluation(checked, force = false) {
  if (checked) {
    if (!state.replay || state.replay.state !== 'decided') {
      showError('Evaluation mode is retrospective and available only after the replay decision is final. Finish the replay first — reference data is never used before a decision.');
      renderToolbar(); return;
    }
    if (!state.meta.evaluation_enabled) {
      showError('Evaluation layer is disabled on this server (METRIX_EVAL_DISABLED); replay decisions are unaffected.');
      renderToolbar(); return;
    }
    state.evalEnabled = true;
    try {
      await fetchEvaluation();
      state.exportIncludeEval = false;
      showError('');
    } catch (e) {
      state.evalEnabled = false; state.evaluation = null;
      showError('Evaluation endpoint error: ' + e.message);
    }
  } else {
    state.evalEnabled = false; state.evaluation = null; state.exportIncludeEval = false;
  }
  if (!force || checked) renderAll();
  syncUrlState();
}

/* =====================================================================================
 * Rendering — workbench
 * ===================================================================================== */
function renderAll() {
  renderToolbar();
  renderObservation();
  renderSegmentation();
  renderMeasurement();
  renderReplay();
  renderDecision();
  renderReliability();
  renderTrace();
  renderEvaluation();
  renderExport();
  renderSidebar();
  renderFlow();
  if (state.tab === 'dataset') renderDataset();
  if (state.tab === 'u1') renderU1();
  fitViewports();
  applyZoom();
}

function renderToolbar() {
  const m = state.meta; if (!m) return;
  // re-enable ROI navigation once a request finishes (setBusy(true) disables it; finally blocks only reset state.busy)
  ['#btn-prev-roi', '#btn-next-roi', '#roi-select'].forEach((sel) => { const el = $(sel); if (el) el.disabled = Boolean(state.busy); });
  const roiMeta = state.rois.find((x) => x.roi === state.roi);
  const foldMeta = $('#roi-fold-meta');
  if (roiMeta) {
    foldMeta.innerHTML = `<b>Held-out fold: ${esc(roiMeta.held_out_fold)}</b> · train: ${esc(roiMeta.training_specimens.join(', '))} · SE offset ${fmtOffset(roiMeta.se_offset_pp)} pp<span class="tm-extra"> · ${esc(roiMeta.method)} · ${esc(roiMeta.result_version)} · ${roiMeta.width}×${roiMeta.height} px (no physical scale)</span>`;
    foldMeta.title = `Held-out fold ${roiMeta.held_out_fold}; training specimens ${roiMeta.training_specimens.join(', ')}; SE offset ${fmtOffset(roiMeta.se_offset_pp)} pp; method ${roiMeta.method}; ${roiMeta.result_version}; ${roiMeta.width}×${roiMeta.height} px crop (no physical scale)`;
  } else foldMeta.textContent = '';
  const cb = $('#eval-toggle');
  const canEval = Boolean(m.evaluation_enabled && state.replay && state.replay.state === 'decided');
  cb.disabled = !canEval;
  cb.checked = Boolean(state.evalEnabled);
  const lab = $('#eval-toggle-label');
  lab.classList.toggle('eval-on', Boolean(state.evalEnabled));
  lab.title = m.evaluation_enabled
    ? (canEval ? 'Turn on retrospective evaluation-only mode (reference, error, counterfactuals; never fed to policy)' : 'Evaluation mode is available only after the decision is final')
    : 'Evaluation layer disabled on this server (METRIX_EVAL_DISABLED)';
  const banner = $('#eval-banner');
  banner.classList.toggle('hidden', !(state.evalEnabled && state.evaluation));
}

function fmtOffset(pp) { return (Number(pp) >= 0 ? '+' : '−') + Math.abs(Number(pp)).toFixed(2); }

function setLayerImages(layerEl, images, key) {
  if (!layerEl) return;
  layerEl.dataset.key = key;
  layerEl.dataset.src = key;
  layerEl.innerHTML = images;
}

function renderObservation() {
  const r = state.replay;
  const chipsEl = $('#obs-chips'); const layer = $('#obs-layer'); const empty = $('#obs-empty'); const cap = $('#obs-caption'); const tag = $('#obs-tag');
  if (!r) { chipsEl.innerHTML = ''; layer.className = 'zoom-layer'; state.compare = false; layer.innerHTML = ''; layer.dataset.key = ''; empty.classList.remove('hidden'); empty.innerHTML = '<div class="big">◎</div><div>Loading replay state…</div>'; cap.textContent = ''; tag.textContent = ''; return; }
  const acquired = r.acquired || [];
  if (!state.activeView || !acquired.includes(state.activeView)) state.activeView = acquired.length ? (r.displayed_mask && r.displayed_mask.view && acquired.includes(r.displayed_mask.view) ? r.displayed_mask.view : acquired[acquired.length - 1]) : null;
  chipsEl.innerHTML = r.views_status.map((v) => {
    const isAcq = v.status === 'acquired';
    const active = isAcq && state.activeView === v.view;
    let st;
    if (isAcq) st = '✓ acquired'; else if (v.status === 'requested') st = 'requested'; else if (!v.in_frozen_v1) st = 'N/A'; else if (v.view === 'se_low') st = 'pending'; else st = 'not acquired';
    const key = { bse_low: '1', se_low: '2', bse_high: '3' }[v.view];
    return `<button type="button" class="chip ${active && !state.compare ? 'active' : ''}" data-obs-view="${esc(v.view)}" ${isAcq ? '' : 'disabled'} title="${esc(v.role_text)}${key && isAcq ? ' · key ' + key : ''}">${esc(v.view_label)} <span class="st">${st}</span></button>`;
  }).join('');
  const cmpBtn = $('#btn-compare');
  if (acquired.length < 2) state.compare = false;
  if (cmpBtn) { cmpBtn.disabled = acquired.length < 2; cmpBtn.setAttribute('aria-pressed', state.compare ? 'true' : 'false'); cmpBtn.title = acquired.length < 2 ? 'Compare needs at least two acquired views' : 'Compare all acquired detector views side by side · key C'; }
  $('#obs-viewport').classList.toggle('comparing', Boolean(state.compare));
  if (!state.activeView) {
    layer.innerHTML = ''; layer.dataset.key = ''; empty.classList.remove('hidden');
    empty.innerHTML = '<div class="big">◎</div><div>No view acquired yet.<br>Press <b>Start replay</b> to acquire BSE-low.</div>';
    tag.textContent = ''; tag.className = 'viewport-tag';
    cap.innerHTML = '<b>Observation viewer (replay mode):</b> only views acquired by the frozen policy are displayed. Frozen v1 starts with BSE-low, then always requests SE-low; BSE-high only if D_low &gt; T = ' + esc(thresholdText()) + '. <b>SE-high is not part of frozen v1 (N/A).</b>';
    return;
  }
  const obs = (r.observations || []).find((o) => o.view === state.activeView);
  if (state.compare) {
    // side-by-side detector comparison: every acquired view, same synchronized zoom/pan
    const key = 'cmp|' + state.sid + '|' + acquired.join(',') + `|${r.epoch}|${r.state_version}`;
    if (state.lastObsSrc !== key) {
      state.lastObsSrc = key;
      layer.className = `zoom-layer compare n${acquired.length}`;
      layer.style.transform = '';
      layer.innerHTML = acquired.map((v) => {
        const o = (r.observations || []).find((x) => x.view === v) || {};
        return `<div class="cmp-cell"><div class="cmp-inner"><img src="/api/replay/${state.sid}/image/${v}.png?e=${r.epoch}&s=${r.state_version}" alt="${esc(o.view_label || v)} acquired observation" draggable="false"></div><span class="cmp-label">${esc(o.view_label || v)}${o.dwell_us !== undefined ? ' · ' + esc(o.dwell_us) + ' µs' : ''}</span></div>`;
      }).join('');
    }
    empty.classList.add('hidden');
    cap.innerHTML = `<b>Detector comparison:</b> ${acquired.length} acquired views side by side (${acquired.map((v) => esc(((r.observations || []).find((x) => x.view === v) || {}).view_label || v)).join(' · ')}), synchronized zoom/pan. Only acquired views are shown; SE-high is not part of frozen v1. Press <b>Compare</b> again (or key C) for the single-view viewer.`;
    return;
  }
  layer.className = 'zoom-layer';
  const src = `/api/replay/${state.sid}/image/${state.activeView}.png?e=${r.epoch}&s=${r.state_version}`;
  if (state.lastObsSrc !== src) {
    state.lastObsSrc = src;
    layer.innerHTML = `<img src="${src}" alt="${esc(obs ? obs.view_label : state.activeView)} acquired observation" draggable="false">`;
  }
  empty.classList.add('hidden');
  tag.textContent = 'ACQUIRED · ' + (obs ? obs.view_label : state.activeView);
  tag.className = 'viewport-tag';
  cap.innerHTML = `<b>${esc(obs.view_label)}</b> · detector <b>${esc(obs.detector)}</b> · dwell <b>${obs.dwell_us} µs</b> (${obs.dwell_s} s) · file_id ${esc(obs.file_id)} · <b>${obs.width}×${obs.height} px</b> · exported from <span class="mono">${esc(obs.source_file)}</span><br><span class="muted">Display: raw stored 8-bit crop. No physical scale bar — pixel dimensions only (no verified physical scale in this pipeline).</span>`;
}

function renderSegmentation() {
  const r = state.replay;
  const chipsEl = $('#seg-chips'); const layer = $('#seg-layer'); const empty = $('#seg-empty'); const cap = $('#seg-caption'); const tag = $('#seg-tag'); const badge = $('#seg-badge');
  if (!r) { chipsEl.innerHTML = ''; layer.innerHTML = ''; empty.classList.remove('hidden'); cap.textContent = ''; tag.textContent = ''; badge.textContent = '—'; badge.className = 'badge grey'; return; }
  const acquired = r.acquired || [];
  const dm = r.displayed_mask || {};
  const maskViews = ['bse_low', 'se_low', 'bse_high', 'se_high'];
  const labels = { bse_low: 'BSE-low mask', se_low: 'SE-low mask', bse_high: 'BSE-high mask', se_high: 'SE-high mask' };
  if (!state.activeMaskView || !acquired.includes(state.activeMaskView)) {
    state.activeMaskView = (dm.view && acquired.includes(dm.view)) ? dm.view : (acquired.length ? acquired[acquired.length - 1] : null);
  }
  chipsEl.innerHTML = maskViews.map((v) => {
    const isAcq = acquired.includes(v);
    const isNa = v === 'se_high';
    const active = isAcq && state.activeMaskView === v;
    const label = isNa ? 'SE-high mask <span class="st">N/A</span>' : `${labels[v]} <span class="st">${isAcq ? '✓' : 'not acquired'}</span>`;
    return `<button type="button" class="chip ${active ? 'active' : ''} ${isNa ? 'na' : ''}" data-seg-view="${v}" ${isAcq ? '' : 'disabled'} title="${isNa ? 'se_high is not part of frozen METRIX v1 (unavailable / not implemented)' : (isAcq ? 'Otsu mask of acquired view ' + v : 'Mask not available until the view is acquired')}">${label}</button>`;
  }).join('');
  if (!state.activeMaskView) {
    layer.innerHTML = ''; empty.classList.remove('hidden'); empty.innerHTML = '<div class="big">▦</div><div>No acquired frame to segment yet.</div>'; tag.textContent = ''; tag.className = 'viewport-tag';
    cap.innerHTML = '<b>No segmentation available.</b> Otsu masks exist only for acquired views; no accepted measurement or reported mask exists before the acceptance gate.';
    badge.textContent = 'No mask'; badge.className = 'badge grey'; return;
  }
  const view = state.activeMaskView;
  const obs = (r.observations || []).find((o) => o.view === view) || {};
  const srcBase = `/api/replay/${state.sid}/image/${view}.png?e=${r.epoch}&s=${r.state_version}`;
  const srcOverlay = `/api/replay/${state.sid}/overlay/${view}.png?e=${r.epoch}&s=${r.state_version}&m=${view}`;
  const key = srcBase + '|' + srcOverlay;
  if (state.lastSegSrc !== key) {
    state.lastSegSrc = key;
    layer.innerHTML = `<img src="${srcBase}" alt="${esc(labels[view])} source view" draggable="false"><img class="overlay" src="${srcOverlay}" alt="${esc(labels[view])} purple overlay" draggable="false">`;
    layer.style.setProperty('--overlay-opacity', String(state.overlayOpacity));
  }
  empty.classList.add('hidden');
  const isReported = dm.view === view && dm.is_accepted_mask;
  const isAbstainLast = r.state === 'decided' && r.decision && r.decision.action === 'ABSTAIN' && dm.view === view;
  if (isReported) { tag.textContent = 'REPORTED SEGMENTATION · ' + (dm.view_label || view); tag.className = 'viewport-tag'; badge.textContent = 'Accepted mask'; badge.className = 'badge green'; }
  else if (isAbstainLast) { tag.textContent = 'INSPECTION ONLY · ABSTAINED · ' + (dm.view_label || view); tag.className = 'viewport-tag abstain'; badge.textContent = 'Inspection only'; badge.className = 'badge red'; }
  else { tag.textContent = 'INSPECTION MASK · ' + (dm.view_label || view); tag.className = 'viewport-tag'; badge.textContent = r.state === 'decided' ? 'Inspection only' : 'Pending gate'; badge.className = 'badge amber'; }
  const isDefault = dm.view === view;
  let html = '';
  if (isDefault && dm.source) {
    html += `<b>Mask source:</b> ${esc(dm.source)}. ${esc(dm.note || '')}`;
  } else {
    html += `<b>Cross-detector inspection mask:</b> Otsu segmentation of the acquired ${esc(obs.view_label || view)} view (percentile-normalized input, polarity fitted on training folds). ${r.state === 'decided' && r.decision.accepted ? 'Not the reported segmentation — the policy reports the ' + esc(dm.view_label || dm.view) + ' mask with the fused fraction.' : 'Not an accepted segmentation — the region has no accepted measurement.'}<br><span class="muted">Base image: ${esc(obs.view_label || view)}, ${obs.dwell_us} µs dwell, file_id ${esc(obs.file_id)} · ${obs.width}×${obs.height} px</span>`;
  }
  cap.innerHTML = html;
}

function renderMeasurement() {
  const r = state.replay; const host = $('#measurement-panel'); if (!host) return;
  if (!r) { host.innerHTML = '<div class="panel-head"><h2>Measurement</h2></div><div class="loading-line"><span class="spinner"></span>Loading…</div>'; return; }
  const meas = r.measurement || {};
  const statusMap = {
    accepted: ['Accepted', 'green'], withheld: ['Withheld', 'red'], withheld_pending_escalation: ['Pending escalation', 'amber'], pending: ['Pending', 'grey'],
  };
  const [stLabel, stCls] = statusMap[meas.status] || [meas.status || 'Pending', 'grey'];
  let body = `<div class="panel-head"><h2>Measurement <span class="sub">eutectic-carbide area fraction</span></h2><span class="badge ${stCls}">${esc(stLabel)}</span></div>`;
  if (meas.status === 'accepted') {
    const c = meas.components || {};
    const off = isNum(c.se_low_offset) ? (c.se_low_offset * 100) : null;
    body += `<div class="meas-status good">Accepted measurement</div>`;
    body += `<div class="big-value">${fpct(meas.fraction)}</div>`;
    body += `<div class="small muted">area fraction = <span class="mono">${fnum(meas.fraction, 6)}</span> (0–1) · percent = 100 × fraction</div>`;
    body += `<div class="frac-line">
      <span class="frac-pill">BSE-low raw <b>${fpct(c.bse_low_fraction)}</b></span>
      <span class="frac-pill">SE-low raw <b>${fpct(c.se_low_raw_fraction)}</b></span>
      <span class="frac-pill off">fold SE offset <b>${off === null ? 'N/A' : (off >= 0 ? '+' : '−') + Math.abs(off).toFixed(2) + ' pp'}</b></span>
      <span class="frac-pill">SE-low calibrated <b>${fpct(c.se_low_calibrated_fraction)}</b></span>
      ${isNum(c.bse_high_fraction) ? `<span class="frac-pill">BSE-high raw <b>${fpct(c.bse_high_fraction)}</b></span>` : ''}
      <span class="frac-pill hl">Fused <b>${fpct(meas.fraction)}</b></span>
    </div>`;
    body += `<div class="meas-note"><b>${esc(meas.estimator)}</b></div>`;
    body += `<div class="meas-note">${esc(meas.fusion_note || meas.fusion_message || '')}</div>`;
    if (!isNum(c.bse_high_fraction) && c.bse_high_note) body += `<div class="meas-note muted">BSE-high fraction: ${esc(c.bse_high_note)}</div>`;
  } else {
    body += `<div class="big-value dim">—</div>`;
    body += `<div class="meas-note">${esc(meas.note || 'No accepted measurement yet.')}</div>`;
  }
  const dm = r.displayed_mask || {};
  let maskLine;
  if (dm.available && dm.is_accepted_mask) maskLine = `Displayed segmentation: <b>${esc(dm.view_label)} Otsu mask</b> (mask area ${fpct(dm.mask_area_fraction)} — not the fused ${fpct(dm.fused_measurement_fraction)} measurement).`;
  else if (dm.available) maskLine = `Displayed mask: <b>${esc(dm.view_label)} Otsu mask</b> — inspection only, no accepted segmentation.`;
  else maskLine = 'Displayed mask: none yet.';
  body += `<div class="rule-box">${maskLine}<br><span class="muted">Cost proxy so far: <b>${fcost(r.cost.cumulative_cost_proxy)}</b> over ${(r.acquired || []).length} distinct view(s). ${esc(r.cost.note)}</span></div>`;
  host.innerHTML = body;
}

function renderReplay() {
  const r = state.replay; const host = $('#replay-panel'); if (!host) return;
  if (!r) { host.innerHTML = '<div class="panel-head"><h2>Acquisition replay</h2></div><div class="loading-line"><span class="spinner"></span>Loading…</div>'; return; }
  const roiMeta = state.rois.find((x) => x.roi === r.roi) || { views: {} };
  const vs = {}; (r.views_status || []).forEach((v) => { vs[v.view] = v; });
  const steps = [
    { view: 'bse_low', num: '1', name: 'BSE-low', desc: 'Mandatory first acquisition. Low-dwell BSE. No estimate accepted before the gate.' },
    { view: 'se_low', num: '2', name: 'SE-low + Stage-1 gate', desc: 'Always requested before the first gate. D_low = 1 − IoU(BSE-low mask, SE-low mask) ≤ T → ACCEPT, else REQUEST BSE-high.' },
    { view: 'bse_high', num: '3', name: 'BSE-high + Stage-2 gate', desc: 'Only if D_low > T. D_high ≤ T → ACCEPT, else ABSTAIN. Not acquired unless requested.' },
    { view: 'se_high', num: '4', name: 'SE-high', desc: 'NOT part of frozen METRIX v1 — unavailable (not implemented); never requested.' },
  ];
  const pipe = steps.map((s) => {
    const st = vs[s.view] ? vs[s.view].status : 'not_acquired';
    const isNa = s.view === 'se_high';
    let cls = 'next';
    if (isNa) cls = 'na'; else if (st === 'acquired') cls = 'done'; else if ((st === 'requested') || (r.state === 'ready' && s.view === 'bse_low') || (r.state === 'awaiting_se_low' && s.view === 'se_low')) cls = 'current';
    let right = '—';
    const vm = roiMeta.views ? roiMeta.views[s.view] : null;
    if (isNa) right = 'N/A';
    else if (st === 'acquired' && vm) right = `✓ ${fcost(vm.step_cost_proxy)}`;
    else if (vm && vm.step_cost_proxy) right = fcost(vm.step_cost_proxy);
    const rightTitle = st === 'acquired' ? 'step cost proxy (charged)' : 'step cost proxy if requested';
    return `<div class="pipe-step ${cls}">
      <div class="pipe-num">${isNa ? '✕' : (st === 'acquired' ? '✓' : s.num)}</div>
      <div><div class="pipe-name">${esc(s.name)} ${isNa ? '<span class="badge grey" style="margin-left:4px;">N/A</span>' : ''}</div><div class="pipe-desc">${esc(s.desc)}</div></div>
      <div class="pipe-cost" title="${rightTitle}">${right}</div>
    </div>`;
  }).join('');
  let primaryLabel, primaryDisabled = state.busy || r.state === 'decided';
  if (r.state === 'ready') primaryLabel = '▶ Start replay (acquire BSE-low)';
  else if (r.state === 'awaiting_se_low') primaryLabel = '▶ Step: acquire SE-low + Stage-1 gate';
  else if (r.state === 'awaiting_bse_high') primaryLabel = '▶ Step: acquire BSE-high + Stage-2 gate';
  else primaryLabel = '✓ Decision final';
  const autoDisabled = state.busy || r.state === 'decided' || r.state === 'ready' ? (state.busy || r.state === 'decided') : false;
  const stateText = { ready: 'ready — nothing acquired', awaiting_se_low: 'BSE-low acquired — SE-low required before first gate', awaiting_bse_high: 'D_low > T — BSE-high requested', decided: 'decided — policy terminated' }[r.state] || r.state;
  host.innerHTML = `<div class="panel-head"><h2>Acquisition replay <span class="sub">frozen policy, step by step</span></h2><span class="badge ${r.state === 'decided' ? (r.decision && r.decision.action === 'ACCEPT' ? 'green' : 'red') : (r.state === 'awaiting_bse_high' ? 'amber' : 'blue')}">${r.state === 'decided' ? 'final' : (r.state === 'ready' ? 'ready' : 'in progress')}</span></div>
    <div class="pipeline">${pipe}</div>
    <div class="replay-actions">
      <button type="button" class="btn primary" id="btn-step" ${primaryDisabled ? 'disabled' : ''}>${primaryLabel}</button>
      <button type="button" class="btn" id="btn-auto" ${autoDisabled ? 'disabled' : ''}>⏩ Replay all</button>
      <button type="button" class="btn ghost" id="btn-reset" ${state.busy ? 'disabled' : ''}>↺ Reset</button>
    </div>
    <div class="replay-status">State: <b>${esc(stateText)}</b> · session <span class="mono">${esc(r.session_id)}</span> · epoch ${r.epoch}<br>All evidence and decisions are recomputed server-side by the frozen engine from acquired views only; <b>se_high is not implemented in frozen v1</b>.</div>`;
}

const ACTION_CLASS = { ACCEPT: 'green', REQUEST: 'amber', ABSTAIN: 'red' };
const ACTION_ICON = { ACCEPT: '✓', REQUEST: '↗', ABSTAIN: '⊘' };

function renderDecision() {
  const r = state.replay; const host = $('#decision-panel'); if (!host) return;
  if (!r) { host.innerHTML = '<div class="panel-head"><h2>Decision engine</h2></div><div class="loading-line"><span class="spinner"></span>Loading…</div>'; return; }
  const d = r.decision;
  let heroCls = '', icon = '…', word = 'Awaiting gate', sub = '', badgeCls = 'grey', badgeText = 'in progress', kv = '';
  if (!d) {
    sub = r.state === 'ready' ? 'No view acquired yet. Start replay to acquire BSE-low.' : 'BSE-low acquired; frozen v1 always requests SE-low before the first acceptance gate. No estimate is accepted yet.';
  } else if (d.action === 'REQUEST') {
    heroCls = 'REQUEST'; icon = ACTION_ICON.REQUEST; word = 'REQUEST'; badgeCls = 'amber'; badgeText = 'in progress';
    sub = `D_low > T — request ${d.next_view_label}`;
    kv = `<dt>Reason code</dt><dd><span class="mono">${esc(d.reason)}</span><br><span class="tiny muted">${esc(d.reason_note || '')}</span></dd>
      <dt>Stage</dt><dd><span class="mono">${esc(d.stage)}</span> · disputed gate: D_low = <b>${fnum(d.D_at_stop, 4)}</b> vs T = ${fnum(d.threshold, 2)}</dd>
      <dt>Acquired</dt><dd class="mono">${esc((d.requested || []).join(' → '))}</dd>
      <dt>Next action</dt><dd><b class="warn">Acquire BSE-high</b> (requested; cost proxy ${fcost((roiMetaCost('bse_high')))} if acquired)</dd>
      <dt>Withholding</dt><dd>Stage-1 candidate fractions are withheld while unresolved — not an accepted measurement.</dd>`;
  } else if (d.action === 'ACCEPT') {
    heroCls = 'ACCEPT'; icon = ACTION_ICON.ACCEPT; word = 'ACCEPT'; badgeCls = 'green'; badgeText = 'final';
    const meas = r.measurement || {};
    sub = `Measurement accepted at ${esc(d.stage)} · ${fpct(meas.fraction)}${d.stage === 'low+se' ? ' (Stage-1 fused fraction)' : ' (Stage-2 fused fraction)'}`;
    kv = `<dt>Reason code</dt><dd><span class="mono">${esc(d.reason)}</span></dd>
      <dt>Gate</dt><dd>${esc(prettyTrigger(d.trigger))} · ${d.stage === 'low+se' ? 'D_low' : 'D_high'} = <b>${fnum(d.D_at_stop, 4)}</b></dd>
      <dt>Acquired</dt><dd class="mono">${esc((d.requested || []).join(' → '))}</dd>
      <dt>Next action</dt><dd>None — policy terminated. <span class="muted">SE-high is not part of frozen v1.</span></dd>`;
  } else {
    heroCls = 'ABSTAIN'; icon = ACTION_ICON.ABSTAIN; word = 'ABSTAIN'; badgeCls = 'red'; badgeText = 'final';
    sub = 'D_high > T — no accepted measurement; candidate estimates withheld';
    kv = `<dt>Reason code</dt><dd><span class="mono">${esc(d.reason)}</span></dd>
      <dt>Gate</dt><dd>${esc(prettyTrigger(d.trigger))}</dd>
      <dt>Acquired</dt><dd class="mono">${esc((d.requested || []).join(' → '))}</dd>
      <dt>Result</dt><dd><b class="bad">No accepted measurement.</b> Withheld candidates are never shown as accepted values. Retrospective reference/error/counterfactuals are available only in Evaluation mode.</dd>
      <dt>Next action</dt><dd>None — policy terminated. <span class="muted">SE-high is not part of frozen v1.</span></dd>`;
  }
  host.innerHTML = `<div class="panel-head"><h2>Decision engine <span class="sub">${esc(r.policy)}</span></h2><span class="badge ${badgeCls}">${badgeText}</span></div>
    <div class="decision-hero ${heroCls}">
      <div class="decision-icon">${icon}</div>
      <div><div class="decision-word">${word}</div><div class="decision-sub">${esc(sub)}</div></div>
    </div>
    ${kv ? `<dl class="kv">${kv}</dl>` : ''}
    <div class="rule-box"><b>Frozen v1 rule:</b> always BSE-low → SE-low → Stage-1 gate <b>D_low ≤ T = ${fnum(r.threshold, 2)} → ACCEPT</b>, else <b>REQUEST BSE-high</b> → Stage-2 gate <b>D_high ≤ T → ACCEPT</b>, else <b>ABSTAIN</b>.<br><span class="muted">D = 1 − IoU(BSE mask, SE-low mask) is cross-detector <b>mask disagreement</b> — not an error estimate, confidence probability or uncertainty interval.</span></div>`;
}

function prettyTrigger(text) { return String(text || '').replace(/<=/g, '≤').replace(/->/g, '→').replace(/\bACCEPT\b/g, 'ACCEPT').replace(/\bABSTAIN\b/g, 'ABSTAIN'); }

function roiMetaCost(view) {
  const m = state.rois.find((x) => x.roi === (state.replay && state.replay.roi));
  if (m && m.views && m.views[view] && m.views[view].step_cost_proxy) return m.views[view].step_cost_proxy;
  return null;
}

function renderReliability() {
  const r = state.replay; const host = $('#reliability-panel'); if (!host) return;
  if (!r) { host.innerHTML = '<div class="panel-head"><h2>Reliability indicators</h2></div><div class="loading-line"><span class="spinner"></span>Loading…</div>'; return; }
  const rel = r.reliability || { indicators: [] };
  const byKey = {}; (rel.indicators || []).forEach((i) => { byKey[i.key] = i; });
  const order = ['mask_risk_low_se', 'mask_iou_low_se', 'mask_risk_high_se', 'mask_iou_high_se', 'd_at_stop', 'reliability_score', 'risk_at_stop_pp', 'uncertainty_interval_95', 'error_probability', 'se_high_crosscheck'];
  const rows = order.map((k) => byKey[k]).filter(Boolean).map((ind) => {
    let valText, valCls = 'val-neutral';
    if (!ind.available || ind.value === null || ind.value === undefined) { valText = 'N/A'; valCls = 'na'; }
    else if (ind.key === 'mask_risk_low_se' || ind.key === 'mask_risk_high_se') { valText = fnum(ind.value, 4); valCls = ind.value <= rel.threshold_T ? 'val-ok' : 'val-fail'; }
    else if (ind.key === 'risk_at_stop_pp') { valText = fnum(ind.value, 2) + ' (= 100 × D)'; valCls = 'val-neutral'; }
    else if (ind.key === 'reliability_score') { valText = fnum(ind.value, 4); valCls = 'val-info'; }
    else if (ind.key === 'd_at_stop') { valText = fnum(ind.value, 4); valCls = 'val-neutral'; }
    else { valText = fnum(ind.value, 4); valCls = 'val-info'; }
    let gate = '';
    if (ind.gate) { const pass = ind.gate.includes('passed'); gate = `<span class="gate-chip ${pass ? 'pass' : 'fail'}">${esc(ind.gate)}</span>`; }
    let def = esc(ind.definition);
    if (!ind.available && ind.na_reason) def += ` <span class="muted">${esc(ind.na_reason)}</span>`;
    return `<div class="indicator ${ind.available ? '' : 'na-row'}">
      <div class="indicator-top"><span class="indicator-symbol">${esc(ind.symbol)}</span><span class="indicator-value ${valCls}">${valText}</span></div>
      ${gate ? `<div>${gate}</div>` : ''}
      <div class="indicator-def">${def}</div>
    </div>`;
  }).join('');
  host.innerHTML = `<div class="panel-head"><h2>Reliability indicators <span class="sub">stage-specific · observed evidence</span></h2><span class="badge purple">T = ${fnum(rel.threshold_T, 2)}</span></div>
    <div class="rel-warning"><b>D = 1 − IoU(mask_BSE, mask_SE)</b> is cross-detector <b>mask disagreement</b>. For frozen v1 it is <b>NOT</b> an error estimate, confidence probability, risk probability or uncertainty interval. Unavailable indicators are shown as N/A.</div>
    ${rows}`;
}

function evalOutcomeLabel(cls) {
  return ({
    accurate_accept: 'Accurate acceptance',
    wrong_accept: 'WRONG ACCEPTANCE — error exceeds tolerance',
    abstention_avoided_wrong_accept: 'ABSTAINED — avoided a wrong acceptance',
    abstention_on_tolerance_ok_candidate: 'ABSTAINED — withheld candidate was within tolerance',
  })[cls] || cls;
}

function renderTrace() {
  const r = state.replay; const host = $('#trace-panel'); if (!host) return;
  if (!r) { host.innerHTML = '<div class="panel-head"><h2>Decision trace</h2></div><div class="loading-line"><span class="spinner"></span>Loading…</div>'; return; }
  const evalOn = Boolean(state.evalEnabled && state.evaluation && state.evaluation.roi === r.roi);
  const ev = evalOn ? state.evaluation : null;
  const rows = (r.history || []).map((h, idx) => {
    const o = h.observation || {}; const e = h.evidence || null; const d = h.decision || null;
    let evHtml = '<span class="muted">— no gate: BSE-low alone is never accepted by frozen v1</span>';
    if (e) {
      const isHigh = e.stage === 'high+se';
      const gateKey = isHigh ? 'D_high' : 'D_low';
      const gateVal = isHigh ? e.D_high : e.D_low;
      let fracs;
      if (e.fractions_reported) {
        if (isHigh) fracs = `BSE-high raw <b>${fpct(e.bse_high_fraction)}</b> · SE-low raw ${fpct(e.se_low_raw_fraction)} → cal <b>${fpct(e.se_low_calibrated_fraction)}</b> (offset ${fmtOffset((e.se_low_offset || 0) * 100)} pp) → fused <b>${fpct(e.fused_high_se)}</b>`;
        else fracs = `BSE-low raw <b>${fpct(e.bse_low_fraction)}</b> · SE-low raw ${fpct(e.se_low_raw_fraction)} → cal <b>${fpct(e.se_low_calibrated_fraction)}</b> (offset ${fmtOffset((e.se_low_offset || 0) * 100)} pp) → fused <b>${fpct(e.fused_low_se)}</b>`;
      } else fracs = '<span class="warn">Candidate fractions withheld</span> <span class="muted">(region not accepted)</span>';
      evHtml = `${gateKey} = <b>${fnum(gateVal, 4)}</b> ${e.gate_passed ? '≤' : '>'} T = ${fnum(e.threshold, 2)} <span class="gate-chip ${e.gate_passed ? 'pass' : 'fail'}">${e.gate_passed ? 'gate passed' : 'gate failed'}</span><br>${fracs}`;
    }
    let decHtml = '<span class="muted">— (acquiring)</span>';
    if (d) decHtml = `<span class="badge ${ACTION_CLASS[d.action] || 'grey'}">${esc(d.action)}</span> <span class="mono small">${esc(d.reason)}</span>${d.action === 'REQUEST' ? `<br><span class="tiny muted">next: acquire ${esc(d.next_view_label || d.next_view)}</span>` : ''}`;
    let evalCell;
    if (!evalOn) evalCell = '<span class="muted">hidden — enable Evaluation mode (retrospective)</span>';
    else if (idx === rowsLastIndex(r)) {
      const a = ev.actual;
      evalCell = `<b>${esc(evalOutcomeLabel(a.outcome_class))}</b><br>ref ${fpct(a.reference_fraction)} · candidate/pred ${fpct(a.prediction_fraction)} · |err| ${fnum(a.error_pp, 2)} pp ${a.accepted ? (a.wrong_stop ? '<span class="badge red">wrong stop</span>' : '<span class="badge green">within tolerance</span>') : '<span class="badge blue">counterfactual only</span>'}`;
    } else if (e && e.stage === 'low+se' && ev) {
      const cf = ev.stage1_candidate;
      evalCell = `Stage-1 counterfactual (if accepted): ${fpct(cf.fraction)} · err ${fnum(cf.error_pp, 2)} pp · ${cf.wrong_stop_if_accepted ? '<span class="badge red">would be wrong stop</span>' : '<span class="badge green">within tolerance</span>'}`;
    } else evalCell = '<span class="muted">—</span>';
    return `<tr class="${d && d.action === 'ABSTAIN' ? 'abstain' : ''}">
      <td class="num">${h.step}</td>
      <td><b>${esc(o.view_label || h.view)}</b><br><span class="tiny muted">detector ${esc(o.detector || '')} · ${o.dwell_us} µs · file ${esc(o.file_id)}</span></td>
      <td>${evHtml}</td>
      <td>${decHtml}</td>
      <td class="num">${fcost(h.cost.step_cost_proxy)}</td>
      <td class="num">${fcost(h.cost.cumulative_cost_proxy)}</td>
      <td class="eval-col">${evalCell}</td>
    </tr>`;
  }).join('');
  host.innerHTML = `<div class="panel-head"><h2>Decision trace — <span class="mono" style="text-transform:none;">${esc(r.roi)}</span></h2><span class="badge blue">per-step · ${(r.history || []).length} step(s) · session ${esc(r.session_id)}</span></div>
    <p class="trace-note"><b>Observed evidence</b> = acquired views, cross-detector disagreement D, gate outcome and the decision they triggered (observation state). <b>Evaluation-only</b> fields (reference, error, counterfactuals) appear in the amber column only when Evaluation mode is enabled; they are retrospective and never fed back to the policy. Reset clears this trace completely.</p>
    <div class="table-wrap">
      <table class="data" id="trace-table">
        <thead><tr><th class="num">Step</th><th>Observation acquired</th><th>Observed evidence · gate · fractions</th><th>Decision after step</th><th class="num">Step cost proxy</th><th class="num">Cumulative cost proxy</th><th class="eval-col">Evaluation only ${evalOn ? '(ON)' : '(off)'}</th></tr></thead>
        <tbody>${rows || '<tr><td colspan="7" class="muted">No steps yet — press “Start replay” to acquire BSE-low.</td></tr>'}</tbody>
      </table>
    </div>
    <p class="trace-note" style="margin-top:8px;margin-bottom:0;">Cost proxy: <span class="mono">dwell_s × 10⁶ × pixel_count</span> summed over distinct requested views (1024×1024 crop = 1,048,576 px). This is a dwell-based proxy, <b>not</b> measured acquisition time or electron dose. Re-reading an acquired view is free; each view is acquired at most once per ROI.</p>`;
}

function rowsLastIndex(r) { return Math.max(0, (r.history || []).length - 1); }

function renderEvaluation() {
  const host = $('#evaluation-panel'); if (!host) return;
  const r = state.replay; const ev = state.evaluation;
  const show = Boolean(state.evalEnabled && ev && r && r.state === 'decided' && ev.roi === r.roi);
  if (!show) { host.classList.add('hidden'); host.innerHTML = ''; return; }
  host.classList.remove('hidden');
  const a = ev.actual; const ref = ev.reference; const p = ev.reference;
  const isWrong = a.outcome_class === 'wrong_accept';
  const isAbst = a.outcome_class.startsWith('abstention');
  const ocCls = isWrong ? 'wrong' : (isAbst ? 'abst' : 'ok');
  const predLabel = a.accepted ? 'Policy prediction (accepted measurement)' : spanCounterfactual();
  function spanCounterfactual() { return 'Withheld candidate — COUNTERFACTUAL (NOT accepted)'; }
  const cfRows = Object.values(ev.counterfactuals || {}).map((cf) => `<tr>
      <td><b>${esc(cf.policy)}</b><br><span class="tiny muted">${esc(cf.note)}</span></td>
      <td class="num">${fpct(cf.prediction_fraction)}</td><td class="num">${fnum(cf.error_pp, 2)}</td>
      <td>${cf.wrong_stop ? '<span class="badge red">yes</span>' : '<span class="badge green">no</span>'}</td>
      <td class="num">${fnum(cf.iou, 3)}</td><td class="num">${fcost(cf.cost_proxy)}</td><td class="tiny mono">${esc((cf.requested || []).join(';'))}</td></tr>`).join('');
  const thRows = ((ev.threshold_counterfactual || {}).grid || []).map((g) => `<tr class="${g.primary ? 'hl' : ''}">
      <td class="num"><b>${g.threshold.toFixed(2)}</b>${g.primary ? ' <span class="badge green">primary</span>' : ''}</td>
      <td><span class="badge ${g.accepted ? 'green' : (g.accepted === false ? 'red' : 'grey')}">${esc(g.action)}</span></td>
      <td class="num">${fpct(g.prediction_fraction)}</td><td class="num">${fnum(g.error_pp, 2)}</td>
      <td>${g.wrong_stop ? '<span class="badge red">wrong stop</span>' : '<span class="muted">—</span>'}</td>
      <td class="tiny mono">${esc((g.requested || []).join(';'))}</td><td class="num">${fcost(g.cost_proxy)}</td></tr>`).join('');
  const e = ev.evidence || {};
  const s1 = ev.stage1_candidate, s2 = ev.stage2_candidate;
  const sc = ev.session_check || {};
  const kpi = (l, v, s = '') => `<div class="stat"><div class="l">${esc(l)}</div><div class="v">${v}</div>${s ? `<div class="s">${esc(s)}</div>` : ''}</div>`;
  host.innerHTML = `<div class="panel-head"><h2>Evaluation mode — retrospective comparison <span class="sub">evaluation only · after decision</span></h2><span class="badge amber">never fed to policy</span></div>
    <div class="eval-grid">
      <div>
        <div class="eval-outcome ${ocCls}">
          <div class="eo-title">${esc(evalOutcomeLabel(a.outcome_class))} <span class="badge ${a.accepted ? (isWrong ? 'red' : 'green') : 'blue'}" style="margin-left:6px;">${a.accepted ? 'ACCEPT' : 'ABSTAIN'} · evaluation only</span>${isWrong ? ' <span class="badge red">WRONG STOP</span>' : ''}</div>
          <div class="eo-text">${esc(a.outcome_text)}</div>
        </div>
        <div class="stat-grid">
          ${kpi(predLabel, fpct(a.prediction_fraction), a.accepted ? 'fused ' + (a.stop_stage === 'low+se' ? 'low+SE' : 'high+SE') + ' fraction' : 'withheld by policy — counterfactual')}
          ${kpi('Reference fraction (eval only)', fpct(a.reference_fraction), 'approximate starter annotation')}
          ${kpi('Absolute error', fnum(a.error_pp, 2) + ' pp', 'tolerance ' + fnum(a.tolerance_pp, 1) + ' pp; 100×|pred−ref|')}
          ${kpi('Signed error', (a.signed_error_pp >= 0 ? '+' : '−') + fnum(Math.abs(a.signed_error_pp), 2) + ' pp', a.signed_error_pp >= 0 ? 'over-estimate' : 'under-estimate')}
          ${kpi('IoU vs reference annotation', fnum(a.iou, 3), 'BSE mask of stopping stage vs reference')}
          ${kpi('Wrong stop?', a.accepted ? (a.wrong_stop ? '<span class="bad">YES</span>' : '<span class="good">no</span>') : '<span class="muted">N/A (abstained)</span>', a.accepted ? 'accepted & |error| > tolerance' : 'no accepted measurement reported')}
        </div>
        <h3 class="section-title" style="margin-top:10px;">Counterfactual candidates &amp; controls (retrospective — never applied)</h3>
        <div class="table-wrap"><table class="data">
          <thead><tr><th>Candidate / control</th><th class="num">Fraction</th><th class="num">|Error| pp</th><th>Wrong if accepted</th><th class="num">IoU</th><th class="num">Cost proxy</th><th>Requested views</th></tr></thead>
          <tbody>
            <tr class="hl"><td><b>Stage-1 candidate</b> (BSE-low + calibrated SE-low)<br><span class="tiny muted">${esc(s1.label)}</span></td><td class="num">${fpct(s1.fraction)}</td><td class="num">${fnum(s1.error_pp, 2)}</td><td>${s1.wrong_stop_if_accepted ? '<span class="badge red">yes</span>' : '<span class="badge green">no</span>'}</td><td class="num muted">—</td><td class="num muted">—</td><td class="tiny">${s1.was_accepted_by_policy ? 'was accepted by policy' : 'not accepted by policy (withheld)'}</td></tr>
            <tr><td><b>Stage-2 candidate</b> (BSE-high + calibrated SE-low)<br><span class="tiny muted">${esc(s2.label)}</span></td><td class="num">${fpct(s2.fraction)}</td><td class="num">${fnum(s2.error_pp, 2)}</td><td>${s2.wrong_stop_if_accepted ? '<span class="badge red">yes</span>' : '<span class="badge green">no</span>'}</td><td class="num muted">—</td><td class="num muted">—</td><td class="tiny">${s2.was_accepted_by_policy ? 'was accepted by policy' : 'not accepted by policy (withheld)'}</td></tr>
            ${cfRows}
          </tbody></table></div>
        <h3 class="section-title" style="margin-top:12px;">Threshold counterfactual sweep (frozen grid 0.50–0.95, post-hoc, all thresholds)</h3>
        <div class="table-wrap"><table class="data">
          <thead><tr><th class="num">Threshold T</th><th>Action</th><th class="num">Prediction</th><th class="num">|Error| pp</th><th>Wrong stop</th><th>Requested views</th><th class="num">Cost proxy</th></tr></thead>
          <tbody>${thRows}</tbody></table></div>
        <p class="trace-note" style="margin-top:6px;margin-bottom:0;">${esc((ev.threshold_counterfactual || {}).note || '')} Alternative thresholds change only the retrospective comparison shown here: the frozen primary T = ${esc(thresholdText())} and the replay decision are unchanged.</p>
      </div>
      <div>
        <h3 class="section-title">Reference annotation (evaluation only)</h3>
        <div class="thumb-row">
          <div class="thumb"><img src="${esc(ev.assets.reference_mask_png)}?t=${Date.now()}" alt="Reference mask (evaluation only)"><div class="cap"><b>Reference mask</b> · <span class="mono">${esc(ref.label_source)}</span> · ${fpct(ref.fraction)} of pixels (${fint(ref.mask_pixels)} / ${fint(ref.roi_pixels)} px). Starter approximate annotation, class EutecticCarbides_all.</div></div>
          <div class="thumb"><img src="${esc(ev.assets.reference_overlay_png)}?t=${Date.now()}" alt="Reference overlay on BSE-low (evaluation only)"><div class="cap"><b>Reference overlay on acquired BSE-low</b> · mint-green tint = reference annotation. Shown only in Evaluation mode.</div></div>
        </div>
        <div class="rule-box" style="margin-top:10px;">
          <b>Session consistency check:</b> ${sc.consistent_with_session_decision ? '<span class="good">✓ consistent</span>' : '<span class="bad">✗ mismatch</span>'} — engine recomputation reproduces the replay decision (${esc(sc.session_action || '')} · <span class="mono">${esc(sc.engine_recomputed_reason || '')}</span>; accepted, reason, requested, prediction and cost compared).
        </div>
        <h3 class="section-title" style="margin-top:12px;">Full-model evidence values (evaluation only)</h3>
        <div class="table-wrap"><table class="data">
          <thead><tr><th>Quantity</th><th class="num">Value</th><th>Definition</th></tr></thead>
          <tbody>
            <tr><td>BSE-low raw fraction</td><td class="num">${fpct(e.low_pred)}</td><td class="tiny muted">Otsu mask area fraction on BSE-low</td></tr>
            <tr><td>SE-low raw fraction</td><td class="num">${fpct(e.se_raw)}</td><td class="tiny muted">Otsu mask area fraction on SE-low</td></tr>
            <tr><td>Fold SE offset</td><td class="num">${(e.se_offset * 100 >= 0 ? '+' : '−') + Math.abs(e.se_offset * 100).toFixed(2)} pp</td><td class="tiny muted">Fitted on training specimens only: ${esc(((r.fold || {}).training_specimens || []).join(', '))} (${esc((r.fold || {}).held_out || '')} held out)</td></tr>
            <tr><td>SE-low calibrated fraction</td><td class="num">${fpct(e.se_pred)}</td><td class="tiny muted">clip(raw + offset, 0, 1)</td></tr>
            <tr><td>BSE-high raw fraction</td><td class="num">${fpct(e.high_pred)}</td><td class="tiny muted">Otsu mask area fraction on BSE-high</td></tr>
            <tr><td>Stage-1 fused (low+SE)</td><td class="num">${fpct(e.fused_low_se)}</td><td class="tiny muted">mean(BSE-low raw, SE-low calibrated)</td></tr>
            <tr><td>Stage-2 fused (high+SE)</td><td class="num">${fpct(e.fused_high_se)}</td><td class="tiny muted">mean(BSE-high raw, SE-low calibrated)</td></tr>
            <tr><td>D_low = 1 − IoU(low, SE)</td><td class="num">${fnum(e.mask_risk_low_se, 4)}</td><td class="tiny muted">mask disagreement, not error probability</td></tr>
            <tr><td>D_high = 1 − IoU(high, SE)</td><td class="num">${fnum(e.mask_risk_high_se, 4)}</td><td class="tiny muted">mask disagreement, not error probability</td></tr>
          </tbody></table></div>
        <div class="disclosure" style="margin-top:10px;"><b>Evaluation-only disclosure.</b> ${esc(ev.warning)}</div>
      </div>
    </div>`;
}

function renderExport() {
  const r = state.replay; const host = $('#export-panel'); if (!host) return;
  if (!r || !state.sid) { host.innerHTML = '<div class="panel-head"><h2>Export</h2></div><div class="loading-line">No active replay session.</div>'; return; }
  const decided = r.state === 'decided';
  const canEval = Boolean(decided && state.meta.evaluation_enabled);
  const incEval = Boolean(state.exportIncludeEval && canEval);
  if (!canEval) state.exportIncludeEval = false;
  const n = (r.acquired || []).length;
  const status = !decided ? `partial state (${r.state}) — no final decision yet` : (r.decision.action === 'ACCEPT' ? `decided · ACCEPT — accepted measurement ${fpct(r.measurement.fraction)}` : 'decided · ABSTAIN — no accepted measurement; candidate estimates withheld');
  const zipHref = `/api/export/${state.sid}?format=zip&include_evaluation=${incEval ? 1 : 0}`;
  const jsonHref = `/api/export/${state.sid}?format=json&include_evaluation=${incEval ? 1 : 0}`;
  host.innerHTML = `<div class="panel-head"><h2>Export — actual selected state <span class="sub">trace · numerical summary · PNG assets with ids, units &amp; provenance</span></h2><span class="badge ${decided ? (r.decision.action === 'ACCEPT' ? 'green' : 'red') : 'amber'}">${decided ? r.decision.action : r.state}</span></div>
    <div class="export-grid">
      <div class="export-hint">
        <b>Current state:</b> ${esc(status)} · ROI <span class="mono">${esc(r.roi)}</span> · view(s): <span class="mono">${esc((r.acquired || []).join(', ') || 'none')}</span> · cost proxy ${fcost(r.cost.cumulative_cost_proxy)}.<br>
        ZIP contains <b>manifest.json</b> (observation state, provenance, engine verification, asset manifest with ids/units), <b>trace.csv</b>, <b>roi_summary.csv</b>, <b>${n}</b> acquired observation PNG(s), <b>${n}</b> Otsu mask PNG(s) and <b>${n}</b> overlay PNG(s) (1024×1024 px, no scale bar). Exported files reflect the state at the moment of download${incEval ? ' and include <b>evaluation/</b> files (reference mask/overlay, error, counterfactuals) marked evaluation-only' : ''}.${decided && r.decision.action === 'ABSTAIN' && !incEval ? ' No candidate fraction is written for an ABSTAINED region.' : ''}
      </div>
      <div class="export-actions">
        <label class="toggle ${incEval ? 'eval-on' : ''}" title="${canEval ? 'Include evaluation-only files in the export (retrospective)' : 'Available only after the decision is final and if the evaluation layer is enabled'}">
          <input type="checkbox" id="export-eval-checkbox" ${incEval ? 'checked' : ''} ${canEval ? '' : 'disabled'}><span class="track"></span><span class="toggle-label">include evaluation-only section</span>
        </label>
        <a class="btn primary" href="${zipHref}" download>⬇ Download ZIP</a>
        <a class="btn" href="${jsonHref}" download>⬇ JSON</a>
      </div>
    </div>`;
}

/* Sequential workflow strip + view-state chips (reflects the real server-side replay state only). */
function renderFlow() {
  const host = $('#flow-strip'); if (!host) return;
  const r = state.replay;
  if (!r) { host.innerHTML = '<div class="loading-line"><span class="spinner"></span>Loading replay state…</div>'; return; }
  const acq = r.acquired || [];
  const hist = r.history || [];
  const h1 = hist.find((h) => h.view === 'se_low') || null;
  const h2 = hist.find((h) => h.view === 'bse_high') || null;
  const d1 = h1 && h1.decision ? h1.decision : null;
  const ev1 = h1 && h1.evidence ? h1.evidence : null;
  const ev2 = h2 && h2.evidence ? h2.evidence : null;
  const d2 = h2 && h2.decision ? h2.decision : null;
  const T = thresholdText();
  const act = (a) => `<b class="${a === 'ACCEPT' ? 'good' : (a === 'ABSTAIN' ? 'bad' : 'warn')}">${esc(a)}</b>`;
  const steps = [];
  // 1. initial observations
  if (acq.includes('se_low')) steps.push(['done', 'Initial observations', 'BSE-low ✓ · SE-low ✓']);
  else if (acq.includes('bse_low')) steps.push(['current', 'Initial observations', 'BSE-low ✓ · SE-low next']);
  else steps.push(['current', 'Initial observations', 'nothing acquired yet']);
  // 2. measurement (Stage-1 candidate)
  if (!h1) steps.push(['pending', 'Measurement', 'after SE-low']);
  else if (d1 && d1.action === 'ACCEPT') steps.push(['done', 'Measurement', 'Stage-1 fused fraction']);
  else steps.push(['done', 'Measurement', 'Stage-1 candidate withheld']);
  // 3. reliability
  if (ev1 && isNum(ev1.D_low)) steps.push([ev1.gate_passed === false ? 'flag' : 'done', 'Reliability', `D_low ${fnum(ev1.D_low, 4)} ${ev1.gate_passed === false ? '&gt;' : '≤'} T ${esc(T)}`]);
  else steps.push(['pending', 'Reliability', 'D_low after SE-low']);
  // 4. decision (Stage-1 gate)
  if (d1) steps.push([d1.action === 'ACCEPT' ? 'done' : 'flag', 'Decision', `Stage 1: ${act(d1.action)}`]);
  else steps.push(['pending', 'Decision', 'Stage-1 gate']);
  // 5. additional acquisition
  if (d1 && d1.action === 'ACCEPT') steps.push(['skipped', 'Additional acquisition', 'not needed — BSE-high not acquired']);
  else if (acq.includes('bse_high')) steps.push(['done', 'Additional acquisition', 'BSE-high ✓ acquired']);
  else if (d1 && d1.action === 'REQUEST') steps.push(['current', 'Additional acquisition', 'BSE-high requested']);
  else steps.push(['pending', 'Additional acquisition', 'only if D_low &gt; T']);
  // 6. updated result
  if (d1 && d1.action === 'ACCEPT') steps.push(['done', 'Updated result', `final = Stage 1 ${act('ACCEPT')}`]);
  else if (d2) steps.push([d2.action === 'ACCEPT' ? 'done' : 'flag', 'Updated result', `D_high ${ev2 && isNum(ev2.D_high) ? fnum(ev2.D_high, 4) : 'N/A'} → ${act(d2.action)}`]);
  else steps.push(['pending', 'Updated result', 'Stage-2 gate']);
  const strip = steps.map((s, i) => `<li class="flow-step ${s[0]}"><span class="fs-num">${s[0] === 'done' ? '✓' : (s[0] === 'skipped' ? '–' : i + 1)}</span><span class="fs-txt"><span class="fs-name">${esc(s[1])}</span><span class="fs-detail">${s[2]}</span></span></li>`).join('<li class="flow-arrow" aria-hidden="true">→</li>');
  const chipState = (v) => {
    if (v.status === 'acquired') return ['acq', 'Acquired'];
    if (v.status === 'requested') return ['req', 'Requested'];
    if (!v.in_frozen_v1) return ['na', 'N/A in frozen v1'];
    return ['not', 'Not acquired'];
  };
  let chips = (r.views_status || []).map((v) => { const [c, t] = chipState(v); return `<span class="vs-chip ${c}" title="${esc(v.role_text || '')}">${esc(v.view_label)} · ${t}</span>`; }).join('');
  if (state.evalEnabled && state.evaluation) chips += '<span class="vs-chip retro" title="Reference annotation shown only in Evaluation mode, after the final decision; never fed to the policy">Reference annotation · Retrospective only</span>';
  else chips += '<span class="vs-chip off" title="Reference annotations are hidden in observation mode">Reference · hidden (evaluation off)</span>';
  const final = r.state === 'decided' && r.decision ? `Final: ${act(r.decision.action)}` : (r.state === 'ready' ? 'Ready' : 'In progress');
  host.innerHTML = `<div class="flow-head"><span class="flow-title">Sequential acquisition</span><span class="flow-final">${final} · cost proxy <b>${fcost(r.cost.cumulative_cost_proxy)}</b></span><span class="vs-row" aria-label="View states">${chips}</span></div><ol class="flow-list">${strip}</ol>`;
}

function renderSidebar() {
  const host = $('#sidebar-state'); if (!host) return;
  const m = state.meta; const r = state.replay;
  if (!m) { host.innerHTML = '<div class="sc-title">Session</div><div>No engine metadata.</div>'; return; }
  const roiMeta = state.rois.find((x) => x.roi === state.roi);
  let html = '<div class="sc-title">Current replay</div>';
  if (roiMeta) html += `<div><b>${esc(roiMeta.roi)}</b></div><div>fold held out: ${esc(roiMeta.held_out_fold)}</div><div>SE offset ${fmtOffset(roiMeta.se_offset_pp)} pp</div>`;
  if (r) {
    const d = r.decision;
    html += `<div style="margin-top:6px;">state: <b>${esc(r.state)}</b></div><div>cost proxy: <b>${fcost(r.cost.cumulative_cost_proxy)}</b></div>`;
    if (d) html += `<div>decision: <b class="${d.action === 'ACCEPT' ? 'good' : (d.action === 'ABSTAIN' ? 'bad' : 'warn')}">${esc(d.action)}</b></div>`;
    html += `<div>eval layer: <b>${state.evalEnabled ? 'ON (retrospective)' : (m.evaluation_enabled ? 'off' : 'disabled')}</b></div>`;
  } else html += '<div>loading…</div>';
  html += `<div style="margin-top:6px;">engine rows verified: <b>${esc(m.engine.verification_vs_frozen_rows.matched)}/${esc(m.engine.verification_vs_frozen_rows.checked)}</b></div>`;
  host.innerHTML = html;
}

/* =====================================================================================
 * Dataset tab
 * ===================================================================================== */
function renderDataset() {
  const m = state.meta; const host = $('#dataset-content'); if (!host || !m) return;
  if (!state.rois.length) { host.innerHTML = '<div class="loading-line"><span class="spinner"></span>Loading ROI metadata…</div>'; return; }
  const folds = {}; (m.folds || []).forEach((f) => { folds[f.held_out] = f; });
  let idx = 0;
  const cards = m.dataset.specimens.map((s) => {
    const f = folds[s.specimen] || {};
    const rows = s.rois.map((roiId) => {
      idx += 1;
      const x = state.rois.find((q) => q.roi === roiId); if (!x) return '';
      const cur = state.roi === roiId;
      return `<div class="roi-row ${cur ? 'current' : ''}">
        <div class="roi-idx">${String(idx).padStart(2, '0')}</div>
        <div><div class="roi-name">${esc(x.roi_label)} <span class="tiny muted mono">${esc(x.roi)}</span></div>
          <div class="roi-sub">crop y${x.crop_yxhw[0]}, x${x.crop_yxhw[1]}, ${x.width}×${x.height} px · orig ${x.original_hw[0]}×${x.original_hw[1]} px<br>dwell BSE-low ${x.views.bse_low.dwell_us} µs · SE-low ${x.views.se_low.dwell_us} µs · BSE-high ${x.views.bse_high.dwell_us} µs · SE-high <b>N/A</b> (not in frozen v1)<br>file ids: BSE-low ${x.views.bse_low.file_id}, SE-low ${x.views.se_low.file_id}, BSE-high ${x.views.bse_high.file_id} · step cost BSE-low ${fcost(x.views.bse_low.step_cost_proxy)}, SE-low ${fcost(x.views.se_low.step_cost_proxy)}, BSE-high ${fcost(x.views.bse_high.step_cost_proxy)}</div></div>
        <button type="button" class="btn small ${cur ? 'primary' : ''}" data-open-roi="${esc(x.roi)}">${cur ? 'Open · current' : 'Open in workbench'}</button>
      </div>`;
    }).join('');
    return `<div class="panel spec-card">
      <div class="panel-head"><h3>${esc(s.specimen)}</h3><span class="badge blue">4 ROIs</span></div>
      <div class="spec-meta">Held-out fold when testing this specimen: <b>${esc(s.specimen)}</b> · training specimens: ${esc((f.training_specimens || []).join(', '))}<br>Training-fold SE offset: <b>${fmtOffset(f.se_offset_pp)} pp</b> (${fnum(f.se_offset_fraction, 6)} fraction) · base Otsu polarity: ${esc(Object.entries(f.base_parameters || {}).map(([k, v]) => k + '=' + v.polarity).join(', '))}</div>
      <div class="roi-list">${rows}</div>
    </div>`;
  }).join('');
  host.innerHTML = `<div class="dataset-grid">${cards}</div>
    <div class="panel" style="margin-top:12px;">
      <div class="panel-head"><h2>Dataset &amp; fold provenance</h2><span class="badge grey">read-only</span></div>
      <ul class="about-list">
        <li><b>Data source:</b> <span class="inline-code">${esc(m.dataset.data_dir)}</span> (<span class="inline-code">METRIX_DATA_DIR</span>) — standard starter processed subset, <span class="inline-code">index.json</span> <span class="inline-code">synthetic = ${esc(String(m.dataset.synthetic))}</span>. The workbench never writes to this directory.</li>
        <li><b>Views per ROI:</b> 4 registered acquisitions exist in the processed index (BSE-low, SE-low, BSE-high, SE-high). Frozen METRIX v1 uses only BSE-low, SE-low and (on escalation) BSE-high; <b>SE-high is not implemented in frozen v1</b> and is never displayed or requested.</li>
        <li><b>Folds:</b> specimen-held-out (3 folds × 4 ROIs), exactly as <span class="inline-code">scripts/run_outer.py</span>: the held-out specimen's labels are guarded from fitting; the SE additive offset is fitted on cross-fitted training-specimen records only. Offsets recomputed live by the engine: AsCast held out ${fmtOffset(folds.AsCast.se_offset_pp)} pp; Q980_0h_WC held out ${fmtOffset(folds.Q980_0h_WC.se_offset_pp)} pp; Q980_9h_AC held out ${fmtOffset(folds.Q980_9h_AC.se_offset_pp)} pp.</li>
        <li><b>Scale:</b> processed crops are 1024×1024 px and carry no verified physical scale in this pipeline — pixel dimensions only, no physical scale bar.</li>
        <li><b>Engine verification:</b> live recomputation matched frozen <span class="inline-code">results/v1_outer/rows.csv</span> for ${esc(m.engine.verification_vs_frozen_rows.matched)}/${esc(m.engine.verification_vs_frozen_rows.checked)} ROIs (mismatches: ${esc(m.engine.verification_vs_frozen_rows.mismatches)}).</li>
      </ul>
    </div>`;
}

/* =====================================================================================
 * Benchmark tab (all numbers from /api/benchmark = frozen v1_outer artefacts)
 * ===================================================================================== */
function renderBenchmark() {
  const host = $('#benchmark-content'); if (!host) return;
  const b = state.benchmark;
  if (!b) { host.innerHTML = '<div class="loading-line"><span class="spinner"></span>Loading frozen benchmark artefacts…</div>'; return; }
  if (!b.available) { host.innerHTML = `<div class="disclosure red"><b>Frozen benchmark unavailable.</b> ${esc(b.error || '')}</div>`; return; }
  const k = b.key_checks; const main = b.main_policies; const rc = b.random_equal_cost; const primary = b.primary;
  const F = benchFacts(b);
  const pctOfHigh = (x) => isNum(x) ? Number(x).toFixed(1) + ' %' : 'N/A';

  /* ---------- disclosure banners ---------- */
  const disclosures = `<div class="disclosure"><b>OUTER-TEST EXPOSURE DISCLOSURE.</b> ${esc(b.outer_test_exposure_disclosure)}</div>
    <div class="disclosure red"><b>RETROSPECTIVE COMPARISON WITH UNEQUAL COVERAGE.</b> METRIX_adaptive accepts <b>${F.nAcc}/${F.nRois} ROIs (${F.cov})</b>; the deterministic controls and the equal-cost random comparator accept <b>${F.ctrlAcc}/${F.ctrlRois} (${F.ctrlCov})</b>. Accepted-only macro MAE is computed over accepted ROIs only and is <b>not</b> directly comparable at face value across different coverages: all-region candidate MAE is <b>${F.allMae} pp</b> for METRIX_adaptive (vs accepted-only ${F.primMae} pp at coverage ${F.cov}) and ${F.randMean} pp for equal-cost random at coverage ${F.randCovShort}. Per-specimen results are shown alongside. Equal-cost random is matched on total cost proxy only — <b>NOT matched on coverage</b>.</div>`;

  /* ---------- KPI cards ---------- */
  const kpis = `<div class="kpi-grid">
    <div class="kpi primary-kpi"><div class="label">Accepted-only macro MAE</div><div class="value good">${F.primMae} <span class="small muted">pp</span></div><div class="sub">METRIX_adaptive · per-specimen mean over accepted ROIs, then macro over ${(F.p.per_specimen || []).length} specimens · ${F.nAcc} accepted of ${F.nRois} at coverage ${F.cov} (unequal coverage — see all-region MAE)</div></div>
    <div class="kpi"><div class="label">All-region candidate MAE</div><div class="value">${F.allMae} <span class="small muted">pp</span></div><div class="sub">all ${F.nRois} ROIs · ${F.nAbst} abstained ROI scored on its withheld Stage-2 candidate (counterfactual, not an accepted measurement)</div></div>
    <div class="kpi"><div class="label">Pooled accepted MAE</div><div class="value">${F.poolMae} <span class="small muted">pp</span></div><div class="sub">mean over the ${F.nAcc} accepted ROIs pooled (not macro) · differs from macro ${F.primMae} pp because specimens contribute different accepted counts</div></div>
    <div class="kpi"><div class="label">Coverage</div><div class="value">${F.cov}</div><div class="sub">${F.nAcc} accepted / ${F.nRois} ROIs · ${F.nAbst} abstained (${esc(F.abst.map((r) => r.roi).join(', ') || 'none')}) · controls ${F.ctrlCov}</div></div>
    <div class="kpi"><div class="label">Wrong-stop / all ROIs</div><div class="value">${F.wrongAll}</div><div class="sub">macro over specimens of wrong accepted / all ROIs · ${F.wrongPooled} wrong of ${F.nRois} (pooled)</div></div>
    <div class="kpi"><div class="label">Wrong-stop / accepted</div><div class="value">${F.wrongAcc}</div><div class="sub">macro over specimens of wrong accepted / accepted (${esc(F.specCounts)}) · tolerance ${fnum(b.tolerance_pp, 1)} pp</div></div>
    <div class="kpi"><div class="label">Accepted IoU (macro)</div><div class="value">${F.primIou}</div><div class="sub">BSE mask of stopping stage vs approximate reference annotations</div></div>
    <div class="kpi"><div class="label">Total cost proxy (${F.nRois} ROIs)</div><div class="value">${fint(k.total_cost_proxy_all_rois)}</div><div class="sub">${pctOfHigh(primary.percent_of_always_high_cost)} of always-high (${fint(main.find((p) => p.policy === 'METRIX_fixed_high').total_cost_proxy_all_rois)}) · dwell-based proxy, not time or dose</div></div>
  </div>`;

  /* ---------- policy table ---------- */
  const polRow = (p) => {
    const cls = p.is_primary ? 'hl' : '';
    const iou = isNum(p.accepted_iou_macro) ? fnum(p.accepted_iou_macro, 3) : 'N/A';
    return `<tr class="${cls}">
      <td><b>${esc(p.policy)}</b>${p.is_primary ? ' <span class="badge green">primary</span>' : ''}<br><span class="tiny muted">${esc(p.role)}</span></td>
      <td class="num">${fnum(p.coverage, 4)} <span class="muted">(${p.n_accepted}/${p.n_rois})</span></td>
      <td class="num"><b>${fnum(p.accepted_mae_macro_pp, 2)}</b></td>
      <td class="num">${isNum(p.accepted_mae_pooled_pp) ? fnum(p.accepted_mae_pooled_pp, 2) : 'N/A'}</td>
      <td class="num">${fnum(p.all_region_mae_macro_pp, 2)}</td>
      <td class="num">${iou}</td>
      <td class="num">${fnum(p.wrong_stop_fraction_of_all, 3)}</td>
      <td class="num">${fnum(p.wrong_stop_fraction_of_accepted, 3)}</td>
      <td class="num">${fint(p.total_cost_proxy_all_rois)}</td>
      <td class="num">${pctOfHigh(p.percent_of_always_high_cost)}</td>
    </tr>`;
  };
  const randomRow = `<tr>
      <td><b>Equal-cost random escalation (20 seeds)</b><br><span class="tiny muted">Same per-fold escalation count as METRIX_adaptive (1 total), always accept. Matched on total cost proxy only — NOT matched on coverage.</span></td>
      <td class="num">${fnum(rc.coverage.mean, 2)} ± ${fnum(rc.coverage.sd, 2)} <span class="muted">(${F.nRois}/${F.nRois} accepted)</span></td>
      <td class="num"><b>${fnum(rc.accepted_mae_macro_pp.mean, 2)} ± ${fnum(rc.accepted_mae_macro_pp.sd, 2)}</b></td>
      <td class="num">N/A <span class="tiny muted">(per-seed pooled not stored)</span></td>
      <td class="num">${fnum(rc.accepted_mae_macro_pp.mean, 2)} ± ${fnum(rc.accepted_mae_macro_pp.sd, 2)} <span class="tiny muted">(cov 1.00)</span></td>
      <td class="num">${fnum(rc.accepted_iou_macro.mean, 3)} ± ${fnum(rc.accepted_iou_macro.sd, 3)}</td>
      <td class="num">${fnum(rc.wrong_stop_fraction_of_all.mean, 3)}</td>
      <td class="num">${fnum(rc.wrong_stop_fraction_of_accepted.mean, 3)}</td>
      <td class="num">${fint(rc.total_cost_proxy_all_rois.mean)} <span class="tiny muted">(sd ${fnum(rc.total_cost_proxy_all_rois.sd, 2)})</span></td>
      <td class="num">${pctOfHigh(rc.percent_of_always_high_cost)}</td>
    </tr>`;
  const policyTable = `<div class="panel" id="bench-policy">
    <div class="panel-head"><h2>Policy comparison — frozen v1_outer</h2><span class="badge grey">source: policies_summary.csv + rows.csv</span></div>
    <div class="table-wrap"><table class="data" id="policy-table">
      <thead><tr><th>Policy</th><th class="num">Coverage (acc / all)</th><th class="num">Accepted-only macro MAE (pp)</th><th class="num">Pooled accepted MAE (pp)</th><th class="num">All-region candidate MAE (pp)</th><th class="num">Accepted IoU (macro)</th><th class="num">Wrong / all</th><th class="num">Wrong / accepted</th><th class="num">Total cost proxy</th><th class="num">% of high cost</th></tr></thead>
      <tbody>${main.map(polRow).join('')}${randomRow}</tbody>
    </table></div>
    <p class="trace-note" style="margin-top:8px;margin-bottom:0;"><b>Metric definitions.</b> Accepted-only macro MAE = mean over specimens of (mean |error| over accepted ROIs in that specimen), then macro-averaged over the 3 specimens (matches policies_summary.csv <span class="mono">mae_pp</span>). Pooled accepted MAE = mean over all accepted ROIs pooled (computed from rows.csv; differs from macro because AsCast has 3 accepted ROIs while the other specimens have 4). All-region candidate MAE = mean |error| over all 12 ROIs using each ROI's stored candidate prediction; for the 1 ABSTAINED ROI this is the withheld Stage-2 candidate error (counterfactual — <b>not</b> an accepted-measurement metric). Wrong-stop uses the 5 pp tolerance and is reported with both denominators. Total cost proxy = Σ over 12 ROIs of dwell_s × 10⁶ × pixel_count over distinct requested views. ${esc(b.all_region_mae_note)}</p>
  </div>`;

  /* ---------- charts ---------- */
  const charts = `<div class="charts-grid" id="bench-charts">
    <div class="panel chart-card">${svgMaeChart(b)}</div>
    <div class="panel chart-card">${svgCoverageChart(b)}</div>
    <div class="panel chart-card">${svgCostChart(b)}</div>
  </div>`;

  /* ---------- per-specimen ---------- */
  const selectable = main.map((p) => p.policy);
  if (!selectable.includes(state.benchPolicy)) state.benchPolicy = 'METRIX_adaptive';
  const pol = main.find((p) => p.policy === state.benchPolicy) || primary;
  const psRows = (pol.per_specimen || []).map((s) => `<tr>
      <td><b>${esc(s.specimen)}</b></td><td class="num">${s.n_accepted}/${s.n_rois} (${fnum(s.coverage, 2)})</td>
      <td class="num">${fnum(s.accepted_mae_pp, 2)}</td><td class="num">${fnum(s.all_region_mae_pp, 2)}</td>
      <td class="num">${isNum(s.accepted_iou) ? fnum(s.accepted_iou, 3) : 'N/A'}</td>
      <td class="num">${fnum(s.wrong_stop_fraction_of_all, 3)}</td><td class="num">${isNum(s.wrong_stop_fraction_of_accepted) ? fnum(s.wrong_stop_fraction_of_accepted, 3) : 'N/A'}</td>
      <td class="num">${fcost(s.mean_cost_proxy_per_roi)}</td><td class="num">${fint(s.total_cost_proxy)}</td></tr>`).join('');
  const macro = `<tr class="hl"><td><b>Macro over specimens</b></td><td class="num">${fnum(pol.coverage, 4)} (${pol.n_accepted}/${pol.n_rois})</td><td class="num">${fnum(pol.accepted_mae_macro_pp, 2)}</td><td class="num">${fnum(pol.all_region_mae_macro_pp, 2)}</td><td class="num">${isNum(pol.accepted_iou_macro) ? fnum(pol.accepted_iou_macro, 3) : 'N/A'}</td><td class="num">${fnum(pol.wrong_stop_fraction_of_all, 3)}</td><td class="num">${fnum(pol.wrong_stop_fraction_of_accepted, 3)}</td><td class="num">${fcost(pol.mean_cost_proxy_per_roi)}</td><td class="num">${fint(pol.total_cost_proxy_all_rois)}</td></tr>`;
  const perSpecimen = `<div class="panel" id="bench-per-specimen">
    <div class="panel-head"><h2>Per-specimen results <span class="sub">specimen-held-out folds · always report per-specimen</span></h2><span class="badge grey">source: rows.csv</span></div>
    <div class="policy-switch">${selectable.map((name) => `<button type="button" class="chip ${name === state.benchPolicy ? 'active' : ''}" data-bench-policy="${esc(name)}">${esc((main.find((p) => p.policy === name) || {}).short_label || name)}</button>`).join('')}</div>
    <div class="table-wrap"><table class="data" id="per-specimen-table">
      <thead><tr><th>Specimen (held-out fold)</th><th class="num">Coverage</th><th class="num">Accepted-only MAE (pp)</th><th class="num">All-region candidate MAE (pp)</th><th class="num">Accepted IoU</th><th class="num">Wrong / all</th><th class="num">Wrong / accepted</th><th class="num">Mean cost proxy / ROI</th><th class="num">Total cost proxy (4 ROIs)</th></tr></thead>
      <tbody>${psRows}${macro}</tbody>
    </table></div>
    <p class="trace-note" style="margin-top:8px;margin-bottom:0;">Selected policy: <b>${esc(pol.policy)}</b>. Per-specimen costs are computed from rows.csv (summary.json stores the per-ROI mean cost in its <span class="mono">per_specimen[].cost_proxy</span> field; total = ${F.nRois && F.p.per_specimen ? F.p.per_specimen[0].n_rois : 'n'} × mean). ${F.belowCov.length ? esc(F.belowCov.map((s) => `${s.specimen} coverage is ${fnum(s.coverage, 2)} (${s.n_accepted}/${s.n_rois} accepted)`).join('; ')) + ' — one ROI moves coverage by ' + F.step + ' pp.' : 'All specimens have full coverage for this policy.'}</p>
  </div>`;

  /* ---------- threshold + budget tables ---------- */
  const thRows = b.threshold_sensitivity.map((t) => `<tr class="${t.primary ? 'hl' : ''}">
      <td class="num"><b>${t.threshold.toFixed(2)}</b>${t.primary ? ' <span class="good">★</span>' : ''}</td>
      <td class="num">${fnum(t.coverage, 3)} (${fnum(t.coverage * 12, 0)}/12)</td>
      <td class="num"><b>${fnum(t.accepted_mae_macro_pp, 2)}</b></td>
      <td class="num">${fnum(t.wrong_stop_fraction_of_all, 3)}</td><td class="num">${fnum(t.wrong_stop_fraction_of_accepted, 3)}</td>
      <td class="num">${t.escalated_rois}</td><td class="num">${fint(t.total_cost_proxy_all_rois)}</td></tr>`).join('');
  const rbRows = b.random_budget_sweep.map((r) => `<tr><td class="num"><b>k = ${r.k_per_fold}</b></td><td class="num">${fnum(r.escalated_rois_mean, 1)} of 12</td><td class="num">${fnum(r.coverage_mean, 2)}</td><td class="num"><b>${fnum(r.accepted_mae_macro_mean_pp, 2)}</b></td><td class="num">${fnum(r.wrong_stop_fraction_of_all_mean, 3)}</td><td class="num">${fint(r.total_cost_proxy_mean)}</td></tr>`).join('');
  const tables = `<div class="bench-split">
    <div class="panel">
      <div class="panel-head"><h2>Threshold sensitivity — post-hoc, all thresholds reported <span class="sub">★ = frozen primary T = ${F.threshold}</span></h2><span class="badge grey">budget_sweep.csv</span></div>
      <div class="table-wrap"><table class="data" id="threshold-table">
        <thead><tr><th class="num">T</th><th class="num">Coverage</th><th class="num">Acc. macro MAE (pp)</th><th class="num">Wrong / all</th><th class="num">Wrong / acc.</th><th class="num">Escalated</th><th class="num">Total cost proxy</th></tr></thead>
        <tbody>${thRows}</tbody></table></div>
      <p class="trace-note" style="margin-top:8px;margin-bottom:0;">Accepted macro MAE = macro over specimens of accepted-only MAE (matches policies_summary.csv <span class="mono">mae_pp</span>); pooled accepted MAE per threshold (budget_sweep.csv <span class="mono">mae_pp</span>, T = ${F.tMin} → ${F.tMax}): ${b.threshold_sensitivity.map((t) => fnum(t.accepted_mae_pooled_pp, 2)).join(', ')} pp. Frozen primary T = ${F.threshold} (★) was chosen on training-only inner validation before the frozen outer run; all thresholds ${F.tMin}–${F.tMax} are reported; the workbench never retunes T. The ${esc(F.plateauText)} rows are identical because the escalated ROI set is unchanged (${isNum(F.primTp.escalated_rois) ? F.primTp.escalated_rois : '—'} escalated ROI at each of those thresholds).</p>
    </div>
    <div class="panel">
      <div class="panel-head"><h2>Random budget sweep — k random upgrades per fold</h2><span class="badge grey">20 seeds each · always accept</span></div>
      <div class="table-wrap"><table class="data" id="budget-table">
        <thead><tr><th class="num">k / fold</th><th class="num">Escalated ROIs</th><th class="num">Coverage</th><th class="num">Accepted macro MAE (pp)</th><th class="num">Wrong / all</th><th class="num">Total cost proxy</th></tr></thead>
        <tbody>${rbRows}</tbody></table></div>
      <p class="trace-note" style="margin-top:8px;margin-bottom:0;">Means over 20 seeds (seeds 0–19) of random escalation of k ROIs per held-out fold (4 ROIs/fold; 12 ROIs total), predictions = Stage-1 fusion for non-escalated and Stage-2 fusion for escalated ROIs, always accepted (coverage 1.00). Per-seed IoU / wrong-accepted values are in the frozen CSVs. This sweep is different from the equal-cost comparator above, which matches METRIX_adaptive's realised escalation count (k = 1 in total, in the AsCast fold).</p>
    </div>
  </div>`;

  /* ---------- per-ROI primary rows ---------- */
  const roiRows = (b.primary_roi_rows || []).map((r) => {
    const bad = !r.accepted || r.wrong_stop;
    return `<tr class="${!r.accepted ? 'abstain' : (r.wrong_stop ? 'abstain' : '')}">
      <td class="mono tiny"><b>${esc(r.roi)}</b></td>
      <td><span class="badge ${r.accepted ? 'green' : 'red'}">${r.accepted ? 'ACCEPT' : 'ABSTAIN'}</span> <span class="mono tiny">${esc(r.reason)}</span></td>
      <td class="num">${fpct(r.prediction_fraction)}${r.accepted ? '' : ' <span class="tiny warn">counterfactual<br>candidate</span>'}</td>
      <td class="num">${fpct(r.reference_fraction)}</td><td class="num"><b>${fnum(r.error_pp, 2)}</b> <span class="tiny muted">(${r.signed_error_pp >= 0 ? '+' : '−'}${fnum(Math.abs(r.signed_error_pp), 2)})</span></td>
      <td>${r.accepted ? (r.wrong_stop ? '<span class="badge red">wrong stop</span>' : '<span class="badge green">accurate</span>') : '<span class="badge blue">no measurement</span>'}</td>
      <td class="num">${fnum(r.iou, 3)}</td><td class="num">${fnum(r.mask_risk_low_se, 4)}</td><td class="num">${isNum(r.mask_risk_high_se) ? fnum(r.mask_risk_high_se, 4) : 'N/A'}</td><td class="num">${fint(r.cost_proxy)}</td>
      <td class="tiny">${esc(r.outcome)}</td></tr>`;
  }).join('');
  const roiTable = `<div class="panel" id="bench-roi">
    <div class="panel-head"><h2>Per-ROI frozen rows — METRIX_adaptive (T = ${F.threshold}) <span class="sub">retrospective evaluation-only data</span></h2><span class="badge amber">evaluation only</span></div>
    <div class="table-wrap"><table class="data" id="roi-table">
      <thead><tr><th>ROI (specimen prefix)</th><th>Decision · engine reason code</th><th class="num">Candidate / accepted fraction</th><th class="num">Reference fraction (eval only)</th><th class="num">|Error| pp (signed)</th><th>Wrong stop</th><th class="num">IoU</th><th class="num">D_low</th><th class="num">D_high</th><th class="num">Cost proxy</th><th>Outcome (retrospective)</th></tr></thead>
      <tbody>${roiRows}</tbody></table></div>
    <p class="trace-note" style="margin-top:8px;margin-bottom:0;">Reference fractions and errors are evaluation-only values from frozen rows.csv (starter approximate annotations). For the ABSTAINED ROI(s): ${esc(F.abstText)} — the stored candidate is scored counterfactually and is <b>not</b> an accepted measurement. These retrospective columns are shown only in this Benchmark tab (evaluation-only) and are never part of any replay/observation-state payload or panel.</p>
  </div>`;

  /* ---------- cross-check, files, disclosures, supplementary ---------- */
  const cc = b.crosscheck; const tc = b.threshold_crosscheck;
  const files = (b.files || []).map((f) => f.available
    ? `<div class="file-item"><a href="${esc(f.url)}" target="_blank" rel="noopener">${esc(f.name)}</a><span class="fs">${humanBytes(f.bytes)} · ${esc(shortSha(f.sha256))}</span></div>`
    : `<div class="file-item"><span class="muted">${esc(f.name)}</span><span class="fs">missing</span></div>`).join('');
  const foot = `<div class="bench-split" id="bench-footer">
    <div class="panel">
      <div class="panel-head"><h2>Cross-checks computed by the workbench</h2><span class="badge ${cc.policies_summary_vs_rows_consistent && cc.summary_json_vs_rows_consistent && tc.consistent ? 'green' : 'red'}">${cc.policies_summary_vs_rows_consistent && cc.summary_json_vs_rows_consistent && tc.consistent ? 'consistent' : 'mismatch'}</span></div>
      <div class="checkline">
        <div>policies_summary.csv vs rows.csv recomputation: <b class="${cc.policies_summary_vs_rows_consistent ? 'good' : 'bad'}">${cc.policies_summary_vs_rows_consistent ? '✓ consistent' : '✗ mismatch'} (${cc.policies_summary_mismatches.length} mismatches)</b></div>
        <div>summary.json vs rows.csv recomputation: <b class="${cc.summary_json_vs_rows_consistent ? 'good' : 'bad'}">${cc.summary_json_vs_rows_consistent ? '✓ consistent' : '✗ mismatch'} (${cc.summary_json_mismatches.length} mismatches)</b></div>
        <div>threshold sweep vs threshold_sensitivity_rows.csv &amp; policies_summary.csv: <b class="${tc.consistent ? 'good' : 'bad'}">${tc.consistent ? '✓ consistent' : '✗ mismatch'} (${tc.mismatches.length} mismatches)</b></div>
        <div style="margin-top:6px;">${esc(cc.note)}</div>
        <div style="margin-top:6px;">Frozen config: <span class="mono">${esc(JSON.stringify(b.config))}</span> · tolerance ${fnum(b.tolerance_pp, 1)} pp · seeds ${esc((b.random_seeds || []).join(', '))} · threshold grid ${esc((b.threshold_grid || []).map((x) => Number(x).toFixed(2)).join(', '))}</div>
        <div style="margin-top:6px;"><b>Folds (recomputed offsets in frozen summary):</b> ${(b.folds || []).map((f) => `${esc(f.held_out_specimen)} held out: ${fmtOffset(f.se_offset_pp)} pp, train = ${esc(f.training_specimens.join(' + '))}`).join(' · ')}</div>
        <div style="margin-top:6px;"><b>Cost definition:</b> ${esc(b.cost_formula)}. ${esc(b.cost_units || '')}. ${esc(b.cost_note)}</div>
      </div>
    </div>
    <div class="panel">
      <div class="panel-head"><h2>Frozen source artefacts (read-only)</h2><span class="badge grey">results/v1_outer</span></div>
      <div class="file-list">${files}</div>
      <div class="disclosure blue" style="margin-top:10px;"><b>Supplementary analyses (S01):</b> supplementary/post-hoc results produced by the science session (e.g. calibration diagnostics, region error decomposition, specimen bias) are <b>not exposed here yet</b> — they remain frozen-v1-separate material pending MTC/S01 validation confirmation. This Benchmark tab shows frozen v1_outer only and never mixes in unvalidated in-progress files.</div>
      <ul class="about-list" style="margin-top:9px;">${(b.cautions || []).map((c) => `<li>${esc(c)}</li>`).join('')}</ul>
    </div>
  </div>`;

  host.innerHTML = `<div style="display:flex;flex-direction:column;gap:12px;">${disclosures}${kpis}${policyTable}${charts}${perSpecimen}${tables}${roiTable}${foot}</div>`;
}

/* ---------- SVG chart builders (every label/number is derived from the /api/benchmark payload) ---------- */
function svgText(x, y, text, opts = {}) {
  const { size = 10.5, anchor = 'start', fill = '#c9d8ee', weight = 500 } = opts;
  return `<text x="${x.toFixed(1)}" y="${y.toFixed(1)}" font-size="${size}" text-anchor="${anchor}" fill="${fill}" font-weight="${weight}">${esc(text)}</text>`;
}

function svgMaeChart(b) {
  const F = benchFacts(b);
  const W = 580, H = 330, L = 148, R = 492, T = 16, rowH = 27;
  const items = b.main_policies.map((p) => ({
    label: p.short_label, value: p.accepted_mae_macro_pp, sd: null, cov: p.coverage,
    color: p.is_primary ? '#22c55e' : (p.policy === 'METRIX_pair' || p.policy === 'METRIX_se_calibrated' || p.policy === 'METRIX_high_pair' ? '#38bdf8' : '#64748b'),
    primary: p.is_primary,
  }));
  const rc = F.rc;
  items.push({ label: 'Equal-cost random', value: rc.accepted_mae_macro_pp.mean, sd: rc.accepted_mae_macro_pp.sd, cov: rc.coverage.mean, color: '#f59e0b', primary: false });
  const xmax = 18;
  const x = (v) => L + (v / xmax) * (R - L);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Accepted-only macro MAE by policy">`;
  s += svgText(0, 12, 'Accepted-only macro MAE by policy (pp, lower is better)', { size: 12.5, weight: 700, fill: '#e2ecfb' });
  for (let v = 0; v <= 15; v += 5) {
    s += `<line x1="${x(v)}" y1="${T + 8}" x2="${x(v)}" y2="${H - 38}" stroke="#1c2c48" stroke-width="1"/>`;
    s += svgText(x(v), H - 24, String(v), { anchor: 'middle', fill: '#7286a5', size: 10.5 });
  }
  s += svgText(R + 12, T + 6, 'coverage', { fill: '#7286a5', size: 9.6, weight: 700 });
  items.forEach((it, i) => {
    const y = T + 18 + i * rowH;
    s += svgText(L - 8, y + 11, it.label, { anchor: 'end', fill: it.primary ? '#bbf7d0' : '#c9d8ee', weight: it.primary ? 700 : 500, size: 10.6 });
    s += `<rect x="${L}" y="${y}" width="${Math.max(1, x(it.value) - L).toFixed(1)}" height="16" rx="3" fill="${it.color}" opacity="${it.primary ? 1 : 0.86}"/>`;
    const valTxt = it.sd !== null ? `${it.value.toFixed(2)} ± ${it.sd.toFixed(2)} pp` : `${it.value.toFixed(2)} pp`;
    s += svgText(x(it.value) + 5, y + 12, valTxt, { weight: 700, fill: it.primary ? '#86efac' : '#e2ecfb', size: 10.6 });
    s += svgText(R + 14, y + 12, it.cov.toFixed(2), { fill: it.primary ? '#86efac' : '#93a4bf', size: 10.2, weight: it.primary ? 700 : 500 });
  });
  s += svgText(0, H - 7, `Accepted-only macro MAE. Unequal coverage: adaptive ${F.covShort} (${F.nAcc}/${F.nRois}) vs controls ${F.ctrlCov} (${F.ctrlAcc}/${F.ctrlRois}); random ${F.randN}-seed mean ± sd.`, { fill: '#93a4bf', size: 9.1 });
  s += '</svg>';
  return `<h3>Measurement error by policy</h3><div class="chart-sub">Frozen v1_outer · accepted-only macro MAE in percentage points · lower is better · coverage shown per bar; accepted-only MAE is not comparable across coverages (all-region MAE in chart 2 and table).</div>${s}<div class="legend"><span><i style="background:#22c55e"></i>primary T=${F.threshold}</span><span><i style="background:#38bdf8"></i>pair / SE-detector controls</span><span><i style="background:#64748b"></i>fixed / training-mean controls</span><span><i style="background:#f59e0b"></i>equal-cost random (${F.randN} seeds)</span></div>`;
}

function svgCoverageChart(b) {
  const F = benchFacts(b);
  const W = 580, H = 376, L = 48, R = 548, T = 38, B = 276;
  const xmin = 0.15, xmax = 1.08, ymin = 0, ymax = 13.5;
  const x = (v) => L + (v - xmin) / (xmax - xmin) * (R - L);
  const y = (v) => B - (v - ymin) / (ymax - ymin) * (B - T);
  const ts = b.threshold_sensitivity;
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Threshold sweep: accepted-only and all-region MAE versus coverage">`;
  s += svgText(0, 12, 'Coverage & error: accepted-only vs all-region MAE', { size: 12.5, weight: 700, fill: '#e2ecfb' });
  for (let v = 0; v <= 12; v += 3) {
    s += `<line x1="${L}" y1="${y(v)}" x2="${R}" y2="${y(v)}" stroke="#1c2c48" stroke-width="1"/>`;
    s += svgText(L - 6, y(v) + 3.5, String(v), { anchor: 'end', fill: '#7286a5', size: 10 });
  }
  for (let c = 0.2; c <= 1.001; c += 0.2) {
    s += `<line x1="${x(c)}" y1="${T}" x2="${x(c)}" y2="${B}" stroke="#16243d" stroke-width="1" stroke-dasharray="2 3"/>`;
    s += svgText(x(c), B + 15, c.toFixed(1), { anchor: 'middle', fill: '#7286a5', size: 10 });
  }
  s += svgText((L + R) / 2, B + 34, 'Coverage = accepted ROIs / all ROIs (macro over specimens)', { anchor: 'middle', fill: '#93a4bf', size: 10 });
  s += `<text x="13" y="${(T + B) / 2}" transform="rotate(-90 13 ${(T + B) / 2})" font-size="10" text-anchor="middle" fill="#93a4bf">Macro MAE (pp)</text>`;
  // threshold path: accepted-only macro MAE vs coverage
  const pts = ts.map((t) => ({ x: x(t.coverage), y: y(t.accepted_mae_macro_pp), t }));
  s += `<polyline fill="none" stroke="#38bdf8" stroke-width="2.2" points="${pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ')}"/>`;
  const labelled = new Set([0.5, 0.55, 0.6, 0.65]);
  pts.forEach((p) => {
    const primary = p.t.primary;
    const isMax = p.t.threshold === F.tMax;
    if (!primary && !labelled.has(p.t.threshold) && !isMax) return;
    s += `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${primary ? 6.5 : 3.6}" fill="${primary ? '#22c55e' : '#0f1a2e'}" stroke="${primary ? '#bbf7d0' : (isMax ? '#f59e0b' : '#38bdf8')}" stroke-width="${primary ? 2 : 1.6}"/>`;
    if (labelled.has(p.t.threshold)) {
      const dy = p.t.threshold === 0.55 ? -8 : -10;
      s += svgText(p.x, p.y + dy, `T=${p.t.threshold.toFixed(2)}`, { anchor: 'middle', fill: '#bae6fd', size: 10, weight: 600 });
    }
  });
  const prim = pts.find((p) => p.t.primary) || { x: x(F.p.coverage), y: y(F.p.accepted_mae_macro_pp) };
  const allP = { x: x(F.p.coverage), y: y(F.p.all_region_mae_macro_pp) };
  // same-coverage all-region candidate MAE point (abstained ROI scored on withheld candidate)
  s += `<line x1="${allP.x.toFixed(1)}" y1="${(allP.y + 7).toFixed(1)}" x2="${prim.x.toFixed(1)}" y2="${(prim.y - 8).toFixed(1)}" stroke="#2dd4bf" stroke-width="1.5" stroke-dasharray="3 3"/>`;
  s += `<rect x="${(allP.x - 5).toFixed(1)}" y="${(allP.y - 5).toFixed(1)}" width="10" height="10" transform="rotate(45 ${allP.x.toFixed(1)} ${allP.y.toFixed(1)})" fill="#0f1a2e" stroke="#2dd4bf" stroke-width="2"/>`;
  s += `<line x1="${(allP.x - 6).toFixed(1)}" y1="${(allP.y - 2).toFixed(1)}" x2="${(allP.x - 14).toFixed(1)}" y2="${(allP.y - 8).toFixed(1)}" stroke="#2dd4bf" stroke-width="1"/>`;
  s += svgText(allP.x - 16, allP.y - 10, 'all-region candidate MAE', { anchor: 'end', fill: '#5eead4', size: 9.6, weight: 700 });
  s += svgText(allP.x - 16, allP.y + 2, `${F.allMae} pp · cov ${F.cov}`, { anchor: 'end', fill: '#5eead4', size: 9.6 });
  // primary accepted-only label block (below-left of the green point)
  s += `<line x1="${(prim.x - 5).toFixed(1)}" y1="${(prim.y + 8).toFixed(1)}" x2="${(prim.x - 24).toFixed(1)}" y2="${(prim.y + 20).toFixed(1)}" stroke="#22c55e" stroke-width="1"/>`;
  const bx = prim.x - 30, by = prim.y + 24;
  s += svgText(bx, by, `${F.plateauText} (primary)`, { anchor: 'end', fill: '#86efac', size: 10.5, weight: 700 });
  s += svgText(bx, by + 12, `accepted-only ${F.primMae} pp · coverage ${F.cov}`, { anchor: 'end', fill: '#86efac', size: 9.8 });
  s += svgText(bx, by + 24, `all-region ${F.allMae} pp at the same coverage ${F.cov}`, { anchor: 'end', fill: '#5eead4', size: 9.8, weight: 600 });
  s += svgText(bx, by + 36, `vs equal-cost random ${F.randMean} pp at coverage ${F.randCovShort}`, { anchor: 'end', fill: '#fcd34d', size: 9.8, weight: 600 });
  // full-coverage controls annotation block (top-left of plot, empty region)
  let ay = T + 12;
  s += svgText(L + 6, ay, `Full-coverage controls & random (coverage ${F.ctrlCov} ≠ adaptive ${F.cov}):`, { fill: '#93a4bf', size: 9.8, weight: 700 });
  ay += 13;
  s += `<circle cx="${L + 10}" cy="${ay - 3}" r="3.3" fill="#38bdf8"/>`;
  s += svgText(L + 18, ay, `Pair (low+SE) ${F.pairMae} pp (= endpoint at T=${F.tMax})`, { fill: '#bae6fd', size: 9.6 });
  ay += 13;
  s += `<circle cx="${L + 10}" cy="${ay - 3}" r="3.3" fill="#f59e0b"/>`;
  s += svgText(L + 18, ay, `Equal-cost random ${F.randMean} ± ${F.randSd} pp (${F.randN} seeds)`, { fill: '#fcd34d', size: 9.6 });
  ay += 13;
  s += `<circle cx="${L + 10}" cy="${ay - 3}" r="3.3" fill="#38bdf8"/>`;
  s += svgText(L + 18, ay, `High pair ${F.highPairMae} pp`, { fill: '#bae6fd', size: 9.6 });
  // full-coverage points (pair ≈ T max endpoint, equal-cost random mean slightly left, high pair below)
  const rx = x(1.0);
  s += `<circle cx="${(rx - 3).toFixed(1)}" cy="${y(F.rc.accepted_mae_macro_pp.mean).toFixed(1)}" r="3.4" fill="#f59e0b"/>`;
  s += `<circle cx="${(rx + 3).toFixed(1)}" cy="${y(F.pair.accepted_mae_macro_pp).toFixed(1)}" r="3.6" fill="#38bdf8"/>`;
  s += `<circle cx="${rx.toFixed(1)}" cy="${y(F.highPair.accepted_mae_macro_pp).toFixed(1)}" r="3.8" fill="#38bdf8"/>`;
  s += svgText(0, H - 32, `Accepted-only MAE = accepted ROIs only. All-region MAE = all ${F.nRois} ROIs (the abstained ROI is scored on its withheld Stage-2 candidate).`, { fill: '#93a4bf', size: 9.3 });
  s += svgText(0, H - 19, `UNEQUAL COVERAGE: METRIX_adaptive ${F.cov} (${F.nAcc}/${F.nRois}) vs full-coverage controls / equal-cost random ${F.ctrlCov} (${F.ctrlAcc}/${F.ctrlRois}).`, { fill: '#fcd34d', size: 9.5, weight: 700 });
  s += svgText(0, H - 6, 'Accepted-only MAE is not comparable across coverages; adaptive abstains on the worst ROI, so its all-region MAE is shown alongside.', { fill: '#93a4bf', size: 9.3 });
  s += '</svg>';
  return `<h3>Error–coverage operating curve</h3><div class="chart-sub">METRIX_adaptive threshold sweep (accepted-only) with its all-region candidate MAE at the same coverage, vs full-coverage controls · retrospective; T unchanged in the workbench.</div>${s}<div class="legend"><span><i style="background:#22c55e"></i>adaptive accepted-only (primary T=${F.threshold})</span><span><i style="background:#2dd4bf;border-radius:1px;transform:rotate(45deg)"></i>adaptive all-region candidate MAE (cov ${F.cov})</span><span><i style="background:#f59e0b"></i>equal-cost random mean (cov ${F.randCovShort})</span><span><i style="background:#38bdf8"></i>fixed controls at cov ${F.ctrlCov}</span></div>`;
}

function svgCostChart(b) {
  const F = benchFacts(b);
  const W = 580, H = 348, L = 46, R = 560, T = 38, B = 278;
  const cmin = Math.log10(4.2e6), cmax = Math.log10(2.0e8), ymin = 0, ymax = 16.5;
  const x = (c) => L + (Math.log10(c) - cmin) / (cmax - cmin) * (R - L);
  const y = (v) => B - (v - ymin) / (ymax - ymin) * (B - T);
  const ts = b.threshold_sensitivity.slice().sort((a, c) => c.threshold - a.threshold); // T max -> min: cost increases
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Error versus cumulative cost proxy">`;
  s += svgText(0, 12, 'Error vs cumulative observation cost (proxy, log scale)', { size: 12.5, weight: 700, fill: '#e2ecfb' });
  for (let v = 0; v <= 15; v += 3) {
    s += `<line x1="${L}" y1="${y(v)}" x2="${R}" y2="${y(v)}" stroke="#1c2c48" stroke-width="1"/>`;
    s += svgText(L - 6, y(v) + 3.5, String(v), { anchor: 'end', fill: '#7286a5', size: 10 });
  }
  [5e6, 1e7, 2e7, 5e7, 1e8, 2e8].forEach((c) => {
    s += `<line x1="${x(c)}" y1="${T}" x2="${x(c)}" y2="${B}" stroke="#16243d" stroke-width="1" stroke-dasharray="2 3"/>`;
    s += svgText(x(c), B + 15, (c / 1e6).toFixed(0) + 'M', { anchor: 'middle', fill: '#7286a5', size: 10 });
  });
  s += svgText((L + R) / 2, B + 34, 'Total cost proxy over 12 ROIs (Σ dwell_s × 10⁶ × px; log scale)', { anchor: 'middle', fill: '#93a4bf', size: 10 });
  s += `<text x="13" y="${(T + B) / 2}" transform="rotate(-90 13 ${(T + B) / 2})" font-size="10" text-anchor="middle" fill="#93a4bf">Accepted-only macro MAE (pp)</text>`;
  const pts = ts.map((t) => ({ x: x(t.total_cost_proxy_all_rois), y: y(t.accepted_mae_macro_pp), t }));
  s += `<polyline fill="none" stroke="#38bdf8" stroke-width="2.2" points="${pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ')}"/>`;
  const tBelow = ts.filter((t) => t.threshold < Number(F.threshold)).sort((a, c) => c.threshold - a.threshold)[0] || {};
  pts.forEach((p) => {
    if (p.t.primary) s += `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="6.5" fill="#22c55e" stroke="#bbf7d0" stroke-width="2"/>`;
    else if (p.t.threshold === Number(F.tMax) || p.t.threshold === tBelow.threshold || p.t.threshold === F.primTp.threshold) s += `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="3.2" fill="#0f1a2e" stroke="#38bdf8" stroke-width="1.5"/>`;
  });
  // random budget sweep k = 0..n-1 (20 seeds each)
  const rb = b.random_budget_sweep || [];
  s += `<polyline fill="none" stroke="#f59e0b" stroke-width="1.4" stroke-dasharray="4 3" points="${rb.map((r) => `${x(r.total_cost_proxy_mean).toFixed(1)},${y(r.accepted_mae_macro_mean_pp).toFixed(1)}`).join(' ')}"/>`;
  rb.forEach((r) => {
    const px = x(r.total_cost_proxy_mean), py = y(r.accepted_mae_macro_mean_pp);
    s += `<rect x="${(px - 4).toFixed(1)}" y="${(py - 4).toFixed(1)}" width="8" height="8" transform="rotate(45 ${px.toFixed(1)} ${py.toFixed(1)})" fill="#f59e0b" stroke="#0b1324" stroke-width="1"/>`;
  });
  const rc = F.rc; const prim = F.p;
  const cx = x(rc.total_cost_proxy_all_rois.mean);
  const cyR = y(rc.accepted_mae_macro_pp.mean); const cyP = y(prim.accepted_mae_macro_pp);
  s += `<line x1="${cx.toFixed(1)}" y1="${cyP.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${cyR.toFixed(1)}" stroke="#fbbf24" stroke-width="1.4" stroke-dasharray="3 3"/>`;
  s += `<circle cx="${cx.toFixed(1)}" cy="${cyR.toFixed(1)}" r="5.5" fill="#f59e0b" stroke="#fde68a" stroke-width="1.8"/>`;
  s += svgText(cx - 9, cyR - 22, `equal-cost random (${F.randN} seeds)`, { anchor: 'end', fill: '#fcd34d', size: 10, weight: 700 });
  s += svgText(cx - 9, cyR - 10, `accepted-only ${F.randMean} pp · coverage ${F.randCovShort}`, { anchor: 'end', fill: '#fcd34d', size: 9.8 });
  s += svgText(cx + 10, cyP + 18, `METRIX_adaptive T=${F.threshold}`, { fill: '#86efac', size: 10.4, weight: 700 });
  s += svgText(cx + 10, cyP + 30, `accepted-only ${F.primMae} pp · coverage ${F.cov}`, { fill: '#86efac', size: 9.9 });
  s += svgText(cx + 10, cyP + 42, `all-region ${F.allMae} pp at the same coverage`, { fill: '#5eead4', size: 9.6, weight: 600 });
  s += svgText(cx + 10, cyP + 54, `same cost proxy as random (${F.costM})`, { fill: '#93a4bf', size: 9.5 });
  s += `<line x1="${cx.toFixed(1)}" y1="${T}" x2="${cx.toFixed(1)}" y2="${B}" stroke="#fbbf24" stroke-width="1" stroke-dasharray="2 3" opacity="0.75"/>`;
  const byT = {}; pts.forEach((p) => { byT[p.t.threshold] = p; });
  const pMax = byT[Number(F.tMax)];
  if (pMax) s += svgText(pMax.x - 7, pMax.y + 14, `T=${F.tMax}`, { anchor: 'end', fill: '#bae6fd', size: 9.8, weight: 600 });
  if (tBelow && byT[tBelow.threshold]) s += svgText(byT[tBelow.threshold].x + 7, byT[tBelow.threshold].y + 15, `T=${tBelow.threshold.toFixed(2)}`, { fill: '#bae6fd', size: 9.8, weight: 600 });
  const pMin = byT[Number(F.tMin)];
  if (pMin) s += svgText(pMin.x - 7, pMin.y + 5, `T=${F.tMin}`, { anchor: 'end', fill: '#bae6fd', size: 9.8, weight: 600 });
  if (rb.length > 2) s += svgText(x(rb[2].total_cost_proxy_mean), y(12.6), `random k=0…${rb.length - 1} per fold (mean)`, { anchor: 'middle', fill: '#fcd34d', size: 9.6, weight: 600 });
  s += svgText(0, H - 7, `Cost proxy only (not time or dose). Random k/fold accepts all (cov ${F.randCovShort}); adaptive abstains on ${F.nAbst} ROI (cov ${F.cov}).`, { fill: '#93a4bf', size: 9.3 });
  s += '</svg>';
  return `<h3>Error–cost trade-off</h3><div class="chart-sub">Adaptive threshold sweep (accepted-only) vs random escalation (k per fold, means) and the equal-cost random comparator. At the same total cost, adaptive's accepted-only MAE is ${F.primMae} pp at coverage ${F.cov}, all-region ${F.allMae} pp; random accepts all at ${F.randMean} pp (coverage ${F.randCovShort}).</div>${s}<div class="legend"><span><i style="background:#38bdf8"></i>METRIX_adaptive threshold sweep</span><span><i style="background:#f59e0b;border-radius:1px;transform:rotate(45deg)"></i>random k upgrades/fold (mean)</span><span><i style="background:#f59e0b"></i>equal-cost random (mean)</span><span><i style="background:#22c55e"></i>primary T=${F.threshold}</span></div>`;
}

/* =====================================================================================
 * About tab
 * ===================================================================================== */
function renderAbout() {
  const host = $('#about-content'); if (!host) return;
  const m = state.meta;
  if (!m) { host.innerHTML = '<div class="loading-line"><span class="spinner"></span>Loading engine metadata…</div>'; return; }
  const v = m.engine.verification_vs_frozen_rows;
  const derived = (state.rois.length ? state.rois : []).length;
  const folds = (m.folds || []).map((f) => `${f.held_out} held out → train [${f.training_specimens.join(', ')}], SE offset ${fmtOffset(f.se_offset_pp)} pp (${fnum(f.se_offset_fraction, 6)})`).join('; ');
  const b = state.benchmark;
  const F = (b && b.available) ? benchFacts(b) : null;
  host.innerHTML = `<div class="about-grid">
    <div class="panel">
      <div class="panel-head"><h2>Scientific engine &amp; version</h2><span class="badge blue">frozen · read-only</span></div>
      <ul class="about-list">
        <li><b>Scientific engine version:</b> <b>${esc(m.engine_version)}</b>.</li>
        <li><b>Engine package:</b> <span class="inline-code">metrix-reliable-sem ${esc(m.engine.package_version)}</span> (from <span class="inline-code">pyproject.toml</span>) · policy version: ${esc(m.engine.policy_version)}.</li>
        <li><b>Frozen modules called by the adapter:</b> <span class="inline-code">src/reliable_sem/v1_final.py</span> (<span class="inline-code">fit_final_v1</span>, <span class="inline-code">FinalV1Model.evidence</span>, <span class="inline-code">decide_final</span>, <span class="inline-code">evaluate_final_decision</span>), <span class="inline-code">v1.py</span> (<span class="inline-code">fit_base</span>, <span class="inline-code">NormalizedStore</span>, <span class="inline-code">view_cost</span>), <span class="inline-code">core.py</span> (percentile normalization, Otsu, IoU), fold construction and validation from <span class="inline-code">scripts/run_outer.py</span>.</li>
        <li><b>Workbench adapter:</b> <span class="inline-code">workbench/engine_adapter.py</span> (observation state), <span class="inline-code">workbench/evaluation.py</span> (retrospective evaluation only), <span class="inline-code">workbench/benchmark.py</span> (frozen CSV/JSON reader), <span class="inline-code">workbench/export.py</span>, <span class="inline-code">workbench/serve.py</span>. Workbench version ${esc(m.workbench_version)}.</li>
        <li><b>Live verification:</b> every ROI is recomputed with the engine and compared field-by-field against frozen <span class="inline-code">results/v1_outer/rows.csv</span>: <b>${esc(v.matched)}/${esc(v.checked)} matched</b>, mismatches: ${esc(v.mismatches)}. ${esc(state.meta.engine.cache ? 'Fold-model cache: ' + (state.meta.engine.cache.loaded ? 'loaded (fitted parameters rebuilt into FinalV1Model)' : 'built via fit_final_v1 on this start') : '')}.</li>
        <li><b>No LLM / no paid API at runtime:</b> fully local, deterministic, API-key-free; no login, payment, database or multi-user layer.</li>
      </ul>
    </div>
    <div class="panel">
      <div class="panel-head"><h2>Frozen v1 policy &amp; data</h2><span class="badge purple">T = ${fnum(m.threshold, 2)}</span></div>
      <ul class="about-list">
        <li><b>Sequence:</b> always acquire <span class="inline-code">bse_low</span> → always request <span class="inline-code">se_low</span> → Stage-1 fused fraction = mean(BSE-low raw Otsu fraction, SE-low raw Otsu fraction + training-fold SE offset); <span class="inline-code">D_low = 1 − IoU(BSE-low mask, SE-low mask)</span>; if D_low ≤ T = ${fnum(m.threshold, 2)} → <b>ACCEPT</b>; else <b>REQUEST bse_high</b> → Stage-2 fused = mean(BSE-high raw, SE-low calibrated); <span class="inline-code">D_high = 1 − IoU(BSE-high mask, SE-low mask)</span>; if D_high ≤ T → <b>ACCEPT</b>, else <b>ABSTAIN</b>.</li>
        <li><b>SE-high:</b> present in the processed index but <b>not part of frozen METRIX v1</b> — unavailable / not implemented; never requested, displayed, costed or exported.</li>
        <li><b>Folds (specimen-held-out):</b> ${esc(folds || '—')}.</li>
        <li><b>Dataset:</b> <span class="inline-code">${esc(m.dataset.data_dir)}</span> (<span class="inline-code">METRIX_DATA_DIR</span>), 3 specimens × 4 ROIs = 12, synthetic = ${esc(String(m.dataset.synthetic))}, ${esc(m.dataset.kind)}. Frozen results: <span class="inline-code">${esc(m.results_dir)}/v1_outer</span> (<span class="inline-code">METRIX_RESULTS_DIR</span>). Both read-only.</li>
        <li><b>Observation viewer:</b> raw stored 8-bit crop as grayscale PNG; 1024×1024 px; <b>no physical scale bar</b> (no verified physical scale in this pipeline); acquired views only, enforced server-side.</li>
      </ul>
    </div>
    <div class="panel">
      <div class="panel-head"><h2>Units, cost &amp; what is NOT claimed</h2><span class="badge amber">N/A explicit</span></div>
      <ul class="about-list">
        <li><b>Fraction / percent:</b> eutectic-carbide area fraction in the ROI, 0–1; percent = 100 × fraction. <b>Error:</b> percentage points (pp) = 100 × |prediction − reference|; tolerance 5 pp; wrong stop = accepted &amp; error &gt; 5 pp.</li>
        <li><b>Cost proxy:</b> <span class="inline-code">dwell_s × 10⁶ × pixel_count</span> summed over distinct requested views (1024×1024 = 1,048,576 px); cumulative per ROI; re-reads are free. <b>Not measured acquisition time and not electron dose.</b></li>
        <li><b>D = 1 − IoU(BSE mask, SE-low mask):</b> cross-detector <b>mask disagreement</b> (0–1). For frozen v1 it is <b>not</b> an error estimate, confidence probability, risk probability or uncertainty interval. The engine fields <span class="inline-code">reliability_score = 1 − D</span> and <span class="inline-code">risk_at_stop_pp = 100 × D</span> are shown only under those names and definitions.</li>
        <li><b>Shown as N/A (not defined by frozen v1):</b> 95 % uncertainty interval / confidence bound, error probability P(error &gt; 5 pp), SE-high cross-check, physical scale, any per-ROI uncertainty band.</li>
        <li><b>Accepted vs withheld:</b> the accepted measurement is the fused two-detector mean; the displayed segmentation is the BSE mask of the stopping stage — the fused fraction is not the area of that mask (both numbers are shown separately). ABSTAINED ROIs report <b>no</b> accepted measurement; candidate fractions are withheld in observation mode and appear only in Evaluation mode as counterfactuals.</li>
      </ul>
    </div>
    <div class="panel">
      <div class="panel-head"><h2>Observation state vs evaluation-only isolation</h2><span class="badge purple">enforced</span></div>
      <ul class="about-list">
        <li><b>Observation path</b> (<span class="inline-code">/api/replay/*</span>) never reads a held-out ROI's reference label or the reference fraction/error. Stage 1 computes evidence only from acquired <span class="inline-code">bse_low</span> and <span class="inline-code">se_low</span> pixels; <span class="inline-code">bse_high</span> pixels are read only at the step that acquires it.</li>
        <li><b>Evaluation path</b> (<span class="inline-code">/api/evaluation/session/{sid}</span>) is a separate module, returns HTTP 409 until the decision is final, requires the explicit "Evaluation mode" toggle, and returns reference mask/fraction, errors, IoU against reference, counterfactual controls (METRIX_pair, METRIX_high_pair, METRIX_se_calibrated, METRIX_fixed_low, METRIX_fixed_high) and the post-hoc threshold sweep. None of it is fed back to the policy.</li>
        <li><b>Tested:</b> with reference labels made inaccessible and the evaluation layer disabled, all 12 replay decisions, measurements, traces and costs are identical to the normal server (see <span class="inline-code">workbench/tests/test_workbench.py</span>).</li>
        <li><b>Benchmark &amp; exports:</b> Benchmark tab reads only frozen <span class="inline-code">results/v1_outer</span> artefacts and labels its numbers retrospective. Exports of a selected state include evaluation material only when explicitly requested after a final decision, under <span class="inline-code">evaluation/</span> paths and <span class="inline-code">evaluation_*</span> columns.</li>
      </ul>
    </div>
    <div class="panel" style="grid-column: 1 / -1;">
      <div class="panel-head"><h2>Disclosures, limitations &amp; supplementary status</h2><span class="badge grey">read before citing</span></div>
      <ul class="about-list">
        <li><b>Outer-test exposure:</b> ${esc(b && b.outer_test_exposure_disclosure ? b.outer_test_exposure_disclosure : 'scripts/diagnose_views.py previously printed evaluator-only outer-test predictions/labels for all 12 ROIs. The outer test is not pristine; treat outer numbers as retrospective.')}</li>
        <li><b>Tiny benchmark:</b> ${F ? `${(F.p.per_specimen || []).length} specimens, ${F.nRois} ROIs; one ROI changes coverage by ${F.step} pp.` : 'Small specimen/ROI benchmark; see Benchmark tab.'} No confidence intervals or significance claims. The mask-disagreement gate is weak (it misses systematic specimen-level bias${F ? `; wrong-stop fraction of accepted is ${F.wrongAcc} (macro)` : ''}). Starter masks are approximate annotations.</li>
        <li><b>Unequal coverage:</b> ${F ? `METRIX_adaptive accepts ${F.nAcc}/${F.nRois} (${F.cov}) with accepted-only macro MAE ${F.primMae} pp; its all-region candidate MAE is ${F.allMae} pp (abstained ROI scored on the withheld Stage-2 candidate). Controls accept ${F.ctrlAcc}/${F.ctrlRois} (${F.ctrlCov}); equal-cost random accepts all (coverage ${F.randCovShort}) at ${F.randMean} pp.` : 'See Benchmark tab.'} Accepted-only MAE is not comparable at face value across coverages; all-region candidate MAE and per-specimen results are reported in the Benchmark tab.</li>
        <li><b>Supplementary analyses (S01):</b> supplementary/post-hoc results from the science session are <b>not exposed in this workbench</b> at this time — they remain separate material pending MTC/S01 validation confirmation. Frozen v1 results are immutable here; no in-progress supplementary files are read or hardcoded.</li>
        <li><b>Out of scope / omitted:</b> live SEM control, uploads or arbitrary new-sample inference, login/accounts/payments/database/multi-user infrastructure, new scientific models or policies, changing threshold T or calibration interactively, SE-high acquisition, Extended track data.</li>
        <li><b>Launch:</b> <span class="inline-code">C:\\Python314\\python.exe workbench\\serve.py --port 8765</span> from the clone root; open <span class="inline-code">http://127.0.0.1:8765/</span>. Environment: <span class="inline-code">METRIX_DATA_DIR</span>, <span class="inline-code">METRIX_RESULTS_DIR</span>, <span class="inline-code">METRIX_EVAL_DISABLED=1</span> (disables evaluation layer; decisions unchanged).</li>
      </ul>
    </div>
  </div>`;
}

/* =====================================================================================
 * SUPPLEMENTARY: METRIX-U1 uncertainty report (read-only, retrospective).
 * Frozen METRIX v1 remains the primary method & decision policy. All U1 values come from
 * /api/u1/* which reads claude_u1/results unchanged; nothing here feeds the v1 replay.
 * Reference/error/inclusion fields are requested only when Evaluation mode is ON.
 * ===================================================================================== */
function u1EvalOn() { return Boolean(state.evalEnabled && state.evaluation); }

function u1RangeSvg(row) {
  const W = 640, H = 132, x0 = 40, x1 = W - 20;
  const X = (f) => x0 + (x1 - x0) * Math.max(0, Math.min(1, Number(f)));
  const env = row.envelope_range, sen = row.sensitivity_range;
  const f = Number(row.estimate);
  const tau = Number(row.tau_pp) / 100;
  let ticks = '';
  for (let p = 0; p <= 100; p += 10) {
    const x = X(p / 100);
    ticks += `<line x1="${x}" y1="96" x2="${x}" y2="101" stroke="#4b5f82"/><text x="${x}" y="114" font-size="10" text-anchor="middle">${p}%</text>`;
  }
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="U1 sensitivity range and training-observed bias envelope on a 0–100 % axis">
    <line x1="${x0}" y1="96" x2="${x1}" y2="96" stroke="#4b5f82"/>${ticks}
    <text x="${x0}" y="12" font-size="10.5">envelope f ± (B_train + u_meas): ${fpct(env.lo)} – ${fpct(env.hi)}</text>
    <rect x="${X(env.lo)}" y="20" width="${Math.max(1, X(env.hi) - X(env.lo))}" height="20" rx="4" fill="rgba(45,212,191,0.18)" stroke="#2dd4bf" stroke-dasharray="4 3"/>
    <text x="${x0}" y="56" font-size="10.5">image-only sensitivity f ± u_meas: ${fpct(sen.lo)} – ${fpct(sen.hi)}</text>
    <rect x="${X(sen.lo)}" y="62" width="${Math.max(1, X(sen.hi) - X(sen.lo))}" height="18" rx="4" fill="rgba(56,189,248,0.45)" stroke="#38bdf8"/>
    <line x1="${X(f - tau)}" y1="86" x2="${X(f + tau)}" y2="86" stroke="#fbbf24" stroke-width="2"/>
    <line x1="${X(f - tau)}" y1="82" x2="${X(f - tau)}" y2="90" stroke="#fbbf24" stroke-width="2"/>
    <line x1="${X(f + tau)}" y1="82" x2="${X(f + tau)}" y2="90" stroke="#fbbf24" stroke-width="2"/>
    <line x1="${X(f)}" y1="16" x2="${X(f)}" y2="92" stroke="#f8fafc" stroke-width="2"/>
    <text x="${X(f)}" y="128" font-size="10.5" text-anchor="middle" font-weight="700">f = ${fpct(f)}</text>
  </svg>
  <div class="legend"><span><i style="background:#2dd4bf"></i>f ± (B_train + u_meas)</span><span><i style="background:#38bdf8"></i>f ± u_meas</span><span><i style="background:#fbbf24"></i>tolerance ±τ around f (${fnum(row.tau_pp, 0)} pp)</span><span><i style="background:#f8fafc"></i>estimate f</span></div>`;
}

async function renderU1() {
  const host = $('#u1-content'); if (!host) return;
  const token = ++state.u1Seq;
  const evalOn = u1EvalOn();
  if (!state.u1Meta || state.u1Meta.evaluation_included !== evalOn) {
    try {
      state.u1Meta = await api(`/api/u1/meta?include_evaluation=${evalOn ? 1 : 0}`); state.u1MetaError = null;
    } catch (e) {
      state.u1MetaError = e.message;
    }
    if (token !== state.u1Seq) return;
  }
  if (state.u1MetaError || !state.u1Meta) {
    host.innerHTML = `<div class="disclosure red"><b>Supplementary METRIX-U1 report unavailable — explicit error state.</b> ${esc(state.u1MetaError || 'unknown error')}<br>Frozen METRIX v1 (primary) is unaffected.</div>`;
    state.u1Meta = null;
    return;
  }
  const m = state.u1Meta;
  if (!m.available_taus_pp.includes(Number(state.u1Tau))) state.u1Tau = m.primary_tau_pp;
  const roi = m.rois.includes(state.roi) ? state.roi : m.rois[0];
  let data = null, rowErr = null;
  try {
    data = await api(`/api/u1/roi/${encodeURIComponent(roi)}?tau=${encodeURIComponent(state.u1Tau)}&include_evaluation=${evalOn ? 1 : 0}`);
  } catch (e) { rowErr = e.message; }
  if (token !== state.u1Seq) return;

  const disclosure = `<div class="panel u1-panel">
      <div class="panel-head"><h2>Status &amp; provenance</h2><span class="badge supp-badge">SUPPLEMENTARY</span></div>
      <div class="disclosure blue"><b>Frozen METRIX v1 is the primary method &amp; decision policy.</b> METRIX-U1 is shown here only as a supplementary uncertainty report — it is not the primary decision and never changes the v1 replay. U1 values are from a <b>retrospective run</b> (outer test exposed before freeze; status <span class="u1-code">${esc(m.status || '')}</span>), loaded unchanged from <span class="u1-code">claude_u1/results</span>.</div>
      <div class="table-wrap" style="margin-top:8px;"><table class="data">
        <thead><tr><th>File</th><th>SHA-256 (computed on load)</th><th>Matches handoff manifest</th></tr></thead>
        <tbody>${Object.entries(m.files).map(([name, f]) => `<tr><td class="mono">${esc(name)}</td><td class="u1-sha">${esc(f.sha256)}</td><td>${f.matches_manifest === true ? '<span class="badge green">yes</span>' : (f.matches_manifest === false ? '<span class="badge red">NO — differs</span>' : '<span class="badge grey">no manifest entry</span>')}</td></tr>`).join('')}</tbody>
      </table></div>
      ${m.manifest_error ? `<div class="small warn">Manifest: ${esc(m.manifest_error)}</div>` : ''}
    </div>`;

  const roiOpts = m.rois.map((r) => `<option value="${esc(r)}" ${r === roi ? 'selected' : ''}>${esc(r)}</option>`).join('');
  const tauOpts = m.available_taus_pp.map((t) => `<option value="${t}" ${Number(t) === Number(state.u1Tau) ? 'selected' : ''}>τ = ${fnum(t, 0)} pp${Number(t) === Number(m.primary_tau_pp) ? ' (pre-registered primary)' : ' (descriptive sweep)'}</option>`).join('');
  const controls = `<div class="panel u1-panel"><div class="u1-controls">
      <div class="field"><label for="u1-roi-select">ROI (shared with Workbench)</label><select id="u1-roi-select">${roiOpts}</select></div>
      <div class="field"><label for="u1-tau-select">Tolerance τ (swept values present in the CSV)</label><select id="u1-tau-select">${tauOpts}</select></div>
      <div class="small muted" style="max-width:520px;">Evaluation mode: <b class="${evalOn ? 'warn' : ''}">${evalOn ? 'ON — retrospective reference fields shown below' : 'OFF — no reference, error or inclusion fields requested'}</b>. Toggle it in the Workbench toolbar (available after the v1 decision is final).</div>
    </div></div>`;

  let roiBlock;
  if (rowErr || !data) {
    roiBlock = `<div class="disclosure red"><b>U1 row unavailable:</b> ${esc(rowErr || 'no data')}</div>`;
  } else {
    const r = data.row;
    const v1 = (state.replay && state.replay.roi === roi && state.replay.state === 'decided' && state.replay.decision) ? state.replay.decision.action : null;
    const icon = ACTION_ICON[r.action] || '…';
    const evalBlock = (evalOn && r.evaluation) ? `<div class="u1-eval" style="margin-top:10px;">
        <h3>Evaluation only · retrospective</h3>
        <div class="tiny" style="color:#fef3c7;margin-bottom:6px;">${esc(r.evaluation.note)}</div>
        <dl class="kv">
          <dt>Reference fraction</dt><dd>${fpct(r.evaluation.reference_fraction)} <span class="tiny muted">(${fnum(r.evaluation.reference_fraction, 4)}; starter approximate annotation)</span></dd>
          <dt>|error|</dt><dd>${fnum(r.evaluation.error_pp, 2)} pp</dd>
          <dt>Signed error</dt><dd>${fnum(r.evaluation.signed_error_pp, 2)} pp</dd>
          <dt>Wrong stop (&gt; 5 pp, accepted)</dt><dd>${r.evaluation.wrong_stop_5pp ? '<span class="badge red">yes</span>' : '<span class="badge grey">no</span>'}</dd>
          <dt>Reference inside f ± (B_train + u_meas)</dt><dd>${r.evaluation.u1_interval_includes_truth ? 'yes' : 'no'}</dd>
          <dt>Reference inside f ± u_meas</dt><dd>${r.evaluation.meas_interval_includes_truth ? 'yes' : 'no'}</dd>
        </dl></div>` : `<div class="small muted" style="margin-top:8px;">Reference / error / inclusion columns hidden — enable Evaluation mode (retrospective) in the Workbench toolbar.</div>`;
    roiBlock = `<div class="u1-grid">
      <div class="panel u1-panel">
        <div class="panel-head"><h2>U1 action <span class="sub">${esc(roi)} · τ = ${fnum(r.tau_pp, 0)} pp</span></h2><span class="badge supp-badge">SUPPLEMENTARY</span></div>
        <div class="decision-hero ${esc(r.action)}"><div class="decision-icon">${icon}</div><div><div class="decision-word">${esc(r.action)}</div>
          <div class="decision-sub">U1 reason code <span class="u1-code">${esc(r.reason_code)}</span> — ${esc(r.reason_gloss)}</div></div></div>
        <div class="small muted" style="margin-top:6px;">Primary frozen v1 decision for this ROI: <b>${v1 ? esc(v1) : 'see Workbench tab'}</b> (the v1 decision is the one that counts).</div>
        <dl class="kv">
          <dt>Estimate f (${esc(r.stage)})</dt><dd><b>${fpct(r.estimate)}</b> <span class="tiny muted">area fraction ${fnum(r.estimate, 4)}</span></dd>
          <dt>BSE / SE-cal fraction</dt><dd>${fnum(r.bse_fraction, 4)} / ${fnum(r.se_cal_fraction, 4)}</dd>
          <dt>u_sens</dt><dd>${fnum(r.u_sens_pp, 2)} pp <span class="tiny muted">(threshold sensitivity of the BSE mask)</span></dd>
          <dt>u_det</dt><dd>${fnum(r.u_det_pp, 2)} pp <span class="tiny muted">(cross-detector differential)</span></dd>
          <dt>u_meas</dt><dd>${fnum(r.u_meas_pp, 2)} pp <span class="tiny muted">= max(u_sens, u_det)</span></dd>
          <dt>B_train</dt><dd>${fnum(r.B_train_pp, 2)} pp <span class="tiny muted">(training-observed bias envelope, ${esc(r.stage)})</span></dd>
          <dt>Half-width H</dt><dd><b>${fnum(r.half_width_pp, 2)} pp</b> <span class="tiny muted">= B_train + u_meas; compared with τ</span></dd>
          <dt>Mask disagreement D</dt><dd>${fnum(r.mask_disagreement_D, 4)}</dd>
          <dt>Shared bias</dt><dd><span class="badge amber">NON-IDENTIFIABLE from acquired views</span><br><span class="tiny muted">${esc(r.shared_bias_status)}</span></dd>
          <dt>Requested views</dt><dd class="mono">${esc(r.requested_views.join(' → '))}</dd>
          <dt>Access log</dt><dd class="tiny mono">${esc(r.access_log_entries.join(' · '))}</dd>
          <dt>Cost proxy</dt><dd>${fcost(r.cost_proxy)} <span class="tiny muted">(${fint(r.n_acquisitions)} acquisitions; proxy, not time or dose)</span></dd>
          <dt>BSE-high acquired by U1</dt><dd>${r.bse_high_acquired_by_u1 ? '<span class="badge amber">yes</span>' : '<span class="badge grey">no</span>'}</dd>
        </dl>
        <div class="rule-box"><b>U1 trace</b><br>${r.trace_steps.map((t) => `<span class="tiny mono">${esc(t)}</span>`).join('<br>')}</div>
      </div>
      <div class="panel u1-panel">
        <div class="panel-head"><h2>Range graphic <span class="sub">0–100 % axis</span></h2></div>
        <div class="u1-range">${u1RangeSvg(r)}</div>
        <div class="u1-range-label">Non-probabilistic sensitivity + training-observed bias envelope — NOT a confidence interval, NOT a calibrated guarantee</div>
        <div class="small muted" style="margin-top:4px;">Inner bar: image-only sensitivity range f ± u_meas. Outer dashed bar: wider envelope f ± (B_train + u_meas). Both clipped to [0, 100] %. The shared (common-mode) bias is not observable from the acquired views; B_train is only the largest specimen-mean residual seen in the two training specimens.</div>
        ${evalBlock}
      </div>
    </div>`;
  }

  const s5 = m.summary_tau5;
  const perTau = m.per_tau_actions.map((t) => `<tr class="${Number(t.tau_pp) === Number(state.u1Tau) ? 'hl' : ''}"><td class="num">${fnum(t.tau_pp, 0)}</td><td class="num">${t.n_accept}/${t.n_rois}</td><td class="num">${t.n_abstain}</td><td class="num">${t.n_bse_high_acquired}</td></tr>`).join('');
  const cmpRows = m.comparison.map((c) => `<tr class="${c.is_u1 ? 'u1row' : ''}">
      <td><b>${esc(c.policy_display)}</b><br><span class="tiny muted">${esc(c.semantics_display)}</span></td>
      <td class="num">${isNum(c.coverage) ? fnum(c.coverage, 3) : '—'}</td>
      <td class="num">${isNum(c.all_region_macro_mae_pp) ? fnum(c.all_region_macro_mae_pp, 2) : '—'}</td>
      <td class="num">${isNum(c.accepted_macro_mae_pp) ? fnum(c.accepted_macro_mae_pp, 2) : '—'}</td>
      <td class="num">${isNum(c.wrong_stops_5pp) ? fint(c.wrong_stops_5pp) : '—'}</td>
      <td class="num">${isNum(c.total_cost_proxy) ? fcost(c.total_cost_proxy) : '—'}</td>
      ${evalOn ? `<td class="num eval-col">${isNum(c.interval_inclusion) ? fnum(c.interval_inclusion, 3) : '—'}</td>` : ''}
      <td class="num">${isNum(c.mean_half_width_pp) ? fnum(c.mean_half_width_pp, 2) : '—'}</td></tr>`).join('');
  const summary = `<div class="panel u1-panel">
      <div class="panel-head"><h2>U1 summary <span class="sub">retrospective</span></h2><span class="badge amber">retrospective</span></div>
      <div class="stat-grid">
        <div class="stat"><div class="l">U1 τ = ${fnum(s5.tau_pp, 0)} pp coverage</div><div class="v">${s5.n_accepted}/${s5.n_rois}</div></div>
        <div class="stat"><div class="l">U1 τ = ${fnum(s5.tau_pp, 0)} pp wrong stops</div><div class="v">${s5.wrong_stops_5pp}</div></div>
        <div class="stat"><div class="l">B_train (stage 1) range</div><div class="v">${fnum(s5.B_train_range_pp[0], 1)}–${fnum(s5.B_train_range_pp[1], 1)} pp</div></div>
      </div>
      <div class="disclosure"><b>Read this before comparing:</b> ${esc(s5.note)}</div>
      <div class="table-wrap" style="margin-top:8px;"><table class="data"><thead><tr><th class="num">τ (pp)</th><th class="num">U1 ACCEPT</th><th class="num">U1 ABSTAIN</th><th class="num">BSE-high acquired</th></tr></thead><tbody>${perTau}</tbody></table></div>
      <h3 class="section-title" style="margin-top:12px;">Policy comparison (u1_comparison.csv)</h3>
      <div class="trace-note">${esc(m.comparison_note)} Comparison columns are retrospective.${evalOn ? ' Reference-inclusion column shown because Evaluation mode is ON.' : ' Reference-inclusion column hidden (Evaluation mode OFF).'}</div>
      <div class="table-wrap"><table class="data"><thead><tr><th>Policy</th><th class="num">Coverage</th><th class="num">All-region macro MAE (pp)</th><th class="num">Accepted macro MAE (pp)</th><th class="num">Wrong stops (&gt; 5 pp)</th><th class="num">Total cost proxy</th>${evalOn ? '<th class="num eval-col">Reference inside range (evaluation only)</th>' : ''}<th class="num">Mean half-width (pp)</th></tr></thead><tbody>${cmpRows}</tbody></table></div>
    </div>`;

  host.innerHTML = disclosure + controls + roiBlock + summary;
}

document.addEventListener('DOMContentLoaded', init);
