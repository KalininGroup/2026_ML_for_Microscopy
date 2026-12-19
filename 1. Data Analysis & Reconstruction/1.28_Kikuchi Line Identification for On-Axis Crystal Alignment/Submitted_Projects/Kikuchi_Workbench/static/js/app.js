/* Frame of the page: tabs, crystal structure, stage settings, and what the three pages share. */
(function (KV) {
  'use strict';
  const { $, el, signed, indices, rows, typed } = KV.ui;
  const C = KV.crystal, T = KV.theory;
  const GAAS_A = 5.6533, ALAS_A = 5.6611; // angstrom, as in workbench/crystal.py
  const MEASURED = /\.(emi|tiff?|png|jpe?g)$/i, MAX_CIF = 5e6;
  const app = { structure: null, structureId: 0, calibration: null, kV: 300, limits: null, tab: 'measured' };
  let cif = null; // {structure} or {error} of the last CIF, kept while the alloy template is shown
  let cache = { id: -1, bands: new Map() };

  // ----- Shared by the pages ---------------------------------------------------------------------------------

  app.betaSign = () => Number(KV.ui.radio('beta-sign'));

  /** {beta_sign, alpha, beta} as the server takes it, or null with a message if a tilt is unusable. */
  app.stageOptions = () => {
    const text = ['alpha', 'beta'].map((id) => $(id).value.trim()), tilts = text.map(typed), empty = !text[0] && !text[1];
    const ok = empty || tilts.every((v) => Math.abs(v) <= 80);
    $('tilt-error').textContent = ok ? '' : 'Enter both tilts as numbers between −80 and 80 degrees, or leave both empty.';
    return ok ? Object.assign({ beta_sign: app.betaSign() }, empty ? {} : { alpha: tilts[0], beta: tilts[1] }) : null;
  };

  app.pxPerDegree = (kV = app.kV) => KV.linalg.rad(1) / (KV.electron.wavelength(kV) * 0.1 * T.CALIBRATION);

  /** Bands of the loaded structure, strongest first, computed once per structure and d min. */
  app.bands = (dMin) => {
    if (cache.id !== app.structureId) cache = { id: app.structureId, bands: new Map() };
    if (!cache.bands.has(dMin)) cache.bands.set(dMin, T.bands(app.structure, dMin));
    return cache.bands.get(dMin);
  };

  /** Key of the band whose centre line passes closest to an image position, or null if none is near. */
  app.pick = (curves, place, pixel) => {
    const ppr = T.detector(place).ppr;
    let best = null;
    for (const c of curves) {
      const gap = T.distance(c, place, pixel) * ppr, reach = Math.max(8, KV.electron.braggAngle(c.band.drawnD, place.kV) * ppr);
      if (gap <= reach && (!best || gap < best.gap)) best = { gap, key: c.band.key };
    }
    return best && best.key;
  };

  /** Call take(key) when a row with data-key is clicked, or chosen with Enter or Space. */
  app.onRow = (table, take) => {
    const find = (e) => e.target.closest('tr[data-key]');
    table.tBodies[0].addEventListener('click', (e) => { const tr = find(e); if (tr) take(tr.dataset.key); });
    table.tBodies[0].addEventListener('keydown', (e) => {
      const tr = find(e);
      if (!tr || (e.key !== 'Enter' && e.key !== ' ')) return;
      e.preventDefault();
      const { key } = tr.dataset;
      take(key);
      const again = [...table.tBodies[0].rows].find((r) => r.dataset.key === key); // the rows may have been rebuilt
      if (again) again.focus();
    });
  };

  app.zoneTable = (table, list) => rows(table, list.map((z) => el('tr', { class: z.found ? 'found' : '' }, [el('td', {}, indices(z.uvw)), el('td', { text: `${z.angle_deg.toFixed(2)}°` }),
    ...[z.d_alpha, z.d_beta, z.target_alpha, z.target_beta].map((v) => el('td', { text: v === null ? '–' : `${signed(v, 2)}°` }))])));

  app.showTab = (name) => {
    app.tab = name;
    for (const button of document.querySelectorAll('[role="tab"]')) {
      const on = button.dataset.tab === name;
      button.setAttribute('aria-selected', String(on));
      button.tabIndex = on ? 0 : -1;
      $(button.dataset.tab).hidden = !on;
    }
    if (name === 'compare') KV.compare.shown();
  };

  // ----- Crystal structure ---------------------------------------------------------------------------------------

  function setStructure(structure, error = '') {
    app.structure = structure;
    app.structureId++;
    if (structure) {
      try { if (!app.bands(1.0).length) error = 'This structure has no allowed reflection with d of 1 Å or more.'; } catch (e) { error = e.message; }
      if (error) app.structure = structure = null;
    }
    $('cif-error').textContent = error;
    renderStructure();
    KV.theorypage.update();
    KV.compare.structureChanged();
    document.body.dataset.structure = structure ? 'loaded' : error ? 'error' : 'none';
  }

  function renderStructure() {
    const s = app.structure, box = $('structure');
    if (!s) { box.replaceChildren(); return; }
    const { a, b, c, alpha, beta, gamma } = s.cell, num = C.fmtNum, count = s.positions.length;
    const formula = Object.entries(s.composition).map(([e, n]) => `${e}${num(n, 2) === '1' ? '' : num(n, 2)}`).join(' ');
    const approximate = Object.keys(s.composition).filter(T.isApproximate);
    box.replaceChildren(
      el('dl', { class: 'kv' }, KV.ui.pairs([
        ['Structure', el('strong', { text: s.name })], ['File', s.file],
        ['Cell', s.cubic ? `cubic, a = ${num(a)} Å` : `a ${num(a)}, b ${num(b)}, c ${num(c)} Å; α ${num(alpha, 2)}, β ${num(beta, 2)}, γ ${num(gamma, 2)}°`],
        ['Contents', `${formula}; ${count} atom position${count === 1 ? '' : 's'} per cell`],
        ['Lattice', s.letter && `${s.letter}${s.letter === 'P' ? ' (primitive)' : ' (centred)'}`],
        ['Space group', s.spaceGroup], ['Symmetry from', s.symmetrySource]])),
      el('ul', { class: 'notes' }, [...s.notes, ...(approximate.length ? [`Scattering factors of ${approximate.join(', ')} are approximate (Thomas–Fermi formula): band positions are not affected, relative intensities are a guide.`] : []),
        ...(s.cubic ? [] : ['This crystal is not cubic. The measured [110] does not carry over: choose the zone axis on the Compare page.'])].map((t) => el('li', { text: t }))));
  }

  /** "Ga4 As4" -> "GaAs"; names that are not a formula stay as they are. */
  function shortName(name) {
    if (!/^([A-Z][a-z]?[\d.]*\s*)+$/.test(name)) return name;
    const parts = [...name.matchAll(/([A-Z][a-z]?)([\d.]*)/g)].map(([, e, n]) => [e, n ? Number(n) : 1]);
    const common = parts.every(([, n]) => Number.isInteger(n)) ? parts.reduce((g, [, n]) => KV.linalg.gcd(g, n), 0) || 1 : 1;
    return parts.map(([e, n]) => e + (n === common ? '' : C.fmtNum(n / common))).join('');
  }

  function readCif(name, text) {
    try { cif = { structure: KV.cif.read(text) }; } catch (e) {
      cif = { structure: null, error: `${name}: ${e instanceof KV.InputError ? e.message : `could not be read (${e.message})`}` };
    }
    if (cif.structure) Object.assign(cif.structure, { file: name, name: shortName(cif.structure.name) });
    KV.ui.setRadio('source', 'cif');
    sourceChanged();
  }

  app.loadCif = async (file) => {
    if (MEASURED.test(file.name)) { KV.measured.upload(file); return; } // dropped in the wrong place
    if (file.size > MAX_CIF) { cif = { structure: null, error: `${file.name}: larger than 5 MB, so it is not read.` }; KV.ui.setRadio('source', 'cif'); sourceChanged(); return; }
    readCif(file.name, await file.text());
  };

  async function loadExample(name) {
    const response = await fetch('examples/' + encodeURIComponent(name)).catch(() => null);
    if (response && response.ok) readCif(name, await response.text()); else $('cif-error').textContent = `${name} could not be loaded.`;
  }

  function readAlloy() {
    const x = typed($('al').value), text = $('a').value.trim(), interpolated = GAAS_A + (ALAS_A - GAAS_A) * x;
    $('a').placeholder = x >= 0 && x <= 1 ? interpolated.toFixed(4) : '';
    const a = text ? typed(text) : interpolated, errors = [];
    if (!(x >= 0 && x <= 1)) errors.push('The Al fraction x must lie between 0 and 1.');
    else if (!(a >= 3 && a <= 10)) errors.push('The lattice parameter a must lie between 3 and 10 Å.');
    $('al').classList.toggle('invalid', !(x >= 0 && x <= 1));
    $('a').classList.toggle('invalid', Boolean(text) && !(a >= 3 && a <= 10));
    if (errors.length) { setStructure(null, errors.join(' ')); return; }
    setStructure(C.zincBlende({ a, x, cation: 'Ga', substituent: 'Al', anion: 'As' }));
  }

  function sourceChanged() {
    const alloy = KV.ui.radio('source') === 'alloy';
    $('pane-alloy').hidden = !alloy;
    $('pane-cif').hidden = alloy;
    if (alloy) readAlloy(); else setStructure(cif && cif.structure, (cif && cif.error) || '');
  }

  // ----- Start ------------------------------------------------------------------------------------------------------

  function stageChanged() {
    KV.measured.stageChanged();
    KV.theorypage.update();
    KV.compare.stageChanged();
  }

  async function start() {
    for (const type of ['dragover', 'drop']) window.addEventListener(type, (e) => e.preventDefault()); // a file dropped beside the boxes must not replace the page
    const response = await fetch('api/hello').catch(() => null), hello = response && response.ok ? await response.json() : null;
    if (!hello) { $('upload-error').textContent = 'The local server cannot be reached. Start it with “Start Kikuchi Workbench.bat” and reload this page.'; document.body.dataset.ready = 'offline'; return; }
    // The page is read from the disk at every visit, the code only at the start: after an update the two would not belong together.
    if (!hello.unchanged) { $('upload-error').textContent = 'The program files were changed after this copy was started. Close the program window, start “Start Kikuchi Workbench.bat” again and reload this page.'; document.body.dataset.ready = 'stale'; return; }
    Object.assign(app, { calibration: hello.calibration, kV: hello.kV, limits: hello.limits });
    KV.ui.session = hello.files; // sent with every request, so that a later copy of the program with other files refuses this page

    const tabs = [...document.querySelectorAll('[role="tab"]')];
    tabs.forEach((button, i) => {
      button.addEventListener('click', () => app.showTab(button.dataset.tab));
      button.addEventListener('keydown', (e) => {
        const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
        if (!step) return;
        const next = tabs[(i + step + tabs.length) % tabs.length];
        app.showTab(next.dataset.tab);
        next.focus();
      });
    });
    KV.compare.init();
    KV.measured.init();
    KV.theorypage.init();
    KV.ui.dropZone($('cif-drop'), $('cif-file'), app.loadCif);
    for (const button of document.querySelectorAll('[data-cif]')) button.addEventListener('click', () => loadExample(button.dataset.cif));
    for (const input of document.querySelectorAll('input[name="source"]')) input.addEventListener('change', sourceChanged);
    for (const id of ['al', 'a']) $(id).addEventListener('input', readAlloy);
    for (const input of document.querySelectorAll('input[name="beta-sign"]')) input.addEventListener('change', stageChanged);
    const typedTilt = KV.ui.debounce(stageChanged, 300);
    for (const id of ['alpha', 'beta']) $(id).addEventListener('input', typedTilt);
    app.showTab('measured');
    document.body.dataset.ready = 'yes';
  }

  KV.app = app;
  start();
})(window.KV = window.KV || {});
