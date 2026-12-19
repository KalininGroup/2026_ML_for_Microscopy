/* "Measured" page: upload, analysis result, cross-check. Every number comes from the local server.
 * Based on zone_axis_finder/static/app.js of the project.
 */
(function (KV) {
  'use strict';
  const { $, el, signed, number, indices, pairs, post, loadImage, rows } = KV.ui;
  const TYPES = ['.emi', '.tif', '.tiff', '.png', '.jpg', '.jpeg'], MAX_BYTES = 40 * 1024 * 1024;
  const COLOR = KV.viewColors;
  // data: the answer of /api/analyse; images: its pictures; cross: the answer of /api/crosscheck;
  // hidden: the tilts do not belong to the stage settings on the page, so none of them is shown
  const state = { data: null, images: null, preview: null, cross: null, hidden: false, ticket: 0, recompute: 0 };
  let view;

  const accepted = () => Boolean(state.data && state.data.status === 'accepted');

  // ----- Messages over the picture ----------------------------------------------------------------

  function note(kind, parts = []) {
    const box = $('picture-note');
    box.hidden = !kind;
    box.dataset.kind = kind || '';
    box.classList.toggle('banner', Boolean(state.preview || state.data));
    box.replaceChildren(...(kind ? [el('div', { class: 'note-box' }, parts)] : []));
  }
  const idle = () => note('idle', ['No image yet. Choose or drop a FluCam frame (.emi, .tif, .png or .jpg), or load the example pattern. The analysis takes about 5 to 20 s.']);

  /** Remove every trace of the previous image, so that nothing of an older file stays on the page. */
  function clear(status) {
    Object.assign(state, { data: null, images: null, preview: null, cross: null, hidden: false });
    state.recompute++;
    for (const id of ['result', 'methods-card', 'checks-card', 'directions-card', 'nearby-card']) $(id).hidden = true;
    for (const id of ['verdict', 'result-file']) $(id).replaceChildren();
    document.body.dataset.measured = status;
    draw();
    KV.compare.measuredChanged();
  }

  function failed(name, message) {
    $('status').textContent = '';
    $('upload-error').textContent = `${name}: ${message}`;
    note('error', [el('strong', { text: name }), el('br'), message, state.preview ? ' The picture below is this file.' : '']);
    document.body.dataset.measured = 'error';
    KV.compare.draw(); // its note said that the pattern is being analysed
  }

  // ----- Upload -------------------------------------------------------------------------------------

  async function upload(file) {
    const ext = file.name.includes('.') ? file.name.slice(file.name.lastIndexOf('.')).toLowerCase() : '';
    if (ext === '.cif') { KV.app.loadCif(file); return; } // dropped on the image box: the measured pattern stays as it is
    const ticket = ++state.ticket, current = () => ticket === state.ticket;
    KV.app.showTab('measured');
    clear('busy');
    $('upload-error').textContent = '';
    if (!TYPES.includes(ext)) { failed(file.name, 'Unsupported file type. Use .emi, .tif, .png or .jpg.'); return; }
    if (file.size > MAX_BYTES) { failed(file.name, 'The file is larger than 40 MB.'); return; }
    const headers = { 'X-File-Name': encodeURIComponent(file.name) };

    $('status').textContent = `Reading ${file.name} …`;
    note('busy', [`Reading ${file.name} …`]);
    const shown = await post('/api/preview', new Blob([file]), headers); // the picture alone: no position, no tilt
    if (!current()) return; // a newer upload replaced this one
    if (shown.error) { failed(file.name, shown.error); return; }
    state.preview = await loadImage(shown.preview);
    if (!current()) return;
    draw();
    $('status').textContent = `Analysing ${file.name} …`;
    note('busy', [el('strong', { text: `Analysing ${file.name} …` }), ' No correction is shown until the analysis is done.']);

    const options = KV.app.stageOptions() || { beta_sign: KV.app.betaSign() }; // unusable tilt input: the values stay hidden until it is corrected
    const query = new URLSearchParams(Object.entries(options).filter(([, v]) => v !== null && v !== undefined));
    const data = await post('/api/analyse?' + query, new Blob([file]), headers);
    if (!current()) return;
    if (data.error) { failed(file.name, data.error); return; }
    const [counts, contrast] = await Promise.all([loadImage(data.previews.counts), loadImage(data.previews.contrast)]);
    if (!current()) return;
    $('status').textContent = '';
    state.data = data;
    state.images = { counts, contrast };
    note(null);
    render();
    KV.compare.measuredChanged();
    if (accepted() && JSON.stringify(KV.app.stageOptions()) !== JSON.stringify(options)) stageChanged(); // changed meanwhile

    if (!accepted()) return;
    renderMethods();
    const cross = await post('/api/crosscheck', { frame: data.frame });
    if (!current()) return;
    state.cross = cross;
    renderMethods();
    draw();
  }

  // ----- Stage settings changed -----------------------------------------------------------------------

  /** Values that do not match the settings on the page are never left visible. */
  function hideValues(message) {
    state.hidden = true;
    $('verdict').replaceChildren(el('p', { class: 'error', text: message }));
    $('directions-card').hidden = $('nearby-card').hidden = $('methods-card').hidden = true;
  }

  async function stageChanged() {
    if (!accepted()) return;
    const ticket = ++state.recompute, d = state.data, options = KV.app.stageOptions();
    if (!options) { hideValues('Correct the tilt input to see the values for these settings.'); return; }
    hideValues('Updating the values for these settings …');
    const report = await post('/api/geometry', Object.assign({ centre: [d.beam.x, d.beam.y], pole: [d.pole.x, d.pole.y], pattern_rotation: d.pattern_rotation }, options));
    if (ticket !== state.recompute || state.data !== d) return;
    if (report.error) { hideValues(`The values could not be updated: ${report.error}`); return; }
    d.report = report;
    renderReport();
    KV.compare.render(); // it quotes these values
  }

  // ----- Picture ------------------------------------------------------------------------------------------

  function draw() {
    const d = state.data;
    const scene = { base: d ? state.images[KV.ui.radio('view')] : state.preview, marks: [] };
    $('measured-key').replaceChildren();
    if (d && $('overlay').checked) {
      const key = (cls, text) => [el('span', { class: `key ${cls}` }), `${text} `];
      const legend = [...key('measured', 'direct beam (cross)'), ...key('search', 'searched area (130 px ≈ 5.8°)')];
      scene.circle = { centre: [d.beam.x, d.beam.y], radius: 130 };
      if (accepted()) {
        scene.segments = d.bands;
        const good = (m) => m && !m.failed && m.reliable;
        if (state.cross && !state.cross.error) {
          if (good(state.cross.solver)) scene.marks.push({ kind: 'square', at: state.cross.solver.pole, color: '#5b6672' });
          if (good(state.cross.network)) scene.marks.push({ kind: 'triangle', at: state.cross.network.pole, color: '#5b6672' });
        }
        scene.marks.push({ kind: 'ring', at: [d.pole.x, d.pole.y], color: COLOR.measured });
        legend.push(...key('measured', 'zone axis (ring)'), ...key('theory', 'bands of the fitted GaAs model'));
        if (state.cross && !state.cross.error) legend.push(...key('other', 'geometric solver (square), neural network (triangle)'));
      }
      scene.marks.push({ kind: 'cross', at: [d.beam.x, d.beam.y], color: COLOR.measured });
      scene.degree = KV.app.pxPerDegree();
      $('measured-key').replaceChildren(...legend);
    }
    view.show(scene);
  }

  // ----- Panels -------------------------------------------------------------------------------------------

  const precise = (v) => `[${v.map((x) => number(x, 3)).join('  ')}]`;
  const nearest = (d) => el('span', {}, [indices(d.nearest), ` ${d.deviation_deg.toFixed(2)}°`]);

  function renderVerdict() {
    const d = state.data, box = $('verdict'), notes = el('ul', { class: 'notes' }, d.notes.map((n) => el('li', { text: n })));
    if (!accepted()) {
      box.replaceChildren(el('p', { class: 'refused-title', text: 'Zone axis not found' }), el('ul', { class: 'reasons' }, d.reasons.map((t) => el('li', { text: t }))),
        el('p', { class: 'hint', text: 'No correction is given for this image. The quality checks below show which limit failed.' }), notes);
      return;
    }
    const p = d.report, spread = (sd, wide) => [`± ${sd.toFixed(3)}° position scatter (1 SD)`, `${signed(wide)}° if the angular scale is 6% larger`];
    const tag = el('span', { class: 'tag warn', text: p.beta_sign === 1 ? 'sign assumed' : 'sign reversed by you' });
    box.replaceChildren(
      KV.ui.big([['Δα', `${signed(p.d_alpha)}°`, spread(p.sd_alpha, p.d_alpha_if_scale_6pct)], ['Δβ', `${signed(p.d_beta)}°`, spread(p.sd_beta, p.d_beta_if_scale_6pct), tag],
        ['Tilt', `${p.tilt_deg.toFixed(3)}°`, [el('span', {}, ['between the beam and the zone axis ', indices([1, 1, 0])]), `${p.tilt_deg_if_scale_6pct.toFixed(3)}° if the angular scale is 6% larger`]]]),
      el('dl', { class: 'kv' }, pairs([
        ['Image taken at', p.current && `α ${signed(p.current[0], 2)}°, β ${signed(p.current[1], 2)}°`],
        ['Target tilt', p.current && `α ${signed(p.target_alpha)}°, β ${signed(p.target_beta)}°`],
        ['Same move with zero start', p.current && `Δα ${signed(p.zero_start[0])}°, Δβ ${signed(p.zero_start[1])}° (without the α–β coupling of the stage model)`],
        ['In-plane rotation of the bands', `${number(d.pattern_rotation)}°${d.rotation_free ? ' (refitted, differs from the calibration)' : ' (calibrated)'}`],
        ['Agreement with the GaAs model', `correlation ${d.correlation.toFixed(2)} (known frames 0.40 to 0.83)`],
        ['Input', `${d.input.kind.toUpperCase()}${d.input.true_counts ? ', detector counts' : ', display grey levels (less reliable)'}`]])),
      el('p', { class: 'hint', text: 'The crystal is tilted off the zone axis by the angle "Tilt". Moving the stage by Δα and Δβ, from the tilt at which the image was taken, removes it. The ± covers the scatter of the zone-axis position on known frames only; the 6% line is the unresolved angular scale.' }),
      notes);
  }

  function renderMethods() {
    $('methods-card').hidden = !accepted() || state.hidden; // its β values carry the sign of the report
    if (!accepted() || state.hidden) return;
    const p = state.data.report, c = state.cross, body = [];
    const names = { solver: 'Geometric solver', network: 'Neural network' };
    const about = { solver: 'Matches the angles between the bands; no band intensities, no machine learning.', network: 'Three small networks trained on simulated patterns.' };
    let far = false;
    for (const [key, name] of Object.entries(names)) {
      const m = c && c[key];
      if (!m) { body.push(el('tr', {}, [el('td', { text: name, title: about[key] }), el('td', { colspan: '4', class: 'wait', text: c && c.error ? c.error : 'running …' })])); continue; }
      if (m.failed || !m.reliable) { body.push(el('tr', {}, [el('td', { text: name, title: about[key] }), el('td', { colspan: '4', class: 'wait', text: 'no reliable answer on this image' })])); continue; }
      const beta = p.beta_sign * m.d_beta, da = m.d_alpha - p.zero_start[0], db = beta - p.zero_start[1], gap = Math.hypot(da, db);
      // The scale uncertainty grows with the tilt, so the tolerance does too.
      const near = gap <= 0.3 + 0.06 * p.tilt_deg;
      far = far || !near;
      body.push(el('tr', { title: about[key] }, [el('td', { text: name }), el('td', { text: `${signed(m.d_alpha, 2)}° ± ${m.sd_alpha.toFixed(2)}` }), el('td', { text: `${signed(beta, 2)}° ± ${m.sd_beta.toFixed(2)}` }),
        el('td', { text: `${gap.toFixed(2)}°` }), el('td', { class: near ? 'pass' : 'fail', text: near ? 'agrees' : 'differs' })]));
    }
    rows($('methods'), body);
    $('methods-note').textContent = (far ? 'At least one method differs by more than 0.3° + 6% of the tilt: look at the overlay before you use the correction. ' : '') +
      'Both come from the hackathon code and use their own calibration, fitted to file-name tilts of known frames. They start from zero tilt. Distance: from the result above; on the known frames it is at most 0.4°.';
  }

  function renderReport() {
    const p = state.data.report;
    state.hidden = false;
    renderVerdict();
    renderMethods();
    rows($('directions'), p.directions.map((d) => el('tr', {}, [el('td', { text: d.axis }), ...[d.before, d.after].map((v) => el('td', {}, [precise(v.precise), el('span', { class: 'near' }, ['≈ ', nearest(v)])]))])));
    rows($('equivalent'), Object.keys(p.directions[0].equivalent).map((label) => {
      const [beam, right, up] = p.directions.map((d) => d.equivalent[label]);
      return el('tr', {}, [el('td', { class: 'wrap', text: label }), el('td', { text: precise(beam.before.precise) }), el('td', {}, [nearest(right.after)]), el('td', {}, [nearest(up.after)])]);
    }));
    KV.app.zoneTable($('nearby'), p.nearby);
    $('directions-card').hidden = $('nearby-card').hidden = false;
  }

  function render() {
    const d = state.data;
    $('result-file').textContent = d.file;
    $('result').hidden = $('checks-card').hidden = false;
    rows($('checks'), d.checks.map((c) => el('tr', { title: c.basis }, [el('td', { class: 'wrap', text: c.label }), el('td', { text: String(c.value) }), el('td', { text: String(c.limit) }),
      el('td', { class: c.passed ? 'pass' : 'fail', text: c.passed ? 'pass' : 'fail' })])));
    if (accepted()) renderReport();
    else { renderVerdict(); $('directions-card').hidden = $('nearby-card').hidden = $('methods-card').hidden = true; }
    $('go-compare').hidden = !d.beam_found;
    document.body.dataset.measured = d.status;
    draw();
  }

  function init() {
    view = new KV.PatternView($('pattern'));
    KV.ui.dropZone($('drop'), $('file'), upload);
    KV.ui.dropZone($('picture'), null, upload);
    for (const input of document.querySelectorAll('input[name="view"]')) input.addEventListener('change', draw);
    $('overlay').addEventListener('change', draw);
    $('to-compare').addEventListener('click', () => KV.app.showTab('compare'));
    $('example-pattern').addEventListener('click', async () => {
      const name = 'FluCam CCD -518 +329.tif';
      const response = await fetch('examples/' + encodeURIComponent(name)).catch(() => null);
      if (!response || !response.ok) { failed(name, 'The example could not be loaded.'); return; }
      upload(new File([await response.blob()], name));
    });
    idle();
    document.body.dataset.measured = 'none';
    draw();
  }

  KV.measured = { state, init, upload, accepted, stageChanged, draw };
})(window.KV = window.KV || {});
