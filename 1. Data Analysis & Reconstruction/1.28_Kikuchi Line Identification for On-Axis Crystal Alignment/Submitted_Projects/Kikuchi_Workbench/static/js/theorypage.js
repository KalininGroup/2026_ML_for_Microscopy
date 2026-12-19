/* "Theory" page: the calculated pattern of the loaded structure, without a measurement. */
(function (KV) {
  'use strict';
  const { $, el, number, plane, indices, pairs, post, loadImage, rows, typed } = KV.ui;
  const T = KV.theory, E = KV.electron, deg = KV.linalg.deg;
  const RECTS = { frame: KV.FRAME, area: { x0: 115.5, y0: 115.5, x1: 395.5, y1: 395.5 }, wide: { x0: -485, y0: -485, x1: 996, y1: 996 } };
  const INPUTS = ['t-u', 't-v', 't-w', 't-kv', 't-rotation', 't-alpha', 't-beta', 't-dmin', 't-strength'];
  const CENTRE = [255.5, 255.5]; // the beam in the middle of the frame: this page does not depend on a measurement
  // curves: bands projected on the detector; widths: calculated band widths from the server, key -> degrees
  const state = { curves: [], place: null, selected: null, picture: null, widths: new Map(), ticket: 0, bands: [] };
  let view;

  /** Numbers from the form, or null with a message in #theory-error. */
  function read() {
    const errors = [], bad = new Set();
    const value = (id, name, lo, hi) => {
      const v = typed($(id).value);
      if (!(v >= lo && v <= hi)) { errors.push(`${name} must lie between ${lo} and ${hi}.`); bad.add(id); }
      return v;
    };
    const uvw = ['t-u', 't-v', 't-w'].map((id) => typed($(id).value));
    if (!uvw.every((v) => Number.isInteger(v) && Math.abs(v) <= 20) || !uvw.some((v) => v)) {
      errors.push('The zone axis needs three integers between −20 and 20, not all zero.');
      for (const id of ['t-u', 't-v', 't-w']) bad.add(id);
    }
    const out = { uvw, kV: value('t-kv', 'The voltage', 60, 1000), rotation: value('t-rotation', 'The rotation', -360, 360), alpha: value('t-alpha', 'Tilt α', -30, 30),
      beta: value('t-beta', 'Tilt β', -30, 30), dMin: value('t-dmin', 'd min', 0.5, 10), strength: value('t-strength', 'The share of the strongest band', 0, 100) };
    for (const id of INPUTS) $(id).classList.toggle('invalid', bad.has(id));
    $('theory-error').textContent = errors.join(' ');
    return errors.length ? null : out;
  }

  /** Where the zone axis appears if the stage is moved by (alpha, beta) away from it. */
  function polePixel(centre, c) {
    const cal = KV.app.calibration, sign = KV.app.betaSign();
    const d = KV.linalg.matVec(KV.linalg.matMul(KV.linalg.rotX(-c.alpha), KV.linalg.rotY(-sign * c.beta)), [0, 0, 1]);
    const det = T.detector({ kV: c.kV, scale: 1, rotation: cal.detector_rotation, e1: cal.e1, e2: cal.e2 });
    return T.toPixel(det, centre, [d[0] / d[2], d[1] / d[2]]);
  }

  function update() {
    const s = KV.app.structure, c = read();
    state.ticket++;
    if (!s || !c) {
      Object.assign(state, { curves: [], place: null, picture: null });
      rows($('theory-bands'), []);
      $('theory-count').textContent = $('theory-caption').textContent = '';
      $('band-card').hidden = true;
      view.show({ empty: s ? 'Correct the highlighted input.' : 'No crystal structure yet.\nChoose a CIF file or the AlGaAs template on the left.' });
      return;
    }
    try { state.bands = KV.app.bands(c.dMin); } catch (error) { $('theory-error').textContent = error.message; state.bands = []; }
    const cal = KV.app.calibration;
    state.place = { uvw: c.uvw, kV: c.kV, scale: 1, rotation: c.rotation, e1: cal.e1, e2: cal.e2, centre: CENTRE, pole: polePixel(CENTRE, c) };
    state.conditions = c;
    request(s, state.place, state.ticket);
    draw();
    renderTable();
  }

  const request = KV.ui.debounce(async (structure, place, ticket) => {
    if (ticket !== state.ticket) return;
    const { uvw, pole, rotation, scale, kV } = place;
    const answer = await post('/api/theory', { crystal: T.forServer(structure), place: { uvw, pole, rotation, scale, kV }, centre: place.centre });
    if (ticket !== state.ticket) return;
    if (answer.error) { $('theory-error').textContent = answer.error; state.picture = null; } else {
      state.widths = new Map(answer.widths.map(([hkl, width]) => [hkl.join(' '), width]));
      state.picture = await loadImage(answer.picture);
    }
    if (ticket !== state.ticket) return;
    draw();
    renderTable();
    document.body.dataset.theory = answer.error ? 'error' : 'done';
  }, 250);

  /** Bands in the shown area that are strong enough, strongest first. */
  function draw() {
    if (!state.place) return;
    const rect = RECTS[KV.ui.radio('theory-view')], s = KV.app.structure, place = state.place, c = state.conditions;
    const all = T.project(s, state.bands, place, rect, (b) => E.braggAngle(b.drawnD, c.kV)).filter((x) => x.visible);
    const top = Math.max(...all.map((x) => x.band.strength), 1e-12);
    for (const x of all) x.share = (100 * x.band.strength) / top;
    state.curves = all.filter((x) => x.share >= c.strength);
    if (state.selected && !state.curves.some((x) => x.band.key === state.selected)) state.selected = null;
    view.show({ rect, base: $('theory-image').checked ? state.picture : null, curves: state.curves, edges: $('theory-edges').checked, centres: $('theory-centres').checked, labels: $('theory-labels').checked,
      selected: state.selected, axes: $('theory-axes').checked ? T.zoneAxes(s, place, rect, KV.ui.radio('theory-view') === 'wide' ? 2 : 3) : null,
      marks: [{ kind: 'cross', at: place.centre, color: '#5b6672' }, { kind: 'diamond', at: place.pole, color: KV.viewColors.theory, label: KV.PatternView.parts(place.uvw, '[', ']') }], degree: KV.app.pxPerDegree(c.kV) });
    $('theory-caption').replaceChildren(`${s.name}, `, indices(place.uvw), ` at ${c.kV} kV, λ = ${E.wavelength(c.kV).toFixed(5)} Å. Cross: direct beam; diamond: zone axis. `,
      'Lines: band edges at the Bragg angle of the strongest order. The grey image is the approximate band model, without background, direct beam and noise.');
  }

  function renderTable() {
    const ppd = KV.app.pxPerDegree(state.conditions.kV);
    $('theory-count').textContent = `(${state.curves.length})`;
    rows($('theory-bands'), state.curves.map((x) => {
      const b = x.band, two = 2 * deg(E.braggAngle(b.drawnD, state.conditions.kV)), w = state.widths.get(b.key);
      const through = b.hkl.reduce((sum, v, i) => sum + v * state.place.uvw[i], 0) === 0;
      return el('tr', { 'data-key': b.key, tabindex: 0, class: b.key === state.selected ? 'selected' : '' }, [el('td', {}, drawn(b)), el('td', { text: b.drawnD.toFixed(3) }), el('td', { text: two.toFixed(3) }),
        el('td', { text: (two * ppd).toFixed(1) }), el('td', { text: w ? (w * ppd).toFixed(1) : '–' }), el('td', { text: x.share.toFixed(1) }), el('td', { text: through ? 'yes' : '' })]);
    }));
    renderBand();
  }
  const drawn = (b) => (b.drawn.join() === b.hkl.join() ? [plane(b.hkl)] : [plane(b.hkl), ' → ', plane(b.drawn)]);

  function renderBand() {
    const x = state.curves.find((c) => c.band.key === state.selected);
    $('band-card').hidden = !x;
    if (!x) return;
    const b = x.band, kV = state.conditions.kV, top = Math.max(...b.orders.map((o) => o.f2), 1e-12), w = state.widths.get(b.key);
    $('band-detail').replaceChildren(
      el('dl', { class: 'kv' }, pairs([['Planes', plane(b.hkl)], ['Plane to the beam', `${number(deg(Math.asin(Math.max(-1, Math.min(1, x.n[2])))), 3)}°`], ['Calculated band width', w && `${w.toFixed(3)}° between the steepest flanks (multiple scattering included)`]])),
      el('table', {}, [el('thead', {}, el('tr', {}, ['Order', 'd (Å)', ['2θ', el('sub', { text: 'B' }), ' (°)'], '|F|² (% of the strongest order)'].map((t) => el('th', {}, t)))),
        el('tbody', {}, b.orders.map((o) => el('tr', {}, [el('td', {}, plane(o.hkl)), el('td', { text: o.d.toFixed(4) }), el('td', { text: (2 * deg(E.braggAngle(o.d, kV))).toFixed(4) }), el('td', { text: ((100 * o.f2) / top).toFixed(1) })])))]));
  }

  function select(key) { state.selected = key === state.selected ? null : key; draw(); renderTable(); }

  function saveCsv() {
    if (!state.place) return;
    const { kV, rotation } = state.conditions, s = KV.app.structure, ppd = KV.app.pxPerDegree(kV);
    KV.ui.saveCsv(`theory_${KV.ui.safe(s.name)}_${state.place.uvw.join('')}.csv`, [
      ['structure', s.name], ['zone axis', state.place.uvw.join(' ')], ['voltage (kV)', kV], ['rotation (deg)', rotation], [],
      ['h', 'k', 'l', 'strongest order', 'd of it (A)', 'Bragg width 2 theta_B (deg)', 'Bragg width (px)', 'calculated width (deg)', 'relative |F|^2 (%)', 'plane to beam (deg)'],
      ...state.curves.map((x) => { const two = 2 * deg(E.braggAngle(x.band.drawnD, kV)), w = state.widths.get(x.band.key);
        return [...x.band.hkl, x.band.drawn.join(' '), x.band.drawnD.toFixed(5), two.toFixed(5), (two * ppd).toFixed(2), w ? w.toFixed(4) : '', x.share.toFixed(2), deg(Math.asin(x.n[2])).toFixed(4)]; })]);
  }

  function init() {
    view = new KV.PatternView($('theory-pattern'), { pick: (p) => { const hit = KV.app.pick(state.curves, state.place, p); if (hit || state.selected) select(hit || state.selected); } });
    for (const id of INPUTS) $(id).addEventListener('input', update);
    for (const input of document.querySelectorAll('input[name="theory-view"]')) input.addEventListener('change', () => { if (state.place) { draw(); renderTable(); } });
    for (const id of ['theory-image', 'theory-edges', 'theory-centres', 'theory-labels', 'theory-axes']) $(id).addEventListener('change', draw);
    KV.app.onRow($('theory-bands'), select);
    $('theory-csv').addEventListener('click', saveCsv);
    $('t-rotation').value = KV.app.calibration.rotation.toFixed(2);
    update();
  }

  KV.theorypage = { state, init, update };
})(window.KV = window.KV || {});
