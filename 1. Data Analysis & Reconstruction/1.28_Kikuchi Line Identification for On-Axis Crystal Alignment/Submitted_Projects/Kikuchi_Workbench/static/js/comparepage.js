/* "Compare" page: the calculated pattern of the loaded structure on top of the measured one.
 * The band curves are drawn here at once; pictures and numbers come from the local server (compare.py).
 */
(function (KV) {
  'use strict';
  const { $, el, signed, number, indices, plane, pairs, post, loadImage, rows, typed } = KV.ui;
  const T = KV.theory, E = KV.electron, deg = KV.linalg.deg, COLOR = KV.viewColors;
  const RADIUS = 130, ZOOM = 140; // px: outer radius of the analysed area; half side of the zoomed view
  const PLACED = { auto: 'where the analysis found the zone axis, position fitted with this structure', measured: 'as measured', start: 'at the beam centre, a starting point only',
    fit: 'fitted to this image', hand: 'changed by hand', search: 'rotation searched', kept: 'fitted with the structure that was loaded before' };
  const VERDICT = {
    match: ['pass', 'The calculated pattern agrees with the image', 'The zone axis and the orientation of the theory fit this image.'],
    partial: ['partial', 'Partial agreement', 'Some strong bands fit and others do not. The structure, the zone axis or the placement may be wrong.'],
    none: ['fail', 'No agreement', 'Most strong bands of the theory do not lie on bands of the image. Check the zone axis, the rotation and the position.'],
    unclear: ['partial', 'No verdict', 'Too few strong bands cross the analysed area.'],
  };
  // place: {uvw, pole, rotation, scale, kV}; placed: key of PLACED; answer: of /api/compare, null while it is out of date;
  // sent: the stage settings ({beta_sign, alpha, beta}) that the answer was computed for;
  // pending: what the next request shall do besides comparing ({search, fit, auto}); invalid: form fields with unusable text;
  // automatic: the placement still comes from the analysis, not from the user; fitted: what the user's last fit left free
  const state = { place: null, placed: 'measured', automatic: true, fitted: null, answer: null, sent: null, images: {}, curves: [], selected: null, pending: {}, ticket: 0, invalid: new Map() };
  let view;

  const measured = () => KV.measured.state.data;
  const frame = () => (measured() && measured().beam_found ? measured() : null);
  const ready = () => Boolean(frame() && KV.app.structure && state.place);
  const visible = () => KV.app.tab === 'compare';

  /** Where the analysis found [110]; on a refused image the beam, as a starting point for placing by hand. */
  function measuredPlace() {
    const d = frame();
    if (!d) return null;
    const pole = d.pole || d.beam;
    return { uvw: [1, 1, 0], pole: [pole.x, pole.y], rotation: d.pole ? d.pattern_rotation : KV.app.calibration.rotation, scale: 1, kV: KV.app.kV };
  }
  /** The measured rotation belongs to [110] of a cubic crystal; for any other crystal it has to be searched. */
  const searchNeeded = () => Boolean(KV.app.structure && !KV.app.structure.cubic);

  /** Back to the analysis. With `fit`, the position is then fitted with the loaded structure, so that α and β come from it. */
  function reset(fit = true) {
    const found = Boolean(frame() && frame().pole), search = searchNeeded();
    state.place = measuredPlace();
    state.placed = frame() && !found ? 'start' : 'measured';
    $('reset').textContent = state.placed === 'start' ? 'Back to the beam centre' : 'Use the measured placement';
    state.automatic = true;
    state.pending = {};
    writeForm();
    changed(fit && found && !search ? { search, fit: [], auto: true } : { search });
  }

  // ----- Placement form ------------------------------------------------------------------------------------

  const FIELDS = {
    'p-rotation': ['The rotation', -360, 360, 2, (p) => p.rotation, (p, v) => { p.rotation = v; }],
    'p-scale': ['The scale', 0.8, 1.25, 4, (p) => p.scale, (p, v) => { p.scale = v; }],
    'p-x': ['The column', -300, 812, 2, (p) => p.pole[0], (p, v) => { p.pole = [v, p.pole[1]]; }],
    'p-y': ['The row', -300, 812, 2, (p) => p.pole[1], (p, v) => { p.pole = [p.pole[0], v]; }],
    'p-kv': ['The voltage', 60, 1000, 1, (p) => p.kV, (p, v) => { p.kV = v; }],
  };
  const AXIS = ['p-u', 'p-v', 'p-w'];
  const short = (v, digits) => String(Number(v.toFixed(digits)));

  function writeForm() {
    const p = state.place;
    for (const [id, [, , , digits, get]] of Object.entries(FIELDS)) $(id).value = p ? short(get(p), digits) : '';
    AXIS.forEach((id, i) => { $(id).value = p ? p.uvw[i] : ''; });
    state.invalid.clear();
    showInvalid();
    for (const id of [...Object.keys(FIELDS), ...AXIS, 'reset', 'fit', 'turn', 'fit-scale']) $(id).disabled = !p;
  }

  function showInvalid() {
    for (const id of [...Object.keys(FIELDS), ...AXIS]) $(id).classList.toggle('invalid', state.invalid.has(AXIS.includes(id) ? 'axis' : id));
    $('place-error').textContent = [...state.invalid.values()].join(' ');
  }

  /** One field was edited. Only its own value is taken over, so the others keep their full precision. */
  function edited(id) {
    if (!state.place) return;
    let search = id === 'p-rotation' ? false : undefined; // a rotation typed by hand replaces a search that is still to come
    if (AXIS.includes(id)) {
      const uvw = AXIS.map((k) => typed($(k).value));
      if (uvw.every((v) => Number.isInteger(v) && Math.abs(v) <= 20) && uvw.some((v) => v)) {
        state.invalid.delete('axis');
        if (uvw.join() !== state.place.uvw.join()) search = true; // the rotation belongs to the zone axis
        state.place.uvw = uvw;
      } else state.invalid.set('axis', 'The zone axis needs three integers between −20 and 20, not all zero.');
    } else {
      const [name, low, high, , , set] = FIELDS[id], v = typed($(id).value);
      if (v >= low && v <= high) { state.invalid.delete(id); set(state.place, v); } else state.invalid.set(id, `${name} must lie between ${number(low, low % 1 ? 2 : 0)} and ${number(high, high % 1 ? 2 : 0)}.`);
    }
    showInvalid();
    state.placed = 'hand';
    changed({ search, byUser: true });
  }

  // ----- Requests ------------------------------------------------------------------------------------------

  /** Something that the result depends on has changed: the old result vanishes and a new one is requested.
   *  want: {search, fit, auto} for the next request; byUser: the user changed the placement; now: without waiting.
   */
  function changed(want = {}) {
    state.ticket++;
    if (want.byUser) state.automatic = false;
    Object.assign(state, { answer: null, images: {} });
    // A search that is still to come is kept. A fit is kept only if the placement did not change (other stage settings).
    const kept = want.byUser ? {} : state.pending;
    state.pending = { search: want.search === undefined ? state.pending.search : want.search, fit: want.fit || kept.fit, auto: want.fit ? want.auto : kept.auto };
    $('compare-error').textContent = '';
    render();
    draw();
    if (!visible()) return; // asked for when the page is opened
    if (want.fit || want.now) request(); else later();
  }
  const later = KV.ui.debounce(() => request(), 350);

  async function request() {
    const status = $('compare-status');
    status.textContent = '';
    if (!ready() || !visible() || state.answer || state.invalid.size) return;
    const ticket = state.ticket, options = KV.app.stageOptions(), want = state.pending, { uvw, pole, rotation, scale, kV } = state.place;
    if (!options) { $('compare-error').textContent = 'Correct the tilt input on the left to see the comparison.'; return; }
    document.body.dataset.compare = 'busy';
    status.textContent = want.fit ? 'Fitting the theory to the image …' : want.search ? 'Finding the rotation …' : 'Comparing …';
    const answer = await post('/api/compare', Object.assign({ frame: frame().frame, crystal: T.forServer(KV.app.structure), place: { uvw, pole, rotation, scale, kV },
      find_rotation: Boolean(want.search), fit: want.fit || null }, options));
    if (ticket !== state.ticket) return;
    status.textContent = '';
    if (answer.error) {
      state.pending = {};
      $('compare-error').textContent = want.auto ? 'This structure could not be fitted to the image, so the theory is shown where the analysis found the zone axis.' : answer.error;
      if (want.fit) request(); // compare at the old placement instead; the message stays
      else document.body.dataset.compare = 'error';
      return;
    }
    const [theory, theoryContrast, difference] = await Promise.all([answer.pictures.theory, answer.pictures.theory_contrast, answer.pictures.difference].map(loadImage));
    if (ticket !== state.ticket) return; // what was asked for stays pending for the request that follows
    state.pending = {};
    if (want.fit && want.auto) state.placed = 'auto';
    else if (want.fit) Object.assign(state, { placed: 'fit', fitted: want.fit });
    else if (want.search) state.placed = 'search';
    Object.assign(state, { answer, sent: options, images: { theory, theoryContrast, difference }, place: answer.place });
    writeForm();
    render();
    draw();
    document.body.dataset.compare = 'done';
  }

  async function rank() {
    if (!state.answer) return;
    const ticket = state.ticket, box = $('ranking');
    $('rank').disabled = true;
    box.replaceChildren(el('p', { class: 'status', text: 'Testing up to 10 zone axes at all rotations. This takes about 10 to 60 s …' }));
    const answer = await post('/api/axes', { frame: frame().frame, crystal: T.forServer(KV.app.structure), place: state.place });
    $('rank').disabled = false;
    if (ticket !== state.ticket) return;
    if (answer.error) { box.replaceChildren(el('p', { class: 'error', text: answer.error })); return; }
    const [best, next] = answer.axes, table = el('table', { class: 'clickable' }, [el('thead', {}, el('tr', {}, ['[uvw]', 'Best rotation (deg)', 'Correlation'].map((t) => el('th', { text: t })))), el('tbody')]);
    rows(table, answer.axes.map((a, i) => el('tr', { 'data-key': i, tabindex: 0, class: a.current ? 'found' : '' }, [el('td', {}, indices(a.uvw)), el('td', { text: number(a.rotation, 1) }), el('td', { text: number(a.r, 2) })])));
    KV.app.onRow(table, (i) => {
      const a = answer.axes[i];
      state.place = Object.assign({}, state.place, { uvw: a.uvw, rotation: a.rotation });
      state.placed = 'search';
      writeForm();
      changed({ now: true, byUser: true });
    });
    box.replaceChildren(el('p', {}, [indices(best.uvw), ` fits best (correlation ${number(best.r, 2)})`, ...(next ? ['; the next one, ', indices(next.uvw), `, reaches ${number(next.r, 2)}`] : []), '.']),
      el('div', { class: 'table-wrap' }, table), el('p', { class: 'hint', text: 'Axes that this crystal cannot tell apart are listed once. Click a row to place the theory that way. On the 15 known files with GaAs, [110] always came first and the next axis reached 55 to 83% of its correlation.' }));
  }

  // ----- Picture -------------------------------------------------------------------------------------------

  const ppd = () => KV.app.pxPerDegree(state.place.kV) / state.place.scale;

  function draw() {
    const d = measured(), s = KV.app.structure, note = $('compare-note');
    const base = KV.ui.radio('base'), onMeasured = base === 'counts' || base === 'contrast', mode = $('c-mode').value;
    const on = $('c-overlay').checked;
    for (const id of ['c-edges', 'c-centres', 'c-labels', 'c-axes', 'c-edge-kind']) $(id).disabled = !on;
    $('c-mode').disabled = !onMeasured;
    $('c-amount').disabled = !onMeasured || mode === 'off';
    const missing = !d ? (document.body.dataset.measured === 'busy' ? 'The measured pattern is being analysed …' : 'Load a measured pattern first (step 1 on the left).')
      : !d.beam_found ? 'No direct beam was found in this image, so a calculated pattern cannot be placed on it.'
        : !s ? 'Now choose the crystal structure (step 2 on the left): a CIF file, an example, or AlGaAs.' : '';
    note.hidden = !missing;
    note.classList.toggle('banner', Boolean(d));
    note.replaceChildren(el('div', { class: 'note-box', text: missing }));
    state.curves = [];
    if (!d) { view.show({ rect: KV.FRAME }); $('compare-caption').textContent = ''; return; }

    const pictures = { counts: KV.measured.state.images.counts, contrast: KV.measured.state.images.contrast, theory: state.images.theoryContrast, difference: state.images.difference };
    const centre = [d.beam.x, d.beam.y];
    const rect = KV.ui.radio('zoom') === 'area' && d.beam_found ? { x0: centre[0] - ZOOM, y0: centre[1] - ZOOM, x1: centre[0] + ZOOM, y1: centre[1] + ZOOM } : KV.FRAME;
    const scene = { rect, base: pictures[base], marks: [], degree: KV.app.pxPerDegree() };
    if (ready()) {
      const place = fullPlace(), limit = strengthLimit(), widths = new Map(state.answer ? state.answer.widths.map(([hkl, w]) => [hkl.join(' '), w]) : []);
      const bragg = (b) => E.braggAngle(b.drawnD, place.kV), byModel = $('c-edge-kind').value === 'model';
      const half = (b) => (byModel && widths.get(b.key) ? KV.linalg.rad(widths.get(b.key)) / 2 : bragg(b));
      const bands = KV.app.bands(1.0), top = strongest(bands, place);
      state.curves = on ? T.project(s, bands.filter((b) => 100 * b.strength >= limit * top), place, rect, half).filter((c) => c.visible) : [];
      Object.assign(scene, { curves: state.curves, edges: $('c-edges').checked, centres: $('c-centres').checked, labels: $('c-labels').checked, selected: state.selected,
        over: onMeasured && mode !== 'off' ? (base === 'counts' ? state.images.theory : state.images.theoryContrast) : null, mode, amount: $('c-amount').value / 100,
        axes: on && $('c-axes').checked ? T.zoneAxes(s, place, rect, 3).filter((a) => Math.hypot(a.pixel[0] - place.pole[0], a.pixel[1] - place.pole[1]) > 1) : null });
      if (!onMeasured && !state.answer) scene.empty = 'Calculating …';
    }
    scene.circle = d.beam_found ? { centre, radius: RADIUS } : null;
    scene.marks.push({ kind: 'cross', at: centre, color: COLOR.measured });
    if (d.pole) scene.marks.push({ kind: 'ring', at: [d.pole.x, d.pole.y], color: COLOR.measured });
    if (ready() && on) scene.marks.push({ kind: 'diamond', at: state.place.pole, color: COLOR.theory, label: KV.PatternView.parts(state.place.uvw, '[', ']') });
    view.show(scene);
    caption(base, scene);
  }

  const fullPlace = () => { const d = frame(), { e1, e2 } = KV.app.calibration; return Object.assign({ e1, e2, centre: [d.beam.x, d.beam.y] }, state.place); };
  const strengthLimit = () => { const v = typed($('p-strength').value), ok = v >= 0 && v <= 100; $('p-strength').classList.toggle('invalid', !ok); return ok ? v : 20; };

  /** Largest |F|^2 among the bands that cross the analysed area; all percentages refer to it, as on the server. */
  function strongest(bands, place) {
    const det = T.detector(place), U = T.orientation(KV.app.structure.lattice, place, det), limit = Math.atan(RADIUS / det.ppr);
    return Math.max(1e-12, ...bands.filter((b) => Math.abs(Math.asin(Math.max(-1, Math.min(1, KV.linalg.matVec(U, b.n)[2])))) < limit).map((b) => b.strength));
  }

  function caption(base, scene) {
    const text = { counts: 'Measured counts (logarithmic).', contrast: 'Measured band contrast: ring mean and slow background removed.',
      theory: 'Calculated band contrast, through the same filter and on the same grey scale as the measured one.',
      difference: 'Measured minus calculated band contrast: mid grey = equal, bright = more intensity in the measurement.' }[base];
    const over = scene.over ? (scene.mode === 'swipe' ? ' Right of the white line: calculated.' : ` With the calculated image on top (${Math.round(100 * scene.amount)}%).`) : '';
    const axes = scene.axes && !scene.axes.length ? ' No other zone axis with indices up to 3 lies in this view.' : '';
    $('compare-caption').textContent = `${text}${over}${axes} Dashed circle: analysed area (40 to 130 px from the beam). Only its bands are compared.`;
  }

  // ----- Results -------------------------------------------------------------------------------------------

  /** Stage moves are given only for a theory that the image supports: in full, or in part (then with a warning). */
  const fits = (a) => Boolean(a) && (a.verdict.result === 'match' || a.verdict.result === 'partial');
  /** The other zone axes of the crystal need an orientation that the image confirms. */
  const confirmed = (a) => Boolean(a) && a.verdict.result === 'match';

  function render() {
    const a = state.answer, d = measured();
    for (const id of ['agreement-card', 'bands-card', 'axes-card']) $(id).hidden = !a;
    $('zone-card').hidden = !confirmed(a);
    $('hand-note').hidden = !(d && d.beam_found && !d.pole);
    $('save-csv').disabled = $('save-png').disabled = !a;
    if (!a) { $('ranking').replaceChildren(); return; }
    renderAgreement(a, d);
    renderBands(a);
    if (confirmed(a)) KV.app.zoneTable($('zones'), a.zone_axes);
  }

  // Where the tilts of a placement come from.
  const SOURCE = {
    auto: 'These values come from the bands of this structure: its pattern was fitted to the image, starting where the analysis found the zone axis.',
    fit: 'These values come from the bands of this structure: its pattern was fitted to the image.',
    measured: 'These values belong to the measured placement (built-in GaAs model); this structure was only laid over it. “Fit to the image” fits this structure itself.',
    search: 'These values belong to this placement; only its rotation was searched.',
    kept: 'These values belong to a placement that was fitted with the structure loaded before, not with this one. “Fit to the image” fits this structure.',
    hand: 'These values belong to the placement that you chose by hand.',
    start: 'These values belong to a placement at the beam centre, which is not a measurement.',
  };

  // A theory that fits only in part: its tilts are shown in the warning colour.
  const DOUBT = 'Uncertain: the theory agrees with the image only in part. These values hold only if the zone axis and its position are right, so do not rely on them. ';
  // No tilts at all for a theory that the image does not support.
  const WITHHELD = {
    none: 'Δα and Δβ are not given, because this theory does not fit the image.',
    unclear: 'Δα and Δβ are not given, because too few strong bands cross the analysed area to check this theory against the image.',
  };

  /** The result of the Measured page, if it was computed for the same stage settings as this comparison. */
  function measuredReport(d, sent) {
    const r = d.pole && d.report, current = sent.alpha !== undefined ? [sent.alpha, sent.beta] : null;
    return r && r.beta_sign === sent.beta_sign && JSON.stringify(r.current) === JSON.stringify(current) ? r : null;
  }

  function renderAgreement(a, d) {
    const v = a.verdict, [cls, title, text] = VERDICT[v.result], L = KV.app.limits, p = a.place, s = KV.app.structure, c = a.correction, sent = state.sent;
    const approximate = Object.keys(s.composition).filter(T.isApproximate);
    const reference = measuredReport(d, sent), gap = reference && Math.hypot(c.d_alpha - reference.d_alpha, c.d_beta - reference.d_beta);
    const away = d.pole ? Math.hypot(p.pole[0] - d.pole.x, p.pole[1] - d.pole.y) : null;
    const beside = (value) => (reference ? `${signed(value)}° on the Measured page` : []);
    const tag = el('span', { class: 'tag warn', text: sent.beta_sign === 1 ? 'sign assumed' : 'sign reversed by you' });
    const tilts = fits(a)
      ? [KV.ui.big([['Δα', `${signed(c.d_alpha)}°`, beside(reference && reference.d_alpha)], ['Δβ', `${signed(c.d_beta)}°`, beside(reference && reference.d_beta), tag],
        ['Tilt', `${c.tilt_deg.toFixed(3)}°`, el('span', {}, ['between the beam and the zone axis ', indices(p.uvw)])]], !confirmed(a)),
      el('p', { class: 'hint', text: `${confirmed(a) ? '' : DOUBT}The crystal is tilted off the zone axis by the angle “Tilt”; moving the stage by Δα and Δβ removes it. ${SOURCE[state.placed]} The uncertainties of the Measured page apply here too.` })]
      : [el('p', { class: 'notes', text: WITHHELD[v.result] })];
    const material = s.cubic ? ': the angles between bands are the same for every cubic crystal. GaAs, AlGaAs and Si fit the known frames equally well, and even Al, Cu or NaCl fit some of them' : '';
    $('agreement').replaceChildren(
      el('p', { class: `verdict ${cls}`, text: title }), el('p', { class: 'verdict-text', text }), ...tilts,
      el('dl', { class: 'kv' }, pairs([
        ['Theory', el('span', {}, [`${s.name}, `, indices(p.uvw)])],
        ['Target tilt', fits(a) && sent.alpha !== undefined && `α ${signed(sent.alpha + c.d_alpha)}°, β ${signed(sent.beta + c.d_beta)}°`],
        ['Distance from the Measured page', reference && fits(a) && `${gap.toFixed(3)}° (the built-in GaAs model is used there)`],
        ['Strong bands that match', `${v.strong_matched} of ${v.strong} (bands with at least ${Math.round(100 * L.strong)}% of the strongest |F|²)`],
        ['Their sideways offset', v.rms_offset_px !== null && `${v.rms_offset_px.toFixed(2)} px = ${(v.rms_offset_px * a.deg_per_px).toFixed(3)}° (RMS)`],
        ['Correlation with the image', `${number(a.correlation, 2)}${a.control.best === null ? '' : `; the same theory at wrong rotations reaches ${number(a.control.best, 2)} at most`}`],
        ['Placement', `${PLACED[state.placed]}${away !== null && state.placed !== 'measured' ? `; ${away.toFixed(2)} px from the measured position` : ''}`],
        ['Scale', Math.abs(p.scale - 1) > 5e-5 && `${p.scale.toFixed(4)}: bands as wide as from a cell ${number(Math.abs(100 * (p.scale - 1)), 1)}% ${p.scale > 1 ? 'larger' : 'smaller'}. It cannot be told apart from the lattice parameter, so it measures neither that nor the camera, and Δα, Δβ and Tilt do not use it.`],
        ['Voltage', Math.abs(p.kV - KV.app.kV) > 1e-6 && `${short(p.kV, 1)} kV, for the calculated pattern only. Δα, Δβ and Tilt keep the calibrated angular scale (${short(KV.app.kV, 1)} kV assumed).`],
        ['Scattering factors', approximate.length > 0 && `approximate for ${approximate.join(', ')}`]])),
      el('p', { class: 'hint', text: `Agreement supports the zone axis and the orientation, not the material${material}. It is no proof: on the known frames with GaAs, 1 of 135 wrong zone axes also reached “agrees”, and a theory shifted by 3 px (0.13°) still did in 4 of 15 files.` }));
  }

  const bandOf = (key) => KV.app.bands(1.0).find((b) => b.key === key);
  const braggPx = (key) => { const b = bandOf(key); return b ? 2 * deg(E.braggAngle(b.drawnD, state.place.kV)) * ppd() : null; };

  function renderBands(a) {
    const limit = strengthLimit(), list = a.bands.filter((b) => 100 * b.strength >= limit);
    $('bands-count').textContent = `(${list.length})`;
    rows($('bands'), list.map((b) => {
      const key = b.hkl.join(' '), wide = braggPx(key);
      return el('tr', { 'data-key': key, tabindex: 0, class: key === state.selected ? 'selected' : '' }, [el('td', {}, plane(b.hkl)), el('td', { text: (100 * b.strength).toFixed(0) }),
        el('td', { text: b.offset_px === null ? '–' : signed(b.offset_px, 2) }), el('td', { text: b.r === null ? '–' : number(b.r, 2) }),
        el('td', { text: `${b.model_px ? b.model_px.toFixed(1) : '–'} / ${wide ? wide.toFixed(1) : '–'}` }),
        el('td', { class: b.matched === null ? 'wait' : b.matched ? 'pass' : 'fail', text: b.matched === null ? 'too short' : b.matched ? 'matches' : 'no match' })]);
    }));
    renderProfile(a);
  }

  function renderProfile(a) {
    const b = a.bands.find((x) => x.hkl.join(' ') === state.selected), shown = Boolean(b && b.profile);
    $('profile').hidden = $('profile-values').hidden = !shown;
    if (!shown) return;
    $('profile-name').replaceChildren('Band ', plane(b.hkl), b.matched ? ': matches' : ': no match');
    KV.profileChart($('profile-chart'), { x: a.across, measured: b.profile.measured, theory: b.profile.theory, bragg: braggPx(state.selected) || b.model_px || 0 });
    const percent = (v) => (v === null ? '–' : number(100 * v, 1));
    rows($('profile-table'), a.across.flatMap((x, i) => (i % 4 ? [] : [el('tr', {}, [el('td', { text: number(x, 0) }), el('td', { text: percent(b.profile.measured[i]) }), el('td', { text: percent(b.profile.theory[i]) })])])));
  }

  function select(key) {
    state.selected = key === state.selected ? null : key;
    draw();
    if (state.answer) renderBands(state.answer);
  }

  // ----- Export --------------------------------------------------------------------------------------------

  const title = () => { const p = state.place; return `${KV.ui.stem(measured().file)}_vs_${KV.ui.safe(KV.app.structure.name)}_${p.uvw.join('')}`; };

  /** From which tilt the moves of the shown answer count, for the exports. */
  function countedFrom() {
    const { alpha, beta } = state.sent, c = state.answer.correction;
    return alpha === undefined ? { text: 'from the tilt at which the image was taken (not entered)' }
      : { text: `from α ${signed(alpha, 2)}°, β ${signed(beta, 2)}° to α ${signed(alpha + c.d_alpha)}°, β ${signed(beta + c.d_beta)}°`, from: [alpha, beta], target: [alpha + c.d_alpha, beta + c.d_beta] };
  }

  function savePng() {
    const source = view.canvas, k = view.dpr, v = state.answer.verdict, p = state.place, a = state.answer, pad = 10 * k, line = 17 * k;
    const text = [`Measured: ${measured().file}`, `Calculated: ${KV.app.structure.name}, [${p.uvw.join(' ')}], rotation ${p.rotation.toFixed(2)}°, scale ${p.scale.toFixed(4)}, ${p.kV} kV, ${PLACED[state.placed]}`,
      `${VERDICT[v.result][1]}: ${v.strong_matched} of ${v.strong} strong bands match, correlation ${a.correlation.toFixed(2)}. Approximate band model, not a full dynamical simulation.`,
      ...(fits(a) ? [`${confirmed(a) ? '' : 'UNCERTAIN, the theory agrees with the image only in part. '}To the zone axis: Δα ${signed(a.correction.d_alpha)}°, Δβ ${signed(a.correction.d_beta)}° (β sign ${state.sent.beta_sign === 1 ? 'assumed' : 'reversed'}), ${countedFrom().text}; tilt off the axis ${a.correction.tilt_deg.toFixed(3)}°. The angular scale may be up to 6% larger.`] : [])];
    const out = el('canvas'), ctx = out.getContext('2d'), font = `${12 * k}px system-ui, "Segoe UI", Arial, sans-serif`, wrapped = [];
    ctx.font = font;
    for (const t of text) {
      let row = '';
      for (const word of t.split(' ')) { const longer = row ? `${row} ${word}` : word; if (row && ctx.measureText(longer).width > source.width - 2 * pad) { wrapped.push(row); row = word; } else row = longer; }
      wrapped.push(row);
    }
    out.width = source.width;
    out.height = source.height + wrapped.length * line + 2 * pad;
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, out.width, out.height);
    ctx.drawImage(source, 0, 0);
    ctx.font = font;
    ctx.fillStyle = COLOR.ink;
    ctx.textBaseline = 'top';
    wrapped.forEach((t, i) => ctx.fillText(t, pad, source.height + pad + i * line));
    out.toBlob((blob) => KV.ui.download(`${title()}.png`, blob));
  }

  function saveCsv() {
    const a = state.answer, p = a.place, v = a.verdict, f = (x, n) => (x === null || x === undefined ? '' : x.toFixed(n));
    KV.ui.saveCsv(`${title()}.csv`, [
      ['measured file', measured().file], ['structure', KV.app.structure.name], ['zone axis', p.uvw.join(' ')], ['placement', PLACED[state.placed]],
      ['axis column, row (px)', f(p.pole[0], 3), f(p.pole[1], 3)], ['rotation (deg)', f(p.rotation, 3)], ['scale', f(p.scale, 4)], ['voltage (kV)', p.kV],
      ['verdict', v.result], ['strong bands matched', v.strong_matched, 'of', v.strong], ['RMS offset (px)', f(v.rms_offset_px, 3)], ['correlation', f(a.correlation, 4)], ['best correlation at wrong rotations', f(a.control.best, 4)],
      ...(fits(a) ? [...(confirmed(a) ? [] : [['warning', 'uncertain: the theory agrees with the image only in part, so the tilts below hold only if the zone axis and its position are right']]),
        ['d alpha (deg)', f(a.correction.d_alpha, 4)], ['d beta (deg)', f(a.correction.d_beta, 4)], ['tilt off the zone axis (deg)', f(a.correction.tilt_deg, 4)],
        ['beta sign', state.sent.beta_sign === 1 ? 'pattern moves right as beta rises (assumed)' : 'reversed'],
        ['image taken at alpha, beta (deg)', ...(countedFrom().from ? countedFrom().from.map((x) => f(x, 3)) : ['not entered: the moves count from the tilt at which the image was taken'])],
        ...(countedFrom().target ? [['target alpha, beta (deg)', ...countedFrom().target.map((x) => f(x, 4))]] : []),
        ['angular scale', 'may be up to 6% larger than assumed; the moves and the tilt grow with it']] : []), [],
      ['h', 'k', 'l', 'relative |F|^2 (%)', 'offset (px)', 'profile correlation', 'calculated width (px)', 'Bragg width of the strongest order (px)', 'matches'],
      ...a.bands.map((b) => [...b.hkl, f(100 * b.strength, 1), f(b.offset_px, 3), f(b.r, 3), f(b.model_px, 2), f(braggPx(b.hkl.join(' ')), 2), b.matched === null ? 'too short' : b.matched ? 'yes' : 'no']),
      ...(confirmed(a) ? [[], ['u', 'v', 'w', 'from beam (deg)', 'd alpha (deg)', 'd beta (deg)'], ...a.zone_axes.map((z) => [...z.uvw, z.angle_deg, z.d_alpha, z.d_beta])] : [])]);
  }

  function init() {
    const near = (pixel) => state.place && ready() && $('c-overlay').checked && Math.hypot(pixel[0] - state.place.pole[0], pixel[1] - state.place.pole[1]) * view.scale < 14;
    view = new KV.PatternView($('compare-pattern'), {
      pick: (pixel) => { const hit = ready() && KV.app.pick(state.curves, fullPlace(), pixel); if (hit || state.selected) select(hit || state.selected); },
      hover: (pixel) => { view.canvas.style.cursor = pixel && near(pixel) ? 'grab' : 'default'; },
      dragStart: near,
      drag: (pixel) => {
        state.place.pole = pixel.map((v) => Math.max(-300, Math.min(812, v)));
        state.placed = 'hand';
        state.ticket++;
        Object.assign(state, { answer: null, images: {} });
        writeForm();
        render();
        draw();
      },
      dragEnd: () => changed({ byUser: true }),
    });
    for (const id of [...Object.keys(FIELDS), ...AXIS]) $(id).addEventListener('input', () => edited(id));
    for (const name of ['base', 'zoom']) for (const input of document.querySelectorAll(`input[name="${name}"]`)) input.addEventListener('change', draw);
    for (const id of ['c-overlay', 'c-edges', 'c-centres', 'c-labels', 'c-axes', 'c-edge-kind', 'c-mode']) $(id).addEventListener('change', draw);
    $('c-amount').addEventListener('input', draw);
    $('p-strength').addEventListener('input', () => { draw(); if (state.answer) renderBands(state.answer); });
    $('reset').addEventListener('click', () => reset(false)); // exactly as measured, without a fit
    $('fit').addEventListener('click', () => changed({ fit: ['rotation', ...($('fit-scale').checked ? ['scale'] : [])], byUser: true }));
    $('turn').addEventListener('click', () => changed({ search: true, now: true, byUser: true }));
    $('rank').addEventListener('click', rank);
    $('save-png').addEventListener('click', savePng);
    $('save-csv').addEventListener('click', saveCsv);
    KV.app.onRow($('bands'), select);
    const L = KV.app.limits;
    $('match-rule').textContent = `A band matches if its profile correlation r is at least ${L.match_r.toFixed(2)} and its offset at most ${L.match_offset} px.`;
    reset();
  }

  KV.compare = {
    state, init, draw, reset, render,
    measuredChanged: () => { state.selected = null; reset(); },
    /** Another crystal: a placement that comes from the analysis starts again. One chosen by the user is kept: with a new
     *  rotation if that was searched, and fitted again if it was fitted. If that fit fails, the label says where the placement comes from.
     */
    structureChanged: () => {
      state.selected = null;
      state.pending = {};
      if (state.automatic || ['auto', 'measured', 'start'].includes(state.placed)) { reset(); return; }
      const again = state.placed === 'fit' || state.placed === 'kept';
      if (again) state.placed = 'kept'; // true until the fit with the new crystal has succeeded
      changed({ search: state.placed === 'search' || searchNeeded(), fit: again ? state.fitted : undefined });
    },
    stageChanged: () => changed(),
    shown: () => { draw(); if (!state.answer) request(); },
  };
})(window.KV = window.KV || {});
