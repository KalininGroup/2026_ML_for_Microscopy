/* Unit tests of the page's modules. test_browser.py runs this function inside the program's page, with the
 * CIF files as {name: text}, and gets [{name, error}] back. Based on viewer/tests/tests.js of the project.
 */
async (FILES) => {
  'use strict';
  const { linalg: L, crystal: C, cif: CIF, electron: E, projection: P, theory: T, ui: UI } = KV;
  const tests = [], test = (name, fn) => tests.push({ name, fn });
  const assert = (ok, message) => { if (!ok) throw new Error(message || 'assertion failed'); };
  const close = (a, b, tol, what) => assert(Math.abs(a - b) <= tol, `${what || 'value'}: expected ${b}, got ${a} (tolerance ${tol})`);
  const closeAll = (a, b, tol, what) => { assert(a.length === b.length, `${what}: length`); a.forEach((x, i) => close(x, b[i], tol, `${what}[${i}]`)); };
  const same = (a, b, what) => assert(JSON.stringify(a) === JSON.stringify(b), `${what}: ${JSON.stringify(a)} is not ${JSON.stringify(b)}`);
  function refused(fn, pattern, what) {
    try { fn(); } catch (e) {
      const all = [].concat(e), text = all.map((x) => x.message).join(' | ');
      assert(all.every((x) => x instanceof KV.InputError), `${what}: expected an InputError, got ${e}`);
      assert(pattern.test(text), `${what}: "${text}" does not match ${pattern}`);
      return all[0];
    }
    throw new Error(`${what}: accepted`);
  }
  const gaas = (o = {}) => C.zincBlende(Object.assign({ a: 5.6533, cation: 'Ga', substituent: 'Al', x: 0, anion: 'As' }, o));
  const place = (o = {}) => Object.assign({ uvw: [1, 1, 0], kV: 300, rotation: 8.3, scale: 1, e1: 0.02, e2: 0.01, centre: [257, 255], pole: [291, 193] }, o);
  const keys = (s, d = 1.0) => T.bands(s, d).map((b) => b.key).sort();
  function random(seed) { // mulberry32
    return () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }

  // ----- Electrons, lattice, orientation -----------------------------------------------------------

  test('wavelength and Bragg angle', () => {
    close(E.wavelength(100), 0.0370144, 2e-7, '100 kV');
    close(E.wavelength(200), 0.0250793, 2e-7, '200 kV');
    close(E.wavelength(300), 0.0196875, 2e-7, '300 kV');
    close(E.braggAngle(3.2640, 300), Math.asin(E.wavelength(300) / (2 * 3.2640)), 1e-15, 'theta_B');
  });

  test('lattice matrices of a cubic and a triclinic cell', () => {
    const cubic = gaas().lattice, tri = C.lattice({ a: 5, b: 6, c: 7, alpha: 80, beta: 95, gamma: 110 });
    close(C.dSpacing(cubic, [1, 1, 1]), 5.6533 / Math.sqrt(3), 1e-12, 'd(111)');
    L.matMul(L.transpose(tri.A), tri.B).forEach((row, i) => row.forEach((v, j) => close(v, i === j ? 1 : 0, 1e-12, 'A^T B')));
    close(L.norm(L.matVec(tri.A, [0, 1, 0])), 6, 1e-12, '|b|');
    close(L.deg(Math.acos(L.dot(L.unit(L.matVec(tri.A, [1, 0, 0])), L.unit(L.matVec(tri.A, [0, 1, 0]))))), 110, 1e-9, 'gamma');
  });

  test('crystal axes at rotation 0', () => {
    const lat = gaas().lattice, h = Math.SQRT1_2, f = T.theoryFrame(lat, [1, 1, 0]);
    closeAll(f.flat(), [h, -h, 0, 0, 0, -1, h, h, 0], 1e-12, '[110]: x along [1 -1 0], y along -[001]');
    closeAll(T.theoryFrame(lat, [2, 2, 0]).flat(), f.flat(), 1e-12, '[220] is [110]');
    closeAll(T.theoryFrame(lat, [0, 0, 1])[1], [0, -1, 0], 1e-12, '[001] uses [010] as reference');
    const tri = CIF.read(FILES['triclinic.cif']).lattice;
    for (const uvw of [[1, 1, 0], [0, 0, 1], [2, -1, 3]]) close(L.det(T.theoryFrame(tri, uvw)), 1, 1e-12, `right-handed for ${uvw}`);
    refused(() => T.theoryFrame(lat, [0, 0, 0]), /not a direction/, '[000]');
  });

  test('the zone axis lands on its pixel and its planes cross there', () => {
    for (const s of [gaas(), CIF.read(FILES['hexagonal_sio2.cif']), CIF.read(FILES['triclinic.cif'])]) {
      for (const p of [place(), place({ uvw: [1, 1, 2], rotation: -130, scale: 1.05 }), place({ uvw: [0, 0, 1], kV: 200, pole: [100, 480] })]) {
        const axis = T.zoneAxes(s, p, { x0: -5000, y0: -5000, x1: 5000, y1: 5000 }).find((a) => a.uvw.join() === p.uvw.join());
        closeAll(axis.pixel, p.pole, 1e-6, `pole of ${p.uvw}`);
        const on = T.project(s, T.bands(s, 1.2), p, KV.FRAME, () => 0.005).filter((c) => L.dot(c.band.hkl, p.uvw) === 0);
        assert(on.length >= 2, `bands through ${p.uvw}`);
        for (const c of on) close(T.distance(c, p, p.pole), 0, 1e-9, `(${c.band.key}) through ${p.uvw}`);
      }
    }
  });

  // ----- Projection ------------------------------------------------------------------------------------

  test('points of edges and centre lines lie on their circles and inside the view', () => {
    let count = 0;
    for (const [p, rect] of [[place(), KV.FRAME], [place({ uvw: [1, 2, 3], rotation: 77 }), { x0: -485, y0: -485, x1: 996, y1: 996 }]]) {
      const det = T.detector(p), half = (b) => E.braggAngle(b.drawnD, p.kV);
      for (const c of T.project(gaas(), T.bands(gaas(), 1.0), p, rect, half)) {
        for (const [lines, sine] of [[c.center, 0], [c.plus, Math.sin(half(c.band))], [c.minus, -Math.sin(half(c.band))]]) {
          for (const [x, y] of lines.flat()) {
            assert(x >= rect.x0 - 1e-6 && x <= rect.x1 + 1e-6 && y >= rect.y0 - 1e-6 && y <= rect.y1 + 1e-6, `(${x}, ${y}) is outside`);
            close(L.dot(c.n, T.direction(det, p.centre, [x, y])), sine, 1e-9, `(${c.band.key})`);
            count++;
          }
        }
      }
    }
    assert(count > 1000, `${count} points`);
  });

  test('clipping misses no visible arc and draws no chord across the view', () => {
    const rand = random(12345);
    for (const fov of [10, 150]) {
      const h = Math.tan(L.rad(fov / 2)), walls = P.viewCone(h, h), tol = 1e-4 * h;
      for (let i = 0; i < 120; i++) {
        const n = L.unit([rand() - 0.5, rand() - 0.5, (rand() - 0.5) * (i % 3 ? 2 : 0.05)]);
        for (const c of [0, Math.sin(L.rad(2))]) {
          const lines = P.projectCircle(n, c, walls, tol), circle = P.circle(n, c);
          for (const line of lines) for (let k = 1; k < line.length; k++) close(L.dot(n, P.fromGnomonic((line[k - 1][0] + line[k][0]) / 2, (line[k - 1][1] + line[k][1]) / 2)), c, 2e-4, 'chord');
          if (i % 10) continue;
          for (let k = 0; k < 2000; k++) {
            const s = circle.point((2 * Math.PI * k) / 2000);
            if (!P.inside(walls, s)) continue;
            const g = P.gnomonic(s), gap = Math.min(...lines.flatMap((l) => l.slice(1).map((b, j) => { // distance to the drawn line
              const a = l[j], d = L.sub([...b, 0], [...a, 0]), q = L.dot(d, d), t = q ? Math.max(0, Math.min(1, ((g[0] - a[0]) * d[0] + (g[1] - a[1]) * d[1]) / q)) : 0;
              return Math.hypot(g[0] - a[0] - t * d[0], g[1] - a[1] - t * d[1]);
            })));
            assert(gap < 5 * tol + 1e-9, `a visible point is missing (field ${fov})`);
          }
        }
      }
    }
  });

  // ----- Bands ---------------------------------------------------------------------------------------------

  test('absences: F centring, diamond, body centring', () => {
    for (const b of T.bands(gaas(), 0.9)) for (const o of b.orders) if (o.f2 > 1e-9) assert(new Set(o.hkl.map((v) => Math.abs(v) % 2)).size === 1, `mixed parity (${o.hkl})`);
    assert(keys(gaas()).includes('0 0 2'), 'GaAs has (002)');
    const si = keys(C.zincBlende({ a: 5.431, cation: 'Si', substituent: 'Al', x: 0, anion: 'Si' }));
    assert(si.includes('0 0 4') && !si.includes('0 0 2') && si.includes('1 1 1'), 'diamond starts at (004), not (002)');
    const iron = C.buildStructure({ name: 'Fe', cell: { a: 2.866, b: 2.866, c: 2.866, alpha: 90, beta: 90, gamma: 90 }, ops: C.BUILTIN[229].ops, sites: [{ label: 'Fe', element: 'Fe', occ: 1, frac: [0, 0, 0] }] });
    assert(iron.letter === 'I' && keys(iron).includes('0 1 1') && keys(iron).includes('0 0 2') && !keys(iron).includes('0 0 1'), 'body centring');
  });

  test('parallel planes are one band, drawn at the strongest order', () => {
    const all = T.bands(gaas(), 1.0);
    same(new Set(all.map((b) => T.primitive(b.hkl).join())).size, all.length, 'one entry per plane');
    for (const b of all) assert(!all.some((q) => q !== b && q.hkl.every((v, i) => v === -b.hkl[i])), `(${b.key}) and its opposite`);
    const b002 = all.find((b) => b.key === '0 0 2');
    same(b002.drawn, [0, 0, 4], '(002) is drawn as (004)');
    assert(all.every((b, i) => !i || b.strength <= all[i - 1].strength), 'sorted by strength');
    refused(() => T.bands(gaas({ a: 20 }), 0.05), /too many reflections/, 'absurd d min');
  });

  // ----- Symmetry and cells -----------------------------------------------------------------------------------

  test('built-in space groups: closed groups with the site multiplicities of the International Tables', () => {
    const count = { 216: 96, 225: 192, 221: 48, 229: 96 };
    const sites = { 216: [[[0, 0, 0], 4], [[0.25, 0.25, 0.25], 4], [[0.1, 0.1, 0.1], 16]], 225: [[[0, 0, 0], 4], [[0.25, 0.25, 0.25], 8], [[0, 0.25, 0.25], 24]], 221: [[[0, 0, 0], 1], [[0, 0.5, 0.5], 3]], 229: [[[0, 0, 0], 2], [[0, 0.5, 0.5], 6]] };
    for (const [n, list] of Object.entries(sites)) {
      const { ops } = C.BUILTIN[n];
      same(C.checkOperators(ops, gaas().lattice.G).length, count[n], `operators of No. ${n}`);
      for (const [frac, m] of list) same(C.expand([{ label: 'X', element: 'Ga', occ: 1, frac }], ops).sites[0].multiplicity, m, `No. ${n} at ${frac}`);
    }
  });

  test('operators: fractions, decimals, and rounded coordinates on a 3-fold axis', () => {
    const op = C.parseSymop('1/2+x, -y+0.5, z-1/4'), three = ['x,y,z', '-y,x-y,z', '-x+y,-x,z'].map(C.parseSymop);
    same([op.R.flat(), op.t], [[1, 0, 0, 0, -1, 0, 0, 0, 1], [0.5, 0.5, 0.75]], 'parsed operator');
    const positions = (frac) => C.expand([{ label: 'A', element: 'Ga', occ: 1, frac }], three).positions.length;
    same([positions([0.3333, 0.6667, 0.25]), positions([0.1, 0.2, 0.3])], [1, 3], 'special and general position');
  });

  const atoms = (s) => s.positions.map((p) => p.species.map((x) => x.element).join('/') + p.frac.map((x) => C.wrap(x + 1e-6).toFixed(3)).join()).sort();

  test('every way to write the GaAs cell gives the same eight atoms', () => {
    const ideal = gaas();
    for (const name of ['GaAs_F-43m.cif', 'gaas_symops_listed.cif', 'gaas_p1_full_cell.cif', 'gaas_syntax_features.cif']) {
      const s = CIF.read(FILES[name]);
      same(atoms(s), atoms(ideal), name);
      assert(s.cubic && s.letter === 'F' && s.cell.a === 5.6533, `${name}: cubic F`);
      same(keys(s), keys(ideal), `bands of ${name}`);
    }
    const supplied = CIF.read(FILES['GaAs_supplied.cif']);
    assert(supplied.positions.length === 8 && supplied.letter === 'F' && supplied.cubic, 'supplied GaAs.cif');
    close(supplied.cell.a, 5.7501821, 1e-9, 'its lattice parameter');
  });

  test('primitive cells and supercells of a cubic lattice become the conventional cell', () => {
    const primitive = CIF.read(FILES['gaas_primitive_rhombohedral.cif']);
    close(primitive.cell.a, 5.6533, 1e-3, 'a of the conventional cell');
    same([primitive.positions.length, primitive.letter, primitive.cubic], [8, 'F', true], 'primitive cell');
    assert(primitive.notes.some((n) => /converted to the conventional cubic cell/.test(n)), 'the change is stated');
    same(keys(primitive), keys(gaas()), 'bands');
    const rows = [0, 0.5].flatMap((shift) => gaas().positions.map((p) => [p.species[0].element, p.frac[0] / 2 + shift, p.frac[1], p.frac[2]])); // the cell twice along a
    const double = CIF.read(cifText({ cell: CELL.replace('a 5.6533', 'a 11.3066'), sg: '', symops: ops('x, y, z'),
      sites: SITES.slice(0, SITES.indexOf('Ga1')) + rows.map(([element, ...frac], i) => `${element}${i} ${frac.join(' ')} 1\n`).join('') }));
    close(double.cell.a, 5.6533, 1e-6, 'a from the doubled cell');
    same([atoms(double).length, double.letter], [8, 'F'], 'doubled cell');
  });

  test('crystals that are not cubic are accepted as they are', () => {
    const quartz = CIF.read(FILES['hexagonal_sio2.cif']), tri = CIF.read(FILES['triclinic.cif']);
    same([quartz.cubic, quartz.positions.length, quartz.composition, quartz.letter], [false, 9, { Si: 3, O: 6 }, 'P'], 'quartz');
    same([tri.cubic, tri.positions.length], [false, 2], 'triclinic');
    const cscl = CIF.read(cifText({ sg: '', symops: ops('x, y, z'), sites: SITES.replace('As1 0.25 0.25 0.25', 'As1 0.5 0.5 0.5') }));
    same([cscl.cubic, cscl.letter, keys(cscl).includes('0 0 1')], [true, 'P', true], 'CsCl type');
  });

  test('one rounded coordinate does not bring back forbidden reflections', () => {
    const text = FILES['gaas_p1_full_cell.cif'].replace(/0\.25(0*)(\s+)0\.75/, '0.251$2 0.75'), s = CIF.read(text);
    assert(s.positions.some((p) => p.frac.some((x) => Math.abs(x - 0.251) < 1e-9)), 'one coordinate is displaced');
    same(keys(s), keys(gaas()), 'bands');
  });

  test('Al and Ga share a site; x never changes a given lattice parameter', () => {
    const s = CIF.read(FILES['AlGaAs_x0.30_F-43m.cif']);
    same([s.positions.length, T.forServer(s).atoms.length], [8, 12], 'positions and entries');
    close(s.composition.Al, 1.2, 1e-12, 'Al');
    for (const x of [0, 0.5, 1]) same(gaas({ x }).cell.a, 5.6533, `a at x = ${x}`);
    same([gaas({ x: 1 }).name, gaas({ x: 0.3 }).name], ['AlAs', 'Al0.3Ga0.7As'], 'names');
    refused(() => gaas({ x: 1.5 }), /between 0 and 1/, 'x');
  });

  // ----- CIF errors ------------------------------------------------------------------------------------------------

  const CELL = '_cell_length_a 5.6533\n_cell_length_b 5.6533\n_cell_length_c 5.6533\n_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n';
  const SITES = 'loop_\n_atom_site_label\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n_atom_site_occupancy\nGa1 0 0 0 1\nAs1 0.25 0.25 0.25 1\n';
  const ops = (...list) => 'loop_\n_space_group_symop_operation_xyz\n' + list.map((o) => `'${o}'`).join('\n') + '\n';
  const cifText = ({ cell = CELL, sg = "_space_group_name_H-M_alt 'F -4 3 m'\n", symops = '', sites = SITES } = {}) => 'data_test\n' + cell + sg + symops + sites;

  test('unusable CIF files get a specific message', () => {
    const typed = (t) => SITES.replace('_atom_site_label', '_atom_site_type_symbol').replace('Ga1', t).replace('As1', 'As');
    for (const [what, text, pattern] of [
      ['missing cell length', cifText({ cell: CELL.replace('_cell_length_b 5.6533\n', '') }), /cell length b/],
      ['no atoms', cifText({ sites: '' }), /no atom sites/],
      ['bad number', FILES['bad_number.cif'], /invalid number '5\.65\.33' .* on line 3/],
      ['bad uncertainty', cifText({ sites: SITES.replace('As1 0.25', 'As1 0.25(') }), /invalid number/],
      ['unknown value', cifText({ cell: CELL.replace('a 5.6533', 'a ?') }), /unknown or inapplicable/],
      ['occupancy above 1', cifText({ sites: SITES.replace('Ga1 0 0 0 1', 'Ga1 0 0 0 1.2') }), /occupancy of site Ga1 is 1\.2/],
      ['negative occupancy', cifText({ sites: SITES.replace('Ga1 0 0 0 1', 'Ga1 0 0 0 -0.1') }), /occupancy of site Ga1/],
      ['overfull site', cifText({ sites: SITES + 'Al1 0 0 0 0.4\n' }), /total occupancy 1\.4/],
      ['bad operator', cifText({ symops: ops('x, y, z', 'x, y, q') }), /malformed symmetry operator 'x, y, q'/],
      ['two components', cifText({ symops: ops('x, y, z', 'x, y') }), /three comma-separated/],
      ['not unimodular', cifText({ symops: ops('x, y, z', '2x, y, z') }), /determinant/],
      ['operators against the cell', cifText({ symops: ops('x, y, z', '-y, x-y, z', '-x+y, -x, z') }), /inconsistent with the cell/],
      ['incomplete operators', cifText({ symops: ops('x, y, z', 'y, z, x') }), /do not form a group/],
      ['no identity', cifText({ symops: ops('-x, -y, -z') }), /identity/],
      ['values missing in a loop', cifText({ sites: SITES.replace('As1 0.25 0.25 0.25 1\n', 'As1 0.25 0.25 0.25\n') }), /not a multiple/],
      ['loop without tags', cifText({ sites: 'loop_\n' + SITES.slice(SITES.indexOf('Ga1')) }), /no tags/],
      ['two structures', cifText() + '\ndata_second\n' + CELL, /2 data blocks \(data_test, data_second\)/],
      ['ambiguous origin', cifText({ sg: "_space_group_name_H-M_alt 'F d -3 m'\n" }), /two origin choices/],
      ['group without operators', cifText({ sg: "_space_group_name_H-M_alt 'P 21/c'\n" }), /no built-in data/],
      ['contradicting group', cifText({ sg: "_space_group_name_H-M_alt 'F -4 3 m'\n_space_group_IT_number 225\n" }), /disagrees with number 225/],
      ['empty file', '   \n', /empty/],
      ['text before the block', '_cell_length_a 5\n', /before the first data_ block/],
      ['no block', '# nothing\n', /no data_ block/],
      ['open text field', cifText() + ';\nunterminated\n', /text field/],
      ['Cartesian atoms', cifText({ sites: 'loop_\n_atom_site_label\n_atom_site_cartn_x\n_atom_site_cartn_y\n_atom_site_cartn_z\nGa1 0 0 0\n' }), /Cartesian/],
      ['unknown element', cifText({ sites: SITES.replace('Ga1', 'Qq1') }), /cannot identify the element/],
      ['composite label', cifText({ sites: SITES.replace('Ga1', 'Al/Ga') }), /one row per element/],
      ['composite type', cifText({ sites: typed('Al0.3Ga0.7') }), /element of atom site 'Al0\.3Ga0\.7'/],
      ['huge cell', cifText({ cell: CELL.replace(/5\.6533/g, '40') }), /above 25/],
      ['impossible angles', cifText({ cell: CELL.replace('alpha 90', 'alpha 20').replace('beta 90', 'beta 20'), sg: '', symops: ops('x,y,z') }), /valid cell/],
    ]) refused(() => CIF.read(text), pattern, what);
  });

  // ----- Drawing and text ---------------------------------------------------------------------------------------------

  test('a click picks the band under it; labels do not overlap', () => {
    const box = UI.el('div'), canvas = UI.el('canvas');
    box.append(canvas);
    document.querySelector('.main').append(box);
    try {
      const s = gaas(), p = place({ pole: [257, 255], rotation: 0 }), view = new KV.PatternView(canvas);
      const curves = T.project(s, T.bands(s, 1.2), p, KV.FRAME, (b) => E.braggAngle(b.drawnD, 300)).filter((c) => c.visible);
      const line = curves.find((c) => c.band.key === '2 -2 0').center[0], at = line[Math.round(0.8 * line.length)];
      same([KV.app.pick(curves, p, at), KV.app.pick(curves, p, [at[0] + 2, at[1] + 2])], ['2 -2 0', '2 -2 0'], 'picked band');
      view.show({ curves, edges: true, labels: true, marks: [], selected: '1 -1 1' });
      const rects = view.taken;
      assert(view.size > 300 && rects.length >= 8, `${rects.length} labels on ${view.size} px`);
      rects.forEach((a, i) => rects.slice(i + 1).forEach((b) => assert(a.x >= b.x + b.w - 1 || b.x >= a.x + a.w - 1 || a.y >= b.y + b.h - 1 || b.y >= a.y + a.h - 1, 'two labels overlap')));
    } finally { box.remove(); }
  });

  test('numbers, names and CSV cells', async () => {
    same([UI.typed(' −1.5 '), UI.typed('2e1'), Number.isNaN(UI.typed('')), Number.isNaN(UI.typed('1,5'))], [-1.5, 20, true, true], 'typed numbers');
    same([UI.signed(-0.0001, 2), UI.signed(-1.234, 2), UI.number(-2, 1)], ['+0.00', '−1.23', '−2.0'], 'signs');
    same([UI.stem('23.20 a/b:c.emi'), UI.safe('Al0.3Ga0.7As')], ['23.20 a_b_c', 'Al0.3Ga0.7As'], 'file names');
    let blob = null;
    const make = URL.createObjectURL;
    URL.createObjectURL = (b) => { blob = b; return '#'; };
    try { UI.saveCsv('x.csv', [['=1+1', 'a "b", c', '-1.5', null, '-x']]); } finally { URL.createObjectURL = make; }
    same((await blob.text()).replace('\ufeff', ''), `'=1+1,"a ""b"", c",-1.5,,'-x\r\n`, 'CSV line');
  });

  const results = [];
  for (const t of tests) {
    try { await t.fn(); results.push({ name: t.name, error: null }); } catch (e) { results.push({ name: t.name, error: String((e && e.message) || e) }); }
  }
  return results;
}
