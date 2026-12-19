/* Lattice, symmetry operators, structure expansion, conventional cubic cell, the AlGaAs template
 * and the geometric (unit scattering factor) structure factor per element. DOM-free.
 * Generalised from viewer/js/crystal.js of the project, which accepts cubic F cells only.
 *
 * Lengths in angstrom, angles in degrees. Fractional coordinates refer to the cell axes.
 * Direct matrix A: columns are a, b, c in Cartesian axes (a along x, b in the xy plane), so a
 * lattice direction [uvw] is the Cartesian vector A [u v w]. Reciprocal matrix B = (A^-1)^T:
 * g(hkl) = B [h k l], |g| = 1/d(hkl), no factor 2 pi.
 */
(function (KV) {
  'use strict';
  const L = KV.linalg;

  class InputError extends Error {
    constructor(message, field) {
      super(message);
      this.name = 'InputError';
      this.field = field || null;
    }
  }
  KV.InputError = InputError;

  const ELEMENTS = ('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge ' +
    'As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb ' +
    'Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf ' +
    'Es Fm Md No Lr').split(' ');

  /** Element symbol with standard capitalisation, or null if it is not an element. */
  function element(symbol) {
    const s = String(symbol == null ? '' : symbol).trim();
    const proper = s.charAt(0).toUpperCase() + s.slice(1).toLowerCase();
    return ELEMENTS.includes(proper) ? proper : null;
  }

  const cosd = (x) => (Math.abs(x - 90) < 1e-12 ? 0 : Math.cos(L.rad(x)));

  /** Direct matrix A, reciprocal matrix B and metric tensor G of a cell. */
  function lattice(cell) {
    const { a, b, c, alpha, beta, gamma } = cell;
    for (const [k, v] of Object.entries({ a, b, c })) {
      if (!(v > 0) || !isFinite(v)) throw new InputError(`cell length ${k} must be a positive number`);
    }
    for (const [k, v] of Object.entries({ alpha, beta, gamma })) {
      if (!(v > 0 && v < 180)) throw new InputError(`cell angle ${k} must lie between 0 and 180 degrees`);
    }
    const ca = cosd(alpha), cb = cosd(beta), cg = cosd(gamma), sg = Math.sin(L.rad(gamma));
    const vol2 = 1 - ca * ca - cb * cb - cg * cg + 2 * ca * cb * cg;
    if (vol2 <= 1e-10) throw new InputError('the cell angles do not describe a valid cell');
    const A = [[a, b * cg, c * cb], [0, b * sg, (c * (ca - cb * cg)) / sg], [0, 0, (c * Math.sqrt(vol2)) / sg]];
    return { A, B: L.transpose(L.inv(A)), G: L.matMul(L.transpose(A), A), volume: L.det(A) };
  }

  const dSpacing = (lat, hkl) => 1 / L.norm(L.matVec(lat.B, hkl));

  // ----- Symmetry operators: x' = R x + t in fractional coordinates -------------------------

  const isVar = (ch) => ch === 'x' || ch === 'y' || ch === 'z';
  const NUM = /^(\d+(?:\.\d*)?|\.\d+)(?:\/(\d+(?:\.\d*)?|\.\d+))?/;

  /** Parse an operator such as "-x+1/2, y, z-0.25". Throws InputError if malformed. */
  function parseSymop(text) {
    const bad = (why) => new InputError(`malformed symmetry operator '${text}': ${why}`);
    const parts = String(text).replace(/\s+/g, '').toLowerCase().split(',');
    if (parts.length !== 3) throw bad('expected three comma-separated components');
    const R = [], t = [];
    for (const p of parts) {
      if (!p) throw bad('empty component');
      const row = [0, 0, 0];
      let c = 0, i = 0, first = true;
      while (i < p.length) {
        let sign = 1;
        if (p[i] === '+' || p[i] === '-') { sign = p[i] === '-' ? -1 : 1; i++; }
        else if (!first) throw bad(`unexpected '${p[i]}'`);
        const m = NUM.exec(p.slice(i));
        let coef = null;
        if (m) {
          const den = m[2] === undefined ? 1 : parseFloat(m[2]);
          if (den === 0) throw bad('division by zero');
          coef = parseFloat(m[1]) / den;
          i += m[0].length;
        }
        if (p[i] === '*') {
          if (coef === null || !isVar(p[i + 1])) throw bad("'*' must join a number and x, y or z");
          i++;
        }
        if (i < p.length && isVar(p[i])) {
          row['xyz'.indexOf(p[i])] += sign * (coef === null ? 1 : coef);
          i++;
        } else if (coef !== null) {
          c += sign * coef;
        } else {
          throw bad(i < p.length ? `unexpected '${p[i]}'` : 'dangling sign');
        }
        first = false;
      }
      R.push(row);
      t.push(c);
    }
    if (R.some((row) => row.some((v) => Math.abs(v - Math.round(v)) > 1e-9))) {
      throw bad('the coefficients of x, y and z must be integers');
    }
    const Ri = R.map((row) => row.map(Math.round));
    if (Math.abs(Math.abs(L.det(Ri)) - 1) > 1e-9) throw bad('the rotation part must have determinant +1 or -1');
    return { R: Ri, t: t.map(wrap), text: String(text).trim() };
  }

  function opToText(op) {
    return op.R.map((row, i) => {
      let s = '';
      row.forEach((v, j) => { if (v) s += (v < 0 ? '-' : (s ? '+' : '')) + (Math.abs(v) === 1 ? '' : Math.abs(v)) + 'xyz'[j]; });
      const t = op.t[i];
      if (t) s += '+' + fraction(t);
      return s || '0';
    }).join(',');
  }

  const applyOp = (op, r) => L.add(L.matVec(op.R, r), op.t);

  /** Wrap a fractional coordinate into [0, 1). */
  function wrap(x) {
    let y = x - Math.floor(x);
    if (y > 1 - 1e-9) y = 0;
    return Math.abs(y) < 1e-12 ? 0 : y;
  }

  /** Key that identifies an operator modulo lattice translations (translations to 0.001). */
  function opKey(op) {
    return op.R.flat().join(',') + '|' + op.t.map((x) => ((Math.round(x * 1000) % 1000) + 1000) % 1000).join(',');
  }

  /** Check a list of operators against the cell. Returns the operators with duplicates removed. */
  function checkOperators(ops, G) {
    const unique = new Map();
    for (const op of ops) unique.set(opKey(op), op);
    const list = [...unique.values()];
    if (!unique.has(opKey({ R: L.identity(), t: [0, 0, 0] }))) {
      throw new InputError('the symmetry operator list does not contain the identity x,y,z');
    }
    const gmax = Math.max(...G.flat().map(Math.abs));
    for (const op of list) {
      const Gt = L.matMul(L.matMul(L.transpose(op.R), G), op.R);
      if (Gt.some((row, i) => row.some((v, j) => Math.abs(v - G[i][j]) > 1e-3 * gmax))) {
        throw new InputError(`symmetry operator '${op.text || opToText(op)}' is inconsistent with the cell parameters (it does not preserve the metric)`);
      }
    }
    for (const p of list) {
      for (const q of list) {
        const prod = { R: L.matMul(p.R, q.R), t: L.add(L.matVec(p.R, q.t), p.t) };
        if (!unique.has(opKey(prod))) {
          throw new InputError(`the symmetry operators do not form a group: the product of '${p.text || opToText(p)}' and '${q.text || opToText(q)}' is missing; the list may be incomplete`);
        }
      }
    }
    return list;
  }

  // ----- Built-in space-group data ------------------------------------------------------------
  // Common cubic groups, for CIFs that list no operators. They are generated from signed permutation
  // matrices and checked in the tests against International Tables site multiplicities
  // (F-43m 4a/4c/16e, Fm-3m 4a/8c/24d, Pm-3m 1a/3c, Im-3m 2a/6b).

  const PERMS = [[0, 1, 2, 1], [1, 2, 0, 1], [2, 0, 1, 1], [0, 2, 1, -1], [2, 1, 0, -1], [1, 0, 2, -1]];
  const F_CENTRING = [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]];

  function signedPermutationOps(keep, centring = F_CENTRING) {
    const ops = [];
    for (const [p0, p1, p2] of PERMS) {
      for (let s = 0; s < 8; s++) {
        const signs = [s & 1 ? -1 : 1, s & 2 ? -1 : 1, s & 4 ? -1 : 1];
        if (!keep(signs[0] * signs[1] * signs[2])) continue;
        const R = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
        [p0, p1, p2].forEach((p, i) => { R[i][p] = signs[i]; });
        for (const t of centring) ops.push({ R, t: t.slice() });
      }
    }
    ops.forEach((op) => { op.text = opToText(op); });
    return ops;
  }

  const BUILTIN = {
    216: { symbol: 'F -4 3 m', ops: signedPermutationOps((prod) => prod === 1) }, // -43m: sign product +1
    225: { symbol: 'F m -3 m', ops: signedPermutationOps(() => true) },          // m-3m: all 48
    221: { symbol: 'P m -3 m', ops: signedPermutationOps(() => true, [[0, 0, 0]]) },
    229: { symbol: 'I m -3 m', ops: signedPermutationOps(() => true, [[0, 0, 0], [0.5, 0.5, 0.5]]) },
  };
  const SYMBOLS = {
    'f-43m': 216, 'fm-3m': 225, 'fm3m': 225, 'f23': 196, 'fm-3': 202, 'fd-3': 203, 'f432': 209,
    'f4132': 210, 'f-43c': 219, 'fm-3c': 226, 'fd-3m': 227, 'fd3m': 227, 'fd-3c': 228, 'pn-3': 201,
    'pn-3n': 222, 'pn-3m': 224, 'pm-3m': 221, 'im-3m': 229, 'p1': 1,
  };
  // Space groups listed with two origin choices in International Tables Vol. A.
  const ORIGIN_CHOICES = new Set([48, 50, 59, 68, 70, 85, 86, 88, 125, 126, 129, 130, 133, 134, 137, 138,
    141, 142, 201, 203, 222, 224, 227, 228]);

  /** Space-group number from a Hermann-Mauguin symbol, or null if unknown here. */
  function symbolNumber(name) {
    if (!name) return null;
    const key = String(name).replace(/[\s_]/g, '').toLowerCase().replace(/:[12sz]$/, '');
    return SYMBOLS[key] || null;
  }

  /** Built-in operators for a space group given by name and/or number, or an InputError. */
  function builtinOperators(name, number) {
    const fromName = symbolNumber(name);
    if (fromName && number && fromName !== number) {
      throw new InputError(`space-group name '${name}' (No. ${fromName}) disagrees with number ${number}`);
    }
    const n = number || fromName;
    const label = name || (n ? `No. ${n}` : '');
    if (!n) {
      throw new InputError(label ? `the CIF lists no symmetry operators and space group '${label}' has no built-in data; add the _space_group_symop_operation_xyz loop`
        : 'the CIF lists neither symmetry operators nor a space group');
    }
    if (BUILTIN[n]) return { number: n, symbol: BUILTIN[n].symbol, ops: BUILTIN[n].ops };
    if (n === 1) return { number: 1, symbol: 'P 1', ops: [{ R: L.identity(), t: [0, 0, 0], text: 'x,y,z' }] };
    if (ORIGIN_CHOICES.has(n) && !/:[12sz]$/i.test(String(name || '').trim())) {
      throw new InputError(`space group ${label} has two origin choices and the CIF lists no symmetry operators, so the atom positions are ambiguous; add the _space_group_symop_operation_xyz loop`);
    }
    throw new InputError(`the CIF lists no symmetry operators and space group ${label} has no built-in data here; add the _space_group_symop_operation_xyz loop`);
  }

  // ----- Expansion of the asymmetric unit -----------------------------------------------------

  const POS_TOL = 2e-3; // fractional, per coordinate

  function samePosition(p, q, tol = POS_TOL) {
    for (let k = 0; k < 3; k++) {
      const d = p[k] - q[k];
      if (Math.abs(d - Math.round(d)) > tol) return false;
    }
    return true;
  }

  /**
   * Apply all operators to every site. Equivalent positions are kept once (mod 1, tolerance
   * POS_TOL); different sites landing on one position (e.g. Al and Ga) become several species
   * on that position.
   */
  function expand(sites, ops) {
    const positions = [];
    const info = [];
    for (const site of sites) {
      const orbit = [];
      for (const op of ops) {
        const p = applyOp(op, site.frac).map(wrap);
        if (!orbit.some((q) => samePosition(p, q))) orbit.push(p);
      }
      info.push(Object.assign({}, site, { multiplicity: orbit.length }));
      for (const p of orbit) {
        let pos = positions.find((q) => samePosition(p, q.frac));
        if (!pos) positions.push((pos = { frac: p, species: [] }));
        pos.species.push({ element: site.element, occ: site.occ, label: site.label });
      }
    }
    return { positions, sites: info };
  }

  const fmtNum = (x, n = 4) => String(+x.toFixed(n));

  /** Short fraction for display: multiples of 1/24 as p/q, otherwise a decimal. */
  function fraction(x) {
    const k = Math.round(x * 24);
    if (Math.abs(x * 24 - k) > 1e-4) return fmtNum(x);
    if (k === 0) return '0';
    const g = L.gcd(k, 24);
    return 24 / g === 1 ? String(k / g) : `${k / g}/${24 / g}`;
  }
  const fmtPos = (p) => p.map(fraction).join(', ');

  const signature = (pos) => pos.species.map((s) => `${s.element}:${s.occ.toFixed(3)}`).sort().join(' ');

  /** Nearest fraction p/q with q <= 12 if it lies within 3e-3, otherwise the number itself. */
  function snap(x) {
    for (let q = 1; q <= 12; q++) if (Math.abs(x - Math.round(x * q) / q) < 3e-3) return wrap(Math.round(x * q) / q);
    return x;
  }

  /**
   * Translations shorter than the cell that map every atom onto an identical one: the centring
   * vectors of an F, I, C or R cell, or the repeats of a supercell. Without the zero vector.
   */
  function centringVectors(positions) {
    const groups = new Map();
    for (const pos of positions) {
      const s = signature(pos);
      if (!groups.has(s)) groups.set(s, []);
      groups.get(s).push(pos.frac);
    }
    const rarest = [...groups.values()].sort((a, b) => a.length - b.length)[0];
    const out = [];
    for (const other of rarest.slice(1)) {
      const t = L.sub(other, rarest[0]).map(wrap).map(snap);
      const ok = [...groups.values()].every((list) => list.every((p) => list.some((q) => samePosition(L.add(p, t), q, 4e-3))));
      if (ok) out.push(t);
    }
    return out;
  }

  /** Lattice letter for a set of centring vectors (a description only). */
  function latticeLetter(translations) {
    const text = translations.map((t) => t.map(fraction).join(' ')).sort().join('; ');
    return { '': 'P', '0 1/2 1/2; 1/2 0 1/2; 1/2 1/2 0': 'F', '1/2 1/2 1/2': 'I', '0 1/2 1/2': 'A', '1/2 0 1/2': 'B', '1/2 1/2 0': 'C',
      '1/3 2/3 2/3; 2/3 1/3 1/3': 'R', '1/3 2/3 1/3; 2/3 1/3 2/3': 'R' }[text] || null;
  }

  /**
   * Three perpendicular lattice vectors of equal length (the conventional cubic cell), as integer or
   * fractional combinations of the cell axes, or null if the lattice is not cubic. Among the
   * equivalent choices the axes closest to the given ones are taken.
   */
  function cubicAxes(lat, translations) {
    const vectors = [];
    for (const t of [[0, 0, 0], ...translations]) {
      for (let i = -2; i <= 2; i++) for (let j = -2; j <= 2; j++) for (let k = -2; k <= 2; k++) {
        const f = [t[0] + i, t[1] + j, t[2] + k], v = L.matVec(lat.A, f), len = L.norm(v);
        if (len > 1e-6) vectors.push({ f, v, len });
      }
    }
    vectors.sort((a, b) => a.len - b.len);
    const axes = L.transpose(lat.A).map(L.unit);
    const square = (a, b) => Math.abs(L.dot(a.v, b.v)) < 5e-4 * a.len * b.len;
    for (let s = 0; s < vectors.length;) {
      let e = s;
      while (e < vectors.length && vectors[e].len < vectors[s].len * (1 + 5e-4)) e++;
      const shell = vectors.slice(s, e);
      let best = null;
      for (const a of shell) for (const b of shell) {
        if (!square(a, b)) continue;
        for (const c of shell) {
          if (!square(a, c) || !square(b, c) || L.det([a.v, b.v, c.v]) < 0) continue;
          const score = L.dot(L.unit(a.v), axes[0]) + L.dot(L.unit(b.v), axes[1]) + L.dot(L.unit(c.v), axes[2]);
          if (!best || score > best.score + 1e-9) best = { score, rows: [a.f, b.f, c.f], a: (a.len + b.len + c.len) / 3 };
        }
      }
      if (best) return best;
      s = e;
    }
    return null;
  }

  /** The atoms of a structure in the cell spanned by `rows` (new axes in terms of the old ones). */
  function changeCell(positions, rows) {
    const toNew = L.inv(L.transpose(rows)); // old fractional coordinates to new ones
    const reach = [0, 1, 2].map((k) => Math.ceil(rows.reduce((s, r) => s + Math.abs(r[k]), 0)) + 1);
    const out = [];
    for (const pos of positions) {
      for (let i = -reach[0]; i <= reach[0]; i++) for (let j = -reach[1]; j <= reach[1]; j++) for (let k = -reach[2]; k <= reach[2]; k++) {
        const raw = L.matVec(toNew, L.add(pos.frac, [i, j, k]));
        if (raw.some((x) => x < -1e-3 || x > 1 - 1e-3)) continue;
        const frac = raw.map(wrap);
        if (!out.some((q) => samePosition(q.frac, frac))) out.push({ frac, species: pos.species });
      }
    }
    return out;
  }

  const isCubicCell = (c) => Math.abs(c.a - c.b) <= 5e-4 * c.a && Math.abs(c.a - c.c) <= 5e-4 * c.a && [c.alpha, c.beta, c.gamma].every((x) => Math.abs(x - 90) <= 0.03);
  const MAX_ATOMS = 800, MAX_LENGTH = 25;

  /**
   * Validate, expand and check a structure description. Any cell is accepted. A cubic lattice that is
   * given in a primitive cell or a supercell is converted to its conventional cubic cell, so that
   * indices such as [1 1 0] have their usual meaning.
   * input: {name, source, cell, spaceGroup, ops, symmetrySource, sites: [{label, element, occ, frac}], notes}
   */
  function buildStructure(input) {
    let cell = Object.assign({}, input.cell), lat = lattice(cell);
    if (Math.max(cell.a, cell.b, cell.c) > MAX_LENGTH) throw new InputError(`cell lengths above ${MAX_LENGTH} Å are not supported`);
    const ops = checkOperators(input.ops, lat.G);
    if (!input.sites.length) throw new InputError('the structure has no atom sites');
    const labels = new Set();
    for (const s of input.sites) {
      if (labels.has(s.label)) throw new InputError(`duplicate atom site label '${s.label}'`);
      labels.add(s.label);
      if (!(s.occ > 0 && s.occ <= 1)) throw new InputError(`occupancy of site ${s.label} is ${s.occ}; it must lie in (0, 1]`);
    }
    let { positions, sites } = expand(input.sites, ops);
    for (const pos of positions) {
      const total = pos.species.reduce((sum, s) => sum + s.occ, 0);
      if (total > 1 + 1e-3) {
        throw new InputError(`total occupancy ${fmtNum(total)} > 1 at (${fmtPos(pos.frac)}): ${pos.species.map((s) => `${s.label} ${fmtNum(s.occ)}`).join(' + ')}`);
      }
    }
    if (positions.length > MAX_ATOMS) throw new InputError(`the cell holds ${positions.length} atom positions; at most ${MAX_ATOMS} are supported`);
    const notes = (input.notes || []).slice();
    let translations = centringVectors(positions);
    const cubic = cubicAxes(lat, translations);
    if (cubic && !(isCubicCell(cell) && Math.abs(cubic.a - cell.a) < 1e-3 * cell.a)) {
      const was = `a = ${fmtNum(cell.a)}, b = ${fmtNum(cell.b)}, c = ${fmtNum(cell.c)} Å, α = ${fmtNum(cell.alpha, 3)}°, β = ${fmtNum(cell.beta, 3)}°, γ = ${fmtNum(cell.gamma, 3)}°`;
      positions = changeCell(positions, cubic.rows);
      cell = { a: cubic.a, b: cubic.a, c: cubic.a, alpha: 90, beta: 90, gamma: 90 };
      lat = lattice(cell);
      translations = centringVectors(positions);
      notes.push(`The CIF uses another cell of this cubic lattice (${was}). It was converted to the conventional cubic cell, a = ${fmtNum(cell.a)} Å; all indices on this page refer to the conventional cell.`);
    }
    const composition = {};
    for (const pos of positions) for (const s of pos.species) composition[s.element] = (composition[s.element] || 0) + s.occ;
    return {
      name: input.name, source: input.source, cell, lattice: lat, cubic: !!cubic, translations, letter: latticeLetter(translations),
      spaceGroup: input.spaceGroup, symmetrySource: input.symmetrySource, nOps: ops.length,
      sites, positions, composition, notes,
    };
  }
  // ----- Template: zinc blende (F-43m), conventional cubic cell -------------------------------

  const ZB_OPS = BUILTIN[216].ops;

  /**
   * Zinc blende with site A at (0,0,0) and site B at (1/4,1/4,1/4). Site A holds `cation` with
   * occupancy 1 - x and `substituent` with occupancy x, e.g. Al(x)Ga(1-x)As. The lattice
   * parameter is taken as given; x never changes it.
   */
  function zincBlende({ a, cation, substituent, x, anion, name, source }) {
    const errors = [];
    const cat = element(cation), an = element(anion), sub = element(substituent);
    if (!(a > 0 && isFinite(a))) errors.push(new InputError('a must be a positive number of ångström', 'a'));
    else if (a < 1 || a > 50) errors.push(new InputError('a must lie between 1 and 50 Å', 'a'));
    if (!cat) errors.push(new InputError(`'${cation}' is not an element symbol`, 'cation'));
    if (!an) errors.push(new InputError(`'${anion}' is not an element symbol`, 'anion'));
    if (!(x >= 0 && x <= 1)) errors.push(new InputError('x must lie between 0 and 1', 'x'));
    if (x > 0 && !sub) errors.push(new InputError(`'${substituent}' is not an element symbol`, 'substituent'));
    else if (x > 0 && sub === cat) errors.push(new InputError('the substituent must differ from the site A element', 'substituent'));
    if (errors.length) throw errors;
    const sites = [];
    if (x < 1) sites.push({ label: `${cat}_A`, element: cat, occ: 1 - x, frac: [0, 0, 0] });
    if (x > 0) sites.push({ label: `${sub}_A`, element: sub, occ: x, frac: [0, 0, 0] });
    sites.push({ label: `${an}_B`, element: an, occ: 1, frac: [0.25, 0.25, 0.25] });
    const r = (v) => fmtNum(v, 3);
    const formula = x === 0 ? `${cat}${an}` : x === 1 ? `${sub}${an}` : `${sub}${r(x)}${cat}${r(1 - x)}${an}`;
    return buildStructure({
      name: name || (cat === an && x === 0 ? `${cat} (diamond type)` : formula),
      source: source || 'manual', cell: { a, b: a, c: a, alpha: 90, beta: 90, gamma: 90 },
      spaceGroup: 'F -4 3 m', ops: ZB_OPS, symmetrySource: 'built-in F -4 3 m (No. 216), 96 operators',
      sites, notes: [],
    });
  }

  // ----- Geometric structure factor -----------------------------------------------------------

  /**
   * Sum over the cell of occupancy * exp(+2 pi i g.r) for each element separately (unit
   * scattering factors). Returns Map element -> [re, im].
   * Reflections forbidden by a centring translation are exactly zero: the centring was verified only
   * within a tolerance, so summing rounded coordinates could leave a spurious remainder.
   */
  function elementFactors(structure, hkl) {
    const out = new Map();
    if (structure.translations.some((t) => { const x = L.dot(hkl, t); return Math.abs(x - Math.round(x)) > 1e-3; })) {
      for (const el of Object.keys(structure.composition)) out.set(el, [0, 0]);
      return out;
    }
    for (const pos of structure.positions) {
      const ph = 2 * Math.PI * (hkl[0] * pos.frac[0] + hkl[1] * pos.frac[1] + hkl[2] * pos.frac[2]);
      const c = Math.cos(ph), s = Math.sin(ph);
      for (const sp of pos.species) {
        const f = out.get(sp.element) || [0, 0];
        f[0] += sp.occ * c;
        f[1] += sp.occ * s;
        out.set(sp.element, f);
      }
    }
    return out;
  }
  /** True if every element's factor vanishes, i.e. absent for any scattering factors. */
  function isAbsent(structure, factors) {
    for (const [el, f] of factors) {
      if (Math.hypot(f[0], f[1]) > 1e-4 * Math.max(1, structure.composition[el])) return false;
    }
    return true;
  }

  KV.crystal = { element, lattice, dSpacing, parseSymop, opToText, applyOp, wrap, checkOperators,
    builtinOperators, symbolNumber, BUILTIN, ELEMENTS, expand, samePosition, fraction, fmtPos, fmtNum,
    centringVectors, cubicAxes, buildStructure, zincBlende, elementFactors, isAbsent };
})(window.KV = window.KV || {});
