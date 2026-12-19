/* The calculated pattern: scattering factors, bands of a crystal, and their place on the FluCam image.
 * DOM-free. The same formulas as workbench/crystal.py, optics.py and fitting.py; the tests compare
 * both. Image pixels are (column, row) with the row axis pointing down, pixel centres at integers.
 */
(function (KV) {
  'use strict';
  const L = KV.linalg, C = KV.crystal, E = KV.electron, P = KV.projection;

  // ----- Electron scattering factors ------------------------------------------------------------

  // X-ray factors f_x(s) = c + sum a_i exp(-b_i s^2), s = 1/(2d), neutral atoms.
  // D. Waasmaier & A. Kirfel, Acta Cryst. A51 (1995) 416. Only the elements of this project.
  const WAASMAIER_KIRFEL = {
    Al: { a: [4.730796, 2.313951, 1.541980, 1.117564, 3.154754], c: 0.139509, b: [3.628931, 43.051167, 0.095960, 108.932388, 1.555918] },
    Ga: { a: [15.758946, 6.841123, 4.121016, 2.714681, 2.395246], c: -0.847395, b: [3.121754, 0.226057, 12.482196, 66.203621, 0.007238] },
    As: { a: [17.025642, 4.503441, 3.715904, 3.937200, 6.790175], c: -2.984117, b: [2.597739, 0.003012, 14.272119, 50.437996, 0.193015] },
  };
  const MOTT_BETHE = 0.0239337, BOHR = 0.529177, S_MIN = 0.05;
  const MOLIERE = [[0.10, 6.0], [0.55, 1.2], [0.35, 0.3]]; // Thomas-Fermi potential in Moliere's approximation
  const DEBYE_WALLER = 0.6; // angstrom^2, assumed for every atom

  /** Electron scattering factor in angstrom (rest mass) at s = 1/(2d). Tabulated for Al, Ga, As, otherwise approximate. */
  function electronFactor(element, s) {
    const x = Math.max(s, S_MIN), z = C.ELEMENTS.indexOf(element) + 1;
    const t = WAASMAIER_KIRFEL[element];
    if (t) return (MOTT_BETHE * (z - t.c - t.a.reduce((sum, a, i) => sum + a * Math.exp(-t.b[i] * x * x), 0))) / (x * x);
    const radius = (0.8853 * BOHR) / Math.cbrt(z), q = 4 * Math.PI * x;
    return ((2 * z) / BOHR) * MOLIERE.reduce((sum, [w, decay]) => sum + w / (q * q + (decay / radius) ** 2), 0);
  }
  const isApproximate = (element) => !(element in WAASMAIER_KIRFEL);

  // ----- Bands of a crystal -----------------------------------------------------------------------

  /** Shortest integer triple along hkl with the first non-zero index positive. */
  function primitive(hkl) {
    const n = hkl.reduce((a, b) => L.gcd(a, b), 0), v = hkl.map((x) => x / n);
    return v.find((x) => x) < 0 ? v.map((x) => -x || 0) : v;
  }

  const G_MAX = 1.0; // 1/angstrom: orders of a band up to here are considered

  /**
   * One entry per set of parallel planes whose first allowed order has d >= dMin, strongest first:
   * {hkl: first allowed order, key, n: unit normal, d, strength, drawn: order with the largest |F|^2,
   *  drawnD, orders: [{hkl, d, f2}]}. Parallel planes such as (111), (222), (333) form one band.
   */
  function bands(structure, dMin) {
    const lat = structure.lattice, { a, b, c } = structure.cell;
    const span = [a, b, c].map((x) => Math.floor(x / dMin + 1e-9));
    if ((2 * span[0] + 1) * (2 * span[1] + 1) * (2 * span[2] + 1) * structure.positions.length > 2e7) {
      throw new KV.InputError(`too many reflections for this large cell at d min = ${dMin} Å`, 'dmin');
    }
    const found = new Map(), limit = (1 / dMin) * (1 + 1e-9);
    for (let h = 0; h <= span[0]; h++) for (let k = -span[1]; k <= span[1]; k++) for (let l = -span[2]; l <= span[2]; l++) {
      if (!(h > 0 || (h === 0 && k > 0) || (h === 0 && k === 0 && l > 0))) continue;
      const hkl = [h, k, l], g = L.norm(L.matVec(lat.B, hkl));
      if (g > limit) continue;
      const key = primitive(hkl).join(' '), before = found.get(key);
      if (before && before.g <= g) continue;
      if (C.isAbsent(structure, C.elementFactors(structure, hkl))) continue;
      found.set(key, { hkl, g });
    }
    const out = [...found.values()].map(({ hkl, g }) => {
      const orders = [];
      for (let m = 1; m === 1 || m * g <= G_MAX; m++) {
        const index = hkl.map((x) => m * x), s = (m * g) / 2;
        let re = 0, im = 0;
        for (const [el, f] of C.elementFactors(structure, index)) { const e = electronFactor(el, s); re += e * f[0]; im += e * f[1]; }
        orders.push({ hkl: index, d: 1 / (m * g), f2: (re * re + im * im) * Math.exp(-2 * DEBYE_WALLER * s * s) });
      }
      const best = orders.reduce((x, y) => (y.f2 > x.f2 * (1 + 1e-9) ? y : x));
      return { hkl, key: hkl.join(' '), n: L.unit(L.matVec(lat.B, hkl)), d: 1 / g, strength: best.f2, drawn: best.hkl, drawnD: best.d, orders };
    });
    return out.sort((x, y) => y.strength - x.strength || y.d - x.d || (x.key < y.key ? -1 : 1));
  }

  // ----- Place of a crystal on the detector -------------------------------------------------------

  const CALIBRATION = 0.39559; // 1/nm per px, stored in the FluCam EMI files

  /** Crystal axes at rotation 0: z along [uvw], y along minus the part of [001] (or [010]) perpendicular to it. */
  function theoryFrame(lat, uvw) {
    const t = L.matVec(lat.A, uvw);
    if (!(L.norm(t) > 0)) throw new KV.InputError('[0 0 0] is not a direction', 'uvw');
    const z = L.unit(t);
    for (const ref of [[0, 0, 1], [0, 1, 0]]) {
      const r = L.unit(L.matVec(lat.A, ref)), y = L.sub(L.scale(z, L.dot(r, z)), r);
      if (L.norm(y) > 1e-6) { const u = L.unit(y); return [L.cross(u, z), u, z]; }
    }
    throw new Error('no reference direction'); // unreachable: [001] and [010] are not parallel
  }

  /**
   * Flat detector. place: {kV, scale, rotation, e1, e2}, see optics.Geometry. Returns the 2 x 2 matrix from
   * tangent units (x/z, y/z) to pixels, its inverse, and the pixels per radian on the beam axis.
   */
  function detector(place) {
    const ppr = 1 / (E.wavelength(place.kV) * 0.1 * CALIBRATION * place.scale);
    const c = Math.cos(L.rad(place.rotation)), s = Math.sin(L.rad(place.rotation)), { e1, e2 } = place;
    // distortion * diag(1, -1) * rotation
    const D = [[1 - e1 / 2, e2 / 2], [e2 / 2, 1 + e1 / 2]], R = [[c, -s], [-s, -c]];
    const M = D.map((row) => [0, 1].map((j) => ppr * (row[0] * R[0][j] + row[1] * R[1][j])));
    const det = M[0][0] * M[1][1] - M[0][1] * M[1][0];
    return { M, inverse: [[M[1][1] / det, -M[0][1] / det], [-M[1][0] / det, M[0][0] / det]], ppr };
  }

  const toPixel = (det, centre, [x, y]) => [det.M[0][0] * x + det.M[0][1] * y + centre[0], det.M[1][0] * x + det.M[1][1] * y + centre[1]];
  function direction(det, centre, [col, row]) {
    const dx = col - centre[0], dy = row - centre[1];
    return L.unit([det.inverse[0][0] * dx + det.inverse[0][1] * dy, det.inverse[1][0] * dx + det.inverse[1][1] * dy, 1]);
  }

  /** Crystal (Cartesian) to lab rotation that puts the zone axis on its pixel, by the smallest turn from the beam. */
  function orientation(lat, place, det) {
    const [x, y, z] = direction(det, place.centre, place.pole);
    const k = [[0, 0, x], [0, 0, y], [-x, -y, 0]], k2 = L.matMul(k, k);
    const turn = L.identity().map((row, i) => row.map((v, j) => v + k[i][j] + k2[i][j] / (1 + z)));
    return L.matMul(turn, theoryFrame(lat, place.uvw));
  }

  /**
   * Curves of the given bands inside an image rectangle {x0, y0, x1, y1} (pixel coordinates).
   * place: {uvw, kV, scale, rotation, e1, e2, centre: [col, row], pole: [col, row]}.
   * half(band): half width of the drawn edges in radians. Returns [{band, n, center, plus, minus, visible}].
   */
  function project(structure, list, place, rect, half) {
    const det = detector(place), U = orientation(structure.lattice, place, det), [cx, cy] = place.centre, M = det.M;
    const walls = [[-M[0][0], -M[0][1], rect.x0 - cx], [M[0][0], M[0][1], cx - rect.x1], [-M[1][0], -M[1][1], rect.y0 - cy], [M[1][0], M[1][1], cy - rect.y1]];
    const tol = 0.3 / det.ppr, pixels = (lines) => lines.map((line) => line.map((p) => toPixel(det, place.centre, p)));
    return list.map((band) => {
      const n = L.matVec(U, band.n), g = P.projectBand(n, half(band), walls, tol);
      const out = { band, n, center: pixels(g.center), plus: pixels(g.plus), minus: pixels(g.minus) };
      out.visible = out.center.length + out.plus.length + out.minus.length > 0;
      return out;
    });
  }

  /** Angle in radians of the plane of a projected band from an image position. */
  function distance(curve, place, pixel) {
    return Math.asin(Math.min(1, Math.abs(L.dot(curve.n, direction(detector(place), place.centre, pixel)))));
  }

  /** Low-index zone axes [uvw] inside a rectangle: [{uvw, pixel, angle from the beam in degrees}]. */
  function zoneAxes(structure, place, rect, maxIndex = 3) {
    const det = detector(place), U = orientation(structure.lattice, place, det), out = [];
    for (let u = -maxIndex; u <= maxIndex; u++) for (let v = -maxIndex; v <= maxIndex; v++) for (let w = -maxIndex; w <= maxIndex; w++) {
      if ([u, v, w].reduce((a, b) => L.gcd(a, b), 0) !== 1) continue;
      const d = L.matVec(U, L.unit(L.matVec(structure.lattice.A, [u, v, w])));
      if (d[2] < 0.1) continue;
      const pixel = toPixel(det, place.centre, [d[0] / d[2], d[1] / d[2]]);
      if (pixel[0] < rect.x0 || pixel[0] > rect.x1 || pixel[1] < rect.y0 || pixel[1] > rect.y1) continue;
      out.push({ uvw: [u, v, w], pixel, angle: L.deg(Math.acos(Math.min(1, d[2]))) });
    }
    return out;
  }

  /** The structure as the server takes it. */
  function forServer(structure) {
    const { a, b, c, alpha, beta, gamma } = structure.cell;
    return { name: structure.name, cell: [a, b, c, alpha, beta, gamma], translations: structure.translations,
      atoms: structure.positions.flatMap((p) => p.species.map((s) => ({ element: s.element, occupancy: s.occ, frac: p.frac }))) };
  }

  KV.theory = { electronFactor, isApproximate, primitive, bands, theoryFrame, detector, direction, toPixel, orientation, project, distance, zoneAxes, forServer,
    CALIBRATION, DEBYE_WALLER };
})(window.KV = window.KV || {});
