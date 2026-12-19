/* Projection of band centre lines and edges, clipped to the field of view. DOM-free.
 *
 * A band of plane normal n (unit, screen axes) and Bragg angle thetaB consists of three circles
 * on the unit sphere of observation directions s:
 *   centre line  n.s = 0             (great circle)
 *   edges        n.s = +-sin(thetaB) (small circles)
 * The gnomonic projection maps a direction s with s_z > 0 to (X, Y) = (s_x / s_z, s_y / s_z), the
 * position on a flat screen at unit distance, in units of the camera length (tangent units).
 * It maps s and -s to the same point, so the curves do not depend on the beam sign; only the
 * name of the + and - edge does (here + means n.s = +sin(thetaB) with s_z > 0).
 *
 * Clipping is done on the sphere: the field of view |X| <= hx, |Y| <= hy is the cone bounded by
 * four planes through the origin, w.s <= 0. A circle meets each plane in at most two points,
 * found analytically, so every arc inside the view is found exactly, nothing behind the screen
 * (s_z <= 0) is ever projected and no wrap-around branch can appear. Each visible arc is then
 * sampled adaptively until the chord error is below the requested tolerance.
 */
(function (KV) {
  'use strict';
  const L = KV.linalg;
  const TWO_PI = 2 * Math.PI;

  const gnomonic = (s) => [s[0] / s[2], s[1] / s[2]];
  const fromGnomonic = (x, y) => L.unit([x, y, 1]);
  /** Stereographic projection of the upper hemisphere onto the unit disc (90 deg -> radius 1). */
  const stereographic = (s) => [s[0] / (1 + s[2]), s[1] / (1 + s[2])];
  const fromStereographic = (x, y) => {
    const q = x * x + y * y;
    return [(2 * x) / (1 + q), (2 * y) / (1 + q), (1 - q) / (1 + q)];
  };

  /** Bounding planes of the view |X| <= hx, |Y| <= hy (tangent units). */
  const viewCone = (hx, hy) => [[1, 0, -hx], [-1, 0, -hx], [0, 1, -hy], [0, -1, -hy]];
  const inside = (walls, s) => walls.every((w) => L.dot(w, s) <= 1e-12);

  /** Circle n.s = c as a function of an angle phi. */
  function circle(n, c) {
    const pick = Math.abs(n[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
    const e1 = L.unit(L.cross(pick, n)), e2 = L.cross(n, e1);
    const r = Math.sqrt(Math.max(0, 1 - c * c));
    const point = (phi) => {
      const a = r * Math.cos(phi), b = r * Math.sin(phi);
      return [c * n[0] + a * e1[0] + b * e2[0], c * n[1] + a * e1[1] + b * e2[1], c * n[2] + a * e1[2] + b * e2[2]];
    };
    return { e1, e2, r, c, n, point };
  }

  /** Angular intervals [phi0, phi1] of the circle that lie inside the cone. */
  function visibleArcs(circ, walls) {
    const cuts = [];
    for (const w of walls) {
      const A = circ.r * L.dot(w, circ.e1), B = circ.r * L.dot(w, circ.e2), Cc = circ.c * L.dot(w, circ.n);
      const R = Math.hypot(A, B);
      if (R < 1e-15) continue;
      const q = -Cc / R;
      if (q < -1 || q > 1) continue;
      const base = Math.atan2(B, A), d = Math.acos(q);
      for (const phi of [base + d, base - d]) cuts.push(((phi % TWO_PI) + TWO_PI) % TWO_PI);
    }
    if (!cuts.length) return inside(walls, circ.point(0)) ? [[0, TWO_PI]] : [];
    cuts.sort((a, b) => a - b);
    const arcs = [];
    for (let i = 0; i < cuts.length; i++) {
      const a = cuts[i], b = i + 1 < cuts.length ? cuts[i + 1] : cuts[0] + TWO_PI;
      if (b - a < 1e-12) continue;
      if (!inside(walls, circ.point((a + b) / 2))) continue;
      const last = arcs[arcs.length - 1];
      if (last && Math.abs(last[1] - a) < 1e-9) last[1] = b;
      else arcs.push([a, b]);
    }
    if (arcs.length > 1) {
      const first = arcs[0], last = arcs[arcs.length - 1];
      if (Math.abs(last[1] - (first[0] + TWO_PI)) < 1e-9) { last[1] = first[1] + TWO_PI; arcs.shift(); }
    }
    return arcs;
  }

  /** Sample phi in [a, b] so that the projected chord error stays below tol. */
  function sampleArc(point, project, a, b, tol) {
    const out = [project(point(a))];
    const refine = (p0, p1, x0, x1, depth) => {
      const pm = (p0 + p1) / 2, xm = project(point(pm));
      if (depth < 14 && Math.hypot(xm[0] - (x0[0] + x1[0]) / 2, xm[1] - (x0[1] + x1[1]) / 2) > tol) {
        refine(p0, pm, x0, xm, depth + 1);
        refine(pm, p1, xm, x1, depth + 1);
      } else {
        out.push(x1);
      }
    };
    const n0 = Math.max(4, Math.ceil((b - a) / (Math.PI / 90)));
    for (let i = 0; i < n0; i++) {
      const p0 = a + ((b - a) * i) / n0, p1 = a + ((b - a) * (i + 1)) / n0;
      refine(p0, p1, out[out.length - 1], project(point(p1)), 0);
    }
    return out;
  }

  /** Gnomonic polylines of the circle n.s = c inside the view. */
  function projectCircle(n, c, walls, tol) {
    const circ = circle(n, c);
    return visibleArcs(circ, walls).map(([a, b]) => sampleArc(circ.point, gnomonic, a, b, tol));
  }

  /** Centre line and both edges of a band, each a list of polylines in tangent units. */
  function projectBand(n, theta, walls, tol) {
    const s = Math.sin(theta);
    return { center: projectCircle(n, 0, walls, tol), plus: projectCircle(n, s, walls, tol), minus: projectCircle(n, -s, walls, tol) };
  }

  KV.projection = { gnomonic, fromGnomonic, stereographic, fromStereographic, viewCone, inside, circle,
    visibleArcs, sampleArc, projectCircle, projectBand };
})(window.KV = window.KV || {});
