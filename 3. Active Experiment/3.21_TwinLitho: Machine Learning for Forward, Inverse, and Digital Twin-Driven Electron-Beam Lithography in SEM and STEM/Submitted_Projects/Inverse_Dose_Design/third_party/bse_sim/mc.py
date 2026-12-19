"""Single-scattering Monte Carlo of electron trajectories (after D. C. Joy,
"Monte Carlo Modeling for Electron Microscopy and Microanalysis", 1995).

Physics
-------
* Elastic scattering: screened Rutherford cross section with the relativistic
  correction, screening parameter alpha = 3.4e-3 Z^0.67 / E.
* Energy loss: continuous slowing down, Bethe stopping power with the
  Joy-Luo low-energy correction (k = 0.85), summed over the elements of a
  compound by mass fraction.
* Compounds: the struck atom is chosen in proportion to its share of the
  total cross section.

Geometry handling
-----------------
Each free path is drawn from an exponential law. If it is longer than
`max_step` nm, the electron moves `max_step` without scattering and draws a
new path from wherever it lands (exact for a Poisson process, by
memorylessness). This lets electrons cross boundaries between materials
with a resolution of `max_step`.

Units: energies in keV, lengths in nm.
"""
import math

import numpy as np
from numba import njit, prange

N_A = 6.02214076e23
CM_TO_NM = 1e7


@njit(cache=True, inline="always")
def _material_at(x, y, z, layer_top, layer_mat, box, box_mat):
    m = layer_mat[0]
    for i in range(layer_top.shape[0]):
        if z >= layer_top[i]:
            m = layer_mat[i]
    for b in range(box.shape[0]):
        if (box[b, 0] <= x < box[b, 1] and box[b, 2] <= y < box[b, 3]
                and box[b, 4] <= z < box[b, 5]):
            m = box_mat[b]
    return m


@njit(cache=True, parallel=True)
def _transport(E0, x0, y0, n, tilt, e_cut, max_step, seed,
               layer_top, layer_mat, box, box_mat,
               nel, Z, A, count, rho, M, ascale, se_eps, se_lam, path, path_len):
    out_E = np.full(n, -1.0)       # exit energy of backscattered electrons, -1 if absorbed
    out_x = np.zeros(n)            # exit point on the surface
    out_y = np.zeros(n)
    out_cz = np.zeros(n)           # exit direction cosine (negative = leaving)
    out_zmax = np.zeros(n)         # deepest point reached
    out_se = np.zeros(n)           # expected number of escaping secondary electrons
    for i in prange(n):
        _one_electron(i, E0, x0, y0, tilt, e_cut, max_step, seed,
                      layer_top, layer_mat, box, box_mat, nel, Z, A, count, rho, M, ascale,
                      se_eps, se_lam, out_E, out_x, out_y, out_cz, out_zmax, out_se, path, path_len)
    return out_E, out_x, out_y, out_cz, out_zmax, out_se


@njit(cache=True)
def _one_electron(i, E0, x0, y0, tilt, e_cut, max_step, seed,
                  layer_top, layer_mat, box, box_mat, nel, Z, A, count, rho, M, ascale,
                  se_eps, se_lam, out_E, out_x, out_y, out_cz, out_zmax, out_se, path, path_len):
    np.random.seed(seed + i * 7919)
    sig = np.zeros(3)
    x, y, z = x0, y0, 0.0
    cx, cy, cz = math.sin(tilt), 0.0, math.cos(tilt)
    E = E0
    zmax = 0.0
    se = 0.0
    rec = i < path.shape[0]
    if rec:
        path[i, 0, 0], path[i, 0, 1] = x, z
        path_len[i] = 1
    while True:
        m = _material_at(x, y, z, layer_top, layer_mat, box, box_mat)
        # --- elastic cross sections, cm^2 per atom
        total = 0.0
        for k in range(nel[m]):
            zk = Z[m, k]
            alpha = ascale[m, k] * 3.4e-3 * zk ** 0.67 / E
            rel = (E + 511.0) / (E + 1024.0)
            s = 5.21e-21 * (zk * zk) / (E * E) * (4.0 * math.pi / (alpha * (1.0 + alpha))) * rel * rel
            sig[k] = count[m, k] * s
            total += sig[k]
        lam = M[m] / (N_A * rho[m] * total) * CM_TO_NM  # mean free path, nm
        # --- stopping power, keV/nm (Joy-Luo)
        dEds = 0.0
        for k in range(nel[m]):
            zk = Z[m, k]
            J = (9.76 * zk + 58.5 * zk ** -0.19) * 1e-3
            w = count[m, k] * A[m, k] / M[m]
            arg = 1.166 * (E + 0.85 * J) / J
            dEds += 78500.0 * rho[m] * w * zk / (A[m, k] * E) * math.log(arg)
        dEds /= CM_TO_NM
        # --- step
        step = -lam * math.log(1.0 - np.random.random())
        scatter = True
        if step > max_step:
            step = max_step
            scatter = False
        # don't lose more than 20% of the energy in one step
        if dEds * step > 0.2 * E:
            step = 0.2 * E / dEds
            scatter = False
        # --- secondary electrons made along this step that escape (analytic average
        # of 0.5 exp(-z/lambda) over the straight step, cut at the surface)
        z1 = z
        z2 = z + step * cz
        dE = dEds * step
        if z2 < 0.0:  # only the part of the step inside the sample deposits energy
            dE *= z1 / (z1 - z2)
            z2 = 0.0
        lamse = se_lam[m]
        if abs(z2 - z1) > 1e-9:
            esc = lamse * (math.exp(-z1 / lamse) - math.exp(-z2 / lamse)) / (z2 - z1)
        else:
            esc = math.exp(-z1 / lamse)
        se += 0.5 * esc * dE * 1000.0 / se_eps[m]
        x += step * cx
        y += step * cy
        z += step * cz
        E -= dEds * step
        if z > zmax:
            zmax = z
        if rec and path_len[i] < path.shape[1] and (scatter or z < 0.0):
            path[i, path_len[i], 0], path[i, path_len[i], 1] = x, z
            path_len[i] += 1
        if z < 0.0:  # left through the surface: backscattered
            out_E[i] = max(E, 0.0)
            # back-project onto z = 0
            t = z / cz
            out_x[i] = x - t * cx
            out_y[i] = y - t * cy
            out_cz[i] = cz
            break
        if E < e_cut:
            break
        if not scatter:
            continue
        # --- pick the struck element
        r = np.random.random() * total
        k = 0
        acc = sig[0]
        while acc < r and k < nel[m] - 1:
            k += 1
            acc += sig[k]
        alpha = ascale[m, k] * 3.4e-3 * Z[m, k] ** 0.67 / E
        R = np.random.random()
        cos_t = 1.0 - 2.0 * alpha * R / (1.0 + alpha - R)
        cos_t = min(1.0, max(-1.0, cos_t))
        sin_t = math.sqrt(1.0 - cos_t * cos_t)
        phi = 2.0 * math.pi * np.random.random()
        cp, sp = math.cos(phi), math.sin(phi)
        if abs(cz) > 0.99999:
            cx, cy, cz = sin_t * cp, sin_t * sp, (1.0 if cz > 0 else -1.0) * cos_t
        else:
            t = math.sqrt(1.0 - cz * cz)
            ncx = cx * cos_t + sin_t * (cx * cz * cp - cy * sp) / t
            ncy = cy * cos_t + sin_t * (cy * cz * cp + cx * sp) / t
            ncz = cz * cos_t - t * sin_t * cp
            norm = math.sqrt(ncx * ncx + ncy * ncy + ncz * ncz)
            cx, cy, cz = ncx / norm, ncy / norm, ncz / norm
    out_zmax[i] = zmax
    out_se[i] = se


class Result:
    """Outcome of one beam position."""

    def __init__(self, E0, n, exit_E, exit_x, exit_y, exit_cz, zmax, se):
        self.E0, self.n = E0, n
        self.exit_E = exit_E  # per electron, -1 if absorbed (aligned by seed across runs)
        bse = exit_E >= 0
        self.bse_E = exit_E[bse]
        self.bse_x, self.bse_y, self.bse_cz = exit_x[bse], exit_y[bse], exit_cz[bse]
        self.zmax = zmax
        self.se = se  # expected escaping SE per electron (SE1 + SE2 together)

    def eta(self, e_min=0.05, e_max=None):
        """Backscatter coefficient: BSE per incident electron.

        By convention BSE have E > 50 eV. `e_min`/`e_max` (keV) give an
        energy-filtered yield, as with an energy-selective BSE detector.
        """
        sel = self.bse_E > e_min
        if e_max is not None:
            sel &= self.bse_E <= e_max
        return sel.sum() / self.n

    def delta(self):
        """Secondary electron yield: escaping SE per incident electron."""
        return float(self.se.mean())

    def delta_err(self):
        return float(self.se.std(ddof=1) / math.sqrt(self.n))

    def eta_err(self, **kw):
        e = self.eta(**kw)
        return math.sqrt(max(e * (1 - e), 1e-12) / self.n)


def simulate(sample, E0, n=10000, x=0.0, y=0.0, tilt_deg=0.0, e_cut=0.05,
             max_step=5.0, seed=1, alpha_scale=None):
    """Fire `n` electrons of energy `E0` keV at (x, y) nm. Returns a Result."""
    g = sample.pack(alpha_scale)
    t = g["materials"]
    out = _transport(float(E0), float(x), float(y), int(n), math.radians(tilt_deg),
                     float(e_cut), float(max_step), int(seed),
                     g["layer_top"], g["layer_mat"], g["box"], g["box_mat"],
                     t["nel"], t["Z"], t["A"], t["count"], t["rho"], t["M"], t["ascale"],
                     t["se_eps"], t["se_lam"], np.zeros((0, 1, 2)), np.zeros(0, np.int64))
    return Result(E0, n, *out)


def trajectories(sample, E0, n=50, x=0.0, max_points=500, max_step=5.0, seed=1, e_cut=0.05):
    """Record the (x, z) path of `n` electrons, at each elastic scattering event.

    Returns (list of (k, 2) arrays, exit energies with -1 for absorbed).
    """
    g = sample.pack()
    t = g["materials"]
    path = np.zeros((n, max_points, 2))
    path_len = np.zeros(n, np.int64)
    out = _transport(float(E0), float(x), 0.0, int(n), 0.0, float(e_cut), float(max_step), int(seed),
                     g["layer_top"], g["layer_mat"], g["box"], g["box_mat"],
                     t["nel"], t["Z"], t["A"], t["count"], t["rho"], t["M"], t["ascale"],
                     t["se_eps"], t["se_lam"], path, path_len)
    return [path[i, :path_len[i]] for i in range(n)], out[0]


def line_scan(sample, E0, xs, n=5000, y=0.0, seed=1, **kw):
    """BSE yield at each x in `xs` (nm). Returns (eta, eta_err, results)."""
    results = [simulate(sample, E0, n=n, x=x, y=y, seed=seed + 100003 * j, **kw)
               for j, x in enumerate(xs)]
    eta = np.array([r.eta() for r in results])
    err = np.array([r.eta_err() for r in results])
    return eta, err, results


def kanaya_okayama_range(material, E0):
    """Kanaya-Okayama electron range in nm (mass-weighted Z and A for compounds)."""
    from . import materials as mats
    m = mats.get(material)
    w = np.array([c * mats.ELEMENTS[s][1] for s, c in m.composition])
    w = w / w.sum()
    Zs = np.array([mats.ELEMENTS[s][0] for s, _ in m.composition])
    As = np.array([mats.ELEMENTS[s][1] for s, _ in m.composition])
    Zeff, Aeff = float(w @ Zs), float(w @ As)
    return 0.0276 * Aeff * E0 ** 1.67 / (Zeff ** 0.889 * m.density) * 1000.0
