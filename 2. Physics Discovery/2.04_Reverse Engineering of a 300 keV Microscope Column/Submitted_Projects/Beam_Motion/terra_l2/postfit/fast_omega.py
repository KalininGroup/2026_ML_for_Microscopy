"""Fast exact model of the beam-current ratio (L3 condenser block), validated against emtwin.

The oracle's current is 1 nA * Omega / Omega0 with Omega = pi R_ap^2 / |det M[:2,2:]|, M the paraxial map source ->
C2 aperture (oracle.py acquire / _maps). In the Larmor frame det M[:2,2:] = m12^2, m12 the scalar solution of the
relativistic paraxial ray equation (Hawkes & Kasper):
    r'' + gamma phi' / (2 phi^) r' + (gamma phi'' + eta^2 B^2) / (4 phi^) r = 0,
    phi^ = phi (1 + eps phi), gamma = 1 + 2 eps phi, eta^2 = e / 2m,
with the axial potential phi (gun lens + accelerator: public, fixed) and the axial field B = sum of the Glaser bells of
C1, C2, C3 (emtwin RaySim._glaser_local: B = Bn (a^2/(a^2+s^2) - gK), |s| < K a, Bn = B0/(1-gK), gK = 1/(1+K^2)).
Source -> z0 = 300 mm (no magnetic field for any admissible C1) is emtwin's own paraxial map, computed once.
z0 -> aperture: RK4 on a uniform grid, all settings at once (numba). Only public design data are used.
"""
import math, numpy as np
from numba import njit
from ..design import NOMINAL
Q_E, M_E, C_L = 1.602176634e-19, 9.1093837015e-31, 299792458.0   # emtwin RaySim constants
EPS = Q_E / (2 * M_E * C_L ** 2)
ETA = math.sqrt(Q_E / (2 * M_E))

Z0 = 0.300
LENSES = ("c1_lens", "c2_lens", "c3_lens")


@njit(cache=True, fastmath=False)
def _rk4(x0, v0, z0, dz, n, P, P1, P2, F, A):
    """P, P1, P2: phi, phi', phi'' on the half-step grid (2n+1); F: lens shapes (nl, 2n+1); A: amplitudes (ns, nl).
    Returns x at the end for every setting."""
    ns, nl = A.shape
    out = np.empty(ns)
    for s in range(ns):
        x = x0
        v = v0
        for i in range(n):
            # coefficients at z_i, z_i + dz/2, z_i + dz
            k = 2 * i
            c1 = np.empty(3)
            c2 = np.empty(3)
            for j in range(3):
                idx = k + j
                ph = P[idx]
                phh = ph * (1.0 + EPS_ * ph)
                gam = 1.0 + 2.0 * EPS_ * ph
                B = 0.0
                for l in range(nl):
                    B += A[s, l] * F[l, idx]
                c1[j] = gam * P1[idx] / (2.0 * phh)
                c2[j] = (gam * P2[idx] + ETA2_ * B * B) / (4.0 * phh)
            # x' = v ; v' = -c1 v - c2 x
            k1x = v
            k1v = -c1[0] * v - c2[0] * x
            xa = x + 0.5 * dz * k1x
            va = v + 0.5 * dz * k1v
            k2x = va
            k2v = -c1[1] * va - c2[1] * xa
            xb = x + 0.5 * dz * k2x
            vb = v + 0.5 * dz * k2v
            k3x = vb
            k3v = -c1[1] * vb - c2[1] * xb
            xc = x + dz * k3x
            vc = v + dz * k3v
            k4x = vc
            k4v = -c1[2] * vc - c2[2] * xc
            x = x + dz / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
            v = v + dz / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
        out[s] = x
    return out


EPS_ = EPS
ETA2_ = ETA * ETA


class FastOmega:
    """log Omega ratios for settings (c1, c2, c3, d1, d2, d3) under a parameter dict {(element, key): value}."""

    def __init__(self, n_steps=6000):
        from emtwin.MicroscopeBuilder import build, load_tree
        from emtwin.RaySim import RaySim
        from tem_twin3.column_oracle.oracle import NOMINAL_COLUMN
        sc = build(load_tree(str(NOMINAL_COLUMN)))
        for name, row in NOMINAL.items():
            if row["kind"] == "lens":
                sc.element(name).params["peak_field"] = row["peak_field_T_at_1"]
        rs = RaySim(sc, rtol=1.e-8)
        self.phi0 = float(rs.phi0)
        M, _ = rs._paraxial_map(sc.source.z, Z0)               # no magnetic field before Z0: x-plane is decoupled
        self.x0, self.v0 = float(M[0, 2]), float(M[2, 2])     # ray from the source axis with unit initial slope
        self.steps = rs.steps.copy()
        self.B_nom = {n: float(NOMINAL[n]["peak_field_T_at_1"]) for n in LENSES}
        self.n = n_steps
        self.base = {(n, k): float(NOMINAL[n][k]) for n in LENSES
                     for k in ("z_mm", "gain", "half_width_mm")}
        self.base.update({(n, "hysteresis"): 0.0 for n in LENSES})
        self.base[("c2_aperture", "z_mm")] = NOMINAL["c2_aperture"]["z_mm"]

    def _axial(self, z):
        U0 = np.full_like(z, self.phi0); U1 = np.zeros_like(z); U2 = np.zeros_like(z)
        for zs, d, dU, K in self.steps:
            u = (z - zs) / d
            full = u >= K
            mid = (u > -K) & ~full
            T = np.tanh(u[mid]); s2 = 1 - T * T
            U0 = U0 + dU * full
            U0[mid] += dU * 0.5 * (1 + T)
            U1[mid] += dU * 0.5 * s2 / d
            U2[mid] += dU * (-T * s2) / (d * d)
        return U0, U1, U2

    def log_omega(self, theta, settings):
        """theta: {(el, key): value} for the 13 condenser-block keys (others nominal). settings: array (ns, 6)."""
        g = lambda el, k: theta.get((el, k), self.base[(el, k)])
        z_ap = g("c2_aperture", "z_mm") * 1e-3
        n = self.n
        dz = (z_ap - Z0) / n
        z = Z0 + 0.5 * dz * np.arange(2 * n + 1)
        P, P1, P2 = self._axial(z)
        F = np.zeros((3, 2 * n + 1))
        A = np.zeros((len(settings), 3))
        S = np.asarray(settings, float)
        for l, el in enumerate(LENSES):
            zc, a, K = g(el, "z_mm") * 1e-3, g(el, "half_width_mm") * 1e-3, 20.0
            gK = 1.0 / (1.0 + K * K)
            s = z - zc
            F[l] = np.where(np.abs(s) < K * a, (a * a / (a * a + s * s) - gK) / (1.0 - gK), 0.0)
            h = g(el, "hysteresis")
            A[:, l] = self.B_nom[el] * S[:, l] * g(el, "gain") * (1.0 + h * S[:, 3 + l])
        x = _rk4(self.x0, self.v0, Z0, dz, n, P, P1, P2, F, A)
        R = 0.5 * 70e-6
        return np.log(math.pi * R * R / (x * x))
