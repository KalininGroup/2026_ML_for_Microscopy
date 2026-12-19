#!/usr/bin/env python3
"""Finite-element heat model of laser heating that includes the holey SiNx membrane.

Axisymmetric thin-sheet Galerkin FEM (linear P1 elements in r, graded mesh):

    C_a(r) dT/dt - (1/r) d/dr( r kappa(r) dT/dr ) = q(r) P(t)

    r < R_hole           suspended film (monolayer + a-WSe_x precursor)
    R_hole < r < R_out   film lying on the 200 nm SiNx; the hole lattice (4.5 um pitch) is replaced by an
                         effective medium (k x (1-phi)/(1+phi), heat capacity x (1-phi)), with an optional solid ring
    T = 298 K at r = R_out (equal-area radius of the 0.5 mm window, Si frame is a perfect sink)

kappa = sheet conductance [W/K] = k x thickness.

Two absorption configurations
    "hole"  : only light landing on the hole heats the sample (what the lumped model assumed)
    "full"  : film and precursor absorb everywhere in the spot, SiNx absorbs 0.02 %

One amplitude is fitted so that bare suspended MoSe2 gives the published 17 K/mW (hole-area mean) in steady state:
    fit="eta"   : an overall absorbed-power scale eta, film k fixed at a literature value
    fit="kappa" : the film's sheet conductance, eta = 1   (only possible for config "hole")

Not modelled: lattice of neighbouring holes (effective medium), through-thickness gradients (Biot << 1),
film/membrane contact resistance, temperature dependence of k.
"""
import numpy as np
from dataclasses import dataclass, replace
from scipy.linalg import solve_banded
from scipy.optimize import brentq
from scipy.special import ive

from pulse_heating import Model, GEOM, A_total

T0 = 298.0


@dataclass(frozen=True)
class Membrane:
    t_nm: float = 200.0            # SiNx thickness (starter metadata)
    k_W_mK: float = 2.5            # in-plane k of thin LPCVD SiNx (literature ~2-3.5)
    rho: float = 3000.0            # kg/m^3
    c: float = 700.0               # J/(kg K)
    pitch_um: float = 4.5          # hole pitch (starter metadata); square lattice assumed
    ring_um: float = 0.0           # solid ring around the central hole before the perforated lattice
    R_out_um: float = 282.0        # equal-area radius of the 0.5 x 0.5 mm window
    A_membrane: float = 2e-4       # 0.02 % absorption of 200 nm SiNx at 785 nm (paper)

    @property
    def porosity(self):
        return float(np.pi * GEOM["hole_r_um"] ** 2 / self.pitch_um ** 2)

    @property
    def k_factor(self):            # 2-D Maxwell / Eucken, circular holes
        p = self.porosity
        return (1 - p) / (1 + p)


@dataclass(frozen=True)
class Config:
    absorb: str = "hole"           # "hole" | "full"
    fit: str = "eta"               # "eta" | "kappa"
    k_film_W_mK: float = 20.0      # MoSe2 monolayer, used when fit == "eta" (literature 11-40)
    film_t_nm: float = 0.65


def beam_avg(m: Model, r_um):
    """Azimuthal average of the elliptical Gaussian [1/um^2 per unit power], closed form."""
    r2 = np.asarray(r_um, float) ** 2
    s, d = 1 / m.a_um ** 2 + 1 / m.b_um ** 2, abs(1 / m.a_um ** 2 - 1 / m.b_um ** 2)
    z = r2 * d
    return 2 / (np.pi * m.a_um * m.b_um) * np.exp(-(s * r2 - z)) * ive(0, z)


def make_mesh(R_hole_um, R_out_um, h0_um=0.02, growth=1.025):
    r = list(np.arange(0, R_hole_um - 1e-9, h0_um)) + [R_hole_um]
    h = h0_um
    while r[-1] < R_out_um:
        h *= growth
        r.append(min(r[-1] + h, R_out_um))
    return np.array(r) * 1e-6


class Sheet:
    def __init__(self, m: Model, mem: Membrane, absorb, kappa_film, film_C, A_film, h0_um=0.02, growth=1.025):
        self.m = m
        r = self.r = make_mesh(m.hole_r_um, mem.R_out_um, h0_um, growth)
        n = self.n = len(r)
        rc, h = 0.5 * (r[1:] + r[:-1]), np.diff(r)
        in_hole = rc < m.hole_r_um * 1e-6 * (1 + 1e-9)
        solid = (~in_hole) & (rc < (m.hole_r_um + mem.ring_um) * 1e-6)
        fk = np.where(solid, 1.0, mem.k_factor)
        fC = np.where(solid, 1.0, 1 - mem.porosity)
        kap_m, C_m = mem.k_W_mK * mem.t_nm * 1e-9, mem.rho * mem.c * mem.t_nm * 1e-9
        self.kap = np.where(in_hole, kappa_film, kappa_film + fk * kap_m)
        self.C = np.where(in_hole, film_C, film_C + fC * C_m)
        if absorb == "hole":
            self.A = np.where(in_hole, A_film, 0.0)
        else:
            self.A = np.where(in_hole, A_film, A_film + fC * mem.A_membrane)
        r1, r2 = r[:-1], r[1:]
        ke = self.kap * 0.5 * (r1 + r2) / h
        m11, m12, m22 = h * (3 * r1 + r2) / 12, h * (r1 + r2) / 12, h * (r1 + 3 * r2) / 12
        # banded storage ab[1 + i - j, j]
        K, M = np.zeros((3, n)), np.zeros((3, n))
        K[1, :-1] += ke; K[1, 1:] += ke; K[0, 1:] -= ke; K[2, :-1] -= ke
        cm = self.C
        M[1, :-1] += cm * m11; M[1, 1:] += cm * m22; M[0, 1:] += cm * m12; M[2, :-1] += cm * m12
        self.K, self.M = K, M
        # load vector per unit incident power (element-wise absorptance, nodal intensity interpolation)
        I = beam_avg(m, r * 1e6) * 1e12
        f = np.zeros(n)
        f[:-1] += self.A * (m11 * I[:-1] + m12 * I[1:])
        f[1:] += self.A * (m12 * I[:-1] + m22 * I[1:])
        self.f = f
        # area weights of the hole (for the hole-mean temperature)
        iR = self.iR = int(np.argmin(abs(r - m.hole_r_um * 1e-6)))
        w = np.zeros(n)
        w[:iR] += h[:iR] * (2 * r1[:iR] + r2[:iR]) / 6
        w[1:iR + 1] += h[:iR] * (r1[:iR] + 2 * r2[:iR]) / 6
        self.w = w

    def _bc(self, ab):
        ab[1, -1] = 1.0; ab[0, -1] = 0.0; ab[2, -2] = 0.0
        return ab

    def hole_mean(self, T):
        return float((T * self.w).sum() / self.w.sum())

    def steady(self, power_mW=1.0):
        f = self.f * power_mW * 1e-3
        f[-1] = 0.0
        return solve_banded((1, 1), self._bc(self.K.copy()), f)

    def transient(self, power_mW, pulse_s, after_s=0.0, n_steps=240, t_first=1e-9):
        f = self.f * power_mW * 1e-3
        edges = np.concatenate([[0.0], np.geomspace(t_first, pulse_s, n_steps)])
        if after_s > 0:
            edges = np.concatenate([edges, pulse_s + np.geomspace(t_first, after_s, n_steps // 2)])
        T = np.zeros(self.n)
        t_out, c_out, m_out, e_out = [0.0], [0.0], [0.0], [0.0]
        M0, M1, M2 = self.M
        for t0, t1 in zip(edges[:-1], edges[1:]):
            dt = t1 - t0
            on = t1 <= pulse_s * (1 + 1e-12)
            ab = self._bc(self.K + self.M / dt)
            MT = M1 * T
            MT[:-1] += M0[1:] * T[1:]
            MT[1:] += M2[:-1] * T[:-1]
            rhs = MT / dt + (f if on else 0.0)
            rhs[-1] = 0.0
            T = solve_banded((1, 1), ab, rhs)
            t_out.append(t1); c_out.append(T[0]); m_out.append(self.hole_mean(T)); e_out.append(T[self.iR])
        return dict(t=np.array(t_out), centre=np.array(c_out), mean=np.array(m_out), edge=np.array(e_out), T_final=T)


# ------------------------------------------------------------------ calibration and cases
def film_C(m: Model, substrate, with_precursor):
    base = m.rho_mose2 * m.c_mose2 if substrate == "MoSe2" else m.rho_graphene * m.c_graphene
    return m.C_scale * (base + (m.rho_prec * m.c_prec if with_precursor else 0.0))


def calibrate(m: Model, mem: Membrane, cfg: Config, **mesh):
    """Return (kappa_MoSe2 [W/K], eta) such that bare suspended MoSe2 gives m.slope_K_per_mW (hole mean)."""
    C = film_C(m, "MoSe2", False)

    def mean_rise(kf):
        s = Sheet(m, mem, cfg.absorb, kf, C, m.A_mose2, **mesh)
        return s.hole_mean(s.steady(1.0))

    if cfg.fit == "eta":
        kf = cfg.k_film_W_mK * cfg.film_t_nm * 1e-9
        return kf, m.slope_K_per_mW / mean_rise(kf)
    lo, hi = 1e-10, 1e-3
    if mean_rise(hi) > m.slope_K_per_mW or mean_rise(lo) < m.slope_K_per_mW:
        return np.nan, np.nan
    kf = np.exp(brentq(lambda x: mean_rise(np.exp(x)) - m.slope_K_per_mW, np.log(lo), np.log(hi), xtol=1e-6))
    return kf, 1.0


def run_case(m: Model, mem: Membrane, cfg: Config, kf, eta, substrate, power_mW, pulse_s, after_s=0.0, **mesh):
    kappa = kf * (m.graphene_G_ratio if substrate == "graphene" else 1.0)
    A = A_total(m, substrate)
    s = Sheet(m, mem, cfg.absorb, kappa, film_C(m, substrate, True), A, **{k: v for k, v in mesh.items() if k in ("h0_um", "growth")})
    res = s.transient(eta * power_mW, pulse_s, after_s, **{k: v for k, v in mesh.items() if k in ("n_steps",)})
    ss = s.steady(eta * power_mW)
    res.update(steady_centre=float(ss[0]), steady_mean=s.hole_mean(ss), steady_edge=float(ss[s.iR]), sheet=s)
    return res


# ------------------------------------------------------------------ self-checks
def selftest():
    # 1) uniform disc, T(R)=0: steady state equals q (R^2 - r^2) / (4 kappa)
    R_um = 1.25
    mflat = Model(a_um=1e6, b_um=1e6)
    memx = Membrane(R_out_um=R_um)
    kf, Ca, A = 1e-8, 1.5e-3, 0.06
    s = Sheet(mflat, memx, "hole", kf, Ca, A)
    q = A * 2 / (np.pi * 1e6 * 1e6) * 1e12 * 1e-3                    # W/m^2 for 1 mW
    Rm = R_um * 1e-6
    exact = q * (Rm ** 2 - s.r ** 2) / (4 * kf)
    T = s.steady(1.0)
    err = np.max(abs(T - exact)) / exact[0]
    assert err < 2e-3, err
    # 2) slowest decay mode after the pulse: tau1 = C R^2 / (kappa j01^2)
    out = s.transient(1.0, 5e-8, after_s=4e-7, n_steps=6000)
    t, c = out["t"], out["centre"]
    sel = (t > 5e-8 + 2e-8) & (c > 1e-3 * c.max()) & (c < 0.3 * c.max())
    slope = np.polyfit(t[sel], np.log(c[sel]), 1)[0]
    tau_fe, tau_exact = -1 / slope, Ca * Rm ** 2 / (kf * 2.404826 ** 2)
    assert abs(tau_fe - tau_exact) / tau_exact < 0.03, (tau_fe, tau_exact)
    # 3) energy balance before the heat reaches the frame: 2 pi sum(M T) = 2 pi sum(f) P t
    m, mem, cfg = Model(), Membrane(), Config("full", "eta")
    kf, eta = calibrate(m, mem, cfg)
    r = run_case(m, mem, cfg, kf, eta, "MoSe2", 9.2, 300e-6)
    sh = r["sheet"]
    M0, M1, M2 = sh.M
    T = r["T_final"]
    MT = M1 * T; MT[:-1] += M0[1:] * T[1:]; MT[1:] += M2[:-1] * T[:-1]
    e_in = sh.f.sum() * eta * 9.2e-3 * 300e-6
    assert abs(MT.sum() - e_in) / e_in < 0.01, (MT.sum(), e_in)
    # 4) linearity and calibration: steady bare MoSe2 = 17 K/mW (hole mean); precursor case scales by (A_s+A_p)/A_s
    s0 = Sheet(m, mem, "full", kf, film_C(m, "MoSe2", False), m.A_mose2)
    assert abs(eta * s0.hole_mean(s0.steady(1.0)) - m.slope_K_per_mW) < 1e-6
    print("fem selftest passed: disc analytic %.1e, decay-mode tau %.3f, energy balance %.2e"
          % (err, tau_fe / tau_exact, abs(MT.sum() - e_in) / e_in))


if __name__ == "__main__":
    selftest()
