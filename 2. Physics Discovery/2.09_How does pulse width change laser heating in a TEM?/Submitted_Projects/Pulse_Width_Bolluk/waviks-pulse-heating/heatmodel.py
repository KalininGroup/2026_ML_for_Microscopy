"""Laser heating of a suspended 2D layer on a holey SiN TEM grid.

Two models of the same experiment (Liu et al., ACS Nano 15, 8638 (2021)):

1. Axisymmetric finite-volume conduction model (the main model).
   Zone 1, r < R: the suspended layer (substrate + precursor) over the imaged hole.
   Zone 2, R < r < L: the perforated SiN membrane, held at T0 at the Si frame.
   Heat source: the azimuthally averaged elliptical Gaussian beam times the local
   absorptance. Heat flows in-plane only (the films are nm thick, so they are
   isothermal through the thickness within picoseconds).

2. The one-temperature balance from the challenge brief,
   C dT/dt = P_abs(t) - G T, for the suspended region alone.

Every model input is in `Case`. Units are SI (m, s, W, K) unless a name says otherwise.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, replace, asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve_banded

T0 = 298.0            # K, starting temperature of the movies (room-temperature grid)
CW_TARGET = 17.0      # K per mW, published CW estimate for bare suspended MoSe2 (SI Note S1)

# Thin-layer properties: thickness t (m), density rho (kg/m3), specific heat c (J/kg K).
# Values are typical bulk/literature numbers; conductivities k are scenario inputs.
LAYERS = {
    "MoSe2":    dict(t=0.65e-9,  rho=6.98e3, c=276.0),   # c from Cp ~70 J/mol K
    "graphene": dict(t=0.335e-9, rho=2.26e3, c=700.0),
    "aWSex":    dict(t=0.65e-9,  rho=9.3e3,  c=210.0),   # ~1 ML equivalent of PLD precursor
}
SIN = dict(rho=3.1e3, c=700.0)                          # LPCVD-type silicon nitride


@dataclass(frozen=True)
class Case:
    substrate: str = "MoSe2"        # "MoSe2" or "graphene"
    k_sub: float = 40.0             # in-plane conductivity of the suspended substrate, W/m K
    A_sub: float = 0.06             # absorptance of the substrate monolayer at 785 nm
    precursor: bool = False         # amorphous WSex on top (movies) or bare (CW reference)
    A_prec: float = 0.05            # absorptance of the precursor film at 785 nm
    hole_d: float = 2.5e-6          # hole diameter
    pitch: float = 4.5e-6           # hole pitch (square lattice assumed)
    t_sin: float = 200e-9           # SiN thickness
    k_sin: float = 2.5              # SiN thin-film conductivity, W/m K (our pick, range 2-3.5)
    window: float = 0.5e-3          # window side; modelled as a disk of equal area
    A_sin: float = 2e-4             # SiN absorptance (0.02 %)
    spot_a: float = 5.2e-6          # reported spot ellipse a
    spot_b: float = 3.7e-6          # reported spot ellipse b
    beam_def: str = "radius"        # "radius": a, b are 1/e^2 semi-axes; "diameter": full axes
    neighbours_covered: bool = False  # other holes under the beam carry the substrate too
    prec_on_web: bool = True        # the PLD precursor also coats (and absorbs on) the SiN web
    A_prec_web: float | None = None  # film absorptance on the SiN web; None = same as A_prec (stage studies)
    k_prec: float = 0.0             # in-plane conductivity of the WSe2 film (0 while amorphous), W/m K
    # ---- options used only by the benchmarks (defaults leave the TEM model unchanged) ----
    K_out_sheet: float | None = None  # sheet conductance (W/K) outside the hole instead of the holey SiN web
    C_out_sheet: float | None = None  # heat capacity per area (J/m^2 K) outside the hole, with K_out_sheet
    g_sink: float = 0.0             # interfacial conductance to a substrate at T0 outside the hole, W/m^2 K
    A_out_sheet: float | None = None  # benchmark only: absorptance of the sheet outside the hole
    eta: float = 1.0               # calibration knob 1: scales every absorptance
    g_scale: float = 1.0            # calibration knob 2: scales every thermal conductance

    # ---- derived geometry ----
    @property
    def R(self):
        return self.hole_d / 2

    @property
    def phi(self):                  # open-area fraction of the holey membrane
        return np.pi * self.R ** 2 / self.pitch ** 2

    @property
    def L(self):                    # equal-area radius of the square window
        return self.window / np.sqrt(np.pi)

    @property
    def w(self):                    # 1/e^2 semi-axes of the beam
        s = 1.0 if self.beam_def == "radius" else 0.5
        return self.spot_a * s, self.spot_b * s

    @property
    def A_hole(self):
        return self.eta * (self.A_sub + (self.A_prec if self.precursor else 0.0))

    @property
    def A_out(self):                # area-weighted absorptance outside the imaged hole
        if self.A_out_sheet is not None:
            return self.A_out_sheet
        a_web = self.A_prec if self.A_prec_web is None else self.A_prec_web
        web = self.A_sin + (a_web if (self.precursor and self.prec_on_web) else 0.0)   # PLD coats the SiN too
        nb = (self.A_sub + (self.A_prec if self.precursor else 0.0)) if self.neighbours_covered else 0.0
        return self.eta * ((1 - self.phi) * web + self.phi * nb)


def beam_azimuthal(r, wx, wy, n=256):
    """Azimuthal average of a unit-power elliptical Gaussian, 1/m^2."""
    th = (np.arange(n) + 0.5) * 2 * np.pi / n
    x = np.outer(r, np.cos(th)); y = np.outer(r, np.sin(th))
    I = 2 / (np.pi * wx * wy) * np.exp(-2 * x ** 2 / wx ** 2 - 2 * y ** 2 / wy ** 2)
    return I.mean(axis=1)


def hole_fraction(case: Case, n=400):
    """Fraction of the laser power that falls on the central hole."""
    f = np.linspace(0, case.R, n + 1); rc = 0.5 * (f[1:] + f[:-1])
    return float(np.sum(beam_azimuthal(rc, *case.w) * np.pi * (f[1:] ** 2 - f[:-1] ** 2)))


class Grid:
    """Finite-volume discretisation of one Case (tridiagonal, implicit in time)."""

    def __init__(self, case: Case, n_in=80, n_out=220):
        self.case = c = case
        sub, pre = LAYERS[c.substrate], LAYERS["aWSex"]
        f = np.concatenate([np.linspace(0, c.R, n_in + 1), c.R * np.geomspace(1, c.L / c.R, n_out + 1)[1:]])
        rc = 0.5 * (f[1:] + f[:-1]); area = np.pi * (f[1:] ** 2 - f[:-1] ** 2); ins = rc < c.R
        Ksub = c.k_sub * sub["t"] + (c.k_prec * pre["t"] if c.precursor else 0.0)
        k_web = c.k_sin * (1 - c.phi) / (1 + c.phi)          # Maxwell estimate for a perforated film
        K = np.where(ins, Ksub, k_web * c.t_sin + (Ksub if c.neighbours_covered else 0.0)) * c.g_scale
        if c.K_out_sheet is not None:
            K = np.where(ins, Ksub * c.g_scale, c.K_out_sheet)
        Csub = sub["rho"] * sub["c"] * sub["t"]; Cpre = pre["rho"] * pre["c"] * pre["t"] if c.precursor else 0.0
        Cout = (1 - c.phi) * SIN["rho"] * SIN["c"] * c.t_sin + (c.phi * Csub if c.neighbours_covered else 0.0)
        C = np.where(ins, Csub + Cpre, Cout if c.C_out_sheet is None else c.C_out_sheet)
        I = beam_azimuthal(rc, *c.w)
        q = np.where(ins, c.A_hole, c.A_out) * I * area   # W absorbed per cell per W of laser
        # conductances between neighbouring cell centres (harmonic mean at the faces)
        Kf = 2 / (1 / K[:-1] + 1 / K[1:])
        Gi = 2 * np.pi * f[1:-1] * Kf / np.diff(rc)
        Gb = 2 * np.pi * f[-1] * K[-1] / (f[-1] - rc[-1])  # last cell to the frame at T0
        self.f, self.rc, self.area, self.ins = f, rc, area, ins
        self.cap = C * area; self.q = q; self.Gi, self.Gb = Gi, Gb
        self.diag = np.concatenate([[0.0], Gi]) + np.concatenate([Gi, [Gb]]) + np.where(ins, 0.0, c.g_sink * area)
        self.i_rim = int(np.searchsorted(rc, c.R)) - 1

    def _banded(self, extra_diag):
        ab = np.zeros((3, len(self.rc)))
        ab[0, 1:] = -self.Gi; ab[1] = self.diag + extra_diag; ab[2, :-1] = -self.Gi
        return ab

    def steady(self, P):
        """Steady temperature rise (K) for a laser power P (W)."""
        return solve_banded((1, 1), self._banded(0.0), self.q * P)

    def observe(self, dT):
        a = self.area[self.ins]
        return dict(centre=float(dT[0]), avg=float(np.sum(dT[self.ins] * a) / a.sum()), rim=float(dT[self.i_rim]))

    def pulse(self, P, t_on, t_end, n=240, t_first=1e-11):
        """Backward-Euler response to one square pulse of power P (W) from t = 0 to t_on.
        Returns times (s), observables (K rise) and the profile at the end of the pulse."""
        ts = np.unique(np.concatenate([[0.0], np.geomspace(t_first, t_on, n), t_on + np.geomspace(t_first, t_end - t_on, n)]))
        T = np.zeros(len(self.rc)); obs = [self.observe(T)]; prof_end = None; tp = 0.0
        for tn in ts[1:]:
            dt = tn - tp
            rhs = self.cap * T / dt + (self.q * P if tn <= t_on * (1 + 1e-12) else 0.0)
            T = solve_banded((1, 1), self._banded(self.cap / dt), rhs)
            obs.append(self.observe(T)); tp = tn
            if prof_end is None and tn >= t_on * (1 - 1e-12):
                prof_end = T.copy()
        return ts, pd.DataFrame(obs), prof_end


def cw_slope(case: Case, observable="avg"):
    """Modelled steady rise per mW for the bare CW reference (K/mW)."""
    g = Grid(replace(case, precursor=False, substrate="MoSe2"))
    return g.observe(g.steady(1e-3))[observable]


def calibrate(case: Case, knob: str, target=CW_TARGET, observable="avg"):
    """Fit one knob so that the bare-MoSe2 CW rise equals `target` K/mW.
    The model is linear in absorbed power and in 1/conductance, so one step is exact."""
    base = replace(case, eta=1.0, g_scale=1.0)
    s = cw_slope(base, observable)
    if knob == "eta":
        return replace(case, eta=target / s, g_scale=1.0), s
    if knob == "g":
        return replace(case, eta=1.0, g_scale=s / target), s
    raise ValueError(knob)


def lumped(P_abs, C, G, t_on, t):
    """One-temperature balance C dT/dt = P_abs - G T for a square pulse (analytic)."""
    tau = C / G; t = np.asarray(t, float)
    rise = P_abs / G * (1 - np.exp(-np.minimum(t, t_on) / tau))
    return rise * np.exp(-np.clip(t - t_on, 0, None) / tau)


# ---------------------------------------------------------------- scenarios
SCENARIO_AXES = dict(
    beam_def=("radius", "diameter"),
    neighbours_covered=(False, True),
    prec_on_web=(True, False),
    k_MoSe2=(20.0, 60.0),
    A_MoSe2=(0.05, 0.07),
    knob=("eta", "g"),
)
K_GRAPHENE = (600.0, 2500.0)


def scenarios():
    """Every combination of the uncertain inputs, each calibrated to the CW reference."""
    rows = []
    for vals in itertools.product(*SCENARIO_AXES.values()):
        s = dict(zip(SCENARIO_AXES, vals))
        base = Case(substrate="MoSe2", k_sub=s["k_MoSe2"], A_sub=s["A_MoSe2"],
                    beam_def=s["beam_def"], neighbours_covered=s["neighbours_covered"], prec_on_web=s["prec_on_web"])
        cal, raw = calibrate(base, s["knob"])
        rows.append(dict(**s, cw_uncalibrated_K_per_mW=raw, eta=cal.eta, g_scale=cal.g_scale, case=cal))
    return rows


def case_for(substrate: str, cal: Case, k_gr: float, A_gr: float = 0.023, **kw):
    """The movie case on `substrate`, carrying the calibration of `cal` (fitted on MoSe2)."""
    if substrate == "MoSe2":
        return replace(cal, precursor=True, **kw)
    return replace(cal, substrate="graphene", k_sub=k_gr, A_sub=A_gr, precursor=True, **kw)


def load_metadata(path):
    """Geometry and absorptance from published-exposure-metadata.csv (rows S1-c, S2-c)."""
    m = pd.read_csv(path).set_index("record_id")
    out = {}
    for rid in ("S1-c", "S2-c"):
        r = m.loc[rid]
        out[rid] = dict(hole_d=r.grid_hole_diameter_um * 1e-6, pitch=r.grid_hole_pitch_um * 1e-6,
                        t_sin=r.grid_membrane_thickness_nm * 1e-9, window=r.grid_window_width_mm * 1e-3,
                        A_sin=r.estimated_grid_absorptance_at_785nm_pct / 100,
                        spot_a=r.reported_spot_a_um * 1e-6, spot_b=r.reported_spot_b_um * 1e-6,
                        A_sub_low=r.estimated_substrate_absorptance_at_785nm_pct_low / 100,
                        A_sub_high=r.estimated_substrate_absorptance_at_785nm_pct_high / 100,
                        A_prec=r.estimated_initial_precursor_absorptance_at_785nm_pct / 100,
                        power_mW=r.reported_laser_power_mW, pulse_ms=r.pulse_width_ms)
    return out
