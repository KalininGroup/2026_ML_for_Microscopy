"""
laserheat.py -- pulse-width dependent laser heating of WSe2 precursor films in a TEM.

Challenge 2.9 (Waviks): a-WSex on monolayer graphene or monolayer MoSe2, suspended over
2.5 um holes in a 200 nm holey SiNx membrane, heated by a 785 nm laser (Liu et al., ACS Nano 2021).

Two models, same inputs:

1. `lumped_response`   one-temperature heat balance  C dT/dt = P_abs(t) - G dT   (the brief's model)
2. `radial_response`   axisymmetric finite-volume model of the film + SiNx membrane, Gaussian beam,
                       heat sink (Si frame) at the window edge. Used to (a) check the lumped model,
                       (b) give the effective C and G, (c) give center-to-edge differences.

Every number that is an assumption rather than data is in ASSUMPTIONS below, with a note.
All temperatures are rises above the 298 K start unless a name ends in _K.
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.linalg import solve_banded

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
KB_EV = 8.617333e-5
T_START_K = 298.0

# --------------------------------------------------------------------------------------
# Assumptions (edit here). Ranges are (low, nominal, high).
# --------------------------------------------------------------------------------------
ASSUMPTIONS = {
    # beam: metadata spot a, b taken as 1/e^2 intensity radii in the specimen plane (tilt included)
    "beam_is_1e2_radius": True,
    # precursor film
    "aWSex_absorptance": (0.04, 0.05, 0.06),       # SI: ~5 % from UV-Vis of 40-shot film; +/-1 % assumed
    "aWSex_thickness_m": 1.0e-9,                    # assumed ~1 nm (few PLD shots); only sets heat capacity
    "aWSex_k": 0.5,                                  # W/m/K amorphous chalcogenide, assumed; lateral path negligible
    "aWSex_rho": 9300.0, "aWSex_cp": 230.0,         # WSe2 bulk values (Bolgar 1990 ~0.22 J/g/K)
    # substrates
    "MoSe2_t": 0.65e-9, "MoSe2_k": (30.0, 40.0, 60.0), "MoSe2_rho": 6900.0, "MoSe2_cp": 280.0,
    "Gr_t": 0.335e-9, "Gr_k": (400.0, 1000.0, 2000.0), "Gr_rho": 2200.0, "Gr_cp": 710.0,
    # support membrane
    "SiNx_k": (2.5, 3.0, 3.5), "SiNx_rho": 3000.0, "SiNx_cp": 700.0,
    # CW thermometry conversion (O'Donnell-Chen); S=1.93, <hw>=15 meV reproduces the -0.33 meV/K
    # slope implied by the Fig. S10b temperature axis vs its theory line
    "odonnell_S": 1.93, "odonnell_hw_eV": 0.015,
}


# --------------------------------------------------------------------------------------
# Inputs from the starter package
# --------------------------------------------------------------------------------------
def read_csv(name):
    with open(os.path.join(DATA, name), newline="") as fh:
        return list(csv.DictReader(fh))


def exposure_row(record_id):
    for row in read_csv("published-exposure-metadata.csv"):
        if row["record_id"] == record_id:
            return row
    raise KeyError(record_id)


@dataclass
class Geometry:
    spot_a: float = 5.2e-6
    spot_b: float = 3.7e-6
    hole_r: float = 1.25e-6
    pitch: float = 4.5e-6
    sinx_t: float = 200e-9
    window_w: float = 0.5e-3

    @classmethod
    def from_metadata(cls, record_id="S2-c"):
        r = exposure_row(record_id)
        f = lambda k: float(r[k])
        return cls(spot_a=f("reported_spot_a_um") * 1e-6, spot_b=f("reported_spot_b_um") * 1e-6,
                   hole_r=f("grid_hole_diameter_um") * 0.5e-6, pitch=f("grid_hole_pitch_um") * 1e-6,
                   sinx_t=f("grid_membrane_thickness_nm") * 1e-9, window_w=f("grid_window_width_mm") * 1e-3)

    @property
    def w_eff(self):  # axisymmetric equivalent 1/e^2 radius
        return np.sqrt(self.spot_a * self.spot_b)

    @property
    def R_out(self):  # equal-area radius of the square window; Si frame = 298 K sink
        return self.window_w / np.sqrt(np.pi)

    @property
    def porosity(self):
        return np.pi * self.hole_r ** 2 / self.pitch ** 2


def beam_fraction_in_disk(R, a, b, n=400):
    """Fraction of an elliptical Gaussian beam (1/e^2 radii a, b) inside a centred disk of radius R."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    s = 2 * (np.cos(th) ** 2 / a ** 2 + np.sin(th) ** 2 / b ** 2)  # I = 2/(pi a b) exp(-s r^2)
    # int_0^R r exp(-s r^2) dr = (1 - exp(-s R^2)) / (2 s); fixed after the overlap test caught a 5 % error
    return float(2 / (np.pi * a * b) * np.mean((1 - np.exp(-s * R ** 2)) / (2 * s)) * 2 * np.pi)


# --------------------------------------------------------------------------------------
# Samples
# --------------------------------------------------------------------------------------
@dataclass
class Sample:
    name: str
    absorptance: float          # total film absorptance at 785 nm
    k_t: float                  # sheet conductance of the suspended film, W/K
    c_area: float               # areal heat capacity of the suspended film, J/m^2/K


def make_sample(kind, which=1, A_sub=None, A_prec=None, k_sub=None):
    """kind: 'MoSe2' (bare), 'WSe2/MoSe2', 'WSe2/graphene'. which: 0 low, 1 nominal, 2 high."""
    a = ASSUMPTIONS
    sub = "Gr" if "graphene" in kind else "MoSe2"
    row = exposure_row("S1-c" if sub == "Gr" else "S2-c")
    A_lo, A_hi = float(row["estimated_substrate_absorptance_at_785nm_pct_low"]) / 100, \
        float(row["estimated_substrate_absorptance_at_785nm_pct_high"]) / 100
    if A_sub is None:
        A_sub = (A_lo, 0.5 * (A_lo + A_hi), A_hi)[which]
    k_sub = a[f"{sub}_k"][1] if k_sub is None else k_sub
    k_t = k_sub * a[f"{sub}_t"]
    c_area = a[f"{sub}_rho"] * a[f"{sub}_cp"] * a[f"{sub}_t"]
    A = A_sub
    if kind.startswith("WSe2"):
        A_prec = a["aWSex_absorptance"][1] if A_prec is None else A_prec
        A += A_prec
        k_t += a["aWSex_k"] * a["aWSex_thickness_m"]
        c_area += a["aWSex_rho"] * a["aWSex_cp"] * a["aWSex_thickness_m"]
    return Sample(kind, A, k_t, c_area)


# --------------------------------------------------------------------------------------
# Laser waveform
# --------------------------------------------------------------------------------------
def square_pulse(power_mW, width_s):
    return lambda t: np.where((t >= 0) & (t < width_s), power_mW * 1e-3, 0.0)


def time_grid(width_s, t_end, dt0=1e-9, growth=1.03):
    """Fine steps after each switch (turn-on at 0, turn-off at width)."""
    def seg(t0, t1):
        ts, dt = [t0], dt0
        while ts[-1] < t1:
            ts.append(min(t1, ts[-1] + dt)); dt *= growth
        return ts
    return np.array(seg(0.0, width_s) + seg(width_s, t_end)[1:])


# --------------------------------------------------------------------------------------
# Model 2: radial finite-volume membrane model
# --------------------------------------------------------------------------------------
def radial_response(sample, power_mW, width_s, geom=None, f_deliv=1.0, k_sinx=None,
                    t_end=None, cw=False, n_in=76, n_out=260, dt0=1e-9, growth=1.03,
                    support=True, return_energy=False, record_hole=False):
    """Returns dict with t, T_mean (mean over the central hole), T_center, T_hole_edge, T_beam_edge,
    final radial profile and r. Implicit Euler, exact for zero power (T stays 0)."""
    geom = geom or Geometry.from_metadata()
    a = ASSUMPTIONS
    k_sinx = a["SiNx_k"][1] if k_sinx is None else k_sinx
    phi = geom.porosity
    k_sin_eff = k_sinx * (1 - phi) / (1 + phi)           # Maxwell-Garnett for the hole lattice
    faces = np.concatenate([np.linspace(0, 3 * geom.hole_r, n_in),
                            np.geomspace(3 * geom.hole_r, geom.R_out, n_out)[1:]])
    rc = 0.5 * (faces[1:] + faces[:-1])
    N = rc.size
    inside = rc < geom.hole_r
    sup = (~inside) if support else np.zeros(N, bool)   # support=False: uniform free sheet (tests)
    K = np.where(sup, sample.k_t + k_sin_eff * geom.sinx_t, sample.k_t)
    Cs = np.where(sup, sample.c_area + a["SiNx_rho"] * a["SiNx_cp"] * geom.sinx_t * (1 - phi), sample.c_area)
    V = np.pi * (faces[1:] ** 2 - faces[:-1] ** 2)
    w = geom.w_eff
    frac = np.exp(-2 * faces[:-1] ** 2 / w ** 2) - np.exp(-2 * faces[1:] ** 2 / w ** 2)
    q_per_W = f_deliv * sample.absorptance * frac        # absorbed W per W of nominal power
    Gf = np.zeros(N + 1)
    Kh = 2 * K[:-1] * K[1:] / (K[:-1] + K[1:])
    Gf[1:N] = 2 * np.pi * faces[1:N] * Kh / (rc[1:] - rc[:-1])
    Gf[N] = 2 * np.pi * faces[N] * K[-1] / (faces[N] - rc[-1])
    C = Cs * V
    P = power_mW * 1e-3

    def idx(r):
        return int(np.argmin(np.abs(rc - r)))

    if cw:  # steady state
        ab = np.zeros((3, N)); ab[1] = Gf[:-1] + Gf[1:]; ab[0, 1:] = -Gf[1:N]; ab[2, :-1] = -Gf[1:N]
        T = solve_banded((1, 1), ab, q_per_W * P)
        return dict(T_mean=float((T[inside] * V[inside]).sum() / V[inside].sum()),
                    T_center=float(T[0]), T_hole_edge=float(T[idx(geom.hole_r)]), profile=T, r=rc)

    t_end = t_end if t_end is not None else width_s + max(20e-3, 2 * width_s)
    t = time_grid(width_s, t_end, dt0=dt0, growth=growth)
    T = np.zeros(N)
    E_in = E_out = 0.0
    rec = {k: [0.0] for k in ("T_mean", "T_center", "T_hole_edge", "T_beam_edge")}
    i_he, i_be = idx(geom.hole_r), idx(w)
    prof_end = None
    hole_hist = [np.zeros(int(inside.sum()))] if record_hole else None
    for k in range(1, t.size):
        dt = t[k] - t[k - 1]
        on = t[k - 1] < width_s                          # power during (t[k-1], t[k]]
        ab = np.zeros((3, N)); ab[1] = C / dt + Gf[:-1] + Gf[1:]
        ab[0, 1:] = -Gf[1:N]; ab[2, :-1] = -Gf[1:N]
        T = solve_banded((1, 1), ab, C / dt * T + (q_per_W * P if on else 0.0))
        if return_energy:
            E_in += dt * (q_per_W.sum() * P if on else 0.0)
            E_out += dt * Gf[N] * T[-1]
        rec["T_mean"].append((T[inside] * V[inside]).sum() / V[inside].sum())
        rec["T_center"].append(T[0]); rec["T_hole_edge"].append(T[i_he]); rec["T_beam_edge"].append(T[i_be])
        if prof_end is None and t[k] >= width_s:
            prof_end = T.copy()
        if record_hole:
            hole_hist.append(T[inside].copy())
    out = {k: np.array(v) for k, v in rec.items()}
    out.update(t=t, profile_end=prof_end, r=rc)
    if record_hole:
        out.update(hole_T=np.array(hole_hist), hole_V=V[inside])
    if return_energy:
        out.update(E_in=E_in, E_out=E_out, E_stored=float((C * T).sum()))
    return out


# --------------------------------------------------------------------------------------
# Model 1: one-temperature lumped model
# --------------------------------------------------------------------------------------
@dataclass
class Lumped:
    G: float   # W/K
    C: float   # J/K
    A: float   # absorptance of the region
    eta: float # fraction of beam power landing on the region
    f: float = 1.0  # delivered-power factor

    @property
    def tau(self):
        return self.C / self.G


def lumped_response(model: Lumped, power_mW, width_s, t=None, t_end=None):
    """Exact exponential integrator for C dT/dt = f*A*eta*P(t) - G T on a piecewise-constant P."""
    if t is None:
        t = time_grid(width_s, t_end if t_end is not None else width_s + max(20e-3, 2 * width_s))
    P = square_pulse(power_mW, width_s)
    T = np.zeros_like(t)
    for k in range(1, t.size):
        dt = t[k] - t[k - 1]
        Pabs = model.f * model.A * model.eta * float(P(np.array(t[k - 1])))
        Tinf = Pabs / model.G
        T[k] = Tinf + (T[k - 1] - Tinf) * np.exp(-dt / model.tau)
    return dict(t=t, T_mean=T)


# --------------------------------------------------------------------------------------
# CW calibration (Fig. S10 / Note S1)
# --------------------------------------------------------------------------------------
def cw_slope_K_per_mW():
    """Convert the digitized exciton-A peaks to temperature with O'Donnell-Chen anchored at the
    77 K mount (0 mW point), then fit dT = s*P through the origin. Returns (s, s_err, table)."""
    rows = read_csv("figure-s10-cw-mose2-eels.csv")
    P = np.array([float(r["reported_laser_power_mW"]) for r in rows])
    E = np.array([float(r["approx_exciton_A_peak_eV"]) for r in rows])
    S, hw = ASSUMPTIONS["odonnell_S"], ASSUMPTIONS["odonnell_hw_eV"]
    shift = lambda T: S * hw * (1 / np.tanh(hw / (2 * KB_EV * T)) - 1)
    T0 = float(rows[0]["mount_temperature_K"])
    # anchor: use the straight-line intercept rather than the single 0 mW point (less noise)
    E0_fit = np.polyval(np.polyfit(P, E, 1), 0.0)
    Tgrid = np.linspace(T0, 1500, 20000)
    Egrid = E0_fit + shift(T0) - shift(Tgrid)
    T = np.interp(-E, -Egrid, Tgrid)
    dT = T - T0
    s = float((P * dT).sum() / (P * P).sum())
    resid = dT - s * P
    s_err = float(np.sqrt((resid ** 2).sum() / (P.size - 1) / (P * P).sum()))
    return s, s_err, dict(P_mW=P, E_eV=E, dT_K=dT)


def calibrate_f(geom=None, A_MoSe2=0.06, slope=17.0, k_sinx=None, k_MoSe2=None, observable="mean"):
    """Delivered-power factor f so the radial model gives `slope` K/mW for bare MoSe2 under CW.
    observable: what the EELS temperature represents -- 'mean' over the suspended hole, or the hole 'center'.
    Only the product f*A_MoSe2 is identifiable from this one slope; predictions for other films use the
    ratio A_sample/A_MoSe2. Linear model, so one solve is enough."""
    s = make_sample("MoSe2", A_sub=A_MoSe2, k_sub=k_MoSe2)
    r = radial_response(s, 1.0, 0, geom=geom, cw=True, k_sinx=k_sinx)
    key = "T_mean" if observable == "mean" else "T_center"
    return slope / r[key], r[key]


def lumped_from_radial(sample, f, geom=None, k_sinx=None, fit_width=10e-3):
    """Build the one-temperature model for the central hole: G from the radial steady state,
    C from a least-squares fit of a single exponential to the radial heating curve over fit_width."""
    geom = geom or Geometry.from_metadata()
    eta = beam_fraction_in_disk(geom.hole_r, geom.spot_a, geom.spot_b)
    ss = radial_response(sample, 1.0, 0, geom=geom, cw=True, f_deliv=f, k_sinx=k_sinx)["T_mean"]  # K per mW
    G = f * sample.absorptance * eta * 1e-3 / ss
    rr = radial_response(sample, 1.0, fit_width, geom=geom, f_deliv=f, k_sinx=k_sinx, t_end=fit_width)
    t, y = rr["t"], rr["T_mean"] / ss
    taus = np.geomspace(1e-7, 0.1, 400)
    err = [np.mean((y - (1 - np.exp(-t / tau))) ** 2) for tau in taus]
    tau = taus[int(np.argmin(err))]
    return Lumped(G=G, C=G * tau, A=sample.absorptance, eta=eta, f=f)


def lumped_film_only(sample, f, geom=None, G=None):
    """Brief-style lumped model with C = heat capacity of the suspended film in the hole only."""
    geom = geom or Geometry.from_metadata()
    eta = beam_fraction_in_disk(geom.hole_r, geom.spot_a, geom.spot_b)
    C = sample.c_area * np.pi * geom.hole_r ** 2
    return Lumped(G=G, C=C, A=sample.absorptance, eta=eta, f=f)


# --------------------------------------------------------------------------------------
# Temperature-dependent SiNx properties (77 K -> 298 K transfer; sensitivity only)
# --------------------------------------------------------------------------------------
# Read by eye from Ftouni et al., Phys. Rev. B 92, 125439 (2015), arXiv:1506.01838, Figs. 4 and 5
# (100 nm low/high-stress LPCVD SiN membranes, 10-300 K). Reading error ~ +/-0.1 W/m/K, +/-0.03 J/g/K.
SIN_T = np.array([10, 25, 50, 77, 100, 150, 200, 250, 300.0])
SIN_K = np.array([0.15, 0.6, 1.15, 1.45, 1.75, 2.2, 2.5, 2.75, 2.95])      # W/m/K
SIN_C = np.array([0.003, 0.02, 0.07, 0.15, 0.23, 0.42, 0.57, 0.70, 0.80])  # J/g/K
# Above 300 K there are no data in that paper: two bounding extrapolations.
HIGH_T_SCENARIOS = {
    "flat": dict(k_slope=0.0, c_slope=0.0),               # k, c frozen at 300 K values
    "rising": dict(k_slope=0.002, c_slope=0.0008),        # +0.2 W/m/K and +0.08 J/g/K per 100 K (to ~1.1 J/g/K at 700 K)
}


def sin_props(T_abs, scenario="flat"):
    sc = HIGH_T_SCENARIOS[scenario]
    T = np.asarray(T_abs, float)
    k = np.interp(T, SIN_T, SIN_K) + sc["k_slope"] * np.clip(T - 300, 0, None)
    c = np.interp(T, SIN_T, SIN_C) + sc["c_slope"] * np.clip(T - 300, 0, None)
    return k / SIN_K[-1], c / SIN_C[-1]       # scale factors relative to the 300 K values


def radial_response_nl(sample, power_mW, width_s, T_mount, geom=None, f_deliv=1.0, scenario="flat",
                       t_end=None, cw=False, n_in=76, n_out=200, dt0=1e-9, growth=1.03, k300=2.95):
    """As radial_response, but SiNx k and c follow sin_props(T) (lagged, semi-implicit; Picard for CW).
    Film properties are held constant. T_mount is the frame/start temperature (77 or 298 K)."""
    geom = geom or Geometry.from_metadata()
    a = ASSUMPTIONS
    phi = geom.porosity
    faces = np.concatenate([np.linspace(0, 3 * geom.hole_r, n_in),
                            np.geomspace(3 * geom.hole_r, geom.R_out, n_out)[1:]])
    rc = 0.5 * (faces[1:] + faces[:-1]); N = rc.size
    inside = rc < geom.hole_r
    Ks0 = k300 * (1 - phi) / (1 + phi) * geom.sinx_t          # SiNx sheet conductance at 300 K
    Cs0 = a["SiNx_rho"] * 800.0 * geom.sinx_t * (1 - phi)     # 0.80 J/g/K at 300 K (Ftouni)
    V = np.pi * (faces[1:] ** 2 - faces[:-1] ** 2)
    w = geom.w_eff
    frac = np.exp(-2 * faces[:-1] ** 2 / w ** 2) - np.exp(-2 * faces[1:] ** 2 / w ** 2)
    q = f_deliv * sample.absorptance * frac * power_mW * 1e-3

    def mats(T):
        ks, cs = sin_props(T_mount + T, scenario)
        K = np.where(inside, sample.k_t, sample.k_t + Ks0 * ks)
        C = np.where(inside, sample.c_area, sample.c_area + Cs0 * cs) * V
        Gf = np.zeros(N + 1)
        Kh = 2 * K[:-1] * K[1:] / (K[:-1] + K[1:])
        Gf[1:N] = 2 * np.pi * faces[1:N] * Kh / (rc[1:] - rc[:-1])
        Gf[N] = 2 * np.pi * faces[N] * K[-1] / (faces[N] - rc[-1])
        return Gf, C

    def solve(Gf, rhs, diag_extra):
        ab = np.zeros((3, N)); ab[1] = diag_extra + Gf[:-1] + Gf[1:]
        ab[0, 1:] = -Gf[1:N]; ab[2, :-1] = -Gf[1:N]
        return solve_banded((1, 1), ab, rhs)

    mean = lambda T: float((T[inside] * V[inside]).sum() / V[inside].sum())
    if cw:
        T = np.zeros(N)
        for _ in range(60):
            Gf, _ = mats(T)
            Tn = solve(Gf, q, 0.0)
            if np.max(np.abs(Tn - T)) < 1e-4:
                T = Tn; break
            T = 0.5 * T + 0.5 * Tn
        return dict(T_mean=mean(T), T_center=float(T[0]))
    t_end = t_end if t_end is not None else width_s * 1.0001
    t = time_grid(width_s, t_end, dt0=dt0, growth=growth)
    T = np.zeros(N); Tm = [0.0]; Tc = [0.0]
    for k in range(1, t.size):
        dt = t[k] - t[k - 1]
        Gf, C = mats(T)
        T = solve(Gf, C / dt * T + (q if t[k - 1] < width_s else 0.0), C / dt)
        Tm.append(mean(T)); Tc.append(T[0])
    return dict(t=t, T_mean=np.array(Tm), T_center=np.array(Tc))
