#!/usr/bin/env python3
"""Pulse width and laser heating of amorphous WSe_x on graphene / MoSe2 in a TEM.

Waviks Vesta, Category 2, "How does pulse width change laser heating in a TEM?"
Data: Liu et al., ACS Nano 15, 8638 (2021) and the starter package (CSV files in ./data).

Model (one temperature):   C dT/dt = P_abs(t) - G (T - T0),   T0 = 298 K
  P_abs = f_beam * P * (A_substrate + A_precursor)      (square pulse, nominal pulse-on power P)
  f_beam = share of an elliptical Gaussian beam (a, b = 1/e^2 radii) that falls on the 2.5 um hole
  G      = fitted to the published ~17 K/mW on bare, suspended MoSe2 (Fig. S10, 77 K mount)
  C      = areal mass x specific heat x hole area (substrate + precursor)

Usage
  python pulse_heating.py                      # run everything, write ./outputs
  python pulse_heating.py --power 9.2 --pulse-ms 0.3 --substrate MoSe2     # one custom case
  python pulse_heating.py --no-movies          # skip movie frame extraction

Dependencies: numpy, scipy, matplotlib, pillow; ffmpeg only for the movie frames.
"""
import argparse
import csv
import json
from functools import lru_cache
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded

import os
import sys

# Beam-width switch: multiplies both reported spot radii (3.7 x 5.2 um). 1.0 = as reported (1/e^2 radii).
# Use  --beam-scale 1.8  on run_all.py / pulse_heating.py, or the BEAM_SCALE environment variable. Results then go to outputs_beam1.8x/.
for _i, _a in enumerate(sys.argv):
    if _a == "--beam-scale" and _i + 1 < len(sys.argv):
        os.environ["BEAM_SCALE"] = sys.argv[_i + 1]
        del sys.argv[_i:_i + 2]
        break
BEAM_SCALE = float(os.environ.get("BEAM_SCALE", "1.0"))

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / ("outputs" if BEAM_SCALE == 1.0 else f"outputs_beam{BEAM_SCALE:g}x")
T0 = 298.0  # K, start temperature

# ------------------------------------------------------------------ inputs from the starter package
def read_rows(name):
    with open(DATA / name, newline="") as fh:
        return list(csv.DictReader(fh))


def load_geometry():
    rows = {r["record_id"]: r for r in read_rows("published-exposure-metadata.csv")}
    g, m = rows["S1-c"], rows["S2-c"]
    return dict(
        a_um=float(m["reported_spot_a_um"]), b_um=float(m["reported_spot_b_um"]),
        hole_r_um=float(m["grid_hole_diameter_um"]) / 2,
        A_graphene=float(g["estimated_substrate_absorptance_at_785nm_pct_low"]) / 100,
        A_mose2=(float(m["estimated_substrate_absorptance_at_785nm_pct_low"]) / 100,
                 float(m["estimated_substrate_absorptance_at_785nm_pct_high"]) / 100),
        A_prec=float(m["estimated_initial_precursor_absorptance_at_785nm_pct"]) / 100,
    )


GEOM = load_geometry()
GEOM0 = dict(GEOM)                                   # as reported, before the beam-width switch
GEOM["a_um"] *= BEAM_SCALE
GEOM["b_um"] *= BEAM_SCALE

# ------------------------------------------------------------------ parameters
@dataclass(frozen=True)
class Model:
    a_um: float = GEOM["a_um"]            # beam semi-axes, taken as 1/e^2 radii (assumption)
    b_um: float = GEOM["b_um"]
    hole_r_um: float = GEOM["hole_r_um"]
    A_mose2: float = sum(GEOM["A_mose2"]) / 2     # 6 % (table range 5-7 %)
    A_graphene: float = GEOM["A_graphene"]        # 2.3 %
    A_prec: float = GEOM["A_prec"]                # 5 % (initial a-WSe_x film)
    slope_K_per_mW: float = 17.0                  # published, bare MoSe2, 77 K mount (FIT TARGET)
    graphene_G_ratio: float = 30.0                # G(graphene) / G(MoSe2): NOT calibrated (literature scaling)
    rho_mose2: float = 4.50e-6                    # kg/m^2 (monolayer, from lattice constant)
    c_mose2: float = 300.0                        # J/(kg K)
    rho_graphene: float = 7.6e-7                  # kg/m^2
    c_graphene: float = 700.0
    rho_prec: float = 9.0e-6                      # kg/m^2 (one monolayer-equivalent of W + 4.2 Se)
    c_prec: float = 270.0
    C_scale: float = 1.0                          # multiplier on C for sensitivity runs

CASES = [  # name, substrate, power mW, pulse width s
    ("S1 published (graphene, 10 ms)", "graphene", 9.2, 10e-3),
    ("S2 published (MoSe2, 10 ms)", "MoSe2", 9.2, 10e-3),
    ("S2 shorter pulse (MoSe2, 300 us)", "MoSe2", 9.2, 300e-6),
]

# ranges used for the uncertainty band (uniform, log-uniform where noted)
RANGES = dict(
    A_mose2=(GEOM["A_mose2"][0], GEOM["A_mose2"][1]),
    A_prec=(0.03, 0.07),
    slope_K_per_mW=(15.0, 19.0),
    C_scale=(0.7, 1.5),                 # log-uniform
    graphene_G_ratio=(3.0, 140.0),      # log-uniform
)

# ------------------------------------------------------------------ beam coupling
def beam_fraction(m: Model):
    return _beam_fraction(m.a_um, m.b_um, m.hole_r_um)


@lru_cache(maxsize=None)
def _beam_fraction(a_um, b_um, R, n=801):
    """Share of the elliptical Gaussian beam power that falls inside the hole (beam centred on hole)."""
    x = np.linspace(-R, R, n)
    X, Y = np.meshgrid(x, x)
    inside = X**2 + Y**2 <= R**2
    I = 2 / (np.pi * a_um * b_um) * np.exp(-2 * X**2 / a_um**2 - 2 * Y**2 / b_um**2)
    return float(I[inside].sum() * (x[1] - x[0]) ** 2)


def radial_intensity(m: Model, r_um):
    """Azimuthally averaged intensity [1/um^2 per unit power] of the elliptical Gaussian."""
    phi = np.linspace(0, 2 * np.pi, 361)[:-1]
    r = np.asarray(r_um)[:, None]
    I = 2 / (np.pi * m.a_um * m.b_um) * np.exp(-2 * (r * np.cos(phi)) ** 2 / m.a_um**2
                                               - 2 * (r * np.sin(phi)) ** 2 / m.b_um**2)
    return I.mean(axis=1)

# ------------------------------------------------------------------ lumped model
def A_total(m: Model, substrate):
    return (m.A_mose2 if substrate == "MoSe2" else m.A_graphene) + m.A_prec


def G_mose2(m: Model):
    """Conductance [W/K] such that bare MoSe2 rises slope K per mW incident (this is THE fit)."""
    return beam_fraction(m) * m.A_mose2 * 1e-3 / m.slope_K_per_mW


def G_of(m: Model, substrate):
    return G_mose2(m) * (m.graphene_G_ratio if substrate == "graphene" else 1.0)


def C_of(m: Model, substrate):
    area = np.pi * (m.hole_r_um * 1e-6) ** 2
    if substrate == "MoSe2":
        sub = m.rho_mose2 * m.c_mose2
    else:
        sub = m.rho_graphene * m.c_graphene
    return m.C_scale * area * (sub + m.rho_prec * m.c_prec)


def P_abs_W(m: Model, substrate, power_mW):
    return beam_fraction(m) * power_mW * 1e-3 * A_total(m, substrate)


def lumped(m: Model, substrate, power_mW, pulse_s, t):
    """Exact solution of C dT/dt = P_abs(t) - G (T-T0) for one square pulse. Returns T(t) [K]."""
    P, G, C = P_abs_W(m, substrate, power_mW), G_of(m, substrate), C_of(m, substrate)
    tau, dTss = C / G, P / G
    t = np.asarray(t, float)
    during = dTss * (1 - np.exp(-np.minimum(t, pulse_s) / tau))
    after = dTss * (1 - np.exp(-pulse_s / tau)) * np.exp(-np.maximum(t - pulse_s, 0) / tau)
    return T0 + np.where(t <= pulse_s, during, after)


def case_summary(m: Model, substrate, power_mW, pulse_s):
    P, G, C = P_abs_W(m, substrate, power_mW), G_of(m, substrate), C_of(m, substrate)
    tau, dTss = C / G, P / G
    return dict(P_abs_mW=P * 1e3, G_uW_per_K=G * 1e6, C_fJ_per_K=C * 1e15, tau_ns=tau * 1e9,
                dT_ss_K=dTss, T_end_K=T0 + dTss * (1 - np.exp(-pulse_s / tau)))


def time_above(m, substrate, power_mW, pulse_s, T_thr):
    """Time per pulse spent above T_thr [s], analytic for the exponential heating/cooling."""
    s = case_summary(m, substrate, power_mW, pulse_s)
    tau, dTss, Te = s["tau_ns"] * 1e-9, s["dT_ss_K"], s["T_end_K"]
    x = T_thr - T0
    if x >= Te - T0:
        return 0.0
    t_up = -tau * np.log(1 - x / dTss) if x > 0 else 0.0
    t_dn = tau * np.log((Te - T0) / x) if x > 0 else np.inf
    return pulse_s - t_up + t_dn

# ------------------------------------------------------------------ uncertainty (Monte Carlo + one-at-a-time)
def sample_models(n=4000, seed=1):
    rng = np.random.default_rng(seed)
    base = Model()
    out = []
    for _ in range(n):
        out.append(replace(
            base,
            A_mose2=rng.uniform(*RANGES["A_mose2"]), A_prec=rng.uniform(*RANGES["A_prec"]),
            slope_K_per_mW=rng.uniform(*RANGES["slope_K_per_mW"]),
            C_scale=float(np.exp(rng.uniform(*np.log(RANGES["C_scale"])))),
            graphene_G_ratio=float(np.exp(rng.uniform(*np.log(RANGES["graphene_G_ratio"])))),
        ))
    return out


def ranges_for_case(substrate, power_mW, pulse_s, models):
    Te = np.array([case_summary(mm, substrate, power_mW, pulse_s)["T_end_K"] for mm in models])
    return dict(p05=float(np.percentile(Te, 5)), p50=float(np.percentile(Te, 50)),
                p95=float(np.percentile(Te, 95)), min=float(Te.min()), max=float(Te.max()))


def tornado(substrate, power_mW, pulse_s):
    base = Model()
    ref = case_summary(base, substrate, power_mW, pulse_s)["T_end_K"]
    rows = []
    names = ["A_mose2", "A_prec", "slope_K_per_mW"] + (["graphene_G_ratio"] if substrate == "graphene" else [])
    for k in names + ["C_scale"]:
        lo, hi = RANGES[k]
        t_lo = case_summary(replace(base, **{k: lo}), substrate, power_mW, pulse_s)["T_end_K"]
        t_hi = case_summary(replace(base, **{k: hi}), substrate, power_mW, pulse_s)["T_end_K"]
        rows.append((k, lo, hi, t_lo, t_hi))
    return ref, rows

# ------------------------------------------------------------------ checks
def zero_power_check(m: Model):
    t = np.logspace(-9, -2, 200)
    worst = 0.0
    for _, sub, _, tp in CASES:
        worst = max(worst, float(np.abs(lumped(m, sub, 0.0, tp, t) - T0).max()))
    return worst


def cw_check(m: Model):
    """Continuous-wave check on bare, suspended MoSe2 (77 K mount)."""
    rows = read_rows("figure-s10-cw-mose2-eels.csv")
    P = np.array([float(r["reported_laser_power_mW"]) for r in rows])
    E = np.array([float(r["approx_exciton_A_peak_eV"]) for r in rows])
    slope_meV, icpt = np.polyfit(P, E * 1e3, 1)
    r2 = 1 - ((E * 1e3 - (slope_meV * P + icpt)) ** 2).sum() / ((E * 1e3 - (E * 1e3).mean()) ** 2).sum()
    f = beam_fraction(m)
    fitted = f * m.A_mose2 * 1e-3 / G_mose2(m)       # = slope by construction
    # a-priori model: literature in-plane k (11-40 W/mK, 20 nominal), thickness 0.65 nm, edge at T0
    apriori = {}
    for k in (11.0, 20.0, 40.0):
        kappa = k * 0.65e-9
        mean_K_mW = f * m.A_mose2 * 1e-3 / (8 * np.pi * kappa)      # uniform heating: area mean = P/(8 pi kappa)
        apriori[k] = dict(mean_K_per_mW=mean_K_mW, center_K_per_mW=2 * mean_K_mW)
    # k that reproduces 17 K/mW if the EELS spot reads the area mean / the centre
    k_mean = f * m.A_mose2 * 1e-3 / (8 * np.pi * m.slope_K_per_mW) / 0.65e-9
    k_center = 2 * k_mean
    return dict(
        S10_slope_meV_per_mW=float(slope_meV), S10_linear_R2=float(r2),
        implied_dEdT_meV_per_K=float(-slope_meV / m.slope_K_per_mW),
        fitted_K_per_mW=float(fitted), published_K_per_mW=m.slope_K_per_mW,
        apriori_literature_k=apriori, k_needed_if_mean_W_per_mK=float(k_mean),
        k_needed_if_center_W_per_mK=float(k_center),
    )

# ------------------------------------------------------------------ radial model (stretch goal)
def radial(m: Model, substrate, power_mW, pulse_s, calib="center", n=240):
    """Axisymmetric heat equation on the hole, T(R)=T0.  kappa_s is fitted so that bare MoSe2 gives the
    published K/mW at the centre (calib='center') or as the area mean (calib='mean')."""
    R = m.hole_r_um * 1e-6
    r = np.linspace(0, R, n + 1)
    dr = r[1] - r[0]
    shape = radial_intensity(m, r * 1e6) * 1e12            # 1/m^2 per unit power
    w_area = 2 * np.pi * r * dr

    def operator(kappa):
        # banded matrix for -kappa*laplacian_r, unknown nodes 0..n-1 (node n fixed at 0)
        ab = np.zeros((3, n))
        for i in range(n):
            if i == 0:
                diag, up = 4 * kappa / dr**2, -4 * kappa / dr**2
                ab[1, 0], ab[0, 1] = diag, up
            else:
                rp, rm = r[i] + dr / 2, r[i] - dr / 2
                ab[1, i] = kappa * (rp + rm) / (r[i] * dr**2)
                if i + 1 < n:
                    ab[0, i + 1] = -kappa * rp / (r[i] * dr**2)
                ab[2, i - 1] = -kappa * rm / (r[i] * dr**2)
        return ab

    def steady(kappa, q):
        return solve_banded((1, 1), operator(kappa), q[:n])

    # calibrate kappa on bare MoSe2, 1 mW incident, absorbed A_mose2
    q1 = m.A_mose2 * 1e-3 * shape                           # W/m^2
    T1 = steady(1.0, q1)                                    # K for kappa = 1 W/K
    metric = T1[0] if calib == "center" else float((T1 * w_area[:n]).sum() / w_area[:n].sum())
    kappa_mose2 = metric / m.slope_K_per_mW
    kappa = kappa_mose2 * (m.graphene_G_ratio if substrate == "graphene" else 1.0)
    rho_c = (m.rho_mose2 * m.c_mose2 if substrate == "MoSe2" else m.rho_graphene * m.c_graphene) \
        + m.rho_prec * m.c_prec
    q = A_total(m, substrate) * power_mW * 1e-3 * shape
    # backward Euler, geometric time steps
    times = np.concatenate([[0], np.geomspace(1e-9, pulse_s, 260)])
    T = np.zeros(n)
    ab_L = operator(kappa)
    for t0, t1 in zip(times[:-1], times[1:]):
        dt = t1 - t0
        ab = ab_L.copy()
        ab[1] += rho_c / dt
        T = solve_banded((1, 1), ab, rho_c / dt * T + q[:n])
    Tss = steady(kappa, q)
    mean = float((T * w_area[:n]).sum() / w_area[:n].sum())
    return dict(r_um=(r[:n] * 1e6).tolist(), dT_K=T.tolist(), center_minus_edge_K=float(T[0]),
                mean_rise_K=mean, steady_center_K=float(Tss[0]), kappa_uW_per_K=float(kappa * 1e6),
                k_eff_W_per_mK=float(kappa_mose2 / 0.65e-9))

# ------------------------------------------------------------------ driver
def run_all(make_movies=True):
    OUT.mkdir(exist_ok=True)
    m = Model()
    models = sample_models()
    res = dict(inputs=dict(beam_fraction=beam_fraction(m), model=m.__dict__,
                           G_mose2_uW_per_K=G_mose2(m) * 1e6, ranges=RANGES), cases=[])
    for name, sub, P, tp in CASES:
        s = case_summary(m, sub, P, tp)
        rg = ranges_for_case(sub, P, tp, models)
        ref, tor = tornado(sub, P, tp)
        s.update(name=name, substrate=sub, power_mW=P, pulse_s=tp, T_end_C=s["T_end_K"] - 273.15,
                 range_K=rg, range_C=[rg["p05"] - 273.15, rg["p95"] - 273.15],
                 fraction_of_steady=1 - float(np.exp(-tp / (s["tau_ns"] * 1e-9))),
                 time_above_433K_ms_per_pulse=1e3 * time_above(m, sub, P, tp, 433.0),
                 time_above_573K_ms_per_pulse=1e3 * time_above(m, sub, P, tp, 573.0),
                 tornado=[dict(param=a, low=b, high=c, T_at_low=d, T_at_high=e) for a, b, c, d, e in tor])
        res["cases"].append(s)
    res["checks"] = dict(zero_power_max_abs_dev_K=zero_power_check(m), cw=cw_check(m))
    res["radial"] = {c: radial(m, "MoSe2", 9.2, 300e-6, calib=c) for c in ("center", "mean")}
    res["radial"]["graphene_center_calib"] = radial(m, "graphene", 9.2, 300e-6, calib="center")
    # graphene: conductance ratio at which graphene would reach MoSe2-like temperature (tension with Fig. 3)
    dT_target = 150.0
    ratio_needed = (m.A_graphene + m.A_prec) / m.A_mose2 * m.slope_K_per_mW * 9.2 / dT_target
    res["graphene_ratio_needed_for_150K_rise"] = float(ratio_needed)
    with open(OUT / "results.json", "w") as fh:
        json.dump(res, fh, indent=1)
    import make_figures
    make_figures.make_all(res, m)
    if make_movies:
        import movie_regions
        movie_regions.make(res)
    print_report(res)
    return res


def print_report(res):
    print(f"beam share on hole: {res['inputs']['beam_fraction']:.3f}   G(MoSe2) = {res['inputs']['G_mose2_uW_per_K']:.3f} uW/K")
    for c in res["cases"]:
        print(f"{c['name']:<36} P_abs {c['P_abs_mW']:.3f} mW  tau {c['tau_ns']:.1f} ns  "
              f"T_end {c['T_end_K']:.0f} K ({c['T_end_C']:.0f} C)  5-95%: {c['range_K']['p05']:.0f}-{c['range_K']['p95']:.0f} K")
    chk = res["checks"]
    print("zero-power max deviation [K]:", chk["zero_power_max_abs_dev_K"])
    print("CW: fitted", round(chk["cw"]["fitted_K_per_mW"], 2), "K/mW vs published", chk["cw"]["published_K_per_mW"])
    rd = res["radial"]["center"]
    print(f"radial (centre-calibrated): centre - edge at 300 us = {rd['center_minus_edge_K']:.0f} K, mean rise {rd['mean_rise_K']:.0f} K")
    rd = res["radial"]["mean"]
    print(f"radial (mean-calibrated)  : centre - edge at 300 us = {rd['center_minus_edge_K']:.0f} K, mean rise {rd['mean_rise_K']:.0f} K")


def selftest():
    """Numerical checks: analytic pulse response vs an ODE solver; zero power; radial vs lumped scaling."""
    from scipy.integrate import solve_ivp
    m = Model()
    for _, sub, P, tp in CASES:
        Pa, G, C = P_abs_W(m, sub, P), G_of(m, sub), C_of(m, sub)
        t = np.geomspace(1e-9, 3 * tp, 300)
        sol = solve_ivp(lambda tt, y: [((Pa if tt <= tp else 0.0) - G * y[0]) / C], (0, 3 * tp), [0.0],
                        method="Radau", rtol=1e-9, atol=1e-12, max_step=tp / 50, first_step=1e-10)
        err = np.abs(sol.y[0] + T0 - lumped(m, sub, P, tp, sol.t)).max()
        assert err < 0.5, (sub, tp, err)
    assert zero_power_check(m) == 0.0
    rc = radial(m, "MoSe2", 9.2, 300e-6, "center")
    assert abs(rc["center_minus_edge_K"] - rc["steady_center_K"]) < 0.5      # 300 us is steady state
    lm = case_summary(m, "MoSe2", 9.2, 300e-6)["dT_ss_K"]
    assert abs(rc["steady_center_K"] - lm) / lm < 0.01                       # centre-calibrated radial = lumped
    print("selftest passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--power", type=float, help="nominal pulse-on power [mW]")
    ap.add_argument("--pulse-ms", type=float, help="pulse width [ms]")
    ap.add_argument("--substrate", choices=["graphene", "MoSe2"], default="MoSe2")
    ap.add_argument("--no-movies", action="store_true")
    ap.add_argument("--selftest", action="store_true", help="run numerical self-checks and exit")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if args.power is not None and args.pulse_ms is not None:
        m = Model()
        s = case_summary(m, args.substrate, args.power, args.pulse_ms * 1e-3)
        rg = ranges_for_case(args.substrate, args.power, args.pulse_ms * 1e-3, sample_models())
        print(json.dumps(dict(case=vars(args), nominal=s, range_5_95_K=[rg["p05"], rg["p95"]]), indent=1))
    else:
        run_all(make_movies=not args.no_movies)


if __name__ == "__main__":
    main()
