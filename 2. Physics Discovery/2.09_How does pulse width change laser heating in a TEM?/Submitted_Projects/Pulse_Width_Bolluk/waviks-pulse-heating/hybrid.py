"""Hybrid heat model: the best-tested part of each team code in one model.

    python hybrid.py                                  # submission run, about 40 s; writes outputs/hybrid_*.csv
    python hybrid.py --power 12 --pulse-us 500        # any laser power (mW) and short pulse (us); writes outputs/custom_*.csv
    python hybrid.py --long-ms 5 --draws 50           # other reference pulse (ms), fewer Monte Carlo draws

What comes from where
  Solver (ours)        axisymmetric finite-volume model of heatmodel.py: benchmarked against Zhang 2015 (0.95) and
                       Dolleman 2018 (0.93-0.96), and equal to Model B's P1 finite elements within 0.2 %.
  Geometry (Model C)   a 2-D correction factor per case, taken from model C with every hole drawn
                       (outputs/team_same_inputs.csv): 2-D rise / axisymmetric rise for the same inputs.
  Absorption (Model C, film-everywhere picture: every hole is covered, and MoSe2 (or graphene) and the precursor
  Model B "full")      absorb in the hole, over the neighbouring holes and on the SiN web.
  Precursor (Model C)  the amorphous film conducts in-plane (1.2 W/m K).
  Superposition        heating and cooling for any power and pulse width from one unit step response (Model C):
  (Model C)            T(t) = P [S(t) - S(t - t_on)].
  Calibration (ours,   one absorbed-power factor eta, refit in every draw so that bare suspended MoSe2 rises
  Model B)             17 K/mW as the hole average.
  Uncertainty (Model B) Monte Carlo over continuous inputs, with paired 300 us / 10 ms results in every draw.
  Crystallinity (ours) version "crystallinity": the film fraction f at 9.2 mW measured from the movies
                       (outputs/staged_film_states.csv), film absorptance (1-f) A_amorphous + f A_WSe2(T)
                       (composite.py optics, solved together with T), film conductivity (1-f) 1.2 + f 49 W/m K.
  Calibration gap      the uncalibrated model is about 8 times too hot for the 17 K/mW reference. That reference fixes
                       absorbed power / heat loss, not each one. Version "base" puts the whole gap on absorbed power (best
                       estimate: the conductances agree with published measurements). Version "base_heat_loss" puts the
                       whole gap on heat loss (every conductance scaled up). It is the opposite limit and gives the
                       smallest pulse-width effect.
Versions: "base" (amorphous film, paper's 5 % precursor absorptance), "base_heat_loss" and "crystallinity".
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve_banded

sys.path.insert(0, str(Path(__file__).resolve().parent))
import heatmodel as hm  # noqa: E402

OUT = Path(__file__).resolve().parent / "outputs"
hm.LAYERS["aWSex"] = dict(t=0.97e-9, rho=9.3e3, c=270.0)   # 9 ug/m2 (about 1 ML of W + 4.2 Se, Model B), c from composition
P_MW = 9.2
CASES = [("S1 graphene, 10 ms", "graphene", 10e-3), ("S2 MoSe2, 10 ms", "MoSe2", 10e-3), ("S2 MoSe2, 300 us", "MoSe2", 300e-6)]
TS = np.arange(298.0, 2500.0, 1.0)
K_PREC_AM, K_WSE2 = 1.2, 49.0

# nominal value, (low, high, "lin" | "log") for the Monte Carlo
INPUTS = {
    "k_MoSe2": (46.0, (25.0, 60.0, "lin"), "W/m K", "1L MoSe2 in-plane; Zhang 2015 measured 59 +/- 18, our refit 42-50"),
    "k_graphene": (1200.0, (600.0, 2500.0, "log"), "W/m K", "suspended CVD graphene, literature 600-2500"),
    "k_SiN": (2.5, (1.5, 3.5, "lin"), "W/m K", "thin LPCVD SiN; x Maxwell factor 0.61 for the holes"),
    "A_MoSe2": (0.06, (0.05, 0.07, "lin"), "", "starter metadata"),
    "A_graphene": (0.023, (0.021, 0.025, "lin"), "", "starter metadata (Model C's extended band)"),
    "A_prec": (0.05, (0.03, 0.07, "lin"), "", "base version: paper's UV-Vis 5 % (Model C/B range 3-7 %)"),
    "slope": (17.0, (15.0, 19.0, "lin"), "K/mW", "CW EELS reference, hole average"),
}


def draw(rng=None):
    p = {k: v[0] for k, v in INPUTS.items()}
    if rng is not None:
        for k, (_, (lo, hi, kind), _, _) in INPUTS.items():
            p[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if kind == "log" else float(rng.uniform(lo, hi))
    return p


# ------------------------------------------------------------------ crystallinity inputs
def cryst_inputs():
    import composite as cp
    pf = cp.precursor_factors()
    A_W = np.interp(TS, TS[::10], np.array([cp.single("WSe2", T) for T in TS[::10]]))
    st = pd.read_csv(OUT / "staged_film_states.csv")
    f = {}
    for movie, sub in (("S1", "graphene"), ("S2", "MoSe2")):
        g = st[st.movie == movie].sort_values("power_mW")      # film state at the chosen power, between measured steps
        f[sub] = tuple(float(np.interp(P_MW, g.power_mW, g[c])) for c in ("cryst_corr", "cryst_norm"))
    return dict(A_W=A_W, a_am=(pf["free_low"], pf["free_high"]), a_web=(pf["web_low"], pf["web_high"]), f=f)


def geometry_factors():
    s = pd.read_csv(OUT / "team_same_inputs.csv").set_index("code")
    m, o = s.loc["Model C"], s.loc["ours"]
    geo = {"CW": m.cw_hole_mean / o.cw_hole_mean, 10e-3: m.rise_10ms / o.rise_10ms, 300e-6: m.rise_300us / o.rise_300us}
    for _, _, t in CASES:                                       # other pulse widths: between the two computed factors
        geo.setdefault(t, float(np.interp(np.log(t), np.log([300e-6, 10e-3]), [geo[300e-6], geo[10e-3]])))
    return geo


# ------------------------------------------------------------------ unit responses (hole average, K per mW per unit absorptance)
def _case(p, substrate, precursor, k_prec, where):
    k = p["k_MoSe2"] if substrate == "MoSe2" else p["k_graphene"]
    return hm.Case(substrate=substrate, k_sub=k, A_sub=1.0 if where == "hole" else 0.0, A_prec=0.0, precursor=precursor,
                   k_prec=k_prec, neighbours_covered=True, prec_on_web=False, k_sin=p["k_SiN"], eta=1.0,
                   A_out_sheet=0.0 if where == "hole" else 1.0)


def steady_unit(p, substrate, precursor, k_prec):
    out = []
    for where in ("hole", "web"):
        g = hm.Grid(_case(p, substrate, precursor, k_prec, where))
        out.append(g.observe(g.steady(1e-3))["avg"])
    return np.array(out)


T_STEP = np.concatenate([[0.0], np.geomspace(1e-10, 40e-3, 420), np.geomspace(42e-3, 0.8, 40)])   # long tail for "base_heat_loss"


def step_unit(p, substrate, precursor, k_prec):
    """Unit step responses S_hole(t), S_web(t) (K per mW): Model C's superposition basis."""
    res = []
    for where in ("hole", "web"):
        g = hm.Grid(_case(p, substrate, precursor, k_prec, where))
        T = np.zeros(len(g.rc)); avg = [0.0]
        for t0, t1 in zip(T_STEP[:-1], T_STEP[1:]):
            dt = t1 - t0
            T = solve_banded((1, 1), g._banded(g.cap / dt), g.cap * T / dt + g.q * 1e-3)
            avg.append(g.observe(T)["avg"])
        res.append(np.array(avg))
    return np.array(res)


def pulse_curve(S, A_h, A_o, P_mW, t_on, t, g=1.0):
    """Superposition: hole-average rise for a square pulse of P_mW from 0 to t_on.
    g scales every conductance at fixed heat capacity, which gives S_g(t) = S(g t) / g exactly."""
    s = lambda tt: np.interp(g * np.asarray(tt), T_STEP, A_h * S[0] + A_o * S[1], left=0.0) / g
    t = np.asarray(t, float)
    return P_mW * (s(t) - np.where(t > t_on, s(np.clip(t - t_on, 0, None)), 0.0))


# ------------------------------------------------------------------ one draw
def run_draw(p, ci, geo, version, u=None):
    """Returns rows: case, unscaled rise per mW (eta = 1), eta, scaled rise per mW, T at 9.2 mW."""
    u = np.random.default_rng(0).uniform(size=3) if u is None else u
    phi = hm.Case().phi; A_sin = hm.Case().A_sin
    Rcw = steady_unit(p, "MoSe2", False, 0.0)
    A_h_cw = p["A_MoSe2"]; A_o_cw = phi * p["A_MoSe2"] + (1 - phi) * (A_sin + p["A_MoSe2"])
    raw_cw = geo["CW"] * (A_h_cw * Rcw[0] + A_o_cw * Rcw[1])
    gap = p["slope"] / raw_cw                                   # 17 K/mW over the uncalibrated model
    eta, g = (1.0, 1.0 / gap) if version == "base_heat_loss" else (gap, 1.0)
    rows = [dict(version=version, case="CW bare MoSe2 (calibration)", unscaled_K_per_mW=raw_cw, eta=eta,
                 scaled_K_per_mW=gap * raw_cw, T_9p2mW_K=np.nan, f_cryst=np.nan, A_film_hole=np.nan, conductance_factor=g)]
    steps = {}
    for name, sub, t_on in CASES:
        A_s = p["A_MoSe2"] if sub == "MoSe2" else p["A_graphene"]
        if version != "crystallinity":
            f, a_h_film, a_nb, a_web, kp = 0.0, None, p["A_prec"], p["A_prec"], K_PREC_AM
        else:
            fr = ci["f"][sub]; f = fr[0] + u[0] * (fr[1] - fr[0])
            a_am = ci["a_am"][0] + u[1] * (ci["a_am"][1] - ci["a_am"][0])
            a_nb = a_am; a_web = ci["a_web"][0] + u[2] * (ci["a_web"][1] - ci["a_web"][0])
            kp = (1 - f) * K_PREC_AM + f * K_WSE2
        key = (sub, kp)
        if key not in steps:
            steps[key] = step_unit(p, sub, True, kp)
        S = steps[key]
        Sh, Sw = (geo[t_on] * np.interp(g * t_on, T_STEP, S[i]) / g for i in (0, 1))
        A_o = phi * (A_s + a_nb) + (1 - phi) * (A_sin + A_s + a_web)
        if version != "crystallinity":
            A_h = A_s + p["A_prec"]
        else:   # film absorptance and temperature solved together; lowest root (the film heats up the staircase)
            A_film = (1 - f) * a_am + f * ci["A_W"]
            resid = hm.T0 + P_MW * eta * ((A_s + A_film) * Sh + A_o * Sw) - TS
            i = np.where(np.diff(np.sign(resid)) != 0)[0]
            T_sol = TS[i[0]] if len(i) else np.nan
            A_h = A_s + float(np.interp(T_sol, TS, A_film))
        raw = A_h * Sh + A_o * Sw
        rows.append(dict(version=version, case=name, unscaled_K_per_mW=raw, eta=eta, scaled_K_per_mW=eta * raw,
                         T_9p2mW_K=hm.T0 + P_MW * eta * raw, f_cryst=f, A_film_hole=A_h - A_s, conductance_factor=g))
    return rows, steps, eta


def properties_table():
    rows = []
    L = hm.LAYERS
    for k, (nom, (lo, hi, _), unit, note) in INPUTS.items():
        rows.append(dict(property=k, nominal=nom, low=lo, high=hi, unit=unit, source=note))
    extra = [
        ("t_MoSe2", L["MoSe2"]["t"] * 1e9, "nm", "monolayer"),
        ("rho_c_MoSe2", L["MoSe2"]["rho"] * L["MoSe2"]["c"] / 1e6, "MJ/m3 K", "6980 kg/m3 x 276 J/kg K (Model C 6900 x 280)"),
        ("t_graphene", L["graphene"]["t"] * 1e9, "nm", "monolayer"),
        ("rho_c_graphene", L["graphene"]["rho"] * L["graphene"]["c"] / 1e6, "MJ/m3 K", "2260 x 700"),
        ("t_precursor", L["aWSex"]["t"] * 1e9, "nm", "9 ug/m2 areal mass (Model B), density 9300 kg/m3"),
        ("rho_c_precursor", L["aWSex"]["rho"] * L["aWSex"]["c"] / 1e6, "MJ/m3 K", "9300 x 270 (c of W + 4.2 Se)"),
        ("k_precursor_amorphous", K_PREC_AM, "W/m K", "Model C"),
        ("k_WSe2_crystalline", K_WSE2, "W/m K", "1L WSe2, Easy et al.; crystallinity version only, x f"),
        ("t_SiN", 200.0, "nm", "starter metadata"),
        ("rho_c_SiN", hm.SIN["rho"] * hm.SIN["c"] / 1e6, "MJ/m3 K", "3100 x 700, x (1 - 0.24) for the holes"),
        ("A_SiN", hm.Case().A_sin, "", "starter metadata (0.02 %)"),
        ("hole_d / pitch", 2.5, "um", "2.5 um holes, 4.5 um pitch, open fraction 0.24"),
        ("window", 0.5, "mm", "modelled as an equal-area disk, frame at 298 K"),
        ("beam", 5.2, "um", "5.2 x 3.7 um, read as 1/e2 semi-axes"),
        ("interfaces", np.nan, "", "perfect contact (film and SiN at one temperature)"),
    ]
    for k, v, unit, note in extra:
        rows.append(dict(property=k, nominal=v, low=np.nan, high=np.nan, unit=unit, source=note))
    return pd.DataFrame(rows)


def figure(curves, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    cols = {"S1 graphene, 10 ms": "#5a9e4b", "S2 MoSe2, 10 ms": "#1b6ca8", "S2 MoSe2, 300 us": "#d9822b"}
    for ax, version in zip(axs, ("base", "crystallinity")):
        for name, (t, T) in curves[version].items():
            ax.plot(t * 1e3, T, color=cols[name], lw=1.5, label=name.replace("us", "µs"))
        ax.set_xscale("log"); ax.set_xlim(1e-6, 30); ax.set_xlabel("time from pulse start (ms)")
        ax.set_title({"base": "Hybrid, amorphous film", "crystallinity": "Hybrid, with crystallinity"}[version], loc="left", fontsize=9)
    axs[0].set_ylabel("hole-average temperature (K)"); axs[0].legend(loc="upper left", fontsize=8)
    for ax, l in zip(axs, "ab"):
        ax.text(-0.1, 1.05, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


def summarise(d):
    rows = []
    for (version, case), g in d.groupby(["version", "case"], sort=False):
        nom = g[g.draw == 0].iloc[0]; mc = g[g.draw > 0]
        q = lambda c: (np.nanpercentile(mc[c], 5), np.nanpercentile(mc[c], 95))
        r = dict(version=version, case=case)
        for c in ("unscaled_K_per_mW", "eta", "scaled_K_per_mW", "T_9p2mW_K", "conductance_factor"):
            lo, hi = q(c); r[c] = nom[c]; r[c + "_p05"] = lo; r[c + "_p95"] = hi
        r["f_cryst"] = nom.f_cryst; r["A_film_hole"] = nom.A_film_hole
        rows.append(r)
    return pd.DataFrame(rows)


VERSIONS = ("base", "base_heat_loss", "crystallinity")


def main(n=200, seed=7, tag="hybrid", plot=True):
    ci, geo = cryst_inputs(), geometry_factors()
    rng = np.random.default_rng(seed)
    rows, curves = [], {}
    for i in range(n + 1):
        p = draw(None if i == 0 else rng)
        u = np.array([0.5, 0.5, 0.5]) if i == 0 else rng.uniform(size=3)
        for version in VERSIONS:
            r, steps, eta = run_draw(p, ci, geo, version, u)
            for x in r:
                x["draw"] = i
            rows += r
            if i == 0:   # nominal curves by superposition with the end-of-pulse absorptances
                phi, A_sin = hm.Case().phi, hm.Case().A_sin
                curves[version] = {}
                for (name, sub, t_on), x in zip(CASES, r[1:]):
                    A_s = p["A_MoSe2"] if sub == "MoSe2" else p["A_graphene"]
                    kp = K_PREC_AM if version != "crystallinity" else (1 - x["f_cryst"]) * K_PREC_AM + x["f_cryst"] * K_WSE2
                    a_nb = p["A_prec"] if version != "crystallinity" else np.mean(ci["a_am"])
                    a_web = p["A_prec"] if version != "crystallinity" else np.mean(ci["a_web"])
                    A_o = phi * (A_s + a_nb) + (1 - phi) * (A_sin + A_s + a_web)
                    t = np.geomspace(1e-9, 3 * max(c[2] for c in CASES), 600)
                    S = steps[(sub, kp)] * geo[t_on]
                    curves[version][name] = (t, hm.T0 + eta * pulse_curve(S, A_s + x["A_film_hole"], A_o, P_MW, t_on, t, x["conductance_factor"]))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / f"{tag}_draws.csv", index=False)
    s = summarise(d); s.to_csv(OUT / f"{tag}_summary.csv", index=False)
    pr = properties_table(); pr.to_csv(OUT / f"{tag}_properties.csv", index=False)
    # paired 300 us vs 10 ms, per draw
    pair = []
    for version, g in d.groupby("version", sort=False):
        a = g[g.case == CASES[1][0]].set_index("draw").T_9p2mW_K; b = g[g.case == CASES[2][0]].set_index("draw").T_9p2mW_K
        drop = 100 * (1 - (b - hm.T0) / (a - hm.T0)); dk = a - b
        pair.append(dict(version=version, drop_pct_nominal=drop.loc[0], drop_pct_p05=np.nanpercentile(drop.loc[1:], 5),
                         drop_pct_p95=np.nanpercentile(drop.loc[1:], 95), dK_nominal=dk.loc[0], dK_p05=np.nanpercentile(dk.loc[1:], 5),
                         dK_p95=np.nanpercentile(dk.loc[1:], 95),
                         matched_T_power_mW=P_MW * (a.loc[0] - hm.T0) / (b.loc[0] - hm.T0),
                         same_T_long_pulse_mW=P_MW * (b.loc[0] - hm.T0) / (a.loc[0] - hm.T0), share_short_cooler=float((dk.loc[1:] > 0).mean())))
    pair = pd.DataFrame(pair); pair.to_csv(OUT / f"{tag}_pulse_effect.csv", index=False)
    pd.DataFrame([dict(case=str(k), factor_2D_over_axisymmetric=v) for k, v in geo.items()]).to_csv(OUT / f"{tag}_geometry_factors.csv", index=False)
    cv = pd.concat([pd.DataFrame(dict(version=v, case=c, t_s=t, T_K=T)) for v, q in curves.items() for c, (t, T) in q.items()])
    cv.to_csv(OUT / f"{tag}_curves.csv", index=False)
    if plot and tag == "hybrid":
        figure(curves, OUT / "fig9_hybrid.png")
    pd.set_option("display.width", 250)
    print("geometry factors (Model C 2-D / axisymmetric):", {str(k): round(v, 3) for k, v in geo.items()})
    print("crystalline fraction at 9.2 mW (measured, normalised):", ci["f"], " amorphous A free-standing", np.round(ci["a_am"], 4), " on web", np.round(ci["a_web"], 4))
    print(s.round(3).to_string(index=False)); print(pair.round(2).to_string(index=False))
    return s, pair, curves


def label(t):
    return f"{t * 1e3:g} ms" if t >= 1e-3 else f"{t * 1e6:g} us"


def run(power_mW=9.2, short_us=300.0, long_ms=10.0, draws=200, **kw):
    """Run the three cases at any power and pulse width.  Returns summary, pulse effect and nominal curves."""
    global P_MW, CASES
    P_MW = float(power_mW); ts, tl = short_us * 1e-6, long_ms * 1e-3
    tl, ts = (round(x, 12) for x in (tl, ts))
    CASES = [(f"S1 graphene, {label(tl)}", "graphene", tl), (f"S2 MoSe2, {label(tl)}", "MoSe2", tl), (f"S2 MoSe2, {label(ts)}", "MoSe2", ts)]
    default = (P_MW, ts, tl, draws) == (9.2, 300e-6, 10e-3, 200)
    return main(draws, tag="hybrid" if default else "custom", **kw)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Pulsed laser heating of WSex on graphene and MoSe2 in the TEM")
    ap.add_argument("--power", type=float, default=9.2, help="laser power in mW (default 9.2)")
    ap.add_argument("--pulse-us", type=float, default=300.0, help="short pulse width in microseconds (default 300)")
    ap.add_argument("--long-ms", type=float, default=10.0, help="reference pulse width in ms (default 10)")
    ap.add_argument("--draws", type=int, default=200, help="Monte Carlo draws (default 200)")
    a = ap.parse_args()
    run(a.power, a.pulse_us, a.long_ms, a.draws)
