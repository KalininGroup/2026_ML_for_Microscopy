"""
run_all.py -- one command for the whole challenge.

    python run_all.py                         # three required cases, checks, ranges, figures, movie regions
    python run_all.py --power 12 --pulse 300e-6 --substrate MoSe2      # any custom case

Dependencies: numpy, scipy, matplotlib, pillow; ffmpeg on PATH for the movie step (skipped if missing).
Outputs go to ./figures and ./results.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import laserheat as L

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

CASES = [  # (label, sample kind, power mW, pulse s)
    ("S1  WSe2/graphene  9.2 mW  10 ms", "WSe2/graphene", 9.2, 10e-3),
    ("S2  WSe2/MoSe2     9.2 mW  10 ms", "WSe2/MoSe2", 9.2, 10e-3),
    ("S2  WSe2/MoSe2     9.2 mW  300 us", "WSe2/MoSe2", 9.2, 300e-6),
]
SLOPE_PUBLISHED = 17.0           # K/mW, Note S1
COLORS = {"WSe2/graphene": "#2a7ab9", "WSe2/MoSe2": "#d0632a", "MoSe2": "#555555"}


def substrate_kind(s):
    s = s.lower()
    return "WSe2/graphene" if s.startswith("g") else ("MoSe2" if s == "bare" else "WSe2/MoSe2")


# ------------------------------------------------------------------------------------------
def nominal_setup():
    f, raw = L.calibrate_f(A_MoSe2=0.06, slope=SLOPE_PUBLISHED)
    return f, raw


def run_case(kind, power_mW, pulse_s, f, A_sub=None, A_prec=None, k_sinx=None, k_sub=None, t_end=None):
    s = L.make_sample(kind, A_sub=A_sub, A_prec=A_prec, k_sub=k_sub)
    t_end = t_end if t_end is not None else pulse_s + 20e-3
    rad = L.radial_response(s, power_mW, pulse_s, f_deliv=f, k_sinx=k_sinx, t_end=t_end)
    lm = L.lumped_from_radial(s, f, k_sinx=k_sinx)
    lum = L.lumped_response(lm, power_mW, pulse_s, t=rad["t"])
    i = int(np.searchsorted(rad["t"], pulse_s))
    return dict(sample=s, radial=rad, lumped_model=lm, lumped=lum, i_end=i,
                end_radial=float(rad["T_mean"][i]), end_lumped=float(lum["T_mean"][i]),
                center_minus_edge=float(rad["T_center"][i] - rad["T_hole_edge"][i]),
                center_minus_beam_edge=float(rad["T_center"][i] - rad["T_beam_edge"][i]))


def case_range(kind, power_mW, pulse_s):
    """End-of-pulse rise over the assumption grid. The MoSe2 absorptance used in the CW calibration
    is the same number as the substrate absorptance of the WSe2/MoSe2 sample (correlated)."""
    a = L.ASSUMPTIONS
    out = []
    A_M_opts = (0.05, 0.07)
    for A_M, A_p, slope, ks, ksub, obs in itertools.product(
            A_M_opts, (a["aWSex_absorptance"][0], a["aWSex_absorptance"][2]), (16.0, 19.2),
            (a["SiNx_k"][0], a["SiNx_k"][2]),
            (a["Gr_k"][0], a["Gr_k"][2]) if "graphene" in kind else (a["MoSe2_k"][0], a["MoSe2_k"][2]),
            ("mean", "center")):
        f, _ = L.calibrate_f(A_MoSe2=A_M, slope=slope, k_sinx=ks, observable=obs)
        r = run_case(kind, power_mW, pulse_s, f, A_sub=None if "graphene" in kind else A_M, A_prec=A_p,
                     k_sinx=ks, k_sub=ksub, t_end=pulse_s * 1.0001)
        out.append(dict(A_MoSe2=A_M, A_prec=A_p, slope=slope, k_SiNx=ks, k_sub=ksub, observable=obs, f=f,
                        fA=f * A_M,
                        radial=r["end_radial"], lumped=r["end_lumped"], c_e=r["center_minus_edge"]))
    return out


# ------------------------------------------------------------------------------------------
def checks(f):
    res = {}
    # zero power
    for kind in ("WSe2/graphene", "WSe2/MoSe2"):
        r = run_case(kind, 0.0, 10e-3, f)
        res[f"zero_power_max_abs_dT_{kind}"] = float(max(np.abs(r["radial"]["T_mean"]).max(),
                                                         np.abs(r["lumped"]["T_mean"]).max()))
    # CW
    s_fit, s_err, tab = L.cw_slope_K_per_mW()
    bare = L.make_sample("MoSe2", A_sub=0.06)
    cw = L.radial_response(bare, 1.0, 0, cw=True, f_deliv=f)
    cw_uncal = L.radial_response(bare, 1.0, 0, cw=True, f_deliv=1.0)
    # also: does a long pulse reach the CW value? (lumped and radial, 1 s)
    lp = run_case("MoSe2", 1.0, 1.0, f, A_sub=0.06, t_end=1.0)
    res.update(cw_published_K_per_mW=SLOPE_PUBLISHED, cw_refit_K_per_mW=s_fit, cw_refit_err=s_err,
               cw_model_K_per_mW=cw["T_mean"], cw_model_uncalibrated_K_per_mW=cw_uncal["T_mean"],
               f_deliv=f, long_pulse_1s_radial=lp["end_radial"], long_pulse_1s_lumped=lp["end_lumped"],
               cw_table=dict(P_mW=tab["P_mW"].tolist(), dT_K=tab["dT_K"].round(1).tolist()))
    fig, ax = plt.subplots(figsize=(5.6, 4))
    ax.plot(tab["P_mW"], tab["dT_K"], "o", color="#c0392b", label="Fig. S10 exciton A → ΔT (O'Donnell–Chen)")
    P = np.linspace(0, 30, 50)
    ax.plot(P, SLOPE_PUBLISHED * P, "-", color="#333", label=f"published {SLOPE_PUBLISHED:.0f} K/mW")
    ax.plot(P, cw["T_mean"] * P, "--", color="#d0632a", label=f"calibrated model {cw['T_mean']:.1f} K/mW (f={f:.3f})")
    ax.plot(P, s_fit * P, ":", color="#2a7ab9", label=f"re-fit {s_fit:.1f}±{s_err:.1f} K/mW")
    ax.set_xlabel("CW laser power (mW)"); ax.set_ylabel("ΔT above mount (K)")
    ax.set_title(f"CW check, bare suspended MoSe$_2$ (77 K mount)\nuncalibrated model: {cw_uncal['T_mean']:.0f} K/mW",
                 fontsize=10)
    ax.legend(fontsize=7.5, frameon=False); ax.set_xlim(0, 30); ax.set_ylim(0, None)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "cw_check.png"), dpi=150); plt.close(fig)
    return res


def plot_cases(f, ranges):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for label, kind, P, w in CASES:
        r = run_case(kind, P, w, f, t_end=w + 20e-3)
        t = r["radial"]["t"]
        for ax in axes:
            ls = "-" if w > 1e-3 else (0, (4, 2))
            ax.plot(t * 1e3, L.T_START_K + r["radial"]["T_mean"], linestyle=ls, color=COLORS[kind], lw=2,
                    label=f"{label.strip()}  radial")
            ax.plot(t * 1e3, L.T_START_K + r["lumped"]["T_mean"], linestyle=ls, color=COLORS[kind], lw=1, alpha=0.55,
                    label=f"{label.strip()}  one-T (τ={r['lumped_model'].tau*1e6:.0f} µs)")
            rg = ranges[label]
            ax.errorbar([w * 1e3], [L.T_START_K + rg["nominal_radial"]],
                        yerr=[[rg["nominal_radial"] - rg["low"]], [rg["high"] - rg["nominal_radial"]]],
                        color=COLORS[kind], capsize=4, lw=1.2, fmt="o", ms=4)
    axes[0].set_xlim(0, 30); axes[0].set_title("Heating and cooling, 0–30 ms (laser on at t = 0)")
    axes[1].set_xscale("log"); axes[1].set_xlim(1e-4, 40)
    axes[1].set_title("Same, log time: the support keeps warming for ms")
    for ax in axes:
        ax.set_xlabel("elapsed time since laser turn-on (ms)"); ax.set_ylabel("film temperature, mean over hole (K)")
        ax.axhline(L.T_START_K, color="#999", lw=0.6)
        sec = ax.secondary_yaxis("right", functions=(lambda K: K - 273.15, lambda C: C + 273.15))
        sec.set_ylabel("°C")
    axes[0].legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle("9.2 mW single pulse, start 298 K. Bars: end-of-pulse range over absorptance, CW slope, "
                 "k(SiNx), k(substrate), model", fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "heating_curves.png"), dpi=150); plt.close(fig)


def plot_center_edge(f):
    s = L.make_sample("WSe2/MoSe2")
    r = L.radial_response(s, 9.2, 300e-6, f_deliv=f, t_end=300e-6 * 1.0001)
    g = L.Geometry.from_metadata()
    fig, ax = plt.subplots(figsize=(6, 3.8))
    rr = r["r"] * 1e6
    ax.plot(rr, L.T_START_K + r["profile_end"], color=COLORS["WSe2/MoSe2"], lw=2)
    ax.axvspan(0, g.hole_r * 1e6, color="#f3d9c9", alpha=0.6, label="suspended hole (r ≤ 1.25 µm)")
    ax.axvline(g.w_eff * 1e6, color="#999", ls="--", lw=1, label="beam 1/e² radius")
    ax.set_xlim(0, 12); ax.set_xlabel("radius from beam centre (µm)"); ax.set_ylabel("T at end of 300 µs pulse (K)")
    T_edge = float(np.interp(g.hole_r, r["r"], r["profile_end"]))
    ax.set_title(f"WSe$_2$/MoSe$_2$, 9.2 mW, end of 300 µs: centre − hole edge = "
                 f"{r['profile_end'][0] - T_edge:.0f} K", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "center_edge_300us.png"), dpi=150); plt.close(fig)


def equivalents(f):
    """Power needed for a 10 ms pulse to match the 300 us end temperature and vice versa,
    plus the 28 mW / 300 us single pulse of Fig. S4."""
    one = lambda w: run_case("WSe2/MoSe2", 1.0, w, f, t_end=w * 1.0001)["end_radial"]
    k10, k03 = one(10e-3), one(300e-6)
    residual_2s = run_case("WSe2/MoSe2", 9.2, 10e-3, f, t_end=2.0)["radial"]["T_mean"][-1]
    return dict(K_per_mW_10ms=k10, K_per_mW_300us=k03, ratio_300us_to_10ms=k03 / k10,
                P_10ms_equiv_to_300us_at_9p2=9.2 * k03 / k10, P_300us_equiv_to_10ms_at_9p2=9.2 * k10 / k03,
                figS4_28mW_300us_T_K=L.T_START_K + 28 * k03,
                residual_rise_at_2s_after_10ms_pulse=float(residual_2s))


# ------------------------------------------------------------------------------------------
def step_response(kind, f=1.0, k_sinx=None, k_sub=None, t_end=0.2, A_sub=None):
    """Laser switched on at t=0 and left on: the end-of-pulse rise for width w is this curve at t=w."""
    s = L.make_sample(kind, k_sub=k_sub, A_sub=A_sub)
    r = L.radial_response(s, 1.0, t_end, f_deliv=f, k_sinx=k_sinx, t_end=t_end)
    cw = L.radial_response(s, 1.0, 0, cw=True, f_deliv=f, k_sinx=k_sinx)
    return r["t"], r["T_mean"], r["T_center"], cw["T_mean"]


def plot_normalized():
    """R(w) = dT(end of pulse w) / dT(CW). Independent of f and of absorptance (linear model):
    depends only on geometry and thermal properties. This is the most robust answer to the brief."""
    a = L.ASSUMPTIONS
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    out = {}
    for kind in ("WSe2/MoSe2", "WSe2/graphene"):
        subk = a["Gr_k"] if "graphene" in kind else a["MoSe2_k"]
        curves = []
        for ks, kf in itertools.product(a["SiNx_k"], (subk[0], subk[2])):
            t, Tm, _, cw = step_response(kind, k_sinx=ks, k_sub=kf)
            curves.append(np.interp(np.geomspace(1e-6, 0.2, 300), t, Tm / cw))
        tt = np.geomspace(1e-6, 0.2, 300)
        t, Tm, _, cw = step_response(kind)
        nom = np.interp(tt, t, Tm / cw)
        lo, hi = np.min(curves, 0), np.max(curves, 0)
        ax.fill_between(tt * 1e3, lo, hi, color=COLORS[kind], alpha=0.2)
        ax.plot(tt * 1e3, nom, color=COLORS[kind], lw=2, label=f"{kind} (radial)")
        lm = L.lumped_from_radial(L.make_sample(kind), 1.0)
        ax.plot(tt * 1e3, 1 - np.exp(-tt / lm.tau), "--", color=COLORS[kind], lw=1,
                label=f"{kind} one-T, τ = {lm.tau*1e6:.0f} µs")
        out[kind] = {f"{w*1e6:g}us": (float(np.interp(w, tt, lo)), float(np.interp(w, tt, nom)), float(np.interp(w, tt, hi)))
                     for w in (100e-6, 300e-6, 1e-3, 10e-3)}
    for w in (0.3, 10):
        ax.axvline(w, color="#999", lw=0.8, ls=":")
    ax.text(0.3, 0.03, " 300 µs", fontsize=8); ax.text(10, 0.03, " 10 ms", fontsize=8)
    ax.set_xscale("log"); ax.set_xlim(1e-3, 200); ax.set_ylim(0, 1.05)
    ax.set_xlabel("pulse width (ms)"); ax.set_ylabel("end-of-pulse ΔT / CW ΔT")
    ax.set_title("Fraction of the CW temperature rise reached by a single pulse\n"
                 "(independent of power, f and absorptance; band: k(SiNx), k(substrate))", fontsize=9.5)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "normalized_response.png"), dpi=150); plt.close(fig)
    return out


def plot_power_width_map(f):
    t, Tm, _, _ = step_response("WSe2/MoSe2", f=f)
    W = np.geomspace(30e-6, 0.1, 200); P = np.linspace(0, 30, 200)
    per_mW = np.interp(W, t, Tm)
    T = L.T_START_K + np.outer(P, per_mW)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    cs = ax.contourf(W * 1e3, P, T, levels=np.arange(300, 1301, 50), cmap="inferno")
    cl = ax.contour(W * 1e3, P, T, levels=[433, 555, 573], colors=["#7fd3ff", "white", "#9fff9f"], linewidths=1.2)
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], color=c) for c in ("#7fd3ff", "white", "#9fff9f")],
              ["433 K = 160 °C (S11 hot stage: defective nanocrystals)", "555 K = model at 10 ms, 9.2 mW",
               "573 K = 300 °C (S11 hot stage: layered WSe$_2$)"],
              fontsize=7, loc="upper right", facecolor="#333", labelcolor="white", framealpha=0.8)
    fig.colorbar(cs, label="end-of-pulse T, nominal calibration (K)")
    for (w, p, lab) in [(10e-3, 9.2, "published"), (300e-6, 9.2, "same power"), (300e-6, 14.5, "matched peak"),
                        (300e-6, 28, "Fig. S4")]:
        ax.plot(w * 1e3, p, "o", mec="white", mfc="none", ms=7)
        ax.annotate(lab, (w * 1e3, p), xytext=(5, 4), textcoords="offset points", color="white", fontsize=8)
    ax.set_xscale("log"); ax.set_xlabel("pulse width (ms)"); ax.set_ylabel("nominal power (mW)")
    ax.set_title("WSe$_2$/MoSe$_2$ pulse map (PREDICTED; absolute scale rests on f)", fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "power_width_map_MoSe2.png"), dpi=150); plt.close(fig)


def matched_exposure(f, Ea_eV=(0.5, 1.0, 1.5, 2.0, 2.5), horizons=(20e-3, 60e-3)):
    """HYPOTHESIS check. Excess thermal exposure D = integral [exp(-Ea/kT) - exp(-Ea/kT0)] dt over heating
    and cooling up to a fixed horizon after turn-on, for (a) the hole centre and (b) the hole area-average of
    the LOCAL rate (not the rate at the mean temperature). Find the 300 us power whose D equals that of
    10 ms at 9.2 mW. The prefactor cancels; Ea does not (swept, not fitted). Linear thermal model."""
    s = L.make_sample("WSe2/MoSe2")
    out = {}
    for H in horizons:
        r10 = L.radial_response(s, 1.0, 10e-3, f_deliv=f, t_end=H, record_hole=True)
        r03 = L.radial_response(s, 1.0, 300e-6, f_deliv=f, t_end=H, record_hole=True)
        def D(r, P, Ea, where):
            T0 = L.T_START_K
            if where == "centre":
                rate = np.exp(-Ea / (L.KB_EV * (T0 + P * r["T_center"])))
            else:
                Th = T0 + P * r["hole_T"]
                rate = (np.exp(-Ea / (L.KB_EV * Th)) * r["hole_V"]).sum(1) / r["hole_V"].sum()
            return np.trapezoid(rate - np.exp(-Ea / (L.KB_EV * T0)), r["t"])
        for where in ("centre", "area-average"):
            for Ea in Ea_eV:
                target = D(r10, 9.2, Ea, where)
                lo, hi = 1.0, 300.0
                for _ in range(50):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if D(r03, mid, Ea, where) < target else (lo, mid)
                out[f"{where} | Ea {Ea:g} eV | horizon {H*1e3:g} ms"] = dict(
                    P_300us_mW=0.5 * (lo + hi), same_power_exposure_ratio=D(r03, 9.2, Ea, where) / target)
    return out


def matched_peak(f):
    """Linear model: P_short = P_long * S_long / S_short, for the end-of-pulse hole centre and hole mean."""
    s = L.make_sample("WSe2/MoSe2")
    res = {}
    for key in ("T_mean", "T_center"):
        e = {}
        for w in (10e-3, 300e-6):
            r = L.radial_response(s, 1.0, w, f_deliv=f, t_end=w * 1.0001)
            e[w] = r[key][int(np.searchsorted(r["t"], w))]
        res["hole mean" if key == "T_mean" else "hole centre"] = 9.2 * e[10e-3] / e[300e-6]
    return res


def transfer_77K(f_lin):
    """Sensitivity of the 77 K -> 298 K transfer using measured SiN k(T), c(T) (Ftouni 2015), two high-T bounds."""
    bare = L.make_sample("MoSe2", A_sub=0.06); s = L.make_sample("WSe2/MoSe2")
    out = {}
    for sc in ("flat", "rising"):
        lo, hi = 0.01, 1.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            slope = L.radial_response_nl(bare, 9.2, 0, 77.0, f_deliv=mid, cw=True, scenario=sc)["T_mean"] / 9.2
            lo, hi = (mid, hi) if slope < SLOPE_PUBLISHED else (lo, mid)
        f = 0.5 * (lo + hi)
        cw298 = L.radial_response_nl(bare, 9.2, 0, 298.0, f_deliv=f, cw=True, scenario=sc)["T_mean"] / 9.2
        e = {w: L.radial_response_nl(s, 9.2, w, 298.0, f_deliv=f, scenario=sc)["T_mean"][-1] for w in (10e-3, 300e-6)}
        lo, hi = 9.2, 40.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            v = L.radial_response_nl(s, mid, 300e-6, 298.0, f_deliv=f, scenario=sc)["T_mean"][-1]
            lo, hi = (mid, hi) if v < e[10e-3] else (lo, mid)
        out[sc] = dict(f=f, cw_slope_at_298K_mount=cw298, T_10ms_K=L.T_START_K + e[10e-3],
                       T_300us_K=L.T_START_K + e[300e-6], ratio=e[300e-6] / e[10e-3], matched_peak_mW=0.5 * (lo + hi))
    return out

def export_designer_data(path, transfer=None, golden=None):
    """Data for the interactive pulse designer (designer/), all from the LINEAR radial model:
    * step responses h(t) (K per mW of nominal power, laser on at t=0 and left on) for the nominal case and every
      one of the 64 calibration/property scenarios, hole mean and hole centre; a square pulse of width w gives
      P*(h(t) - h(t-w)) exactly (superposition);
    * the true CW (steady-state) rise per mW for each of those, so the CW fraction is not approximated by h(0.2 s);
    * the nominal step response of every cell inside the hole, with its area weight, so the page can integrate
      the area-averaged LOCAL Arrhenius rate (same definition as matched_exposure);
    * the temperature-dependent SiN anchor results (MoSe2 only) as a separate, conditional table; they are
      NOT applied to the linear curves, because a scalar correction cannot represent a nonlinear model;
    * golden values from the Python solver that tests/test_designer_js.py checks the page's JavaScript against."""
    a = L.ASSUMPTIONS
    tg = np.concatenate([[0.0], np.geomspace(1e-7, 0.2, 260)])
    r4 = lambda arr: [float(f"{v:.4g}") for v in arr]
    data = dict(version="v3.2", t=r4(tg), substrates={}, T0=L.T_START_K,
                note="h in K per mW of nominal power; mean = hole area-average, centre = hole centre")
    for kind, label in (("WSe2/MoSe2", "MoSe2"), ("WSe2/graphene", "graphene")):
        subk = a["Gr_k"] if "graphene" in kind else a["MoSe2_k"]
        sc = []
        for A_M, A_p, slope, ks, ksub, obs in itertools.product(
                (0.05, 0.07), (a["aWSex_absorptance"][0], a["aWSex_absorptance"][2]), (16.0, 19.2),
                (a["SiNx_k"][0], a["SiNx_k"][2]), (subk[0], subk[2]), ("mean", "center")):
            f, _ = L.calibrate_f(A_MoSe2=A_M, slope=slope, k_sinx=ks, observable=obs)
            s = L.make_sample(kind, A_sub=None if "graphene" in kind else A_M, A_prec=A_p, k_sub=ksub)
            r = L.radial_response(s, 1.0, 0.2, f_deliv=f, k_sinx=ks, t_end=0.2)
            cw = L.radial_response(s, 1.0, 0, cw=True, f_deliv=f, k_sinx=ks)
            sc.append(dict(mean=r4(np.interp(tg, r["t"], r["T_mean"])), centre=r4(np.interp(tg, r["t"], r["T_center"])),
                           cw_mean=float(cw["T_mean"]), cw_centre=float(cw["T_center"])))
        f, _ = L.calibrate_f()
        s = L.make_sample(kind)
        r = L.radial_response(s, 1.0, 0.2, f_deliv=f, t_end=0.2, record_hole=True)
        cw = L.radial_response(s, 1.0, 0, cw=True, f_deliv=f)
        hole = np.array([np.interp(tg, r["t"], r["hole_T"][:, j]) for j in range(r["hole_T"].shape[1])])
        nom = dict(mean=r4(np.interp(tg, r["t"], r["T_mean"])), centre=r4(np.interp(tg, r["t"], r["T_center"])),
                   cw_mean=float(cw["T_mean"]), cw_centre=float(cw["T_center"]),
                   hole_w=r4(r["hole_V"] / r["hole_V"].sum()), hole_h=[r4(row) for row in hole])
        data["substrates"][label] = dict(nominal=nom, scenarios=sc)
    if transfer:
        data["nonlinear_SiN_MoSe2"] = transfer
    if golden:
        data["golden"] = golden
    with open(path, "w") as fh:
        json.dump(data, fh, separators=(",", ":"))
    return path


def golden_values(f, results):
    """Python reference numbers for the designer's JavaScript (MoSe2, nominal, linear model)."""
    s = L.make_sample("WSe2/MoSe2")
    end = {}
    for w in (300e-6, 1e-3, 10e-3):
        r = L.radial_response(s, 9.2, w, f_deliv=f, t_end=w * 1.0001)
        i = int(np.searchsorted(r["t"], w))
        end[f"{w:g}"] = dict(mean=L.T_START_K + r["T_mean"][i], centre=L.T_START_K + r["T_center"][i])
    me = {k.replace(" | horizon 20 ms", ""): v["P_300us_mW"] for k, v in results["matched_exposure_hypothesis"].items()
          if "horizon 20 ms" in k}
    return dict(end_T_9p2mW=end, matched_peak_mW=results["matched_peak_mW"], matched_exposure_300us_mW=me)


def spot_radius_stress(factors=(0.8, 0.9, 1.0, 1.1, 1.2)):
    """STRESS TEST, not a measured beam uncertainty: scale both beam radii together (aspect kept), recalibrate f
    for each geometry, and recompute the 9.2 mW MoSe2 cases. Kept separate from the 64-scenario envelope."""
    from dataclasses import replace
    s = L.make_sample("WSe2/MoSe2")
    g = L.Geometry.from_metadata()
    out = {}
    for fac in factors:
        gg = replace(g, spot_a=g.spot_a * fac, spot_b=g.spot_b * fac)
        f, _ = L.calibrate_f(geom=gg)
        a, b = [L.radial_response(s, 9.2, w, geom=gg, f_deliv=f, t_end=w) for w in (300e-6, 10e-3)]
        u, v = a["T_mean"][-1], b["T_mean"][-1]
        out[f"{fac:g}"] = dict(T_300us_K=L.T_START_K + u, T_10ms_K=L.T_START_K + v, ratio=u / v,
                               matched_peak_mW=9.2 * v / u,
                               centre_minus_hole_edge_300us_K=a["T_center"][-1] - a["T_hole_edge"][-1])
    return out


def build_designer():
    """designer/template.html + design_data.json -> designer/index.html, one self-contained file (no fetch, no
    remote fonts), so it opens offline from disk."""
    d = os.path.join(HERE, "designer")
    tpl = open(os.path.join(d, "template.html"), encoding="utf-8").read()
    data = open(os.path.join(d, "design_data.json"), encoding="utf-8").read().replace("</", "<\\/")
    assert "/*__DESIGN_DATA__*/null" in tpl
    with open(os.path.join(d, "index.html"), "w", encoding="utf-8") as fh:
        fh.write(tpl.replace("/*__DESIGN_DATA__*/null", data))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--power", type=float, help="mW, custom case")
    ap.add_argument("--pulse", type=float, help="s, custom case")
    ap.add_argument("--substrate", default="MoSe2", help="MoSe2 | graphene | bare")
    ap.add_argument("--skip-movies", action="store_true")
    a = ap.parse_args()
    f, raw = nominal_setup()

    if a.power is not None:
        kind = substrate_kind(a.substrate)
        r = run_case(kind, a.power, a.pulse or 10e-3, f)
        print(f"{kind}, {a.power} mW, {a.pulse} s: end-of-pulse T = {L.T_START_K + r['end_radial']:.0f} K (radial), "
              f"{L.T_START_K + r['end_lumped']:.0f} K (one-T); centre−hole edge {r['center_minus_edge']:.0f} K")
        return

    print(f"Calibration: uncalibrated radial model gives {raw:.0f} K/mW for bare MoSe2; "
          f"delivered-power factor f = {f:.3f} to match {SLOPE_PUBLISHED} K/mW")
    results = dict(checks=checks(f), cases={}, equivalents=equivalents(f), assumptions=L.ASSUMPTIONS)
    ranges = {}
    for label, kind, P, w in CASES:
        nom = run_case(kind, P, w, f, t_end=w * 1.0001)
        grid = case_range(kind, P, w)
        vals = [g["radial"] for g in grid] + [g["lumped"] for g in grid]
        ranges[label] = dict(nominal_radial=nom["end_radial"], nominal_lumped=nom["end_lumped"],
                             low=float(min(vals)), high=float(max(vals)),
                             low_radial_only=float(min(g["radial"] for g in grid)),
                             high_radial_only=float(max(g["radial"] for g in grid)),
                             center_minus_hole_edge=nom["center_minus_edge"],
                             center_minus_hole_edge_range=(float(min(g["c_e"] for g in grid)),
                                                           float(max(g["c_e"] for g in grid))),
                             center_minus_beam_edge=nom["center_minus_beam_edge"],
                             tau_lumped_us=nom["lumped_model"].tau * 1e6, G_lumped_W_per_K=nom["lumped_model"].G,
                             C_lumped_J_per_K=nom["lumped_model"].C, absorptance=nom["sample"].absorptance)
        R = ranges[label]
        print(f"{label}: end-of-pulse {L.T_START_K + R['nominal_radial']:.0f} K radial / "
              f"{L.T_START_K + R['nominal_lumped']:.0f} K one-T; range {L.T_START_K + R['low']:.0f}–"
              f"{L.T_START_K + R['high']:.0f} K")
    results["cases"] = ranges
    # paired comparison on MoSe2: same assumptions, only the pulse width changes
    g10 = case_range("WSe2/MoSe2", 9.2, 10e-3)
    g03 = case_range("WSe2/MoSe2", 9.2, 300e-6)
    rad = [b["radial"] / a_["radial"] for a_, b in zip(g10, g03)]
    lum = [b["lumped"] / a_["lumped"] for a_, b in zip(g10, g03)]
    dT = [a_["radial"] - b["radial"] for a_, b in zip(g10, g03)]
    results["paired_MoSe2_300us_vs_10ms"] = dict(
        ratio_radial=(min(rad), max(rad)), ratio_one_T=(min(lum), max(lum)),
        drop_K_radial=(min(dT), max(dT)))
    print("Paired MoSe2 300 us / 10 ms rise ratio: radial %.2f-%.2f, one-T %.2f-%.2f; drop %.0f-%.0f K"
          % (min(rad), max(rad), min(lum), max(lum), min(dT), max(dT)))
    results["normalized_response"] = plot_normalized()
    plot_power_width_map(f)
    results["matched_exposure_hypothesis"] = matched_exposure(f)
    print("Matched exposure (hypothesis):", {k: round(v["P_300us_mW"], 1) for k, v in results["matched_exposure_hypothesis"].items()})
    results["matched_peak_mW"] = matched_peak(f)
    print("Matched peak:", results["matched_peak_mW"])
    results["transfer_77K_to_298K"] = transfer_77K(f)
    print("77 K -> 298 K transfer with measured SiN k(T), c(T):", json.dumps(results["transfer_77K_to_298K"], indent=1))
    os.makedirs(os.path.join(HERE, "designer"), exist_ok=True)
    export_designer_data(os.path.join(HERE, "designer", "design_data.json"), results["transfer_77K_to_298K"],
                         golden_values(f, results))
    build_designer()
    sys.path.insert(0, os.path.join(HERE, "benchmark"))
    import benchmark
    results["benchmark_castioni2025"] = benchmark.run()
    plot_cases(f, ranges)
    plot_center_edge(f)
    results["spot_radius_stress"] = spot_radius_stress()
    movies_ok = (not a.skip_movies and shutil.which("ffmpeg")
                 and os.path.isfile(os.path.join(HERE, "movies", "nn1c00571_si_003.mp4")))
    if movies_ok:
        import movie_regions
        mr, _ = movie_regions.annotate(os.path.join(HERE, "movies"), FIG)
        results["movie_regions"] = mr
        tr, _ = movie_regions.traces(os.path.join(HERE, "movies"), FIG)
        results["movie_traces"] = tr
        results["movie_onset_robustness"] = movie_regions.robustness(os.path.join(HERE, "movies"))
        # onset power -> model temperature (nominal calibration), a cross-substrate consistency check
        oT = {}
        for mid, kind in (("S1", "WSe2/graphene"), ("S2", "WSe2/MoSe2")):
            per = run_case(kind, 1.0, 10e-3, f, t_end=10e-3 * 1.0001)["end_radial"]
            for name, o in tr[mid]["onsets"].items():
                if o["onset_mW"] is not None:
                    oT[f"{mid}: {name}"] = dict(onset_mW=o["onset_mW"], model_T_K=L.T_START_K + per * o["onset_mW"])
        results["onset_model_temperatures"] = oT
        print("Onsets mapped to model T:", {k: round(v["model_T_K"]) for k, v in oT.items()})
    # a thermal-only run must not overwrite the complete result set
    out_name = "results.json" if movies_ok else "results_thermal_only.json"
    print(f"Writing {out_name}")
    with open(os.path.join(HERE, out_name), "w") as fh:
        json.dump(results, fh, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps({k: results[k] for k in ("checks", "equivalents")}, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
