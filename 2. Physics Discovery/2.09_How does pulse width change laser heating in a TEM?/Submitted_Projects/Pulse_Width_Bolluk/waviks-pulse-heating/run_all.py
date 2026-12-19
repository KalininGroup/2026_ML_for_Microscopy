"""Run every check and case of the Waviks pulse-width challenge and write outputs/.

    python run_all.py              # everything, about a minute on a laptop
    python run_all.py --power 12 --pulse-us 300 1000 10000   # other powers / pulse widths

Outputs (in outputs/): checks.csv, scenarios.csv, case_summary.csv,
movie_frame_predictions.csv and four figures.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import heatmodel as hm

HERE = Path(__file__).resolve().parent
DATA, OUT = HERE / "data", HERE / "outputs"

# our picks for the single "nominal" line drawn inside each scenario band
NOMINAL = dict(beam_def="radius", neighbours_covered=False, prec_on_web=True, k_MoSe2=40.0, A_MoSe2=0.06, knob="eta", k_gr=1500.0)
PLAUSIBLE_FACTOR = 4.0   # keep scenarios whose fitted knob is within 4x of the published inputs

CASES = [  # (label, substrate, power mW, pulse s) -- the three runs of the brief
    ("S1 graphene, 10 ms", "graphene", 9.2, 10e-3),
    ("S2 MoSe2, 10 ms", "MoSe2", 9.2, 10e-3),
    ("S2 MoSe2, 300 µs", "MoSe2", 9.2, 300e-6),
]
COLORS = {"S1 graphene, 10 ms": "#0072B2", "S2 MoSe2, 10 ms": "#E69F00", "S2 MoSe2, 300 µs": "#CC3311"}
DASHES = {"S1 graphene, 10 ms": "-", "S2 MoSe2, 10 ms": "--", "S2 MoSe2, 300 µs": "-"}


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
        "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight", "font.family": "DejaVu Sans",
    })


def panel_letter(ax, s):
    ax.text(-0.16, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


# ------------------------------------------------------------------ model runs
def check_defaults_against_metadata():
    meta = hm.load_metadata(DATA / "published-exposure-metadata.csv")
    c = hm.Case()
    for rid, m in meta.items():
        for k in ("hole_d", "pitch", "t_sin", "window", "A_sin", "spot_a", "spot_b", "A_prec"):
            assert np.isclose(getattr(c, k), m[k]), (rid, k, getattr(c, k), m[k])
    assert np.isclose(meta["S1-c"]["A_sub_low"], 0.023) and meta["S1-c"]["power_mW"] == 9.2
    assert meta["S2-c"]["A_sub_low"] == 0.05 and meta["S2-c"]["A_sub_high"] == 0.07
    return meta


def checks():
    rows = []
    g = hm.Grid(hm.Case())
    ts, ob, _ = g.pulse(0.0, 10e-3, 40e-3)
    rows.append(dict(check="zero power keeps film at T0", value=float(np.abs(ob.values).max()), unit="K (max |rise|)", passes=bool(np.abs(ob.values).max() == 0)))
    # analytic: uniform sheet, narrow source -> dT(r) = P_abs/(2 pi K) ln(L/r)
    c = hm.Case(); Ks = c.k_sub * hm.LAYERS["MoSe2"]["t"]
    cu = replace(c, k_sin=Ks / c.t_sin * (1 + c.phi) / (1 - c.phi), spot_a=0.3e-6, spot_b=0.3e-6, A_sin=c.A_sub)
    gu = hm.Grid(cu); dT = gu.steady(1e-3); i = np.searchsorted(gu.rc, 10e-6)
    ana = gu.q.sum() * 1e-3 / (2 * np.pi * Ks) * np.log(cu.L / gu.rc[i])
    rows.append(dict(check="solver vs analytic sheet solution at r = 10 µm", value=float(dT[i] / ana - 1), unit="relative error", passes=bool(abs(dT[i] / ana - 1) < 1e-3)))
    gf = hm.Grid(c, 160, 440); r1, r2 = g.observe(g.steady(1e-3))["avg"], gf.observe(gf.steady(1e-3))["avg"]
    rows.append(dict(check="grid refinement x2 (hole-average CW rise)", value=float(r1 / r2 - 1), unit="relative change", passes=bool(abs(r1 / r2 - 1) < 0.01)))
    a = [hm.Grid(c).pulse(9.2e-3, 300e-6, 1e-3, n=n)[1].avg.iloc[n] for n in (240, 480)]
    rows.append(dict(check="time-step refinement x2 (300 µs end of pulse)", value=float(a[0] / a[1] - 1), unit="relative change", passes=bool(abs(a[0] / a[1] - 1) < 0.01)))
    # radiation is negligible: both faces, emissivity 1, at 600 K, over the hole
    Ah = np.pi * c.R ** 2; Grad = 2 * Ah * 4 * 5.67e-8 * 600 ** 3
    Gcond = hm.hole_fraction(c) * c.A_sub * 1e-3 / g.observe(g.steady(1e-3))["avg"]
    rows.append(dict(check="radiative / conductive loss from the hole (upper bound)", value=float(Grad / Gcond), unit="ratio", passes=bool(Grad / Gcond < 1e-2)))
    return pd.DataFrame(rows)


def run_ensemble(pulses_s=(10e-3, 300e-6), power_mW=9.2, t_after=40e-3):
    """All scenarios x substrates x pulse widths. Returns per-run table and curves."""
    recs, curves = [], {}
    scen = hm.scenarios()
    for si, s in enumerate(scen):
        for k_gr in hm.K_GRAPHENE:
            for sub in ("graphene", "MoSe2"):
                if sub == "MoSe2" and k_gr != hm.K_GRAPHENE[0]:
                    continue
                case = hm.case_for(sub, s["case"], k_gr)
                g = hm.Grid(case)
                for t_on in pulses_s:
                    if sub == "graphene" and t_on != 10e-3 and pulses_s == (10e-3, 300e-6):
                        continue
                    ts, ob, prof = g.pulse(power_mW * 1e-3, t_on, t_on + t_after)
                    j = int(np.searchsorted(ts, t_on * (1 - 1e-12)))
                    after = ob.avg.values[j:]; ta = ts[j:] - t_on
                    cool10 = float(ta[np.argmax(after <= 0.1 * after[0])]) if np.any(after <= 0.1 * after[0]) else np.nan
                    ss = g.observe(g.steady(power_mW * 1e-3))
                    recs.append(dict(scenario=si, **{k: s[k] for k in hm.SCENARIO_AXES}, k_graphene=k_gr if sub == "graphene" else np.nan,
                                     substrate=sub, power_mW=power_mW, pulse_s=t_on, eta=s["eta"], g_scale=s["g_scale"],
                                     cw_uncalibrated_K_per_mW=s["cw_uncalibrated_K_per_mW"],
                                     end_avg_K=hm.T0 + ob.avg[j], end_centre_K=hm.T0 + ob.centre[j], end_rim_K=hm.T0 + ob.rim[j],
                                     centre_minus_edge_K=ob.centre[j] - ob.rim[j], steady_avg_K=hm.T0 + ss["avg"],
                                     fraction_of_steady=ob.avg[j] / ss["avg"], cool_to_10pct_s=cool10,
                                     hole_fraction=hm.hole_fraction(case), P_abs_hole_mW=power_mW * hm.hole_fraction(case) * case.A_hole))
                    curves[(si, sub, k_gr if sub == "graphene" else None, t_on)] = (ts, ob.avg.values + hm.T0, g.rc, prof)
    df = pd.DataFrame(recs)
    df["plausible"] = (df.eta >= 1 / PLAUSIBLE_FACTOR) & (df.g_scale <= PLAUSIBLE_FACTOR)
    return df, curves


def nominal_case(sub):
    base = hm.Case(substrate="MoSe2", k_sub=NOMINAL["k_MoSe2"], A_sub=NOMINAL["A_MoSe2"],
                   beam_def=NOMINAL["beam_def"], neighbours_covered=NOMINAL["neighbours_covered"], prec_on_web=NOMINAL["prec_on_web"])
    cal, raw = hm.calibrate(base, NOMINAL["knob"])
    return hm.case_for(sub, cal, NOMINAL["k_gr"]), cal, raw


def summarise(df):
    rows = []
    for label, sub, P, t_on in CASES:
        d = df[(df.substrate == sub) & np.isclose(df.pulse_s, t_on)]
        case, _, _ = nominal_case(sub); g = hm.Grid(case)
        ts, ob, _ = g.pulse(P * 1e-3, t_on, t_on + 40e-3); j = int(np.searchsorted(ts, t_on * (1 - 1e-12)))
        for subset, dd in (("all", d), ("plausible", d[d.plausible])):
            rows.append(dict(case=label, scenarios=subset, n=len(dd),
                             end_avg_K_min=dd.end_avg_K.min(), end_avg_K_max=dd.end_avg_K.max(),
                             end_centre_K_min=dd.end_centre_K.min(), end_centre_K_max=dd.end_centre_K.max(),
                             centre_minus_edge_K_min=dd.centre_minus_edge_K.min(), centre_minus_edge_K_max=dd.centre_minus_edge_K.max(),
                             fraction_of_steady_min=dd.fraction_of_steady.min(), fraction_of_steady_max=dd.fraction_of_steady.max(),
                             nominal_end_avg_K=hm.T0 + ob.avg[j], nominal_centre_minus_edge_K=ob.centre[j] - ob.rim[j]))
    return pd.DataFrame(rows)


def paired_pulse_effect(df):
    """Same scenario, 300 µs vs 10 ms on MoSe2: how much lower is the end-of-pulse rise?"""
    m = df[df.substrate == "MoSe2"].pivot_table(index="scenario", columns="pulse_s", values="end_avg_K")
    first = df[df.substrate == "MoSe2"].groupby("scenario").first()
    red = (m[10e-3] - m[300e-6]) / (m[10e-3] - hm.T0)
    return pd.DataFrame({"reduction": red, "dK": m[10e-3] - m[300e-6], "plausible": first.plausible, "prec_on_web": first.prec_on_web})


def lumped_nominal():
    """The brief's one-temperature model for the MoSe2 hole, fitted to the CW check."""
    case, cal, _ = nominal_case("MoSe2")
    sub, pre = hm.LAYERS["MoSe2"], hm.LAYERS["aWSex"]
    C = np.pi * case.R ** 2 * (sub["rho"] * sub["c"] * sub["t"] + pre["rho"] * pre["c"] * pre["t"])
    f = hm.hole_fraction(case)
    G = f * cal.A_hole * 1e-3 / hm.CW_TARGET        # absorbed per mW on bare MoSe2 / (17 K)
    P_abs = 9.2e-3 * f * case.A_hole
    return dict(C=C, G=G, tau=C / G, P_abs=P_abs, rise_ss=P_abs / G)


def movie_predictions(df):
    """Predicted end-of-pulse hole-average temperature for every movie frame (10 ms pulses)."""
    fm = pd.read_csv(DATA / "movie-frame-pulse-map.csv")
    per_mW = {}
    for sub in ("graphene", "MoSe2"):
        d = df[(df.substrate == sub) & np.isclose(df.pulse_s, 10e-3) & df.plausible]
        per_mW[sub] = ((d.end_avg_K - hm.T0) / d.power_mW).agg(["min", "max"])
    sub = fm.substrate.map({"graphene": "graphene", "MoSe2": "MoSe2"})
    lo = np.array([per_mW[s]["min"] for s in sub]); hi = np.array([per_mW[s]["max"] for s in sub])
    out = fm[["movie_id", "substrate", "frame_index_0_based", "playback_time_s", "power_label_mW"]].copy()
    out["predicted_end_of_pulse_K_low"] = hm.T0 + lo * out.power_label_mW
    out["predicted_end_of_pulse_K_high"] = hm.T0 + hi * out.power_label_mW
    return out, per_mW


# ------------------------------------------------------------------ figures
def fig_heating_cooling(df, curves):
    style()
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.32))
    lum = lumped_nominal()
    for label, sub, P, t_on in CASES:
        keys = [k for k in curves if k[1] == sub and np.isclose(k[3], t_on)
                and df[(df.scenario == k[0]) & (df.substrate == sub)].plausible.iloc[0]]
        tgrid = np.concatenate([[0.0], np.geomspace(1e-10, 50e-3, 900)])
        Ys = np.array([np.interp(tgrid, curves[k][0], curves[k][1]) for k in keys])
        case, _, _ = nominal_case(sub); g = hm.Grid(case)
        ts, ob, _ = g.pulse(P * 1e-3, t_on, t_on + 40e-3); yn = np.interp(tgrid, ts, ob.avg.values + hm.T0)
        for ax, xs in ((axs[0], tgrid * 1e3), (axs[1], np.maximum(tgrid, 1e-10))):
            ax.fill_between(xs, Ys.min(0), Ys.max(0), color=COLORS[label], alpha=0.18, lw=0)
            ax.plot(xs, yn, color=COLORS[label], ls=DASHES[label], lw=1.6, label=label)
    t_l = np.geomspace(1e-10, 50e-3, 600)
    axs[1].plot(t_l, hm.T0 + hm.lumped(lum["P_abs"], lum["C"], lum["G"], 10e-3, t_l), color="#333333", ls=":", lw=1.2,
                label="one-temperature model,\nMoSe2 10 ms")
    axs[1].legend(loc="upper left", handles=[axs[1].lines[-1]])
    axs[0].set_xlim(0, 30); axs[0].set_xlabel("Time since laser on (ms)"); axs[0].set_ylabel("Hole-average temperature (K)")
    axs[0].set_title("Support heats and cools over ms")
    axs[1].set_xscale("log"); axs[1].set_xlim(1e-9, 5e-2); axs[1].set_xlabel("Time since laser on (s)")
    axs[1].set_title("Membrane responds in ns, support in ms")
    axs[1].set_xticks([1e-9, 1e-7, 1e-5, 1e-3, 1e-1][:-1]); axs[1].set_xticklabels(["1 ns", "100 ns", "10 µs", "1 ms"])
    for ax in axs:
        ax.set_ylim(hm.T0 - 10, None); ax.margins(x=0.02)
    axs[0].legend(loc="upper right", handlelength=2.2)
    panel_letter(axs[0], "a"); panel_letter(axs[1], "b")
    return fig


def fig_cw_check(df):
    style()
    eels = pd.read_csv(DATA / "figure-s10-cw-mose2-eels.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=0.38, width_ratios=[1, 1.25]))
    ax = axs[0]
    ax.plot(eels.reported_laser_power_mW, eels.approx_exciton_A_peak_eV * 1e3, "o", color="#333333", ms=4)
    p = np.polyfit(eels.reported_laser_power_mW, eels.approx_exciton_A_peak_eV * 1e3, 1)
    xx = np.linspace(0, 28, 50); ax.plot(xx, np.polyval(p, xx), color="#333333", lw=0.8)
    ax.text(0.97, 0.92, f"{p[0]:.1f} meV per mW", transform=ax.transAxes, ha="right", fontsize=8)
    ax.set_xlabel("CW laser power (mW)"); ax.set_ylabel("Exciton A peak (meV)")
    ax.set_title("Published EELS reference (77 K mount)")
    ax = axs[1]
    d = df[(df.substrate == "MoSe2") & np.isclose(df.pulse_s, 10e-3)].drop_duplicates("scenario")
    groups = [("radius", False), ("radius", True), ("diameter", False), ("diameter", True)]
    names = ["radii,\nimaged hole", "radii,\nall holes", "diameters,\nimaged hole", "diameters,\nall holes"]
    rng = np.random.default_rng(0)
    for i, (bd, nb) in enumerate(groups):
        dd = d[(d.beam_def == bd) & (d.neighbours_covered == nb)].drop_duplicates(["k_MoSe2", "A_MoSe2"])
        for k, mk in ((20.0, "o"), (60.0, "s")):
            e = dd[dd.k_MoSe2 == k]
            ax.plot(i + rng.uniform(-0.12, 0.12, len(e)) + (-0.08 if k == 20 else 0.08), e.cw_uncalibrated_K_per_mW, mk,
                    mfc="white", mec="#333333", ms=4.5, label=f"k = {k:.0f} W/m·K" if i == 0 else None)
    ax.axhline(hm.CW_TARGET, color="#CC3311", lw=1.2)
    ax.text(3.45, hm.CW_TARGET * 1.08, "published 17 K/mW", color="#AA2200", ha="right", va="bottom", fontsize=8)
    ax.set_yscale("log"); ax.set_ylim(10, 300); ax.set_yticks([10, 30, 100, 300]); ax.set_yticklabels(["10", "30", "100", "300"])
    ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=7); ax.set_xlim(-0.5, 3.5)
    ax.set_ylabel("Uncalibrated model rise (K/mW)")
    lo, hi = d.cw_uncalibrated_K_per_mW.min() / hm.CW_TARGET, d.cw_uncalibrated_K_per_mW.max() / hm.CW_TARGET
    ax.set_title(f"Uncalibrated model is {lo:.1f}–{hi:.0f}× too hot")
    ax.set_xlabel("Beam a, b read as · holes carrying MoSe2", fontsize=8)
    ax.legend(loc="upper left", fontsize=7, handletextpad=0.2)
    panel_letter(axs[0], "a"); panel_letter(axs[1], "b")
    return fig


def fig_profile(df, curves):
    style()
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for label, t_on in (("S2 MoSe2, 10 ms", 10e-3), ("S2 MoSe2, 300 µs", 300e-6)):
        keys = [k for k in curves if k[1] == "MoSe2" and np.isclose(k[3], t_on)
                and df[(df.scenario == k[0]) & (df.substrate == "MoSe2")].plausible.iloc[0]]
        rr = np.geomspace(0.02e-6, 200e-6, 400)
        Ys = np.array([np.interp(rr, curves[k][2], curves[k][3]) + hm.T0 for k in keys])
        case, _, _ = nominal_case("MoSe2"); g = hm.Grid(case)
        _, _, prof = g.pulse(9.2e-3, t_on, t_on + 1e-3)
        ax.fill_between(rr * 1e6, Ys.min(0), Ys.max(0), color=COLORS[label], alpha=0.18, lw=0)
        ax.plot(rr * 1e6, np.interp(rr, g.rc, prof) + hm.T0, color=COLORS[label], ls=DASHES[label], lw=1.6, label=f"end of {label.split(', ')[1]}")
    ax.axvline(1.25, color="#6B6B6B", lw=0.8, ls=":"); ax.text(1.35, 0.97, "hole edge", transform=ax.get_xaxis_transform(), fontsize=7, color="#6B6B6B", va="top")
    ax.set_xscale("log"); ax.set_xlim(0.1, 200); ax.set_xticks([0.1, 1, 10, 100]); ax.set_xticklabels(["0.1", "1", "10", "100"])
    ax.set_xlabel("Distance from hole centre (µm)"); ax.set_ylabel("Temperature (K)")
    ax.set_title("MoSe2 at 9.2 mW: in-hole drop is the same")
    ax.legend(loc="lower left")
    return fig


def fig_movies(sm, mf):
    """One labelled region from each movie at 9.2 mW, with the predicted temperature range."""
    import matplotlib.patches as mpatches
    style()
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.6), gridspec_kw=dict(width_ratios=[1.2, 1], wspace=0.3, hspace=0.38))
    rng = sm[sm.scenarios == "plausible"].set_index("case")
    # --- S1 graphene
    r = mf["S1"]; ax = axs[0, 0]; ax.imshow(r["img"], cmap="gray"); ax.set_axis_off()
    cy, cx = r["centre"]; u, v, hl, hw = r["line"]
    ax.add_patch(mpatches.Rectangle((cx - 48, cy - 48), 96, 96, fill=False, ec="#FFB000", lw=1.4))
    ax.plot([cx - hl * u[0], cx + hl * u[0]], [cy - hl * u[1], cy + hl * u[1]], color="#FFB000", lw=1.0)
    ax.text(cx - 54, cy + 40, "layer\nfringes", color="#FFB000", fontsize=8, ha="right", va="center", fontweight="bold")
    lo, hi = rng.loc["S1 graphene, 10 ms", ["end_avg_K_min", "end_avg_K_max"]]
    ax.set_title(f"Movie S1, graphene, frame 78, 9.2 mW\npredicted {lo:.0f}–{hi:.0f} K at end of pulse")
    ax = axs[0, 1]
    ax.plot(r["profile_nm"], r["profile"], color="#333333", lw=1.0)
    for x in r["minima_nm"]:
        ax.axvline(x, color="#0072B2", lw=0.8, ls=":")
    sp = r["spacings_nm"]
    ax.text(0.03, 0.04, f"dark-fringe spacing {', '.join(f'{s:.2f}' for s in sp)} nm\nFFT of the box: {r['d_fft_nm']:.2f} nm",
            transform=ax.transAxes, fontsize=8, va="bottom")
    ax.set_xlabel("Position along the line (nm)"); ax.set_ylabel("Intensity (8-bit)")
    ax.set_title("~0.74 nm layers: Regime I intermediates")
    ax.margins(y=0.25)
    # --- S2 MoSe2
    r = mf["S2"]; ax = axs[1, 0]; ax.imshow(r["img"], cmap="gray"); ax.set_axis_off()
    x0, y0, n = r["box"]
    ax.add_patch(mpatches.Rectangle((x0, y0), n, n, fill=False, ec="#FFB000", lw=1.4))
    ax.text(x0 + 6, y0 + 6, "FFT region", color="#FFB000", fontsize=8, va="top", fontweight="bold")
    lo, hi = rng.loc["S2 MoSe2, 10 ms", ["end_avg_K_min", "end_avg_K_max"]]
    lo3, hi3 = rng.loc["S2 MoSe2, 300 µs", ["end_avg_K_min", "end_avg_K_max"]]
    ax.set_title(f"Movie S2, MoSe2, frame 78, 9.2 mW\n10 ms: {lo:.0f}–{hi:.0f} K; 300 µs: {lo3:.0f}–{hi3:.0f} K")
    ax = axs[1, 1]
    from scipy import ndimage as ndi
    P = ndi.gaussian_filter(r["P"], 1.5); c = n // 2; h = 100
    kmax = h / n / r["scale"]; L = np.log10(P[c - h:c + h, c - h:c + h] + 1)
    ax.imshow(L, cmap="magma", extent=[-kmax, kmax, kmax, -kmax], vmin=np.percentile(L, 50), vmax=np.percentile(L, 99.95))
    ky, kx = r["k"]; sx, sy = kx / n / r["scale"], ky / n / r["scale"]
    for sgn in (1, -1):
        ax.add_patch(mpatches.Circle((sgn * sx, sgn * sy), 0.35, fill=False, ec="#56B4E9", lw=1.0))
    ax.text(0.03, 0.97, f"d = {r['d_nm']:.2f} nm", transform=ax.transAxes, color="white", fontsize=8, va="top")
    ax.set_xlabel("Spatial frequency (1/nm)"); ax.set_ylabel("Spatial frequency (1/nm)")
    ax.set_title("One lattice-fringe set, 0.25 nm")
    for a_, l_ in zip(axs.ravel(), "abcd"):
        panel_letter(a_, l_)
    return fig


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--power", type=float, default=None, help="extra run: laser power in mW (MoSe2 and graphene)")
    ap.add_argument("--pulse-us", type=float, nargs="*", default=None, help="extra run: pulse widths in µs")
    a = ap.parse_args(argv)
    OUT.mkdir(exist_ok=True)
    check_defaults_against_metadata()
    ck = checks(); ck.to_csv(OUT / "checks.csv", index=False)
    df, curves = run_ensemble()
    df.to_csv(OUT / "scenarios.csv", index=False)
    sm = summarise(df); sm.to_csv(OUT / "case_summary.csv", index=False)
    pe = paired_pulse_effect(df); pe.to_csv(OUT / "pulse_width_effect_MoSe2.csv")
    mv, per_mW = movie_predictions(df); mv.to_csv(OUT / "movie_frame_predictions.csv", index=False)
    lum = lumped_nominal()
    import movie_frames
    mf = movie_frames.analyse()
    pd.DataFrame([dict(movie="S1", substrate="graphene", frame=78, nm_per_px=mf["S1"]["scale"], region_centre_xy=f"{mf['S1']['centre'][1]},{mf['S1']['centre'][0]}",
                       feature="layer fringes", spacing_fft_nm=mf["S1"]["d_fft_nm"], spacings_line_nm=";".join(f"{s:.3f}" for s in mf["S1"]["spacings_nm"])),
                  dict(movie="S2", substrate="MoSe2", frame=78, nm_per_px=mf["S2"]["scale"], region_centre_xy=f"{mf['S2']['box'][0] + 192},{mf['S2']['box'][1] + 192}",
                       feature="lattice fringes", spacing_fft_nm=mf["S2"]["d_nm"], spacings_line_nm="")]).to_csv(OUT / "movie_measurements.csv", index=False)
    for name, fig in (("fig1_heating_cooling.png", fig_heating_cooling(df, curves)), ("fig2_cw_check.png", fig_cw_check(df)),
                      ("fig3_end_of_pulse_profile.png", fig_profile(df, curves)), ("fig4_movies_9p2mW.png", fig_movies(sm, mf))):
        fig.savefig(OUT / name, dpi=250 if name.startswith("fig4") else 400); plt.close(fig)
    print(f"Movie S1 layer-fringe spacing: FFT {mf['S1']['d_fft_nm']:.2f} nm, line {np.round(mf['S1']['spacings_nm'], 2)} nm; "
          f"Movie S2 lattice spacing {mf['S2']['d_nm']:.3f} nm")
    pd.set_option("display.width", 160)
    print(ck.to_string(index=False))
    print("\nEnd-of-pulse hole-average temperature (K):")
    print(sm[["case", "scenarios", "n", "end_avg_K_min", "end_avg_K_max", "nominal_end_avg_K", "centre_minus_edge_K_min", "centre_minus_edge_K_max"]].round(0).to_string(index=False))
    print(f"\n300 µs vs 10 ms on MoSe2, same scenario: rise lower by {pe[pe.plausible].reduction.min():.0%}–{pe[pe.plausible].reduction.max():.0%} (plausible), {pe.reduction.min():.0%}–{pe.reduction.max():.0%} (all)")
    print(pe[pe.plausible].groupby("prec_on_web").reduction.agg(["min", "max"]).round(3).to_string())
    ratio = 1.0 / (1.0 - pe[pe.plausible].reduction)
    print(f"Power needed at 300 µs to match the 10 ms end-of-pulse rise (model is linear): {ratio.min():.2f}–{ratio.max():.2f}× (plausible)")
    print(f"Lumped one-temperature model (MoSe2 hole): C = {lum['C']:.2e} J/K, G = {lum['G']:.2e} W/K, tau = {lum['tau']*1e9:.1f} ns, "
          f"9.2 mW plateau {hm.T0 + lum['rise_ss']:.0f} K (same for 10 ms and 300 µs)")
    import stages
    nom = sm.drop_duplicates("case").set_index("case").nominal_end_avg_K
    nominal_slopes = {"graphene": (nom["S1 graphene, 10 ms"] - hm.T0) / 9.2, "MoSe2": (nom["S2 MoSe2, 10 ms"] - hm.T0) / 9.2}
    st, spm, sdr, T_res = stages.run(df, nominal_slopes)
    print("\nFilm stages, MoSe2 at 9.2 mW (plausible scenarios):")
    print(st.round(2).to_string(index=False))
    print(spm.round(0).to_string(index=False))
    print(f"Damage-onset check: observed onset-power ratio graphene/MoSe2 {sdr.observed_low.iloc[0]:.2f}–{sdr.observed_high.iloc[0]:.2f}")
    print(sdr.groupby("film").agg(ratio_min=("ratio", "min"), ratio_max=("ratio", "max"), n_inside=("inside", "sum"), n=("ratio", "size")).round(2).to_string())
    print("inside, by precursor-on-web:", sdr[sdr.inside].groupby("prec_on_web").size().to_dict(), "of", sdr.groupby("prec_on_web").size().to_dict())
    pe_in = pe.loc[sorted(set(sdr[sdr.inside].scenario))]
    print(f"300 µs reduction in the damage-consistent scenarios: {pe_in.reduction.min():.0%}–{pe_in.reduction.max():.0%}")
    print(f"1L WSe2 A exciton meets the 785 nm photon at {T_res:.0f} K (Varshni fit)")
    keep = sorted(set(df[df.plausible & (df.substrate == "MoSe2")].scenario)); sc_all = hm.scenarios()
    ic, icx = stages.interface_check([(i, sc_all[i]) for i in keep]); ic.to_csv(OUT / "interface_check.csv", index=False)
    print("\nTwo layers: film-to-substrate temperature step at the hole centre, q_film/h (K), plausible scenarios:")
    print(ic.groupby(["power_mW", "A_film", "h_MW_m2K"]).dT_centre_K.agg(["min", "max"]).round(1).unstack("h_MW_m2K").to_string())
    print({k: (round(v, 3) if not isinstance(v, dict) else {kk: round(vv, 2) for kk, vv in v.items()}) for k, v in icx.items()})
    eps = icx["registry_strain_WSe2_pct"]
    print(f"Resonance with 785 nm if WSe2 takes the full {eps:.2f} % registry strain: "
          f"{stages.strained_resonance(eps, -50):.0f} K (uniaxial gauge -50 meV/%), {stages.strained_resonance(eps, -100):.0f} K (2x, biaxial guess)")
    import extra_checks
    print("\n--- Extra checks ---")
    extra_checks.run()
    import composite
    print("\n--- Composite (heterostructure) optics ---")
    composite.run()
    import staged
    print("\n--- Stage-resolved model (film state from the movies) ---")
    staged.run()
    import benchmarks
    print("\n--- Solver benchmarks against published experiments ---")
    benchmarks.run()
    if a.power or a.pulse_us:
        P = a.power or 9.2; pul = [u * 1e-6 for u in (a.pulse_us or [10000, 300])]
        ex, _ = run_ensemble(tuple(pul), P)
        ex = ex[ex.plausible]
        print(f"\nExtra runs at {P} mW (plausible scenarios), end-of-pulse hole-average K:")
        print(ex.groupby(["substrate", "pulse_s"]).end_avg_K.agg(["min", "max"]).round(0).to_string())
    return df, curves


if __name__ == "__main__":
    main()
