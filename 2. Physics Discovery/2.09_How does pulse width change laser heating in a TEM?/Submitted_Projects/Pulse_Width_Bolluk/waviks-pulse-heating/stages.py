"""Do the film's stages (crystallization, then damage) change the heating answer?

The movies show the a-WSex film change with laser power (Liu et al. 2021, Figs. 3 and 5):
  Regime I   defective nanocrystals and small 2D nanodomains (MoSe2 from 6 mW, graphene up to 13.4 mW)
  Regime II  planar, epitaxial 1L WSe2 (MoSe2 by 13.5 mW, graphene 13.4-17.1 mW)
  Regime III Se-poor, dewetted W-rich particles, some bare substrate (MoSe2 beyond 14 mW, graphene 17.1-20 mW)

Each stage changes two model inputs: the film's absorptance at 785 nm and its in-plane conductivity.
This script re-runs the calibrated model with stage-specific values and writes
outputs/stage_effects.csv, outputs/stage_power_map.csv and outputs/fig5_stages.png.

Values that are our picks (no measurement on these films) are marked "pick".
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import heatmodel as hm

_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy 1 and 2

OUT = Path(__file__).resolve().parent / "outputs"

K_WSE2_1L = 49.0   # W/m K, suspended 1L WSe2 at room temperature (Easy et al., arXiv:2011.00730: 49 +/- 14)

# (label, film absorptance over the hole, film absorptance on the SiN web, film conductivity W/m K)
STAGES = [
    ("As deposited / Regime I\n(amorphous, nanodomains)", 0.05, 0.05, 0.0),        # starter metadata 5 %
    ("Regime II, crystalline WSe2\nbelow exciton (pick 2 %)", 0.02, 0.05, K_WSE2_1L),
    ("Regime II, hot WSe2\nat exciton (pick 10 %)", 0.10, 0.05, K_WSE2_1L),
    ("Regime II, web\ncrystallized too", 0.02, 0.02, K_WSE2_1L),
    ("Regime III, film\ndewetted away", 0.00, 0.05, 0.0),
    ("Regime III, W-rich\nparticles (pick 10 %)", 0.10, 0.05, 0.0),
]

# observed stage windows (mW) from the paper's text, 10 ms pulses, 0.5 Hz
STAGE_WINDOWS = {
    "MoSe2": [("I", 6.0, 13.5), ("II", 13.5, 14.0), ("III", 14.0, 16.7)],
    "graphene": [("I", 6.0, 13.4), ("II", 13.4, 17.1), ("III", 17.1, 20.0)],
}
# damage (Regime III) onset brackets: last power with an intact film, first power with damage
DAMAGE_BRACKET = {"MoSe2": (13.5, 14.9), "graphene": (17.1, 20.0)}


def varshni_wse2(T):
    """1L WSe2 A-exciton energy (eV), Varshni fit of Arora et al., Nanoscale 7, 10421 (2015), arXiv:1503.01682."""
    return 1.744 - 4.24e-4 * T ** 2 / (T + 170.0)


def resonance_temperature(E_laser=1239.84 / 785):
    T = np.linspace(200, 1200, 100001)
    return float(T[np.argmin(np.abs(varshni_wse2(T) - E_laser))])


def stage_runs(plausible_scen, power_mW=9.2, pulses=(10e-3, 300e-6)):
    recs = []
    for si, s in plausible_scen:
        for label, a_h, a_w, k_f in STAGES:
            case = hm.case_for("MoSe2", s["case"], hm.K_GRAPHENE[0], A_prec=a_h, A_prec_web=a_w, k_prec=k_f)
            g = hm.Grid(case)
            for t_on in pulses:
                ts, ob, _ = g.pulse(power_mW * 1e-3, t_on, t_on * 1.5)
                j = int(np.searchsorted(ts, t_on * (1 - 1e-12)))
                recs.append(dict(scenario=si, stage=label, A_film_hole=a_h, A_film_web=a_w, k_film=k_f,
                                 prec_on_web=s["prec_on_web"], knob=s["knob"], pulse_s=t_on,
                                 end_avg_K=hm.T0 + ob.avg[j], centre_minus_edge_K=ob.centre[j] - ob.rim[j]))
    d = pd.DataFrame(recs)
    piv = d.pivot_table(index=["scenario", "stage"], columns="pulse_s", values="end_avg_K")
    red = ((piv[10e-3] - piv[300e-6]) / (piv[10e-3] - hm.T0)).rename("reduction_300us")
    return d.merge(red.reset_index(), on=["scenario", "stage"])


def summary(d):
    rows = []
    for label, *_ in STAGES:
        x = d[d.stage == label]
        r = dict(stage=label.replace("\n", " "))
        for t_on, tag in ((10e-3, "10ms"), (300e-6, "300us")):
            y = x[np.isclose(x.pulse_s, t_on)]
            r[f"end_avg_K_{tag}_min"], r[f"end_avg_K_{tag}_max"] = y.end_avg_K.min(), y.end_avg_K.max()
        y = x[np.isclose(x.pulse_s, 10e-3)]
        r["reduction_300us_min"], r["reduction_300us_max"] = y.reduction_300us.min(), y.reduction_300us.max()
        r["centre_minus_edge_K_min"], r["centre_minus_edge_K_max"] = y.centre_minus_edge_K.min(), y.centre_minus_edge_K.max()
        rows.append(r)
    return pd.DataFrame(rows)


def damage_ratio_check(plausible_scen):
    """If damage starts at the same film temperature on both substrates, the onset powers should scale
    inversely with each substrate's heating per mW. Compare the model ratio (MoSe2 rise / graphene rise,
    10 ms) with the observed onset brackets, for the amorphous film and for the two Regime II films
    (damage starts from the crystalline film)."""
    films = [("as deposited", 0.05, 0.0), ("Regime II, 2 %", 0.02, K_WSE2_1L), ("Regime II, 10 %", 0.10, K_WSE2_1L)]
    lo = DAMAGE_BRACKET["graphene"][0] / DAMAGE_BRACKET["MoSe2"][1]
    hi = DAMAGE_BRACKET["graphene"][1] / DAMAGE_BRACKET["MoSe2"][0]

    def rise(case):
        g = hm.Grid(case); ts, ob, _ = g.pulse(1e-3, 10e-3, 15e-3)
        j = int(np.searchsorted(ts, 10e-3 * (1 - 1e-12))); return ob.avg[j]

    rows = []
    for name, a_h, k_f in films:
        for si, s in plausible_scen:
            kw = dict(A_prec=a_h, A_prec_web=0.05, k_prec=k_f)
            m = rise(hm.case_for("MoSe2", s["case"], hm.K_GRAPHENE[0], **kw))
            for k_gr in hm.K_GRAPHENE:
                gr = rise(hm.case_for("graphene", s["case"], k_gr, **kw))
                rows.append(dict(film=name, scenario=si, k_graphene=k_gr, prec_on_web=s["prec_on_web"],
                                 neighbours_covered=s["neighbours_covered"], knob=s["knob"], ratio=m / gr))
    out = pd.DataFrame(rows)
    out["observed_low"], out["observed_high"] = lo, hi
    out["inside"] = (out.ratio >= lo) & (out.ratio <= hi)
    return out


def power_map(df):
    """Per-mW heating (10 ms, plausible) -> temperature range at the edges of each observed stage window."""
    p = df[df.plausible & np.isclose(df.pulse_s, 10e-3)]
    rows = []
    for sub, wins in STAGE_WINDOWS.items():
        s = (p[p.substrate == sub].end_avg_K - hm.T0) / p[p.substrate == sub].power_mW
        for name, P0, P1 in wins:
            rows.append(dict(substrate=sub, regime=name, power_from_mW=P0, power_to_mW=P1,
                             T_from_K_min=hm.T0 + s.min() * P0, T_from_K_max=hm.T0 + s.max() * P0,
                             T_to_K_min=hm.T0 + s.min() * P1, T_to_K_max=hm.T0 + s.max() * P1))
    return pd.DataFrame(rows), {sub: ((p[p.substrate == sub].end_avg_K - hm.T0) / p[p.substrate == sub].power_mW).agg(["min", "max"]) for sub in STAGE_WINDOWS}


def fig_stages(sm, slopes, nominal_slopes):
    from run_all import style, panel_letter, COLORS
    style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw=dict(width_ratios=[1, 1.0], wspace=0.95))
    # (a) temperature vs power with the observed regimes
    P = np.linspace(0, 20, 201)
    for sub, col in (("graphene", COLORS["S1 graphene, 10 ms"]), ("MoSe2", COLORS["S2 MoSe2, 10 ms"])):
        lo, hi = slopes[sub]["min"], slopes[sub]["max"]
        a.fill_between(P, hm.T0 + lo * P, hm.T0 + hi * P, color=col, alpha=0.18, lw=0)
        a.plot(P, hm.T0 + nominal_slopes[sub] * P, color=col, lw=1.4, ls="-" if sub == "graphene" else "--",
               label=f"{'S1 graphene' if sub == 'graphene' else 'S2 MoSe2'}, 10 ms")
    for T, txt in ((433, "E-chip Regime I, 160 °C"), (573, "E-chip Regime II, 300 °C"), (773, "WSe$_2$ decomposes, 500 °C")):
        a.axhline(T, color="#6B6B6B", lw=0.7, ls=":")
        a.text(0.3, T + 12, txt, fontsize=7, color="#4D4D4D", bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.5))
    for sub, wins in STAGE_WINDOWS.items():
        y = 1650 if sub == "graphene" else 1520
        for name, P0, P1 in wins:
            a.plot([P0, P1], [y, y], color=COLORS["S1 graphene, 10 ms"] if sub == "graphene" else COLORS["S2 MoSe2, 10 ms"],
                   lw=3 if name != "III" else 1.6, ls="-" if name != "III" else (0, (2, 1)), solid_capstyle="butt")
            a.text(0.5 * (P0 + P1), y + 25, name, ha="center", va="bottom", fontsize=7)
    a.text(0.3, 1660, "graphene", fontsize=7, va="center", color=COLORS["S1 graphene, 10 ms"])
    a.text(0.3, 1530, "MoSe$_2$", fontsize=7, va="center", color="#9A6A00")
    a.set_xlim(0, 20); a.set_ylim(280, 1760)
    a.set_xlabel("Laser power (mW)"); a.set_ylabel("End-of-pulse hole-average T (K)")
    a.set_title("Observed regimes on the model T scale")
    a.legend(loc="center left", bbox_to_anchor=(0.0, 0.62))
    panel_letter(a, "a")
    # (b) stage effect at 9.2 mW, MoSe2, 10 ms vs 300 µs
    y = np.arange(len(sm))[::-1]
    for (tag, col, off, mk) in (("10ms", COLORS["S2 MoSe2, 10 ms"], 0.15, "s"), ("300us", COLORS["S2 MoSe2, 300 µs"], -0.15, "o")):
        lo, hi = sm[f"end_avg_K_{tag}_min"], sm[f"end_avg_K_{tag}_max"]
        b.hlines(y + off, lo, hi, color=col, lw=2.2)
        b.plot(lo, y + off, mk, color=col, ms=3.5); b.plot(hi, y + off, mk, color=col, ms=3.5,
                                                          label="10 ms" if tag == "10ms" else "300 µs")
    for yi, (_, r) in zip(y, sm.iterrows()):
        b.text(1255, yi, f"−{r.reduction_300us_min:.0%} to −{r.reduction_300us_max:.0%}", va="center", fontsize=7)
    b.text(1255, len(sm) - 0.45, "300 µs vs 10 ms", fontsize=7, color="#4D4D4D")
    b.set_ylim(-0.6, len(sm) - 0.15)
    b.set_yticks(y); b.set_yticklabels([st[0] for st in STAGES], fontsize=7)
    b.set_xlim(300, 1250); b.set_xlabel("End-of-pulse hole-average T (K)")
    b.set_title("MoSe$_2$ at 9.2 mW: every stage, 300 µs is cooler")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    panel_letter(b, "b")
    return fig


def run(df, nominal_slopes):
    scen = hm.scenarios()
    keep = sorted(set(df[df.plausible & (df.substrate == "MoSe2")].scenario))
    d = stage_runs([(i, scen[i]) for i in keep])
    sm = summary(d); sm.to_csv(OUT / "stage_effects.csv", index=False)
    pm, slopes = power_map(df); pm.to_csv(OUT / "stage_power_map.csv", index=False)
    dr = damage_ratio_check([(i, scen[i]) for i in keep]); dr.to_csv(OUT / "stage_damage_ratio_check.csv", index=False)
    fig = fig_stages(sm, slopes, nominal_slopes)
    fig.savefig(OUT / "fig5_stages.png"); plt.close(fig)
    return sm, pm, dr, resonance_temperature()


# ---------------------------------------------------------------- two layers and their interface
A_WSE2, A_MOSE2, A_GR = 3.297, 3.283, 2.445   # monolayer lattice constants (Å) as quoted by Liu et al. 2021
H_VDW = (0.5e6, 1e6, 3e6, 10e6, 50e6)         # W/m^2 K; measured vdW / 2D-substrate interfaces span ~0.4-52 MW/m^2 K


def interface_check(plausible_scen, powers_mW=(9.2, 14.0), films=(0.05, 0.10)):
    """The main model gives the WSe2 film and its substrate one temperature (perfect thermal contact).
    With a finite interface conductance h, an amorphous film (no lateral conduction) sits above the
    substrate by exactly q_film/h at steady state, and the substrate temperature does not change,
    because all heat the film absorbs still flows into the substrate at the same place.
    For a crystalline film the step is smaller than q_film/h."""
    rows = []
    for si, s in plausible_scen:
        c = s["case"]
        r = np.linspace(0, c.R, 200); I = hm.beam_azimuthal(r, *c.w)
        for A_f in films:
            for P in powers_mW:
                q = P * 1e-3 * I * c.eta * A_f
                for h in H_VDW:
                    rows.append(dict(scenario=si, A_film=A_f, power_mW=P, h_MW_m2K=h / 1e6,
                                     dT_centre_K=q[0] / h, dT_hole_avg_K=_trapz(q * r, r) / _trapz(r, r) / h))
    out = pd.DataFrame(rows)
    pre = hm.LAYERS["aWSex"]
    C_film = pre["rho"] * pre["c"] * pre["t"]
    extra = dict(tau_interface_ns={h / 1e6: C_film / h * 1e9 for h in H_VDW},
                 coupling_length_nm={h / 1e6: np.sqrt(K_WSE2_1L * 0.65e-9 / h) * 1e9 for h in H_VDW},
                 mismatch_WSe2_MoSe2_pct=(A_WSE2 - A_MOSE2) / A_WSE2 * 100,
                 mismatch_WSe2_graphene_pct=(A_WSE2 - A_GR) / A_WSE2 * 100,   # relative to WSe2, as the paper quotes (0.4 %, 25.8 %)
                 registry_strain_WSe2_pct=(A_MOSE2 - A_WSE2) / A_WSE2 * 100,
                 moire_period_nm=A_WSE2 * A_MOSE2 / abs(A_WSE2 - A_MOSE2) / 10)
    return out, extra


def strained_resonance(strain_pct, gauge_meV_per_pct):
    """Temperature at which the strained 1L WSe2 A exciton meets the 785 nm photon."""
    T = np.linspace(200, 1200, 100001)
    E = varshni_wse2(T) + gauge_meV_per_pct * strain_pct / 1000
    return float(T[np.argmin(np.abs(E - 1239.84 / 785))])
