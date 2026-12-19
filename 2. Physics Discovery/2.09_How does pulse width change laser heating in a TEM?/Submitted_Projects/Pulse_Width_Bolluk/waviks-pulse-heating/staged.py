"""Stage-resolved heating model: the film state at each power comes from the movies, not from picks.

Inputs per power step (data/crystallinity_per_frame.csv, made by crystallinity.py from the supplementary movies):
  f(P)  crystalline fraction of the film, measured as lattice-resolved area. Two readings are carried:
        'measured'   = lattice-resolved area after subtracting the < 6 mW baseline (a lower bound: tiles off a
                       zone axis or out of focus show no spots even when crystalline),
        'normalised' = the same, divided by its plateau before dewetting (the paper calls that plateau a
                       continuous 2D film, so it is taken as fully crystalline).
  Regime III steps (film breaking up) are flagged from the movies: the lattice signal falls by more than 30 % from
  its peak, or the Otsu bimodality passes its threshold.

Film optics and heat flow per step:
  A_film(T) = (1 - f) * A_amorphous + f * A_WSe2(T)     A_amorphous from the paper's UV-Vis 5 % converted to a
                                                          free-standing film (6.1-7.5 %, composite.py);
                                                          A_WSe2(T) from measured 1L WSe2 optics (Hsu 2019) shifted
                                                          with temperature (Varshni fit, Arora 2015)
  k_film = f * 49 W/m K (1L WSe2, Easy et al.); the film on the SiN web stays amorphous (4.9-7.5 %), because the
  web runs far cooler than the hole.
  Regime III: bracketed by film gone (0 %) and W-rich particles (10 %, a pick), no film conduction.
The end-of-pulse hole temperature and A_film(T) are solved together. The staircase is followed in order and the
solution nearest the previous step's temperature is kept, so a jump appears only when that branch ends.
The substrate calibration (eta or g) and the scenario ensemble are those of the main model.
Writes outputs/staged_*.csv and outputs/fig7_staged.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import heatmodel as hm
import composite as cp
import crystallinity as cr
import stages

OUT = Path(__file__).resolve().parent / "outputs"
F_GRID = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
A_AM = None   # filled from composite.precursor_factors()
TS = np.arange(295.0, 3000.0, 1.0)


def film_states():
    st = cr.stage_table()
    rows = []
    for movie, g in st.groupby("movie"):
        g = g.sort_values("power_mW").reset_index(drop=True)
        sm = g.cryst_corr.rolling(3, center=True, min_periods=1).mean()
        i_pk = int(sm.idxmax())
        drop = (g.index > i_pk) & (g.cryst_corr < 0.7 * sm[i_pk])
        first_drop = g.loc[drop, "power_mW"].min()
        regime3_from = np.nanmin([first_drop, g.dewet_flag_from_mW.iloc[0]])
        on = g[(g.cryst_corr > 0.05) & (g.cryst_corr.shift(-1) > 0.05)]
        g["regime3"] = g.power_mW >= regime3_from
        g["substrate"] = "graphene" if movie == "S1" else "MoSe2"
        g["onset_mW"] = on.power_mW.min()
        g["plateau_from_mW"] = g.loc[(g.cryst_norm >= 0.9), "power_mW"].min()
        g["regime3_from_mW"] = regime3_from
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def _end_avg(case, t_on):
    g = hm.Grid(case); ts, ob, _ = g.pulse(1e-3, t_on, t_on * 1.5)
    return ob.avg[int(np.searchsorted(ts, t_on * (1 - 1e-12)))]          # rise per mW


def coefficients(sc, substrate, k_gr, pulses):
    """Per scenario and f: rise per mW = a0 + b * A_film + c * A_web (the model is linear in each absorptance)."""
    out = {}
    for i, s in sc:
        cal = s["case"]
        for t in pulses:
            co = []
            for f in F_GRID:
                kw = dict(k_prec=f * stages.K_WSE2_1L)
                a0 = _end_avg(hm.case_for(substrate, cal, k_gr, A_prec=0.0, A_prec_web=0.0, **kw), t)
                b = (_end_avg(hm.case_for(substrate, cal, k_gr, A_prec=0.05, A_prec_web=0.0, **kw), t) - a0) / 0.05
                c = (_end_avg(hm.case_for(substrate, cal, k_gr, A_prec=0.0, A_prec_web=0.05, **kw), t) - a0) / 0.05 if s["prec_on_web"] else 0.0
                co.append((a0, b, c))
            out[(i, t)] = np.array(co)
    return out


def solve_staircase(states, coef, sc, A_W, a_am, a_web, reading, pulse):
    """Follow the staircase for one scenario set; returns rows per scenario and power."""
    rows = []
    for i, s in sc:
        co = coef[(i, pulse)]
        T_prev = hm.T0
        for _, st in states.iterrows():
            P = st.power_mW
            if P == 0:
                continue
            f = float(st["cryst_norm" if reading == "normalised" else "cryst_corr"])
            a0, b, c = (np.interp(f, F_GRID, co[:, k]) for k in range(3))
            web = a_web if s["prec_on_web"] else 0.0
            if st.regime3:
                a0z, bz, cz = co[0]                       # no film conduction
                lo = hm.T0 + P * (a0z + bz * 0.0 + cz * web)
                hi = hm.T0 + P * (a0z + bz * 0.10 + cz * web)
                rows.append(dict(scenario=i, power_mW=P, f=f, regime3=True, T_K=np.nan, T_lo_K=lo, T_hi_K=hi, n_roots=0, jumped=False))
                continue
            A_film = (1 - f) * a_am + f * A_W
            fT = hm.T0 + P * (a0 + b * A_film + c * web) - TS
            roots = TS[np.where(np.diff(np.sign(fT)) != 0)[0]]
            T = roots[np.argmin(np.abs(roots - T_prev))] if len(roots) else np.nan
            jumped = bool(len(roots) and abs(T - T_prev) > 150 and T_prev > hm.T0 + 1)
            rows.append(dict(scenario=i, power_mW=P, f=f, regime3=False, T_K=T, T_lo_K=T, T_hi_K=T, n_roots=len(roots),
                             jumped=jumped, A_film=float(np.interp(T, TS, A_film)) if np.isfinite(T) else np.nan))
            T_prev = T if np.isfinite(T) else T_prev
    return rows


def run():
    pf = cp.precursor_factors()
    A_W = np.interp(TS, TS[::5], np.array([cp.single("WSe2", T) for T in TS[::5]]))
    sc = cp.plausible()
    states = film_states(); states.to_csv(OUT / "staged_film_states.csv", index=False)
    combos = [(am, wb) for am in (pf["free_low"], pf["free_high"]) for wb in (pf["web_low"], pf["web_high"])]
    all_rows = []
    for substrate, kgs, pulses in (("MoSe2", (600,), (10e-3, 300e-6)), ("graphene", hm.K_GRAPHENE, (10e-3,))):
        stt = states[states.substrate == substrate]
        for kg in kgs:
            coef = coefficients(sc, substrate, kg, pulses)
            for t in pulses:
                for reading in ("measured", "normalised"):
                    for am, wb in combos:
                        for r in solve_staircase(stt, coef, sc, A_W, am, wb, reading, t):
                            all_rows.append(dict(substrate=substrate, k_graphene=kg if substrate == "graphene" else np.nan,
                                                 pulse_s=t, reading=reading, A_amorphous=am, A_web=wb, **r))
    d = pd.DataFrame(all_rows); d.to_csv(OUT / "staged_temperatures.csv", index=False)
    summ = d.groupby(["substrate", "pulse_s", "power_mW"]).agg(
        f_meas=("f", "min"), f_norm=("f", "max"), regime3=("regime3", "first"),
        T_min=("T_lo_K", "min"), T_max=("T_hi_K", "max"), T_median=("T_K", "median"),
        jumps=("jumped", "sum"), multi=("n_roots", lambda v: int((v > 1).sum()))).reset_index()
    summ.to_csv(OUT / "staged_summary.csv", index=False)
    # pulse-width effect within each scenario/combination, non-Regime-III steps
    m = d[(d.substrate == "MoSe2") & ~d.regime3]
    pv = m.pivot_table(index=["scenario", "reading", "A_amorphous", "A_web", "power_mW"], columns="pulse_s", values="T_K")
    red = ((pv[10e-3] - pv[300e-6]) / (pv[10e-3] - hm.T0)).rename("reduction_300us").reset_index()
    red.to_csv(OUT / "staged_reduction.csv", index=False)
    sc_df = pd.read_csv(OUT / "scenarios.csv"); pl = sc_df[sc_df.plausible]
    main_slopes, main_median = {}, {}
    for sub, t in (("graphene", 10e-3), ("MoSe2", 10e-3), ("MoSe2", 300e-6)):
        x = pl[(pl.substrate == sub) & np.isclose(pl.pulse_s, t)]
        sl = (x.end_avg_K - hm.T0) / x.power_mW
        main_slopes[(sub, t)] = (sl.min(), sl.max()); main_median[(sub, t)] = sl.median()
    fig = fig_staged(states, summ, main_slopes); fig.savefig(OUT / "fig7_staged.png")
    import matplotlib.pyplot as plt; plt.close(fig)
    # how much of the spread is the film stage, holding the thermal scenario fixed
    w = d[~d.regime3].groupby(["substrate", "k_graphene", "pulse_s", "power_mW", "scenario"], dropna=False).T_K.agg(lambda v: v.max() - v.min())
    spread = w.groupby(["substrate", "pulse_s", "power_mW"]).median().rename("stage_spread_K_median").reset_index()
    spread.to_csv(OUT / "staged_stage_spread.csv", index=False)
    print("Movie-measured stages (onset of lattice signal, plateau, Regime III from):")
    print(states[["substrate", "onset_mW", "plateau_from_mW", "regime3_from_mW"]].drop_duplicates().to_string(index=False))
    for sub, t in (("graphene", 10e-3), ("MoSe2", 10e-3), ("MoSe2", 300e-6)):
        x = summ[(summ.substrate == sub) & np.isclose(summ.pulse_s, t) & (summ.power_mW == 9.2)].iloc[0]
        sp = spread[(spread.substrate == sub) & np.isclose(spread.pulse_s, t) & (spread.power_mW == 9.2)].stage_spread_K_median.iloc[0]
        print(f"9.2 mW {sub} {t*1e3:g} ms: staged {x.T_min:.0f}-{x.T_max:.0f} K (median {x.T_median:.0f}); "
              f"main median {hm.T0 + main_median[(sub, t)] * 9.2:.0f} K; film f = {x.f_meas:.2f}-{x.f_norm:.2f}; "
              f"spread from stage inputs alone (median over scenarios) {sp:.0f} K")
    r92 = red[red.power_mW == 9.2]
    print(f"300 µs lower than 10 ms (MoSe2, staged): {red.reduction_300us.min():.0%}-{red.reduction_300us.max():.0%} over the staircase; "
          f"{r92.reduction_300us.min():.0%}-{r92.reduction_300us.max():.0%} at 9.2 mW")
    mr = summ.groupby("substrate").multi.max()
    print("Steps with more than one solution (max count over combinations):", mr.to_dict(), "| jumps on the followed branch:", int(summ.jumps.sum()))
    return states, d, summ, red


def fig_staged(states, summ, main_slopes):
    import matplotlib.pyplot as plt
    from run_all import style, panel_letter, COLORS
    style()
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.0), gridspec_kw=dict(wspace=0.62))
    a = axs[0]
    for sub, col, ls, mk in (("graphene", COLORS["S1 graphene, 10 ms"], "-", "o"), ("MoSe2", COLORS["S2 MoSe2, 10 ms"], "--", "s")):
        x = states[states.substrate == sub]
        a.plot(x.power_mW, 100 * x.cryst_corr, color=col, ls=ls, marker=mk, ms=2.5, lw=1.1, label=f"{'S1 graphene' if sub == 'graphene' else 'S2 MoSe$_2$'}")
        r3 = x.regime3_from_mW.iloc[0]
        a.axvline(r3, color=col, lw=0.7, ls=":")
    a.set_xlabel("Laser power (mW)"); a.set_ylabel("Lattice-resolved area (%)")
    a.set_title("Crystallinity, from movies")
    a.legend(loc="upper left", fontsize=7)
    panel_letter(a, "a")
    for ax, sub, letter in ((axs[1], "graphene", "b"), (axs[2], "MoSe2", "c")):
        pulses = (10e-3, 300e-6) if sub == "MoSe2" else (10e-3,)
        for t in pulses:
            key = "S1 graphene, 10 ms" if sub == "graphene" else ("S2 MoSe2, 10 ms" if t == 10e-3 else "S2 MoSe2, 300 µs")
            col = COLORS[key]
            x = summ[(summ.substrate == sub) & np.isclose(summ.pulse_s, t)]
            ok = ~x.regime3.astype(bool)
            ax.fill_between(x.power_mW[ok], x.T_min[ok], x.T_max[ok], color=col, alpha=0.25, lw=0,
                            label=f"{'10 ms' if t == 10e-3 else '300 µs'}, staged")
            ax.fill_between(x.power_mW[~ok], x.T_min[~ok], x.T_max[~ok], facecolor="none", edgecolor=col, hatch="////", lw=0.4)
            lo, hi = main_slopes[(sub, t)]
            P = x.power_mW.values
            ax.plot(P, hm.T0 + lo * P, color=col, lw=0.8, ls="--"); ax.plot(P, hm.T0 + hi * P, color=col, lw=0.8, ls="--",
                                                                       label=f"{'10 ms' if t == 10e-3 else '300 µs'}, main (fixed)")
        ax.set_xlabel("Laser power (mW)"); ax.set_ylabel("End-of-pulse hole-average T (K)")
        ax.set_xlim(5, 21 if sub == "graphene" else 17.5)
        ax.set_title("Graphene, staged" if sub == "graphene" else "MoSe$_2$, staged")
        panel_letter(ax, letter)
    h, l = axs[2].get_legend_handles_labels()
    import matplotlib.patches as mpatches
    h.append(mpatches.Patch(facecolor="none", edgecolor="#4D4D4D", hatch="////", lw=0.4)); l.append("Regime III bracket (film gone to W particles)")
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.62, -0.06), ncol=3, fontsize=7)
    return fig


if __name__ == "__main__":
    run()
