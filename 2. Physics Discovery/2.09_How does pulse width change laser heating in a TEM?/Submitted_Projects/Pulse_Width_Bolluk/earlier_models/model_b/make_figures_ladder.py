import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pulse_heating import OUT, T0

CLS = {"first": "#7fb3d5", "poly": "#52a06b", "epi": "#2e7d32", "dewet": "#c0392b"}


def cls(label):
    if "dewet" in label: return "dewet"
    if "epitaxial" in label or "planar" in label: return "epi"
    if "polycrystalline" in label or "vertical" in label: return "poly"
    return "first"


def make(res):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, sub, title in zip(axs, ("MoSe2", "graphene"), ("MoSe2 (Fig. 5, Movie S2)", "graphene (Fig. 3, Movie S1)")):
        rows = res["ladder"][sub]
        P = np.array([r["power_mW"] for r in rows])
        for key, lab in (("T10_mean", "10 ms, hole mean"),):
            ax.errorbar(P, [r[key]["p50"] for r in rows],
                        yerr=[[r[key]["p50"] - r[key]["p05"] for r in rows], [r[key]["p95"] - r[key]["p50"] for r in rows]],
                        fmt="none", ecolor="0.5", capsize=3, lw=1)
        ax.plot(P, [r["T10_mean"]["p50"] for r in rows], color="0.3", lw=1)
        ax.plot(P, [r["T10_centre"]["p50"] for r in rows], color="0.3", lw=1, ls="--")
        shown = set()
        for r in rows:
            c = cls(r["outcome"])
            ax.scatter([r["power_mW"]], [r["T10_mean"]["p50"]], s=90, color=CLS[c], zorder=3, edgecolor="k", lw=0.6,
                       label=None if c in shown else {"first": "first crystalline phases", "poly": "polycrystalline / vertical domains",
                                                      "epi": "epitaxial or planar WSe2", "dewet": "dewetting"}[c])
            shown.add(c)
        if sub == "MoSe2":
            f = res["fig_s4"]
            ax.errorbar([f["power_mW"]], [f["T300_mean"]["p50"]], yerr=[[f["T300_mean"]["p50"] - f["T300_mean"]["p05"]], [f["T300_mean"]["p95"] - f["T300_mean"]["p50"]]],
                        fmt="*", ms=14, color="#e08a1e", mec="k", capsize=3, label="Fig. S4: one 300 us pulse, crystalline", zorder=4)
        ax.axhline(573, color="0.6", lw=0.8, ls=":")
        ax.set_title(title, fontsize=10); ax.set_xlabel("laser power (mW)"); ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="upper left")
    axs[0].set_ylabel("modelled end-of-pulse temperature (K)")
    fig.text(0.5, 0.005, "10 ms pulses: dots = hole mean (bars 5-95 %), dashed = hole centre (median). Star = 28 mW, 300 us pulse, hole mean. Dotted: 573 K.", ha="center", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(OUT / "fig7_ladder.png", dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.3))
    Ea = [1.0, 1.5, 2.0, 3.0]
    for metric, ls in (("mean", "-"), ("centre", "--")):
        b = res["budget"][metric]
        for key, col, lab in (("dose_300us_over_10ms_same_power", "#e08a1e", "300 us at 9.2 mW"),
                              ("dose_300us_matched_T_over_10ms", "#2b7bba", "300 us at matched end temperature")):
            y = [b[str(e)][key]["p50"] for e in Ea]
            axs[0].plot(Ea, y, ls, color=col, marker="o", label=f"{lab} ({metric})")
            if metric == "mean":
                axs[0].fill_between(Ea, [b[str(e)][key]["p05"] for e in Ea], [b[str(e)][key]["p95"] for e in Ea], color=col, alpha=0.15)
    axs[0].axhline(1, color="0.5", lw=0.8)
    axs[0].set_yscale("log"); axs[0].set_xlabel("activation energy (eV)"); axs[0].set_ylabel("thermal budget relative to one 10 ms pulse at 9.2 mW")
    axs[0].set_title("Thermal budget per pulse", fontsize=10); axs[0].legend(fontsize=7.5); axs[0].grid(alpha=0.25, which="both")
    for metric, ls in (("mean", "-"), ("centre", "--")):
        b = res["budget"][metric]
        y = [b[str(e)]["dose_28mW_300us_over_10ms_14p9mW"]["p50"] for e in Ea]
        axs[1].plot(Ea, y, ls, color="#c0392b", marker="o", label=f"28 mW, 300 us vs 14.9 mW, 10 ms ({metric})")
        if metric == "mean":
            axs[1].fill_between(Ea, [b[str(e)]["dose_28mW_300us_over_10ms_14p9mW"]["p05"] for e in Ea],
                                [b[str(e)]["dose_28mW_300us_over_10ms_14p9mW"]["p95"] for e in Ea], color="#c0392b", alpha=0.15)
    axs[1].axhline(1, color="0.5", lw=0.8); axs[1].set_yscale("log")
    axs[1].set_xlabel("activation energy (eV)"); axs[1].set_ylabel("budget ratio")
    axs[1].set_title("Below 1: the 28 mW / 300 us pulse stays under the dewetting budget", fontsize=9.5)
    axs[1].legend(fontsize=7.5); axs[1].grid(alpha=0.25, which="both")
    fig.tight_layout(); fig.savefig(OUT / "fig8_thermal_budget.png", dpi=150); plt.close(fig)
