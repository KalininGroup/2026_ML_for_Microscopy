import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pulse_heating import OUT, T0

COL = {"S1 graphene, 10 ms": "#2b7bba", "S2 MoSe2, 10 ms": "#c0392b", "S2 MoSe2, 300 us": "#e08a1e"}


def make(res):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, (cfgname, title) in zip(axs, (("hole/eta", "Light only on the hole (film k = 20 W/mK)"),
                                          ("full/eta", "Film and precursor absorb across the spot (k = 20 W/mK)"),
                                          ("hole/kappa", "Light only on the hole, film k fitted (313 W/mK)"))):
        for c in res["nominal"][cfgname]["cases"]:
            t = np.array(c["curve"]["t"]) * 1e3
            ax.plot(t, T0 + np.array(c["curve"]["mean"]), color=COL[c["name"]], lw=2, label=c["name"] + " (hole mean)")
            ax.plot(t, T0 + np.array(c["curve"]["centre"]), color=COL[c["name"]], lw=1.2, ls="--")
        ax.axhline(573, color="0.5", lw=0.8, ls=":")
        ax.set_xscale("log"); ax.set_xlim(1e-6, 20)
        ax.set_xlabel("time since laser on (ms)"); ax.set_title(title, fontsize=9.5)
        ax.grid(alpha=0.25)
    axs[0].set_ylabel("temperature (K)")
    axs[0].legend(fontsize=8, loc="upper left")
    fig.text(0.5, 0.005, "solid: hole-area mean (what the 17 K/mW fit uses); dashed: centre of hole; dotted: 573 K. Pulses end at 0.3 ms and 10 ms.", ha="center", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "fig5_fem_curves.png", dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    nm = res["nominal"]["hole/eta"]
    for c in nm["cases"][1:]:
        r, dT = np.array(c["profile_end"]["r_um"]), np.array(c["profile_end"]["dT"])
        axs[0].plot(r, T0 + dT, color=COL[c["name"]], lw=2, label=c["name"])
    axs[0].axvline(1.25, color="0.4", lw=0.8, ls=":"); axs[0].text(1.45, 300, "hole edge", fontsize=8, color="0.3")
    axs[0].set_xscale("log"); axs[0].set_xlabel("radius (um)"); axs[0].set_ylabel("temperature at end of pulse (K)")
    axs[0].set_title("Radial profile, MoSe2 (light only on hole)", fontsize=10); axs[0].legend(fontsize=8); axs[0].grid(alpha=0.25)
    mc = res["mc"]["both"]
    labels = ["graphene\n10 ms", "MoSe2\n10 ms", "MoSe2\n300 us"]
    keys = ["graphene_mean", "mose2_10ms_mean", "mose2_300us_mean"]
    for i, (k, lab) in enumerate(zip(keys, labels)):
        d = mc[k]
        axs[1].plot([i, i], [T0 + d["p05"], T0 + d["p95"]], color=list(COL.values())[i], lw=6, alpha=0.5, solid_capstyle="butt")
        axs[1].plot([i], [T0 + d["p50"]], "o", color=list(COL.values())[i], ms=8)
    ls = res["lumped"]
    for i, l in enumerate(ls):
        axs[1].plot([i - 0.3, i + 0.3], [T0 + l["end_rise_K"]] * 2, color="k", lw=1.5, ls="--")
    axs[1].set_xticks(range(3)); axs[1].set_xticklabels(labels); axs[1].set_ylabel("end-of-pulse temperature, hole mean (K)")
    axs[1].set_title("FEM 5-95 % range with membrane (bars) vs lumped model (dashed)", fontsize=10); axs[1].grid(alpha=0.25, axis="y")
    fig.tight_layout(); fig.savefig(OUT / "fig6_fem_profiles.png", dpi=150); plt.close(fig)
