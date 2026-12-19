"""Summary figure: heating and cooling of the three required cases, one-temperature model and membrane FEM, on one elapsed-time axis."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pulse_heating as ph
from pulse_heating import OUT, T0

COL = {"S1 graphene, 10 ms": "#2b7bba", "S2 MoSe2, 10 ms": "#c0392b", "S2 MoSe2, 300 us": "#e08a1e"}
LAB = {"S1 graphene, 10 ms": "S1 graphene, 10 ms", "S2 MoSe2, 10 ms": "S2 MoSe2, 10 ms", "S2 MoSe2, 300 us": "S2 MoSe2, 300 µs"}


def make(res=None):
    res = res or json.load(open(OUT / "fem_results.json"))
    t = np.logspace(-9, np.log10(20e-3), 600)
    m = ph.Model()
    fig, ax = plt.subplots(figsize=(8.6, 4.1))
    mc = res["mc"]["both"]
    keys = {"S1 graphene, 10 ms": "graphene_mean", "S2 MoSe2, 10 ms": "mose2_10ms_mean", "S2 MoSe2, 300 us": "mose2_300us_mean"}
    for i, (name, sub, P, tp) in enumerate(ph.CASES):
        ck = ("S1 graphene, 10 ms", "S2 MoSe2, 10 ms", "S2 MoSe2, 300 us")[i]
        cur = [np.array(c["curve"]["mean"]) for cfg in ("hole/eta", "full/eta") for c in res["nominal"][cfg]["cases"] if c["name"] == ck]
        tt = np.array([c["curve"]["t"] for c in res["nominal"]["hole/eta"]["cases"] if c["name"] == ck][0]) * 1e3
        lo, hi = np.minimum(cur[0], cur[1]), np.maximum(cur[0], cur[1])
        ax.fill_between(tt, T0 + lo, T0 + hi, color=COL[ck], alpha=0.25, lw=0)
        ax.plot(tt, T0 + 0.5 * (cur[0] + cur[1]), color=COL[ck], lw=2, label=LAB[ck] + " (FEM)")
        ax.plot(t * 1e3, ph.lumped(m, sub, P, tp, t), color=COL[ck], lw=1.2, ls="--")
        d = mc[keys[ck]]
        x = tp * 1e3
        ax.plot([x, x], [T0 + d["p05"], T0 + d["p95"]], color="k", lw=1.6)
        ax.plot([x], [T0 + d["p50"]], "o", color="k", ms=4)
    ax.set_xscale("log"); ax.set_xlim(1e-6, 20); ax.set_ylim(290, 660)
    ax.set_xlabel("elapsed time since laser turn-on (ms)"); ax.set_ylabel("temperature (K)")
    ax.grid(alpha=0.25)
    h, l = ax.get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h += [Line2D([], [], color="0.3", ls="--", lw=1.2), Line2D([], [], color="k", lw=1.6, marker="o", ms=4)]
    l += ["one-temperature model (nominal)", "end-of-pulse 5-95 % range (FEM)"]
    ax.legend(h, l, fontsize=8, loc="upper left", frameon=True)
    ax.set_title("Heating and cooling at 9.2 mW, starting at 298 K (FEM: hole mean, band = two absorption pictures)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig12_summary_curves.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    make()
