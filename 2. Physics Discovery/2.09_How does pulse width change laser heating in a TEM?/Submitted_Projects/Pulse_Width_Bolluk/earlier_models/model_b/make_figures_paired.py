"""Fig 10: why the predicted ranges overlap but the pulse-width comparison is still clear (paired draws)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pulse_heating import OUT, T0


def make(res=None):
    res = res or json.load(open(OUT / "fem_results.json"))
    d = res["draws"]
    a, b = np.array(d["mose2_10ms"]) + T0, np.array(d["mose2_300us"]) + T0
    cfg = np.array(d["config"])
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.5))
    ax = axs[0]
    lo, hi = 400, 700
    ax.plot([lo, hi], [lo, hi], color="0.4", lw=1, ls="--")
    for k, col, lab in ((0, "#2b7bba", "light only on hole"), (1, "#c0392b", "film absorbs across spot")):
        ax.scatter(a[cfg == k], b[cfg == k], s=9, alpha=0.5, color=col, label=lab, lw=0)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("MoSe2 end of 10 ms pulse (K)"); ax.set_ylabel("MoSe2 end of 300 us pulse (K)")
    ax.text(0.04, 0.93, "every draw is below the 1:1 line", transform=ax.transAxes, fontsize=9)
    ax.set_title("Same model draw, both pulse widths", fontsize=10); ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=0.25)
    ax = axs[1]
    diff = a - b
    bins = np.linspace(0, 130, 27)
    ax.hist([diff[cfg == 0], diff[cfg == 1]], bins=bins, stacked=True, color=["#2b7bba", "#c0392b"], alpha=0.85)
    q = np.percentile(diff, [5, 50, 95])
    for x in q:
        ax.axvline(x, color="k", lw=1, ls=":")
    ax.set_xlabel("10 ms minus 300 us end-of-pulse temperature, same draw (K)"); ax.set_ylabel("draws")
    ax.set_title(f"Paired difference: median {q[1]:.0f} K, 5-95 % {q[0]:.0f}-{q[2]:.0f} K", fontsize=10); ax.grid(alpha=0.25)
    fig.text(0.5, 0.005, f"600 Monte Carlo draws. Marginal ranges: 10 ms {np.percentile(a,5):.0f}-{np.percentile(a,95):.0f} K, 300 us {np.percentile(b,5):.0f}-{np.percentile(b,95):.0f} K. "
             "They overlap because shared inputs (absorption, conductance) move both pulses together, so each pair stays ordered.", ha="center", fontsize=8.3)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "fig10_paired_difference.png", dpi=150); plt.close(fig)
    print(f"paired: {np.mean(diff>0)*100:.0f}% of draws 300us cooler; diff 5/50/95 = {q.round(0)}; "
          f"marginal overlap {np.percentile(a,5):.0f}-{np.percentile(a,95):.0f} vs {np.percentile(b,5):.0f}-{np.percentile(b,95):.0f}")


if __name__ == "__main__":
    make()
