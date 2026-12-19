"""Figures from results/bench (benchmark) and afmac/tip_tables (challenge 5 calibration).

  python scripts/make_figures.py      -> figures/*.png
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "results" / "bench"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C_OURS, C_BASE, C_GREY = "#2a6fdb", "#9aa0a6", "#5f6368"


def load(which):
    out = {}
    for f in sorted(BENCH.glob(f"*_{which}.json")):
        out[f.stem.rsplit("_", 1)[0]] = json.loads(f.read_text())
    return out


def fig_tip_tables():
    fig, ax = plt.subplots(1, 1, figsize=(4.6, 3.4))
    for f in sorted((ROOT / "afmac" / "tip_tables").glob("*.json")):
        t = json.loads(f.read_text())
        R = np.array(t["radius"]) * 1e9
        for name, vals in t["per_sample"].items():
            ax.plot(R, -np.array(vals) * 1e9, "-", lw=1, alpha=0.8, label=f"{t['probe']}: {name}")
    ax.set_xscale("log")
    ax.set_xlabel("tip radius (nm)")
    ax.set_ylabel("|median MinForce| (nN)")
    ax.set_title("Challenge 5: adhesion vs tip radius, three samples per probe")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "c5_tip_tables.png", dpi=160)


def fig_tip_estimates():
    res = load("c5")
    if not res:
        return
    t = np.array([r["true_radius"] for r in res.values()]) * 1e9
    e = np.array([r["radius"] for r in res.values()]) * 1e9
    lo = np.array([r["radius_range"][0] for r in res.values()]) * 1e9
    hi = np.array([r["radius_range"][1] for r in res.values()]) * 1e9
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.errorbar(t, e, yerr=[e - lo, hi - e], fmt="o", color=C_OURS, ms=4, capsize=2)
    lim = [min(t.min(), e.min()) * 0.8, max(t.max(), e.max()) * 1.2]
    ax.plot(lim, lim, color=C_GREY, lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ticks = [2, 5, 10, 20, 50]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        axis.set_major_formatter(matplotlib.ticker.FixedFormatter([str(v) for v in ticks]))
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    for x, y, n in zip(t, e, res):
        ax.annotate(n.split("_")[0], (x, y), fontsize=6, xytext=(4, -8), textcoords="offset points")
    ax.set_xlabel("true tip radius (nm)"); ax.set_ylabel("estimated (nm)")
    ax.set_title("Challenge 5 on randomized samples")
    fig.tight_layout()
    fig.savefig(FIG / "c5_estimates.png", dpi=160)


def fig_bench():
    base = load("default")
    panels = [("c1", "fmax_nN", "peak force (nN)", True), ("c1", "feedback_err_nm", "feedback error (nm)", False),
              ("c3", "scan_seconds", "frame time (s)", False), ("c4", "feedback_err_nm", "feedback error (nm)", False)]
    fig, axs = plt.subplots(1, len(panels), figsize=(12, 3.2))
    for ax, (which, key, label, logy) in zip(axs, panels):
        ours = load(which)
        names = sorted(set(ours) & set(base))
        x = np.arange(len(names))
        fl = 0.05 if logy else -np.inf          # MaxForce can be ~0 or negative (no touch)
        ax.bar(x - 0.2, [max(base[n]["score"][key], fl) for n in names], 0.4, color=C_BASE, label="twin defaults")
        ax.bar(x + 0.2, [max(ours[n]["score"][key], fl) for n in names], 0.4, color=C_OURS, label=which.upper())
        if which == "c1":
            ax.scatter(x + 0.2, [ours[n]["f_max"] * 1e9 for n in names], marker="_", s=200, color="k",
                       label="force limit", zorder=3) if key == "fmax_nN" else None
        ax.set_xticks(x, [n.split("_")[0] for n in names], fontsize=7)
        ax.set_ylabel(label)
        if logy:
            ax.set_yscale("log")
        ax.set_title(f"{which.upper()}: {label}")
        ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "benchmark.png", dpi=160)


if __name__ == "__main__":
    fig_tip_tables()
    if BENCH.exists():
        fig_bench()
        fig_tip_estimates()
    print("figures in", FIG)
