"""Figures for the synthetic benchmarks (analytic test set and FEM test set) and accuracy-vs-speed."""
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aidic.plotstyle import DIV, METHOD_COLOR, SEQ, setup  # noqa: E402
from aidic.strain import strain_on_grid  # noqa: E402

setup()
T = ROOT / "results/tables"
FIG = ROOT / "results/figures"
ORDER = ["DIC (IC-GN)", "RefineNet x3", "RAFT + RefineNet", "RAFT (pretrained)", "DIS", "Farneback"]


def grouped(df, value, title, ylabel, fname, scale=1.0, kinds=None):
    piv = df.pivot_table(index="kind", columns="method", values=value, aggfunc="median") * scale
    kinds = kinds or list(piv.index)
    meths = [m for m in ORDER if m in piv.columns]
    x = np.arange(len(kinds))
    wdt = 0.8 / len(meths)
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for j, m in enumerate(meths):
        ax.bar(x + (j - (len(meths) - 1) / 2) * wdt, piv.loc[kinds, m], wdt * 0.9, label=m, color=METHOD_COLOR[m])
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}" if str(f"{v:g}")[0] in "25" else ""))
    ax.set_xticks(x, kinds)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(ncol=len(meths), frameon=False, loc="upper left", bbox_to_anchor=(0, 1.18), fontsize=7.5)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=160)
    plt.close(fig)


bench = pd.read_csv(T / "synth_benchmark.csv")
kinds = ["translation", "rotation", "tension", "shear", "affine", "gauss", "sinus", "band", "crack"]
grouped(bench, "rmse_px", "Displacement error, held-out synthetic test (median RMSE per pair, crack zone excluded)",
        "RMSE (px)", "synth_disp_by_kind.png", kinds=kinds)
grouped(bench, "strain_rmse", "Strain error (same 5x5 plane-fit operator for all methods)", "RMSE strain (%)",
        "synth_strain_by_kind.png", scale=100, kinds=kinds)
if (T / "synth_benchmark_fem.csv").exists():
    fem = pd.read_csv(T / "synth_benchmark_fem.csv")
    grouped(fem, "rmse_px", "FEM test (physically based fields, never seen in training): displacement error",
            "RMSE (px)", "fem_disp_by_kind.png")
    grouped(fem, "strain_rmse", "FEM test: strain error", "RMSE strain (%)", "fem_strain_by_kind.png", scale=100)

# accuracy vs speed (runtime on the real 2048x1536 frame, idle machine; scripts/timing.py)
tm = pd.read_csv(T / "timing.csv").set_index("method").time_ms
acc = bench.groupby("method").rmse_px.median()
pts = [("DIC IC-GN CPU (subset 41, step 10)", "DIC (IC-GN)", "o", "DIC CPU"),
       ("DIC IC-GN GPU (subset 41, step 10)", "DIC (IC-GN)", "s", "DIC GPU (ours, vectorised)"),
       ("Farneback (CPU)", "Farneback", "o", "Farneback"), ("DIS (CPU)", "DIS", "o", "DIS"),
       ("RAFT large (pretrained)", "RAFT (pretrained)", "o", "RAFT pretrained"),
       ("RefineNet x1, 3 iters", "RefineNet", "o", "RefineNet x1"),
       ("RefineNet x3, 3 iters", "RefineNet x3", "o", "RefineNet x3 (+sigma)"),
       ("RAFT + RefineNet x3", "RAFT + RefineNet", "o", "RAFT + RefineNet x3")]
fig, ax = plt.subplots(figsize=(6.4, 3.9))
for key, m, mk, lab in pts:
    if key not in tm or m not in acc:
        continue
    ax.scatter(tm[key], acc[m], s=64, color=METHOD_COLOR[m], marker=mk, zorder=3, edgecolor="white", linewidth=1.5)
    ax.annotate(lab, (tm[key], acc[m]), textcoords="offset points", xytext=(6, 4), fontsize=7.5, color="#191919")
ax.set_xscale("log")
ax.set_yscale("log")
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}" if str(f"{v:g}")[0] in "25" else ""))
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax.set_xlabel("time per 2048x1536 frame (ms, log scale)")
ax.set_ylabel("median displacement RMSE, synthetic (px)")
ax.set_title("Accuracy vs speed (lower-left is better)")
fig.tight_layout()
fig.savefig(FIG / "accuracy_vs_speed.png", dpi=160)
plt.close(fig)
print("figures done")
