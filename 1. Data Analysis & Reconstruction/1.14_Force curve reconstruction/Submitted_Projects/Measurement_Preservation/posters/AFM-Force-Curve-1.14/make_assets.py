"""Generate poster-scale renderings (300 dpi) from the verified Challenge 1.14 source CSVs.

These are re-plottings of the actual verified data at larger typography for A0 print legibility.
Run from this folder:  G:\\michack-afm\\.venv\\Scripts\\python.exe make_assets.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "challenge-1.14" / "figures" / "source_data"
ASSETS = HERE / "assets"
ASSETS.mkdir(exist_ok=True)
FONT = "Times New Roman"
COL = {"linear": "#6B6B6B", "pchip": "#D55E00", "cubic": "#009E73", "pca": "#0072B2"}
LAB = {"linear": "Linear", "pchip": "PCHIP", "cubic": "Cubic spline", "pca": "Low-rank PCA"}
MRK = {"linear": "o", "pchip": "s", "cubic": "^", "pca": "D"}
ORDER = ["linear", "pchip", "cubic", "pca"]

plt.rcParams.update({
    "font.family": "serif", "font.serif": [FONT], "font.weight": "bold",
    "axes.labelweight": "bold", "axes.titleweight": "bold", "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white", "axes.edgecolor": "black",
    "axes.linewidth": 1.3, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.width": 1.2, "ytick.major.width": 1.2, "xtick.labelsize": 13.0, "ytick.labelsize": 13.0,
    "axes.labelsize": 14.5, "axes.titlesize": 15.0, "legend.fontsize": 12.5, "legend.frameon": False,
    "mathtext.fontset": "stix", "mathtext.default": "bf", "pdf.fonttype": 42, "svg.fonttype": "none",
})


def save(fig, name):
    fig.savefig(ASSETS / name, dpi=400, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def bold_ticks(ax):
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold"); lab.set_fontfamily(FONT)


def frame(ax):
    for s in ["top", "bottom", "left", "right"]:
        ax.spines[s].set_linewidth(1.3); ax.spines[s].set_color("black")
    bold_ticks(ax)


def p_methods():
    fig = plt.figure(figsize=(10.2, 5.35)); ax = fig.add_axes([0.005, 0.005, 0.99, 0.99])
    ax.set_xlim(0, 10.2); ax.set_ylim(0, 5.35); ax.axis("off")

    def box(x, y, w, h, title, body, fc="#EAF2FB", ec="#1F4E79"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.10", fc=fc, ec=ec, lw=1.4, zorder=2))
        ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top", fontsize=16.5, fontweight="bold", fontfamily=FONT, color="#0B2545", zorder=3)
        ax.text(x + w / 2, y + h - 0.62, body, ha="center", va="top", fontsize=13.3, fontweight="bold", fontfamily=FONT, color="#111111", linespacing=1.22, zorder=3)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16, lw=1.8, color="#0B2545", zorder=4))

    box(0.08, 2.95, 3.15, 2.25, "1  Input and calibration",
        "9 official NHF 2.6 WaveMode NMA\nforce maps · 4.948 GB · both scans\n\nF(t) = interaction × S_def × k\n(calibrated force, reported in nN)\napproach / retract split at turn")
    box(3.52, 2.95, 3.15, 2.25, "2  Grouped leakage-free split",
        "4 contiguous row bands per force map\n→ one band held out completely\n→ 8,192 training curves + 1,024\n    validation curves from other 3 bands\n→ 1,024 test curves in held-out band")
    box(6.96, 2.95, 3.15, 2.25, "3  Sampling and reconstruction",
        "Masks: uniform grid vs training-only\nD-optimal pivoted QR (endpoints kept)\nRetain 50 / 25 / 10 / 5% of samples\n\nLinear · PCHIP · cubic spline\nLow-rank ridge-PCA (rank ≤ 16)")
    arrow(3.25, 4.05, 3.50, 4.05); arrow(6.69, 4.05, 6.94, 4.05)
    box(0.08, 0.22, 3.15, 2.25, "4  Curve error",
        "RMSE, MAE, nRMSE, R²\nagainst the full original curve\n\n73,728 held-out curves per\nmethod × mask × fraction\n(9 files × 2 directions × 4 folds\n× 1,024 curves)", fc="#F4F7FA")
    box(3.52, 0.22, 3.15, 2.25, "5  Physical measurements",
        "Defined identically for original\nand reconstruction (in nN):\n\n• Peak repulsive force on approach\n• Adhesion magnitude on retract\n\nMAE, RMSE, bias, correlation", fc="#F4F7FA")
    box(6.96, 0.22, 3.15, 2.25, "6  Payload and trade-offs",
        "Raw int16 payload bytes =\nn_curves × k × 2 bytes × scans\n+ PCA model overhead (~kB)\n\nPaired win rates on identical\nheld-out curves; worst-case\nerror analysis", fc="#F4F7FA")
    arrow(1.65, 2.92, 1.65, 2.51); arrow(5.10, 2.92, 5.10, 2.51); arrow(8.54, 2.92, 8.54, 2.51)
    save(fig, "p_methods.png")


def p_curves():
    df = pd.read_csv(SRC / "Fig02_force_curves.csv")
    specs = [("b", "10% retained, uniform"), ("c", "5% retained, uniform"), ("f", "5% retained, importance")]
    fig, axes = plt.subplots(3, 1, figsize=(6.6, 8.1))
    for ax, (pid, title) in zip(axes, specs):
        sub = df[df.panel == pid]
        frac = sub.fraction_target.iloc[0]; strat = sub.sampling.iloc[0]
        orig = sub[sub.method == "original"].sort_values("sample_index")
        x = orig.sample_index.to_numpy(); yo = orig.force_nN.to_numpy()
        mask = orig.is_retained_sample.to_numpy() == 1
        ax.plot(x, yo, color="black", lw=2.3, label="Original", zorder=5)
        ax.scatter(x[mask], yo[mask], s=26, facecolor="black", edgecolor="white", linewidth=0.6, zorder=6, label="Retained samples")
        styles = {"pca": "-", "pchip": (0, (4, 2)), "cubic": (0, (1.2, 1.4)), "linear": (0, (3, 1.4, 1, 1.4))}
        for m in ["pchip", "cubic", "pca"]:
            s = sub[sub.method == m].sort_values("sample_index")
            ax.plot(s.sample_index, s.force_nN, color=COL[m], lw=1.9 if m == "pca" else 1.4, ls=styles[m], label=LAB[m], zorder=7 if m == "pca" else 3)
        rm = {m: float(np.sqrt(np.mean((sub[sub.method == m].sort_values("sample_index").force_nN.to_numpy() - yo) ** 2))) for m in ["pca", "pchip", "cubic"]}
        ax.set_title(title, fontsize=14.8, pad=6)
        ax.set_xlabel("Sample index within wave period"); ax.set_ylabel("Force (nN)")
        ax.set_xlim(0, 165); ax.axhline(0, color="#999999", lw=0.7, zorder=0)
        ax.text(0.025, 0.975, f"RMSE (nN)\nPCA  {rm['pca']:.3f}\nPCHIP  {rm['pchip']:.3f}\nCubic  {rm['cubic']:.3f}", transform=ax.transAxes, fontsize=11.0,
                fontweight="bold", fontfamily=FONT, va="top", ha="left", bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#BBBBBB", alpha=0.94, lw=0.7), zorder=10)
        frame(ax)
    axes[0].set_ylabel("Force (nN)")
    handles = [Line2D([0], [0], color="black", lw=2.3, label="Original"), Line2D([0], [0], color="none", marker="o", mfc="black", mec="white", ms=7, label="Retained samples"),
               Line2D([0], [0], color=COL["pchip"], lw=1.8, ls=(0, (4, 2)), label="PCHIP"), Line2D([0], [0], color=COL["cubic"], lw=1.8, ls=(0, (1.2, 1.4)), label="Cubic spline"),
               Line2D([0], [0], color=COL["pca"], lw=2.2, label="Low-rank PCA")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.035), ncol=3, prop={"family": FONT, "weight": "bold", "size": 12.5}, frameon=False)
    fig.tight_layout(rect=(0.005, 0.005, 0.995, 0.955), h_pad=1.3)
    save(fig, "p_curves.png")


def p_error():
    df = pd.read_csv(SRC / "Fig03_error_vs_fraction.csv")
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 7.4), sharey=True)
    for ax, strat, title in zip(axes, ["uniform", "importance"], ["Uniform sampling", "Training-derived importance"]):
        sub = df[df.sampling == strat]
        for m in ORDER:
            s = sub[sub.method == m].sort_values("fraction_target")
            ax.errorbar(s.fraction_target * 100, s.rmse_mean, yerr=s.stratum_sem_rmse, color=COL[m], marker=MRK[m], ms=7.0, lw=2.0, capsize=3.0, elinewidth=1.3, label=LAB[m])
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks([5, 10, 25, 50]); ax.set_xticklabels(["5", "10", "25", "50"]); ax.minorticks_off()
        ax.set_xlabel("Retained samples per curve (%)"); ax.set_title(title, fontsize=14.8, pad=6)
        ax.grid(axis="y", which="major", color="#DDDDDD", lw=0.6, zorder=0)
        if strat == "uniform":
            ax.text(0.04, 0.96, "100% retained: exact\nreconstruction (RMSE = 0)", transform=ax.transAxes, fontsize=10.8, fontweight="bold", fontfamily=FONT, va="top", ha="left")
        else:
            ax.text(0.96, 0.045, "100% retained: exact\nreconstruction (RMSE = 0)", transform=ax.transAxes, fontsize=10.8, fontweight="bold", fontfamily=FONT, va="bottom", ha="right")
        frame(ax)
    axes[0].set_ylabel("Curve RMSE (nN), mean ± SEM")
    handles = [Line2D([0], [0], color=COL[m], marker=MRK[m], lw=2.0, ms=7, label=LAB[m]) for m in ORDER]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=4, prop={"family": FONT, "weight": "bold", "size": 12.0}, frameon=False)
    fig.tight_layout(rect=(0.005, 0.005, 0.995, 0.965), h_pad=1.2)
    save(fig, "p_error.png")


def p_measurement():
    df = pd.read_csv(HERE.parents[2] / "challenge-1.14" / "results" / "summary_method.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 7.6))
    specs = [((0, 0), "uniform", "peak", "Uniform — peak force"), ((0, 1), "uniform", "adh", "Uniform — adhesion"),
             ((1, 0), "importance", "peak", "Importance — peak force"), ((1, 1), "importance", "adh", "Importance — adhesion")]
    for (r, c), strat, kind, title in specs:
        ax = axes[r, c]; sub = df[df.sampling == strat]
        for m in ORDER:
            s = sub[sub.method == m].sort_values("fraction_target")
            ycol = "peak_mae_mean" if kind == "peak" else "adh_mae_mean"
            ecol = "stratum_sem_peak_mae" if kind == "peak" else "stratum_sem_adh_mae"
            ax.errorbar(s.fraction_target * 100, s[ycol], yerr=s[ecol], color=COL[m], marker=MRK[m], ms=6.2, lw=1.7, capsize=2.6, elinewidth=1.1, label=LAB[m])
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks([5, 10, 25, 50]); ax.set_xticklabels(["5", "10", "25", "50"]); ax.minorticks_off()
        ax.set_xlabel("Retained samples (%)"); ax.set_ylabel(("Peak force MAE (nN)" if kind == "peak" else "Adhesion MAE (nN)"))
        ax.set_title(title, fontsize=14.0, pad=5); ax.grid(axis="y", which="major", color="#DDDDDD", lw=0.6, zorder=0)
        frame(ax)
    handles = [Line2D([0], [0], color=COL[m], marker=MRK[m], lw=1.9, ms=6.5, label=LAB[m]) for m in ORDER]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.045), ncol=4, prop={"family": FONT, "weight": "bold", "size": 12.8}, frameon=False)
    fig.tight_layout(rect=(0.005, 0.005, 0.995, 0.975), h_pad=1.5, w_pad=1.2)
    save(fig, "p_measurement.png")


def p_parity():
    fig, axes = plt.subplots(2, 1, figsize=(6.2, 7.2))
    for ax, tag, xlab, ylab, title in [(axes[0], "peak", "Original peak force (nN)", "Reconstructed (nN)", "Peak repulsive force"),
                                        (axes[1], "adhesion", "Original adhesion magnitude (nN)", "Reconstructed (nN)", "Adhesion magnitude")]:
        p = pd.read_csv(SRC / f"Fig04_parity_{tag}.csv")
        o = "orig_peak_nN" if tag == "peak" else "orig_adh_nN"
        pr = "pred_peak_nN" if tag == "peak" else "pred_adh_nN"
        cols = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
        for f in sorted(p.fold.unique()):
            s = p[p.fold == f]
            ax.scatter(s[o], s[pr], s=7, alpha=0.5, color=cols[int(f) % 4], edgecolor="none")
        lo = float(min(p[o].min(), p[pr].min())); hi = float(max(p[o].max(), p[pr].max())); pad = 0.03 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="black", lw=1.4, ls="--")
        ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad); ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(xlab); ax.set_ylabel(ylab); ax.set_title(title + " — PCA + importance, 10%", fontsize=13.6, pad=5)
        mae = float(np.mean(np.abs(p[pr] - p[o]))); r = float(np.corrcoef(p[o], p[pr])[0, 1])
        ax.text(0.03, 0.97, f"MAE = {mae:.3f} nN\nr = {r:.4f}\nn = {len(p)}", transform=ax.transAxes, va="top", ha="left", fontsize=11.2, fontweight="bold", fontfamily=FONT,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#BBBBBB", alpha=0.92, lw=0.7))
        frame(ax)
    fig.tight_layout(rect=(0.005, 0.005, 0.995, 0.995), h_pad=1.4)
    save(fig, "p_parity.png")


def p_failures():
    df = pd.read_csv(SRC / "Fig06_failure_cases.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.8))
    for ax, pid in zip(axes.ravel(), ["a", "b", "c", "d"]):
        sub = df[df.panel == pid]
        x = sub.sample_index.to_numpy(); orig = sub.original_nN.to_numpy(); rec = sub.reconstructed_nN.to_numpy()
        mask = sub.is_retained_sample.to_numpy() == 1
        m = str(sub.method.iloc[0]); strat = str(sub.sampling.iloc[0]); fid = str(sub.file_id.iloc[0]); frac = float(sub.fraction_target.iloc[0]) * 100
        ax.plot(x, orig, color="black", lw=2.1, label="Original", zorder=4)
        ax.plot(x, rec, color=COL[m], lw=1.9, ls="-" if strat == "uniform" else "--", label="Reconstructed", zorder=5)
        ax.scatter(x[mask], orig[mask], s=18, facecolor=COL[m], edgecolor="black", linewidth=0.5, zorder=6)
        ax.axvline(84 if len(x) == 166 else (151 if len(x) == 300 else 306), color="#666666", lw=0.9, ls=":", zorder=1)
        ax.axhline(0, color="#999999", lw=0.6, zorder=0)
        title_map = {"a": "(a) PCA — worst RMSE", "b": "(b) PCHIP — worst RMSE", "c": "(c) PCHIP — adhesion miss", "d": "(d) Cubic — peak miss"}
        ax.set_title(title_map[pid], fontsize=12.8, pad=5)
        ax.set_xlabel("Sample index"); ax.set_ylabel("Force (nN)")
        txt = f"{fid} · {frac:.0f}% retained\nRMSE {sub.rmse_nN.iloc[0]:.2f} nN\n|ΔPeak| {sub.peak_abs_err_nN.iloc[0]:.2f} nN\n|ΔAdh| {sub.adh_abs_err_nN.iloc[0]:.2f} nN"
        ax.text(0.025, 0.97, txt, transform=ax.transAxes, ha="left", va="top", fontsize=10.0, fontweight="bold", fontfamily=FONT,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#BBBBBB", alpha=0.93, lw=0.7), zorder=10)
        frame(ax)
    fig.tight_layout(rect=(0.005, 0.005, 0.995, 0.995), h_pad=1.2, w_pad=1.0)
    save(fig, "p_failures.png")


def p_baselines():
    df = pd.read_csv(HERE.parents[2] / "challenge-1.14" / "results" / "summary_method.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.9))
    specs = [("rmse_mean", "Curve RMSE at 5% retained (nN)"), ("adh_mae_mean", "Adhesion MAE at 5% retained (nN)")]
    x = np.arange(4); width = 0.36
    for ax, (metric, title) in zip(axes, specs):
        sub = df[np.isclose(df.fraction_target, 0.05)]
        vu = [float(sub[(sub.method == m) & (sub.sampling == "uniform")][metric].iloc[0]) for m in ORDER]
        vi = [float(sub[(sub.method == m) & (sub.sampling == "importance")][metric].iloc[0]) for m in ORDER]
        for i, m in enumerate(ORDER):
            b1 = ax.bar(i - width / 2, vu[i], width, color=COL[m], edgecolor="black", lw=0.8, zorder=2)
            b2 = ax.bar(i + width / 2, vi[i], width, color="white", edgecolor=COL[m], lw=1.5, hatch="////", zorder=2)
            for bar, val in [(b1[0], vu[i]), (b2[0], vi[i])]:
                ax.text(bar.get_x() + bar.get_width() / 2, val * 1.10, f"{val:.3f}", ha="center", va="bottom", rotation=90, fontsize=10.0, fontweight="bold", fontfamily=FONT)
        ax.set_yscale("log"); finite = vu + vi; ax.set_ylim(min(finite) * 0.42, max(finite) * 4.8)
        ax.set_xticks(x); ax.set_xticklabels(["Linear", "PCHIP", "Cubic", "PCA"], fontsize=12.0)
        ax.set_title(title, fontsize=14.4, pad=5); ax.grid(axis="y", which="major", color="#DDDDDD", lw=0.6, zorder=0)
        frame(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor="#555555", edgecolor="black", label="Uniform"),
               plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#555555", hatch="////", label="Importance (training-only)")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.055), ncol=2, prop={"family": FONT, "weight": "bold", "size": 12.2}, frameon=False)
    fig.tight_layout(rect=(0.005, 0.005, 0.995, 0.975), w_pad=1.2)
    save(fig, "p_baselines.png")


if __name__ == "__main__":
    p_methods(); p_curves(); p_error(); p_measurement(); p_parity(); p_failures(); p_baselines()
    # provenance copies of the exact source CSVs used for poster asset generation
    prov = HERE / "provenance"; prov.mkdir(exist_ok=True)
    for name in ["Fig02_force_curves.csv", "Fig03_error_vs_fraction.csv", "Fig04_measurement_vs_fraction.csv", "Fig04_parity_peak.csv", "Fig04_parity_adhesion.csv", "Fig06_failure_cases.csv"]:
        shutil.copy2(SRC / name, prov / name)
    shutil.copy2(HERE.parents[2] / "challenge-1.14" / "results" / "summary_method.csv", prov / "summary_method.csv")
    print("poster assets written:", sorted(p.name for p in ASSETS.glob("*.png")))
