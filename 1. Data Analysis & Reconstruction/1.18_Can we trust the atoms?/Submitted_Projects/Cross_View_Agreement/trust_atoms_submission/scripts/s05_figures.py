"""Three main figures (PNG 300 dpi + PDF) from frozen-evaluation outputs.

Figure 3 example rule (declared in code, applied mechanically):
  (a) experimental 00007 (pre-specified in the study plan);
  (b) synthetic test, highest noise index (noise-11): scene with the median final-method F1
      among the 21 scenes (lower-median, ties -> lower image_id);
  (c) synthetic test image with the lowest final-method F1 overall (ties -> lower image_id).
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from trust_atoms import core  # noqa: E402,F401
from atoms_challenge.data import read_manifest, read_sample  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

import argparse  # noqa: E402

_ap = argparse.ArgumentParser()
_ap.add_argument("--out", default=str(ROOT / "outputs/figures"),
                 help="figure directory (default: the original outputs/figures)")
R = json.loads((ROOT / "outputs/final_results.json").read_text())
FIG = Path(_ap.parse_args().out).resolve()
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "savefig.dpi": 300, "font.family": "DejaVu Sans"})
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"
GRAY, INK, INK2 = "#8a8a8a", "#191919", "#666666"
DS = [("synthetic_test", "Synthetic test (21 scenes, 252 images)"), ("experimental", "Experimental (10 images)")]


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ Figure 1
METH = [("raw", "Raw", GRAY, "o"), ("gaussian_only", "Gaussian (selected)", BLUE, "*"),
        ("union", "Union", ORANGE, "s"), ("filtered_union_t0.5", "Filt. t=0.5", ORANGE, "^"),
        ("filtered_union_t0.7", "Filt. t=0.7", ORANGE, "v"), ("filtered_union_t0.85", "Filt. t=0.85", ORANGE, "D")]
fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), gridspec_kw={"height_ratios": [1.15, 1]})
for col, (ds, title) in enumerate(DS):
    tab = R[ds]["methods_table"]
    ax = axes[0, col]
    for m, lab, c, mk in METH:
        t = tab[m]
        if "grouped_bootstrap_ci" in t:
            ci = t["grouped_bootstrap_ci"]
            ax.errorbar(t["f1"], t["mean_error_px"],
                        xerr=[[t["f1"] - ci["f1_ci"][0]], [ci["f1_ci"][1] - t["f1"]]],
                        yerr=[[t["mean_error_px"] - ci["mean_error_ci"][0]], [ci["mean_error_ci"][1] - t["mean_error_px"]]],
                        fmt="none", ecolor=c, elinewidth=1, alpha=0.6, capsize=0)
        ax.scatter(t["f1"], t["mean_error_px"], s=150 if mk == "*" else 55, c=c, marker=mk,
                   edgecolors="white", linewidths=1.2, zorder=3, label=lab)
    ax.margins(x=0.12, y=0.15)
    ax.set_xlabel("Pooled F1 (higher = better detection)")
    ax.set_ylabel("Mean matched position error (px, lower = better)")
    note = ("bars: 95% CI, base-scene bootstrap" if ds == "synthetic_test"
            else "Union, t=0.5 and t=0.7 coincide (identical points)")
    ax.set_title(f"{title}\n{note}", loc="left", color=INK, fontsize=9.5)
    ax.legend(frameon=False, loc="upper right" if ds == "synthetic_test" else "center left",
              fontsize=7.5, markerscale=0.8)
    ax = axes[1, col]
    x = np.arange(len(METH))
    fp = [tab[m]["fp"] for m, *_ in METH]; fn = [tab[m]["fn"] for m, *_ in METH]
    b1 = ax.bar(x - 0.2, fp, 0.38, color=ORANGE, label="Extra columns (FP)", edgecolor="white", linewidth=1)
    b2 = ax.bar(x + 0.2, fn, 0.38, color=BLUE, label="Missing columns (FN)", edgecolor="white", linewidth=1)
    for bars in (b1, b2):
        for bar in bars:
            ax.annotate(f"{int(bar.get_height())}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        textcoords="offset points", xytext=(0, 2), ha="center", fontsize=7, color=INK2)
    ax.set_xticks(x, [lab.replace(" (selected)", "\n(selected)") for _, lab, *_ in METH], fontsize=8)
    ax.set_ylabel("Columns (pooled count)")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(fp + fn) * 1.3)
    ax.legend(frameon=False, loc="upper center", ncol=2)
fig.suptitle("Figure 1. Detection vs localization trade-off (same fixed atom finder; selection frozen on synthetic validation)",
             x=0.01, ha="left", fontsize=10.5, color=INK)
fig.tight_layout()
save(fig, "fig1_detection_localization_tradeoff")

# ------------------------------------------------------------------ Figure 2
SC = [("official_gaussian", "Official (Gaussian view)", BLUE, "o", "-"), ("official_raw", "Official (Raw view)", ORANGE, "s", "-"),
      ("agreement", "Agreement", AQUA, "^", "-"), ("combined", "Combined (τ=0.5 px)", YELLOW, "D", "-")]
fig, axes = plt.subplots(2, 3, figsize=(12, 7.2))
metrics = [("accepted_failure_rate", "Accepted failure rate (F1 < 0.8)"), ("f1", "Pooled F1 of accepted images"),
           ("mean_error_px", "Mean matched error of accepted (px)")]
for row, (ds, title) in enumerate(DS):
    rel_ = R[ds]["reliability"]
    for col, (key, ylab) in enumerate(metrics):
        ax = axes[row, col]
        rnd = rel_["random"]["fine_curve"]
        cov = [c["coverage"] for c in rnd]
        ax.fill_between(cov, [c[key + "_p2.5"] for c in rnd], [c[key + "_p97.5"] for c in rnd], color=GRAY, alpha=0.18, lw=0)
        ax.plot(cov, [c[key] for c in rnd], color=GRAY, lw=1.5, ls="--", label="Random ranking (mean, 95% band)")
        for s, lab, c, mk, ls in SC:
            fine = rel_[s]["fine_curve"]
            ax.plot([p["coverage"] for p in fine], [p[key] for p in fine], color=c, lw=2, ls=ls)
            off = rel_[s]["official_curve"]
            ax.scatter([p["coverage"] for p in off], [p[key] for p in off], color=c, marker=mk, s=40,
                       edgecolors="white", linewidths=1, zorder=4, label=lab)
        ax.set_xlim(0, 1.03)
        # name curves that are hidden because they coincide exactly
        short = {"official_gaussian": "Official(G)", "official_raw": "Official(R)", "agreement": "Agreement", "combined": "Combined"}
        same = [f"{short[a]} = {short[b]}" for i, (a, *_) in enumerate(SC) for (b, *_) in SC[i + 1:]
                if [p[key] for p in rel_[a]["fine_curve"]] == [p[key] for p in rel_[b]["fine_curve"]]]
        if same and not (key == "accepted_failure_rate" and ds == "experimental"):
            ypos = {"accepted_failure_rate": 0.12, "f1": 0.04, "mean_error_px": 0.96}[key]
            ax.text(0.97, ypos, "identical curves:\n" + "\n".join(same), transform=ax.transAxes, ha="right",
                    va="top" if key == "mean_error_px" else "bottom", fontsize=7, color=INK2)
        ax.set_xlabel("Retained-image coverage")
        ax.set_ylabel(ylab)
        if key == "accepted_failure_rate" and ds == "experimental":
            ax.set_ylim(-0.02, 0.2)
            ax.text(0.5, 0.5, "No official failures among the\n10 experimental images:\nall rankings give 0 at every coverage",
                    transform=ax.transAxes, ha="center", va="center", fontsize=8, color=INK2)
        if key == "accepted_failure_rate" and ds == "synthetic_test":
            ax.text(0.97, 0.6, "only 1 official failure\nin 252 images", transform=ax.transAxes, ha="right",
                    fontsize=8, color=INK2)
    axes[row, 0].set_title(title, loc="left", color=INK)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.suptitle("Figure 2. Reliability vs retained-image coverage — all rankings applied to the same final predictions (Gaussian-only)\n"
             "markers: official coverages (≈25/50/75/100%; experimental rounds to 3/5/8/10 images); lines: 5% steps",
             x=0.01, ha="left", fontsize=10.5, color=INK)
fig.tight_layout(rect=(0, 0.04, 1, 1))
save(fig, "fig2_reliability_vs_coverage")

# ------------------------------------------------------------------ Figure 3
def read_rows(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


syn = read_rows(ROOT / "outputs/synthetic_test/per_image_final.csv")
exp = read_rows(ROOT / "outputs/experimental/per_image_final.csv")
ex_a = next(r for r in exp if "-00007-" in r["image_id"])
n11 = sorted([r for r in syn if r["noise_level"] == "noise-11"], key=lambda r: (float(r["final_f1"]), r["image_id"]))
ex_b = n11[(len(n11) - 1) // 2]
ex_c = sorted(syn, key=lambda r: (float(r["final_f1"]), r["image_id"]))[0]
examples = [("experimental", ex_a, "(a) Experimental 00007 — pre-specified"),
            ("synthetic_test", ex_b, "(b) Synthetic, noise-11, median-F1 scene"),
            ("synthetic_test", ex_c, "(c) Synthetic, lowest final F1 (only official failure)" if float(ex_c["final_f1"]) < 0.8
             else "(c) Synthetic, lowest final F1")]
cols = {ds: read_rows(ROOT / f"outputs/{ds}/column_level.csv") for ds in ("experimental", "synthetic_test")}


def show(ax, img):
    lo, hi = np.percentile(img, [1, 99])
    ax.imshow(np.clip((img - lo) / max(hi - lo, 1e-12), 0, 1), cmap="gray", interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)


fig, axes = plt.subplots(3, 2, figsize=(9.6, 14.2))
for row, (ds, ex, title) in enumerate(examples):
    data = ROOT / ("data/prepared/ladder-30" if ds == "synthetic_test" else "data/prepared/experimental")
    mrow = next(r for r in read_manifest(data, "test") if r["image_id"] == ex["image_id"])
    img, truth = read_sample(data, mrow)
    lo, hi = np.percentile(img, [1, 99])
    gimg = gaussian_filter((img - lo) / max(hi - lo, 1e-12), 1.0)
    cl = [c for c in cols[ds] if c["image_id"] == ex["image_id"]]
    g = [c for c in cl if c["view"] == "gaussian"]; rw = [c for c in cl if c["view"] == "raw"]
    # left: inference-time flags on the RAW image (no references used)
    ax = axes[row, 0]
    show(ax, img)
    stable = [c for c in g if c["cross_view"] == "matched" and float(c["displacement_px"]) <= 0.5]
    unstable = [c for c in g if c["cross_view"] == "matched" and float(c["displacement_px"]) > 0.5]
    gonly = [c for c in g if c["cross_view"] == "gaussian_only"]
    ronly = [c for c in rw if c["cross_view"] == "raw_only"]
    for pts, lab, col, mk, sz in [(stable, f"Agreed, stable d≤0.5 px ({len(stable)})", BLUE, "o", 16),
                                  (unstable, f"Agreed, unstable d>0.5 px ({len(unstable)})", YELLOW, "s", 18),
                                  (ronly, f"Raw-only ({len(ronly)})", MAGENTA, "^", 34),
                                  (gonly, f"Gaussian-only ({len(gonly)})", AQUA, "D", 30)]:
        if pts:
            ax.scatter([float(p["x"]) for p in pts], [float(p["y"]) for p in pts], s=sz, c=col, marker=mk,
                       edgecolors="black", linewidths=0.4, label=lab)
        else:
            ax.scatter([], [], s=sz, c=col, marker=mk, edgecolors="black", linewidths=0.4, label=lab)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=False, fontsize=7.5)
    ax.set_title(f"{title}\nRaw image + cross-view flags (inference-time)\n"
                 f"agreement={float(ex['agreement']):.3f}, combined={float(ex['combined']):.3f}, "
                 f"official(G)={float(ex['official_gaussian']):.3f}", loc="left", fontsize=8.5, color=INK)
    # right: evaluation-only TP/FP/FN of the final method on the Gaussian-enhanced image
    ax = axes[row, 1]
    show(ax, gimg)
    tp = [c for c in g if c["is_tp"] == "True"]; fp = [c for c in g if c["is_tp"] == "False"]
    ax.scatter(truth[:, 0], truth[:, 1], s=60, facecolors="none", edgecolors=AQUA, linewidths=1.0, label="Reference column")
    ax.scatter([float(p["x"]) for p in tp], [float(p["y"]) for p in tp], s=10, c=BLUE, marker="o",
               edgecolors="white", linewidths=0.3, label=f"TP ({len(tp)})")
    ax.scatter([float(p["x"]) for p in fp], [float(p["y"]) for p in fp], s=44, c=ORANGE, marker="X",
               edgecolors="black", linewidths=0.4, label=f"FP ({len(fp)})")
    shared = sum(1 for c in rw if c["cross_view"] == "matched" and c["is_tp"] == "False" and c.get("partner_is_tp") == "False")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, frameon=False, fontsize=7.5)
    ax.set_title(f"Gaussian-enhanced image + final predictions (evaluation-only)\n"
                 f"F1={float(ex['final_f1']):.3f}, FN={ex['final_fn']}, mean err={float(ex['final_mean_error_px']):.3f} px; "
                 f"FPs shared by both views: {shared}", loc="left", fontsize=8.5, color=INK)
fig.suptitle("Figure 3. Spatial reliability: disagreement flags (left) vs reference-based errors (right)",
             x=0.01, ha="left", fontsize=10.5, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.985))
save(fig, "fig3_spatial_reliability")
(FIG / "fig3_examples.json").write_text(json.dumps({t: e["image_id"] for _, e, t in examples}, indent=2) + "\n")
print(json.dumps({t: e["image_id"] for _, e, t in examples}, indent=2))
