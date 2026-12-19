"""Generate the three curated figures for A2 (vector SVG + 300-DPI PNG).

Strictly separates populations:
  - Fig 1 & Fig 3: Reserved training diagnostics training(480..719), n=240
    (run ffc969f17432455ab24ece45750d55a1; fit ref a64fb4df82064b1fb4b32b02b622c7fd).
  - Fig 2: Canonical synthetic tuning split, n=60 (Looks 1-9 at revision ae02e0cf).
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def save_both(fig, out_dir: Path, stem: str):
    for ext in ("svg", "png"):
        path = out_dir / f"{stem}.{ext}"
        fig.savefig(path, dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def make_fig1(diag: dict, out_dir: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.12, 1.05]})
    ks = [1, 2, 3, 5, 10]
    x = np.arange(len(ks))
    by_k = diag["oracle"]["by_k"]

    exact_rec = [100.0 * by_k[str(k)]["exact_recall"] for k in ks]
    near_rec = [100.0 * by_k[str(k)]["near_recall"] for k in ks]
    w_near_rec = [100.0 * by_k[str(k)]["weighted_near_oracle"] for k in ks]

    # Panel A: Oracle recall vs K
    ax1.plot(x, near_rec, "o-", color="#1b6ca8", lw=2.2, ms=6.5, label="Nominal near-hit in top-K (pooled)")
    ax1.plot(x, w_near_rec, "s-", color="#009e73", lw=2.2, ms=6.0, label="Weighted near-hit oracle S (1:2:3)")
    ax1.plot(x, exact_rec, "^-", color="#d95f02", lw=2.0, ms=6.0, label="Exact generating template in top-K")

    # Clean non-overlapping offsets for each point
    wn_offsets = [(-2, -13), (0, -13), (0, -13), (-16, -2), (-22, -1)]
    ex_offsets = [(2, -14), (0, -14), (0, -14), (0, -14), (0, -15)]
    for xi, nr, wn, ex, woff, eoff in zip(x, near_rec, w_near_rec, exact_rec, wn_offsets, ex_offsets):
        ax1.annotate(f"{nr:.1f}%", (xi, nr), xytext=(0, 7), textcoords="offset points",
                     ha="center", va="bottom", fontsize=7.8, color="#1b6ca8", fontweight="bold")
        ax1.annotate(f"{wn:.1f}%", (xi, wn), xytext=woff, textcoords="offset points",
                     ha="center", va="top", fontsize=7.6, color="#007a5a", fontweight="bold")
        ax1.annotate(f"{ex:.1f}%", (xi, ex), xytext=eoff, textcoords="offset points",
                     ha="center", va="top", fontsize=7.6, color="#c04f00")

    vm = diag["variant_metrics"]
    for label, val, ls, col in [
        ("Realized window86 S (87.1%)", 100 * vm["window86"]["overall"], ":", "#6a3d9a"),
        ("Realized window5 S (85.8%)", 100 * vm["window5"]["overall"], "--", "#333333"),
        ("Realized window2 S (84.6%)", 100 * vm["window2"]["overall"], "-.", "#7f7f7f"),
    ]:
        ax1.axhline(val, ls=ls, lw=1.2, color=col, alpha=0.85, label=label)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"K={k}" for k in ks])
    ax1.set_xlim(-0.35, 4.35)
    ax1.set_ylim(67.5, 103.5)
    ax1.set_ylabel("Recall / Weighted near-hit rate (%)")
    ax1.set_xlabel("Candidate pool size K (official Pearson ranking)")
    ax1.set_title("A. Oracle Top-K Recall vs Realized Weighted S")
    ax1.grid(axis="y", ls=":", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.4)
    ax1.text(0.02, 0.02, "Oracle bounds selection from top-K templates\nonly; not off-grid means or 86-action decisions.",
             transform=ax1.transAxes, fontsize=7.2, color="#444444",
             bbox=dict(boxstyle="round,pad=0.28", fc="#f7f7f7", ec="#cccccc", lw=0.7))

    # Panel B: Recoverable top-1 near misses by level & distortion profile
    groups = [
        ("Easy\n(2)", "level", "easy"),
        ("Medium\n(6)", "level", "medium"),
        ("Hard\n(21)", "level", "hard"),
        ("Miscalib.\n(16)", "profile", "miscalibrated"),
        ("Mixed\n(13)", "profile", "mixed"),
        ("Noisy-tip\n(0)", "profile", "noisy-tip"),
        ("Warm-br.\n(0)", "profile", "warm-broad"),
    ]
    gx = np.arange(len(groups))
    k_show = [2, 3, 5, 10]
    k_colors = ["#a6cee3", "#5fa2ce", "#1f78b4", "#08306b"]
    width = 0.19

    totals = []
    for _, kind, key in groups:
        sub = by_k["5"]["by_level"][key] if kind == "level" else by_k["5"]["by_profile"][key]
        totals.append(sub["top1_near_misses"])
    ax2.bar(gx, totals, width=0.82, color="#f2f2f2", edgecolor="#888888", lw=0.9,
            linestyle="--", label="Total top-1 near misses (n=29)", zorder=1)

    for ki, (k, col) in enumerate(zip(k_show, k_colors)):
        vals = []
        for _, kind, key in groups:
            sub = by_k[str(k)]["by_level"][key] if kind == "level" else by_k[str(k)]["by_profile"][key]
            vals.append(sub["recoverable_near_misses"])
        pos = gx + (ki - 1.5) * width
        ax2.bar(pos, vals, width=width, color=col, edgecolor="white", lw=0.5,
                label=f"Recoverable in top-{k}", zorder=2)
        if k == 5:
            for xi_g, v, tot in zip(gx, vals, totals):
                if tot > 0:
                    ax2.text(xi_g, tot + 0.45, f"top-5:\n{v}/{tot}",
                             ha="center", va="bottom", fontsize=7.2, color="#08306b", fontweight="bold")

    ax2.axvline(2.5, color="#555555", ls=":", lw=1.0)
    ax2.text(1.0, 25.3, "By Difficulty Level", ha="center", fontsize=8.4, fontweight="bold", color="#333333")
    ax2.text(4.5, 25.3, "By Distortion Profile", ha="center", fontsize=8.4, fontweight="bold", color="#333333")
    ax2.set_xticks(gx)
    ax2.set_xticklabels([g[0] for g in groups], fontsize=8.0)
    ax2.set_ylim(0, 27.2)
    ax2.set_ylabel("Count of top-1 nominal near-hit misses")
    ax2.set_xlabel("Subgroup (total top-1 nominal near misses in parentheses)")
    ax2.set_title("B. Recoverable Top-1 Near Misses (20/29 in Top-5)")
    ax2.grid(axis="y", ls=":", alpha=0.45)
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.72), frameon=True, framealpha=0.94, fontsize=7.5)

    fig.suptitle(
        "Figure 1 — Reserved Training Diagnostics (training 480–719, n = 240, 80/level, 82/86 triples; run ffc969f1)",
        fontsize=11.0, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    save_both(fig, out_dir, "fig1_oracle_recall_vs_k")


def make_fig2(summary: dict, out_dir: Path):
    rows = summary["tuning_matrix"]
    a2_rows = rows[1:]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2), gridspec_kw={"width_ratios": [1.12, 1.08]})

    # Panel A: Weighted S difference (pp vs baseline/official)
    y = np.arange(len(a2_rows))[::-1]
    labels = [f"L{r['look']}: {r['spec'].split('/')[1]}" for r in a2_rows]
    diffs = [r["diff_vs_baseline_pp"] for r in a2_rows]
    colors, edges = [], []
    for r in a2_rows:
        sp = r["spec"]
        if sp == "a2/window2":
            colors.append("#009e73"); edges.append("#004d38")
        elif sp == "a2/window5":
            colors.append("#1b6ca8"); edges.append("#0b3556")
        elif sp in ("a2/window3", "a2/window86", "a2/profile5"):
            colors.append("#5fa2ce"); edges.append("#1b6ca8")
        elif sp == "a2/vote5":
            colors.append("#e69f00"); edges.append("#996600")
        else:
            colors.append("#cc5544"); edges.append("#7a2218")

    ax1.barh(y, diffs, height=0.60, color=colors, edgecolor=edges, lw=1.2)
    ax1.axvline(0.0, color="#222222", lw=1.2)
    ax1.axvline(2.5, color="#009e73", ls="--", lw=1.0, alpha=0.7)
    ax1.text(2.5, 7.62, "+2.50 pp (1 hard case)", fontsize=7.6, color="#006b4f",
             ha="center", va="bottom", fontweight="bold")

    for yi, d, r in zip(y, diffs, a2_rows):
        ex = r["pooled_exact_count"]
        if r["spec"] == "a2/window2":
            tag = " [Finalist #1: 46/60 ex]"
        elif r["spec"] == "a2/window5":
            tag = " [H1 primary: 37/60 ex]"
        else:
            tag = f" [{ex}/60 ex]"
        bold = r["spec"] in ("a2/window2", "a2/window5")
        if d >= 0:
            ax1.text(d + 0.35, yi, f"{d:+.2f} pp{tag}", va="center", ha="left",
                     fontsize=7.8, fontweight="bold" if bold else "normal")
        else:
            ax1.text(d + 0.45, yi, f"{d:+.2f} pp{tag}", va="center", ha="left",
                     fontsize=7.8, color="white", fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlim(-17.0, 14.5)
    ax1.set_ylim(-0.7, 8.15)
    ax1.set_xlabel("Weighted near-hit difference ΔS vs baseline/official (pp)")
    ax1.set_title("A. Tuning ΔS vs Baseline (S = 0.8250; Looks 2–9)")
    ax1.grid(axis="x", ls=":", alpha=0.45)

    # Put note neatly inside the completely empty lower-left region (x < 0, y in [0, 4])
    ax1.text(-16.4, 0.0,
             "Paired tuning CI unavailable\n"
             "(aggregates only; no label\n"
             "reconstruction).\n\n"
             "Deterministic finalist:\n"
             "a2/window2 (46/60 exact >\n"
             "45, 37, 22). Distinct from\n"
             "H1; exploratory until 240-\n"
             "map lead holdout check.",
             fontsize=7.2, color="#333333", va="bottom", ha="left",
             bbox=dict(boxstyle="round,pad=0.35", fc="#f7f7f7", ec="#cccccc", lw=0.7))

    # Panel B: Per-level near-hit rates + pooled exact-hit rate across all 9 tuning specs
    all_labels = [r["spec"].split("/")[1] if r["spec"] != "baseline/official" else "baseline" for r in rows]
    x = np.arange(len(rows))
    w = 0.20
    easy_nr = [100 * r["by_level"]["easy"]["near"] for r in rows]
    med_nr = [100 * r["by_level"]["medium"]["near"] for r in rows]
    hard_nr = [100 * r["by_level"]["hard"]["near"] for r in rows]
    ex_rate = [100 * r["pooled_exact_rate"] for r in rows]

    ax2.bar(x - 1.5 * w, easy_nr, width=w, color="#a6cee3", edgecolor="white", label="Easy near (n=20)")
    ax2.bar(x - 0.5 * w, med_nr, width=w, color="#1f78b4", edgecolor="white", label="Medium near (n=20)")
    ax2.bar(x + 0.5 * w, hard_nr, width=w, color="#08306b", edgecolor="white", label="Hard near (n=20)")
    ax2.bar(x + 1.5 * w, ex_rate, width=w, color="#e69f00", edgecolor="#7a5200", lw=0.6, hatch="//", label="Pooled exact (n=60)")

    for xi, r in zip(x, rows):
        ax2.text(xi + 1.5 * w, 100 * r["pooled_exact_rate"] + 1.6, f"{r['pooled_exact_count']}",
                 ha="center", va="bottom", fontsize=7.3, color="#7a5200", fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(all_labels, rotation=28, ha="right", fontsize=8.1)
    ax2.set_ylim(0, 117)
    ax2.set_ylabel("Hit rate (%) [exact count annotated /60]")
    ax2.set_title("B. Per-Level Near Hits vs Pooled Exact Recovery")
    ax2.grid(axis="y", ls=":", alpha=0.45)
    ax2.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.94, fontsize=7.5)

    fig.suptitle(
        "Figure 2 — Canonical Synthetic Tuning Matrix (tune, n = 60, 20/level; rev ae02e0cf; inputs 569d37a6)",
        fontsize=11.0, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    save_both(fig, out_dir, "fig2_tuning_score_differences")


def make_fig3(diag: dict, out_dir: Path):
    fig = plt.figure(figsize=(13.0, 6.4))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.12, 1.0], height_ratios=[1.35, 0.78], hspace=0.44, wspace=0.28)

    # Panel A (top-left): Reliability diagram in 5 equal-width bins
    ax_rel = fig.add_subplot(gs[0, 0])
    ax_cnt = fig.add_subplot(gs[1, 0], sharex=ax_rel)

    u_w5 = diag["uncertainty_by_variant"]["window5"]
    u_p5 = diag["uncertainty_by_variant"]["profile5"]
    p_ref = u_w5["primary_fit_ref_p"]

    ax_rel.plot([0, 1], [0, 1], "--", color="#666666", lw=1.1, label="Perfect calibration (y = x)")
    ax_rel.axhline(p_ref, ls=":", color="#888888", lw=1.2,
                   label=f"Fit constant ref ({p_ref:.3f}; Brier {u_w5['brier_vs_primary_fit_ref']['mean_y']:.4f})")

    for name, u, col, marker, dx in [
        (f"window5 (Brier {u_w5['brier_score']:.4f}, Δ={u_w5['brier_vs_primary_fit_ref']['diff']:+.4f})", u_w5, "#1b6ca8", "o", -0.012),
        (f"profile5 (Brier {u_p5['brier_score']:.4f}, Δ={u_p5['brier_vs_primary_fit_ref']['diff']:+.4f})", u_p5, "#d95f02", "s", +0.012),
    ]:
        xs, ys, yerr_lo, yerr_hi = [], [], [], []
        for b in u["reliability_5bins"]:
            if b["count"] > 0:
                k_hits = round(b["near_hit_rate"] * b["count"])
                lo, hi = wilson_ci(k_hits, b["count"])
                xs.append(b["mean_conf"] + dx)
                ys.append(b["near_hit_rate"])
                yerr_lo.append(b["near_hit_rate"] - lo)
                yerr_hi.append(hi - b["near_hit_rate"])
        ax_rel.errorbar(xs, ys, yerr=[yerr_lo, yerr_hi], fmt=marker + "-", color=col,
                        lw=1.8, ms=6.0, capsize=3.0, label=name)

    ax_rel.annotate("10/186 high-conf misses\n(7 miscalib., 3 mixed;\n0 noisy-tip / warm-broad)",
                    xy=(0.931, 0.946), xytext=(0.03, 0.80),
                    arrowprops=dict(arrowstyle="->", color="#7a2218", lw=1.0, connectionstyle="arc3,rad=-0.12"),
                    fontsize=7.4, color="#7a2218",
                    bbox=dict(boxstyle="round,pad=0.28", fc="#fff5f5", ec="#d99b9b", lw=0.7))

    ax_rel.set_xlim(-0.02, 1.03)
    ax_rel.set_ylim(-0.03, 1.06)
    ax_rel.set_ylabel("Empirical nominal near-hit rate (Wilson 95% CI)")
    ax_rel.set_title("A. Near-Hit Confidence Reliability (5 Equal-Width Bins)")
    ax_rel.grid(ls=":", alpha=0.45)
    ax_rel.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.3)
    plt.setp(ax_rel.get_xticklabels(), visible=False)

    # Bottom-left: Bin counts histogram strip
    centers = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    w5_cnt = [b["count"] for b in u_w5["reliability_5bins"]]
    p5_cnt = [b["count"] for b in u_p5["reliability_5bins"]]
    bw = 0.068
    b1 = ax_cnt.bar(centers - bw / 2, w5_cnt, width=bw, color="#1b6ca8", alpha=0.85, label="window5 bin count")
    b2 = ax_cnt.bar(centers + bw / 2, p5_cnt, width=bw, color="#d95f02", alpha=0.85, label="profile5 bin count")
    for bar, c in zip(b1, w5_cnt):
        ax_cnt.text(bar.get_x() + bar.get_width() / 2, c + 5, f"{c}", ha="center", va="bottom",
                    fontsize=7.5, color="#1b6ca8", fontweight="bold")
    for bar, c in zip(b2, p5_cnt):
        ax_cnt.text(bar.get_x() + bar.get_width() / 2, c + 5, f"{c}", ha="center", va="bottom",
                    fontsize=7.5, color="#c04f00")
    ax_cnt.axhline(10, color="#777777", ls=":", lw=1.0, label="Sparse bin threshold (n = 10)")
    ax_cnt.set_xticks(centers)
    ax_cnt.set_xticklabels(["[0.0,0.2)", "[0.2,0.4)", "[0.4,0.6)", "[0.6,0.8)", "[0.8,1.0]"])
    ax_cnt.set_ylim(0, 232)
    ax_cnt.set_ylabel("Bin count n_b")
    ax_cnt.set_xlabel("Predicted near-hit confidence c = Σ q_i^(86) H(a, z_i)")
    ax_cnt.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.3)

    # Panel B (top-right): Ratio confusion matrix for window5
    ax_cm = fig.add_subplot(gs[0, 1])
    ratios = ["0.7", "0.8", "0.9"]
    grid_n = {"0.7": 20, "0.8": 42, "0.9": 24}
    cm_dict = diag["ratio_confusion"]["window5"]["matrix_true_by_pred"]
    mat = np.array([[cm_dict[wt][wp] for wp in ratios] for wt in ratios], dtype=float)
    row_pct = 100.0 * mat / mat.sum(axis=1, keepdims=True)
    im = ax_cm.imshow(row_pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(3):
        for j in range(3):
            val = int(mat[i, j])
            pct = row_pct[i, j]
            txt_col = "white" if pct > 55 else "#111111"
            ax_cm.text(j, i, f"{val}\n({pct:.1f}%)", ha="center", va="center",
                       fontsize=8.8, fontweight="bold" if i == j else "normal", color=txt_col)
    ax_cm.set_xticks(range(3))
    ax_cm.set_yticks(range(3))
    ax_cm.set_xticklabels([f"Pred {r}\n(G={grid_n[r]})" for r in ratios])
    ax_cm.set_yticklabels([f"True {r}\n(n={int(mat[i].sum())})" for i, r in enumerate(ratios)])
    ax_cm.set_title(f"B. window5 Ratio Confusion (Acc = {100*diag['ratio_confusion']['window5']['accuracy']:.1f}%, 225/240)")
    cbar = fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
    cbar.set_label("Row share (%)", fontsize=8.0)

    # Panel C (bottom-right): Action-shift decomposition
    ax_sh = fig.add_subplot(gs[1, 1])
    sh_vars = ["window2", "window3", "window5", "profile5", "window86"]
    sx = np.arange(len(sh_vars))
    cp_vals = [diag["shift_decomposition"][v]["n_coverage_preserving"] for v in sh_vars]
    tt_vals = [diag["shift_decomposition"][v]["n_truth_trading"] for v in sh_vars]

    ax_sh.bar(sx, cp_vals, width=0.56, color="#e69f00", edgecolor="#7a5200", lw=0.8,
              label="Coverage-preserving (boundary hedge)")
    ax_sh.bar(sx, tt_vals, bottom=cp_vals, width=0.56, color="#1b6ca8", edgecolor="#0b3556", lw=0.8,
              label="Truth-trading shift")
    for xi, v in zip(sx, sh_vars):
        b = diag["shift_decomposition"][v]["breakdown"]["all"]
        tot = b["n"]
        net_nr = b["near_wins"] - b["near_losses"]
        net_ex = b["exact_gained"] - b["exact_sacrificed"]
        ax_sh.text(xi, tot + 5, f"Δnr {net_nr:+d}\nΔex {net_ex:+d}", ha="center", va="bottom",
                   fontsize=7.4, fontweight="bold", color="#222222")

    ax_sh.set_xticks(sx)
    ax_sh.set_xticklabels(sh_vars, fontsize=8.3)
    ax_sh.set_ylim(0, 198)
    ax_sh.set_ylabel("Changed actions (/240)")
    ax_sh.set_title("C. Shifts vs Top-1: Hedging vs Truth Trading")
    ax_sh.grid(axis="y", ls=":", alpha=0.45)
    ax_sh.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.3)

    fig.suptitle(
        "Figure 3 — Reserved Diagnostics (training 480–719, n = 240; run ffc969f1): Reliability, Ratio Confusion & Shift Mechanism",
        fontsize=10.8, fontweight="bold", y=0.99,
    )
    save_both(fig, out_dir, "fig3_reliability_and_ambiguity")


def main():
    out_dir = Path("figures/curated/a2")
    out_dir.mkdir(parents=True, exist_ok=True)
    diag = json.loads(Path("artifacts/a2/diag_480_719_summary.json").read_text())
    summary = json.loads(Path("results/curated/a2/summary.json").read_text())
    make_fig1(diag, out_dir)
    make_fig2(summary, out_dir)
    make_fig3(diag, out_dir)
    print("Regenerated all 3 polished figures (SVG + PNG) in figures/curated/a2/")


if __name__ == "__main__":
    main()
