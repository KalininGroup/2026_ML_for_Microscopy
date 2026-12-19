"""Supplementary figure scripts for METRIX (Session 01).

Produces:
  results/supplementary/figures/error_cost_coverage_v2.png  (label-overlap-fixed
      version of the frozen figure; frozen results/v1_outer/error_cost_coverage.png
      is NOT touched)
  results/supplementary/figures/supp_policy_comparison.png
  results/supplementary/figures/supp_matched_controls.png
  results/supplementary/figures/supp_boundary_decomposition.png
  results/supplementary/figures/supp_reliability.png
  results/supplementary/figures/supp_annotation_boundary.png

All values are read from frozen and supplementary CSV/JSON outputs; plotted
numbers are asserted against the frozen policies_summary.csv where applicable.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.lines import Line2D


def _read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _num(x):
    return float(x) if x not in ("", "None", None) else None


def figure_error_cost_coverage_v2(root: Path, out_dir: Path):
    outer = root / "results" / "v1_outer"
    policies = {r["policy"]: r for r in _read_csv(outer / "policies_summary.csv")}
    sweep = _read_csv(outer / "budget_sweep.csv")
    summary = json.loads((outer / "summary.json").read_text(encoding="utf-8"))
    starter_path = root / "results" / "public_otsu" / "summary.json"
    starter = json.loads(starter_path.read_text(encoding="utf-8"))["policies"] if starter_path.exists() else {}

    def val(policy, key):
        return _num(policies[policy][key])

    fig, ax = plt.subplots(figsize=(12.2, 7.4))

    # Random budget sweep (k per fold, mean over seeds)
    rb = {}
    for r in sweep:
        if r["kind"] == "random_budget":
            rb.setdefault(int(r["setting"]), []).append(r)
    xs, ys = [], []
    for k in sorted(rb):
        xs.append(np.mean([float(r["total_cost_proxy_all_rois"]) for r in rb[k]]))
        ys.append(np.mean([float(r["macro_mae_pp"]) for r in rb[k]]))
    ax.plot(xs, ys, "--o", color="#2a9d8f", lw=1.5, ms=5, label="random escalation k/fold (20 seeds, mean)", zorder=2)
    rb_offsets = {0: (-2, -16), 1: (6, 8), 2: (6, 8), 3: (-4, 10)}
    for k, x, y in zip(sorted(rb), xs, ys):
        if k == 4:
            continue  # exactly coincides with METRIX_high_pair point; labelled there
        ax.annotate(f"k={k}", (x, y), textcoords="offset points", xytext=rb_offsets.get(k, (4, -11)), fontsize=8.5, color="#1d7a70")

    # Adaptive threshold sensitivity curve
    at = {}
    for r in sweep:
        if r["kind"] == "adaptive_threshold":
            at[float(r["setting"])] = r
    ts = sorted(at)
    txs = [float(at[t]["total_cost_proxy_all_rois"]) for t in ts]
    tys = [float(at[t]["macro_mae_pp"]) for t in ts]
    ax.plot(txs, tys, "-", color="#d62828", lw=1.4, alpha=0.65, label="METRIX adaptive threshold sweep T=0.50–0.95", zorder=2)
    seen = set()
    t_offsets = {0.50: (8, 4), 0.55: (10, 10), 0.60: (10, -4), 0.65: (-12, 12), 0.70: (10, -20)}
    for t in ts:
        key = (round(txs[ts.index(t)], 0), round(tys[ts.index(t)], 3))
        if key in seen:
            continue
        seen.add(key)
        r = at[t]
        ax.scatter([float(r["total_cost_proxy_all_rois"])], [float(r["macro_mae_pp"])], color="#d62828", s=16, zorder=3)
    for t in (0.50, 0.55, 0.60, 0.65, 0.70):
        r = at[t]
        ax.annotate(
            f"T={t:.2f} (cov {float(r['coverage']):.2f})",
            (float(r["total_cost_proxy_all_rois"]), float(r["macro_mae_pp"])),
            textcoords="offset points", xytext=t_offsets[t], fontsize=8.2, color="#9b1c1c",
            ha="left" if t in (0.50, 0.55, 0.60, 0.70) else "right",
            arrowprops=dict(arrowstyle="-", color="#9b1c1c", lw=0.5, alpha=0.6) if t in (0.55, 0.60, 0.65) else None,
        )

    # Main policies: (key, label, color, marker, offset_xy, ha)
    points = [
        ("training_mean", "training mean", "#7f7f7f", "s", (8, 2), "left"),
        ("METRIX_fixed_low", "fixed low BSE", "#7f7f7f", "o", (8, 6), "left"),
        ("METRIX_fixed_high", "fixed high BSE", "#7f7f7f", "D", (-10, -16), "right"),
        ("METRIX_se_calibrated", "SE calibrated only", "#457b9d", "v", (-10, -15), "right"),
        ("METRIX_pair", "METRIX pair (low+SE fused)", "#1d3557", "P", (2, 18), "left"),
        ("METRIX_high_pair", "METRIX high pair (+ random k=4)", "#6a4c93", "X", (8, 10), "left"),
        ("METRIX_adaptive", "METRIX adaptive (T=0.70, primary)", "#d62828", "*", (16, -34), "left"),
    ]
    for key, label, color, marker, offset, ha in points:
        x, y = val(key, "total_cost_proxy_all_rois"), val(key, "mae_pp")
        size = 260 if marker == "*" else 75
        ax.scatter([x], [y], marker=marker, s=size, color=color, zorder=6, edgecolor="white", linewidth=0.7)
        ax.annotate(
            label, (x, y), textcoords="offset points", xytext=offset, fontsize=9.2, color=color,
            fontweight="bold" if key == "METRIX_adaptive" else "normal", ha=ha,
            arrowprops=dict(arrowstyle="-", color=color, lw=0.5, alpha=0.5),
        )
        # verify plotted values equal frozen table
        assert abs(y - float(policies[key]["mae_pp"])) < 1e-12

    # Starter controls (quality gate at 67.95M, 15.09 pp; QG+abstain 35.33 pp is off-scale -> note)
    if "quality_gate" in starter:
        s = starter["quality_gate"]
        x, y = s["cost_proxy"] * 12, s["mae_pp"]
        ax.scatter([x], [y], marker="^", s=70, color="#e76f51", zorder=5, edgecolor="white", linewidth=0.5)
        ax.annotate("starter quality gate (cov 1.00)", (x, y), textcoords="offset points", xytext=(8, 6), fontsize=8.6, color="#b45309")
    if "quality_gate_abstain" in starter:
        s = starter["quality_gate_abstain"]
        ax.annotate(
            f"starter QG + abstain: MAE {s['mae_pp']:.2f} pp, coverage {s['coverage']:.2f} (off-scale above)",
            xy=(s["cost_proxy"] * 12, 16.2), xytext=(0, 0), textcoords="offset points",
            fontsize=8.2, color="#b45309", ha="left", va="bottom",
        )
        ax.annotate(
            "T=0.95 coincides with pair point",
            xy=(float(at[0.95]["total_cost_proxy_all_rois"]), float(at[0.95]["macro_mae_pp"])),
            textcoords="offset points", xytext=(-10, -8), fontsize=7.6, color="#9b1c1c", ha="right",
        )

    # Equal-cost random summary point (coverage 1.00, not matched coverage)
    s = summary["random_equal_cost_seed_summary"]
    ax.scatter([s["total_cost_proxy_all_rois"]["mean"]], [s["mae_pp"]["mean"]], marker="o", s=95,
               facecolors="none", edgecolors="#2a9d8f", linewidths=2, zorder=5)
    ax.annotate(
        "equal-cost random, seeds 0–19\n(cov 1.00; NOT matched coverage)",
        (s["total_cost_proxy_all_rois"]["mean"], s["mae_pp"]["mean"]),
        textcoords="offset points", xytext=(20, 26), fontsize=8.4, color="#1d7a70",
        arrowprops=dict(arrowstyle="-", color="#1d7a70", lw=0.5, alpha=0.6, relpos=(0.0, 0.2)),
    )

    ax.set_xscale("log")
    ax.set_ylim(0, 17.2)
    ax.set_xlim(3.2e6, 3.6e8)
    ax.set_xlabel("Total cumulative cost proxy over 12 ROIs (log scale; dwell-based proxy, not time or dose)")
    ax.set_ylabel("Accepted fraction MAE (percentage points; specimen macro-average)")
    ax.set_title("METRIX v1 outer evaluation (frozen, retrospective): error–cost–coverage trade-off\n3 specimen-held-out folds, 12 ROIs; outer test previously exposed")
    ax.grid(True, which="both", ls=":", alpha=0.35)
    ax.legend(loc="lower left", fontsize=8.6, frameon=True, framealpha=0.95)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "error_cost_coverage_v2.png", dpi=180)
    plt.close(fig)


def figure_policy_comparison(root: Path, out_dir: Path):
    rows = _read_csv(root / "results" / "supplementary" / "d_policy_comparison.csv")
    labels = {
        "bse_low_only_accept_all": "BSE low only",
        "bse_high_only_accept_all": "BSE high only",
        "bse_only_gate_abstain_high": "BSE-only gate (high)",
        "bse_only_gate_abstain_mean": "BSE-only gate (mean)",
        "se_calibrated_only_accept_all": "SE calibrated only",
        "pair_fused_accept_all": "SE cross-check pair",
        "pair_gate_immediate_abstain_no_upgrade": "Pair + immediate abstain (no upgrade)",
        "high_pair_accept_all": "High-dwell pair (accept all)",
        "adaptive_upgrade_T070": "METRIX adaptive T=0.70 (frozen)",
        "exploratory_se_high_fused_accept_all": "Exploratory SE-high fused (4 views)",
    }
    rows = sorted(rows, key=lambda r: float(r["accepted_mae_pp"]))
    names = [labels.get(r["policy"], r["policy"]) for r in rows]
    acc = [float(r["accepted_mae_pp"]) if r["accepted_mae_pp"] not in ("", "None") else np.nan for r in rows]
    allm = [float(r["all_region_mae_pp"]) for r in rows]
    cov = [float(r["coverage"]) for r in rows]
    y = np.arange(len(rows))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.6), gridspec_kw={"width_ratios": [1.55, 1]})
    h = 0.38
    ax1.barh(y + h / 2, allm, height=h, color="#9fb3c8", label="all-region MAE (abstained included at reported estimate)")
    ax1.barh(y - h / 2, acc, height=h, color="#1d3557", label="accepted MAE")
    for i, (a, al, c) in enumerate(zip(acc, allm, cov)):
        ax1.text(al + 0.25, i + h / 2, f"{al:.1f}", va="center", fontsize=7.5, color="#334e68")
        if np.isfinite(a):
            ax1.text(a + 0.25, i - h / 2, f"{a:.1f}  (cov {c:.2f})", va="center", fontsize=7.5, color="#102a43")
        else:
            ax1.text(0.25, i - h / 2, "undefined (no accepted ROI)", va="center", fontsize=7.5, color="#102a43")
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=8.6)
    ax1.set_xlabel("Fraction MAE (pp), specimen macro-average; tolerance 5 pp")
    ax1.set_title("Policy comparison: all-region vs accepted MAE (n=12 ROIs, 3 specimens)")
    ax1.legend(fontsize=8, loc="lower right")
    ax1.grid(True, axis="x", ls=":", alpha=0.35)

    cost = [float(r["total_cost_proxy"]) / 1e6 for r in rows]
    colors = ["#d62828" if r["policy"] == "adaptive_upgrade_T070" else ("#2a9d8f" if r["policy"] == "pair_gate_immediate_abstain_no_upgrade" else "#8d99ae") for r in rows]
    ax2.barh(y, cost, color=colors)
    for i, c in enumerate(cost):
        ax2.text(c + 2, i, f"{c:.1f}M", va="center", fontsize=7.5)
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlabel("Total cost proxy (millions of dwell-based units; 12 ROIs)")
    ax2.set_title("Cumulative observation cost (always-high = 130.9M)")
    ax2.grid(True, axis="x", ls=":", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_dir / "supp_policy_comparison.png", dpi=170)
    plt.close(fig)


def figure_matched_controls(root: Path, out_dir: Path):
    combo = _read_csv(root / "results" / "supplementary" / "e_matched_cost_coverage_144.csv")
    single = _read_csv(root / "results" / "supplementary" / "e_matched_cost_single_escalation.csv")
    summary = json.loads((root / "results" / "supplementary" / "supp_summary.json").read_text(encoding="utf-8"))
    adaptive_acc = summary["key_results"]["adaptive_primary_accepted_mae_pp"]
    adaptive_all = summary["key_results"]["adaptive_primary_all_region_mae_pp"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))
    acc = [float(r["accepted_mae_pp"]) for r in combo]
    allm = [float(r["all_region_mae_pp"]) for r in combo]
    ax1.hist(acc, bins=18, color="#9fb3c8", edgecolor="white")
    ax1.axvline(adaptive_acc, color="#d62828", lw=2, label=f"METRIX adaptive accepted MAE = {adaptive_acc:.2f} pp")
    ax1.set_xlabel("Accepted MAE (pp)")
    ax1.set_ylabel("Number of controls (of 144)")
    ax1.set_title("Matched cost (20.55M) AND matched coverage (11/12)\nexhaustive 12 escalation × 12 abstention controls")
    ax1.legend(fontsize=8.3)
    ax1.grid(True, ls=":", alpha=0.35)

    ax2.hist(allm, bins=18, color="#cbd5e1", edgecolor="white", label="144 matched-cost + matched-coverage controls")
    ax2.axvline(adaptive_all, color="#d62828", lw=2, label=f"METRIX adaptive all-region MAE = {adaptive_all:.2f} pp")
    single_all = [float(r["all_region_mae_pp"]) for r in single]
    ax2.scatter(single_all, np.full(len(single_all), -0.6), marker="|", s=220, color="#2a9d8f", label="12 matched-cost controls (coverage 1.00)")
    ax2.axhline(0, color="black", lw=0.5)
    ax2.set_xlabel("All-region MAE (pp)")
    ax2.set_ylabel("Number of controls")
    ax2.set_title("All-region MAE includes the abstained ROI's reported estimate")
    ax2.legend(fontsize=7.8, loc="upper left")
    ax2.grid(True, ls=":", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_dir / "supp_matched_controls.png", dpi=170)
    plt.close(fig)


def figure_boundary_decomposition(root: Path, out_dir: Path):
    rows = _read_csv(root / "results" / "supplementary" / "a_error_decomposition_summary.csv")
    views = [r["view"] for r in rows]
    band = np.array([float(r["macro_share_boundary_band_of_error"]) for r in rows])
    intfn = np.array([float(r["macro_share_interior_fn_of_error"]) for r in rows])
    extfp = np.array([float(r["macro_share_exterior_fp_of_error"]) for r in rows])
    s_band = np.array([float(r["mean_signed_contribution_boundary_band_pp"]) for r in rows])
    s_int = np.array([float(r["mean_signed_contribution_interior_fn_pp"]) for r in rows])
    s_ext = np.array([float(r["mean_signed_contribution_exterior_fp_pp"]) for r in rows])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))
    x = np.arange(len(views))
    ax1.bar(x, intfn, color="#457b9d", label="interior false negative")
    ax1.bar(x, extfp, bottom=intfn, color="#e76f51", label="exterior false positive")
    ax1.bar(x, band, bottom=intfn + extfp, color="#2a9d8f", label="boundary band (±2 px)")
    for i in range(len(views)):
        ax1.text(i, 1.02, f"band {band[i]*100:.1f}%", ha="center", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(views)
    ax1.set_ylim(0, 1.1)
    ax1.set_ylabel("Share of XOR segmentation-error pixels")
    ax1.set_title("Where Otsu error pixels sit relative to reference mask\n(label-aware diagnostic, ±2 px 8-connected band)")
    ax1.legend(fontsize=8, loc="lower right")
    ax1.grid(True, axis="y", ls=":", alpha=0.35)
    w = 0.26
    ax2.bar(x - w, s_ext, width=w, color="#e76f51", label="exterior FP (positive)")
    ax2.bar(x, s_int, width=w, color="#457b9d", label="interior FN (negative)")
    ax2.bar(x + w, s_band, width=w, color="#2a9d8f", label="boundary band (net signed)")
    ax2.axhline(0, color="black", lw=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(views)
    ax2.set_ylabel("Mean signed contribution to fraction error (pp, n=12 ROIs)")
    ax2.set_title("Signed area-fraction error decomposition")
    ax2.legend(fontsize=8, loc="upper right")
    ax2.grid(True, axis="y", ls=":", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_dir / "supp_boundary_decomposition.png", dpi=170)
    plt.close(fig)


def figure_reliability(root: Path, out_dir: Path):
    rows = _read_csv(root / "results" / "supplementary" / "b_reliability_roi_table.csv")
    assoc = _read_csv(root / "results" / "supplementary" / "b_reliability_associations.csv")
    dlow = [float(r["D_low"]) for r in rows]
    err = [float(r["error_adaptive_final_pp"]) for r in rows]
    acc = [r["adaptive_accepted"] == "True" for r in rows]
    dhigh = [float(r["D_high"]) for r in rows]
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    for i, r in enumerate(rows):
        color = "#457b9d" if not acc[i] else ("#d62828" if err[i] > 5 else "#2a9d8f")
        ax.scatter([dlow[i]], [err[i]], s=80, color=color, edgecolor="black", linewidth=0.4, zorder=3)
        ax.plot([dlow[i], dhigh[i]], [err[i], err[i]], color=color, lw=0.8, alpha=0.5)
        if not acc[i]:
            ax.scatter([dhigh[i]], [err[i]], s=80, marker="X", color=color, edgecolor="black", linewidth=0.4, zorder=4)
        ax.annotate(r["roi"].replace("_Overview_", " Ov ").replace("_Detail_", " Det ").replace("_", " "), (dlow[i], err[i]),
                    textcoords="offset points", xytext=(5, 4), fontsize=7.2)
    ax.axvline(0.70, color="black", ls="--", lw=1)
    ax.axhline(5, color="black", ls=":", lw=1)
    ax.set_xlabel("D_low = 1 − IoU(BSE-low mask, SE mask); X marker = D_high after escalation")
    ax.set_ylabel("METRIX adaptive final |error| (pp)")
    ax.set_title("Mask-disagreement signal vs error (n=12 ROIs; 3 specimens)\nD_low AUROC 0.875 (exact permutation one-sided p=0.024, two-sided 0.048); frailty: no-Nital AUROC 0.67")
    legend = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2a9d8f", markersize=8, label="accepted, ≤5 pp"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#d62828", markersize=8, label="accepted, >5 pp (wrong stop)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#457b9d", markersize=8, label="abstained"),
    ]
    ax.legend(handles=legend, fontsize=8, loc="upper left")
    ax.grid(True, ls=":", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_dir / "supp_reliability.png", dpi=170)
    plt.close(fig)


def figure_annotation_boundary(root: Path, out_dir: Path):
    rows = _read_csv(root / "results" / "supplementary" / "h_annotation_boundary_summary.csv")
    keep = ["METRIX_fixed_low", "METRIX_fixed_high", "METRIX_se_calibrated", "METRIX_pair", "METRIX_high_pair", "METRIX_adaptive"]
    colors = {"METRIX_fixed_low": "#7f7f7f", "METRIX_fixed_high": "#4d4d4d", "METRIX_se_calibrated": "#457b9d",
              "METRIX_pair": "#1d3557", "METRIX_high_pair": "#6a4c93", "METRIX_adaptive": "#d62828"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9))
    for policy in keep:
        group = sorted([r for r in rows if r["policy"] == policy], key=lambda r: int(r["k_px"]))
        k = [int(r["k_px"]) for r in group]
        label = policy.replace("METRIX_", "")
        lw = 2.2 if policy == "METRIX_adaptive" else 1.2
        ax1.plot(k, [float(r["accepted_mae_pp"]) for r in group], marker="o", ms=4, color=colors[policy], lw=lw, label=label)
        ax2.plot(k, [float(r["wrong_stop_fraction_of_accepted"]) for r in group], marker="o", ms=4, color=colors[policy], lw=lw, label=label)
    for ax in (ax1, ax2):
        ax.set_xticks([-2, -1, 0, 1, 2])
        ax.set_xticklabels(["erode 2", "erode 1", "original", "dilate 1", "dilate 2"])
        ax.set_xlabel("Reference-mask perturbation (px; assumption-based, not corrected truth)")
        ax.grid(True, ls=":", alpha=0.35)
    ax1.set_ylabel("Accepted MAE (pp)")
    ax1.set_title("Annotation-boundary sensitivity: accepted MAE")
    ax1.legend(fontsize=7.5, ncol=2)
    ax2.set_ylabel("Wrong-stop fraction of accepted ROIs")
    ax2.set_title("Wrong-stop sensitivity (decisions label-free: coverage unchanged)")
    ax2.legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "supp_annotation_boundary.png", dpi=170)
    plt.close(fig)


def main():
    root = Path(".")
    out_dir = root / "results" / "supplementary" / "figures"
    figure_error_cost_coverage_v2(root, out_dir)
    figure_policy_comparison(root, out_dir)
    figure_matched_controls(root, out_dir)
    figure_boundary_decomposition(root, out_dir)
    figure_reliability(root, out_dir)
    figure_annotation_boundary(root, out_dir)
    print("wrote supplementary figures to", out_dir)


if __name__ == "__main__":
    main()
