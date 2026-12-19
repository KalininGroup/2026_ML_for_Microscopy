"""Additional scientific figures from frozen METRIX v1 outputs and real starter images.

Figures written to results/v1_outer/:
  segmentation_overlays.png       real SEM crops, detector masks, reference contours
  risk_coverage.png               threshold sensitivity + policy operating points
  per_specimen_performance.png    accepted MAE and coverage by held-out specimen
  decision_trace_examples.png     success, correct abstention, and wrong-stop cases

The script re-derives the frozen training-only fold models to recover masks that
run_outer.py did not serialise; every re-derived prediction/decision is asserted
against the frozen rows.csv.  No parameter is fitted on held-out specimens and no
frozen output is overwritten.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

from reliable_sem.core import Dataset
from reliable_sem.v1 import NormalizedStore
from reliable_sem.v1_final import FinalConfig, decide_final, fit_final_v1

ROOT = Path(".")
OUT = ROOT / "results" / "v1_outer"
DATA = ROOT / "data" / "processed"

NAVY = "#1d3557"
TEAL = "#2a9d8f"
RED = "#d62828"
BLUE = "#457b9d"
PURPLE = "#6a4c93"
GOLD = "#e9c46a"
GREY = "#7f7f7f"
ORANGE = "#e76f51"


def read_rows(name):
    with (OUT / name).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def tf(x):
    return x if isinstance(x, bool) else str(x).strip().lower() == "true"


def macro_metrics(rows, tol=5.0):
    specs = sorted({r["specimen"] for r in rows})
    per = {}
    for spec in specs:
        group = [r for r in rows if r["specimen"] == spec]
        acc = [r for r in group if tf(r["accepted"])]
        wrong = sum(float(r["error_pp"]) > tol for r in acc)
        per[spec] = {
            "coverage": len(acc) / len(group),
            "mae": float(np.mean([float(r["error_pp"]) for r in acc])) if acc else None,
            "iou": float(np.mean([float(r["iou"]) for r in acc])) if acc else None,
            "wrong_all": wrong / len(group),
            "wrong_acc": wrong / len(acc) if acc else None,
        }
    def m(key):
        vals = [v[key] for v in per.values() if v[key] is not None]
        return float(np.mean(vals)) if vals else None
    return {
        "per_specimen": per,
        "coverage": m("coverage"),
        "mae": m("mae"),
        "iou": m("iou"),
        "wrong_acc": m("wrong_acc"),
    }


def derive_selected_masks():
    """Re-run the frozen training-only fold estimation to recover masks for four ROIs."""
    selected = {
        "AsCast_Detail_Vilella": "success",
        "Q980_0h_WC_Overview_Nital": "systematic_bias_mild",
        "Q980_9h_AC_Detail_Vilella": "wrong_stop",
        "AsCast_Detail_Nital": "correct_abstention",
    }
    rows = {(r["policy"], r["roi"]): r for r in read_rows("rows.csv")}
    dataset = Dataset(DATA)
    store = NormalizedStore(dataset)
    config = FinalConfig()
    evidence_by_roi = {}
    positions = {r["roi"]: r for r in dataset.regions}
    for held_out, train, test in dataset.folds():
        allowed = {r["roi"] for r in train}
        real_label = dataset.label
        def guarded_label(roi, allowed=allowed, loader=real_label):
            if roi not in allowed:
                raise AssertionError(f"Outer-test label access attempted: {roi}")
            return loader(roi)
        model = fit_final_v1(train, store, guarded_label, config)
        assert held_out not in model.training_specimens
        for region in test:
            roi = region["roi"]
            ev = model.evidence(region, store)
            dec = decide_final(ev, config)
            frozen = rows[("METRIX_adaptive", roi)]
            assert abs(float(frozen["low_pred"]) - ev.low_pred) < 1e-12
            assert abs(float(frozen["se_raw"]) - ev.se_raw) < 1e-12
            assert abs(float(frozen["se_pred"]) - ev.se_pred) < 1e-12
            assert abs(float(frozen["high_pred"]) - ev.high_pred) < 1e-12
            assert abs(float(frozen["mask_risk_low_se"]) - ev.mask_risk_low_se) < 1e-12
            assert abs(float(frozen["mask_risk_high_se"]) - ev.mask_risk_high_se) < 1e-12
            assert abs(float(frozen["prediction_fraction"]) - dec["prediction_fraction"]) < 1e-12
            assert tf(frozen["accepted"]) == bool(dec["accepted"])
            assert frozen["stop_stage"] == dec["stop_stage"]
            assert abs(float(frozen["cost_proxy"]) - float(dec["cost_proxy"])) < 1e-6
            if roi in selected:
                evidence_by_roi[roi] = {
                    "specimen": region["specimen"],
                    "low": store(roi, "bse_low"),
                    "se": store(roi, "se_low"),
                    "high": store(roi, "bse_high") if "bse_high" in dec["requested"] else None,
                    "low_mask": ev.low_mask,
                    "se_mask": ev.se_mask,
                    "high_mask": ev.high_mask if "bse_high" in dec["requested"] else None,
                    "reference": dataset.label(roi),
                    "badge": selected[roi],
                    "frozen": frozen,
                }
    print("re-derived frozen masks/predictions for", len(evidence_by_roi), "ROIs; all matched rows.csv")
    return evidence_by_roi


def fig_overlays(ev):
    order = [
        ("AsCast_Detail_Vilella", "ACCEPTED - accurate stop", TEAL),
        ("Q980_0h_WC_Overview_Nital", "ACCEPTED - wrong stop (17.1 pp)", RED),
        ("Q980_9h_AC_Detail_Vilella", "ACCEPTED - systematic bias (20.9 pp)", RED),
        ("AsCast_Detail_Nital", "ABSTAINED after escalation (40.5 pp withheld)", BLUE),
    ]
    fig, axes = plt.subplots(4, 5, figsize=(16.8, 13.8))
    col_titles = ["BSE low (initial)", "SE low (paired)", "BSE high (only if escalated)",
                  "Mask disagreement map", "Reference annotation"]
    for row_i, (roi, label, color) in enumerate(order):
        d = ev[roi]
        r = d["frozen"]
        err = float(r["error_pp"])
        dlow = float(r["mask_risk_low_se"])
        dhigh = float(r["mask_risk_high_se"])
        cols = axes[row_i]
        cols[0].imshow(d["low"], cmap="gray", vmin=0, vmax=1)
        cols[1].imshow(d["se"], cmap="gray", vmin=0, vmax=1)
        if d["high"] is not None:
            cols[2].imshow(d["high"], cmap="gray", vmin=0, vmax=1)
        else:
            cols[2].set_facecolor("#eef1f6")
            cols[2].text(0.5, 0.5, "not acquired\nD_low = %.3f <= 0.70" % dlow,
                         ha="center", va="center", fontsize=11, color="#33415c", transform=cols[2].transAxes)
            cols[2].set_xticks([]); cols[2].set_yticks([])
        # Categorical pixel agreement map (more legible than contour lines on texture).
        H, W = d["low_mask"].shape
        rgb = np.empty((H, W, 3), dtype=float)
        rgb[:] = np.array([0.07, 0.10, 0.15])
        both = d["low_mask"] & d["se_mask"]
        low_only = d["low_mask"] & ~d["se_mask"]
        se_only = d["se_mask"] & ~d["low_mask"]
        rgb[both] = np.array([0.84, 0.88, 0.93])
        rgb[low_only] = np.array([0.0, 0.72, 0.90])
        rgb[se_only] = np.array([0.88, 0.20, 0.62])
        cols[3].imshow(rgb)
        cols[3].contour(d["reference"].astype(float), levels=[0.5], colors=["#ffb703"], linewidths=1.8)
        if d["high_mask"] is not None:
            cols[3].contour(d["high_mask"].astype(float), levels=[0.5], colors=["#ff8c1a"], linewidths=1.4, linestyles="--")
        cols[4].imshow(d["reference"], cmap="gray", vmin=0, vmax=1)
        for j in range(5):
            cols[j].set_xticks([]); cols[j].set_yticks([])
            for spine in cols[j].spines.values():
                spine.set_edgecolor("#c9d1dc")
                spine.set_linewidth(0.8)
        title_color = color
        symbol = "OK" if color == TEAL else ("FAIL" if color == RED else "ABSTAIN")
        row_title = f"[{symbol}] {roi}\n{label}  |  D_low={dlow:.3f}" + (f"  |  D_high={dhigh:.3f}" if d["high"] is not None else "")
        cols[0].set_title(row_title, fontsize=9.1, loc="left", color=title_color, fontweight="bold", pad=6)
        pred = float(r["prediction_fraction"]) * 100
        ref = float(r["reference_fraction"]) * 100
        txt = (f"low BSE {float(r['low_pred'])*100:.1f}%\n"
               f"SE raw {float(r['se_raw'])*100:.1f}% -> cal {float(r['se_pred'])*100:.1f}%\n"
               f"high BSE {float(r['high_pred'])*100:.1f}%\n"
               f"reported {pred:.1f}%  |  ref {ref:.1f}%\n"
               f"error {err:.1f} pp\n"
               f"cost {float(r['cost_proxy']):,.0f}")
        cols[4].text(0.025, 0.025, txt, transform=cols[4].transAxes, fontsize=7.2, color="white", va="bottom", ha="left",
                     bbox=dict(boxstyle="round,pad=0.28", fc="#0b1627", ec="#ffffff", alpha=0.86), linespacing=1.25)
    handles = [
        Line2D([0], [0], color="#d6e0ed", lw=6.0, label="both masks agree (light grey)"),
        Line2D([0], [0], color="#00b8e6", lw=6.0, label="BSE-low mask only (cyan)"),
        Line2D([0], [0], color="#e0339e", lw=6.0, label="SE-low mask only (magenta)"),
        Line2D([0], [0], color="#ffb703", lw=2.2, label="reference annotation contour (gold)"),
        Line2D([0], [0], color="#ff8c1a", lw=2.0, ls="--", label="BSE-high mask when escalated (orange)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8.9, bbox_to_anchor=(0.5, 0.008), columnspacing=1.0, handletextpad=0.5)
    fig.suptitle("METRIX v1 - real SEM crops, cross-detector mask agreement, and failure modes (frozen T = 0.70)", fontsize=15, color=NAVY, fontweight="bold", y=0.993)
    fig.text(0.5, 0.966, "Rows: accepted success, accepted wrong stop, systematic specimen bias, and correct abstention on the only gross detector disagreement.  "
             "Masks are label-free at decision time; error is evaluated after the decision.", ha="center", fontsize=9.0, color="#33415c")
    fig.subplots_adjust(left=0.065, right=0.992, top=0.858, bottom=0.062, wspace=0.06, hspace=0.36)
    for j, title in enumerate(col_titles):
        pos = axes[0, j].get_position()
        fig.text((pos.x0 + pos.x1) / 2, 0.908, title, ha="center", va="bottom", fontsize=10.2, color=NAVY, fontweight="bold")
    fig.savefig(OUT / "segmentation_overlays.png", dpi=175)
    plt.close(fig)


def fig_risk_coverage():
    policies = {r["policy"]: r for r in read_rows("policies_summary.csv")}
    sens = read_rows("threshold_sensitivity_rows.csv")
    fig, ax = plt.subplots(figsize=(11.8, 6.6))
    thresholds = sorted({float(r["decision_threshold"]) for r in sens})
    xs, ys, ws, labels = [], [], [], []
    for t in thresholds:
        rows = [r for r in sens if abs(float(r["decision_threshold"]) - t) < 1e-9]
        m = macro_metrics(rows)
        xs.append(m["coverage"]); ys.append(m["mae"]); ws.append(m["wrong_acc"]); labels.append(t)
    ax.plot(xs, ys, "-o", color=RED, lw=2.0, ms=6, zorder=3, label="METRIX adaptive threshold sweep (T = 0.50-0.95)")
    for x, y, t, w in zip(xs, ys, labels, ws):
        if t in (0.50, 0.55, 0.60, 0.65, 0.70):
            note = f"T={t:.2f}\nwrong/accepted={w:.2f}" if w is not None else f"T={t:.2f}"
            off = {0.50: (9, 4), 0.55: (-10, 14), 0.60: (8, 8), 0.65: (8, 10), 0.70: (-8, -38)}[t]
            ax.annotate(note, (x, y), textcoords="offset points", xytext=off, fontsize=8.4, color="#8a1c1c")
    ax.annotate("T = 0.75-0.90\n(plateau)", (xs[labels.index(0.75)], ys[labels.index(0.75)]), textcoords="offset points", xytext=(-30, 74), fontsize=8.0, color="#8a1c1c", ha="center", arrowprops=dict(arrowstyle="-", color="#8a1c1c", lw=0.6))
    pts = [
        ("METRIX_fixed_low", GREY, "o"),
        ("METRIX_fixed_high", GREY, "D"),
        ("METRIX_se_calibrated", BLUE, "v"),
        ("METRIX_pair", NAVY, "P"),
        ("METRIX_high_pair", PURPLE, "X"),
        ("METRIX_adaptive", RED, "*"),
    ]
    for key, col, mk in pts:
        r = policies[key]
        x = float(r["coverage"]); y = float(r["mae_pp"])
        ax.scatter([x], [y], marker=mk, s=240 if mk == "*" else 85, color=col, edgecolor="white", linewidth=0.7, zorder=5)
    s = json.load((OUT / "summary.json").open(encoding="utf-8"))["random_equal_cost_seed_summary"]
    rx = s["coverage"]["mean"]; ry = s["mae_pp"]["mean"]; rsd = s["mae_pp"]["sd"]
    ax.errorbar([rx], [ry], yerr=[rsd], fmt="o", mfc="none", mec=TEAL, ecolor=TEAL, capsize=4, ms=9, mew=2, zorder=5)
    # Stacked callouts to the right of coverage=1.0 to avoid label collisions.
    callouts = [
        (15.67, "fixed low BSE  (cov 1.00, MAE 15.67)", GREY, (1.0, 15.6679)),
        (14.41, "fixed high BSE  (cov 1.00, MAE 14.41)", GREY, (1.0, 14.4059)),
        (10.95, "METRIX pair low+SE  (cov 1.00, MAE 11.30)\nequal-cost random, 20 seeds  (cov 1.00, 11.27 +/- 0.06)", TEAL, (1.0, 11.266)),
        (9.85, "METRIX high pair  (cov 1.00, MAE 10.46)", PURPLE, (1.0, 10.4639)),
        (8.95, "SE calibrated only  (cov 1.00, MAE 10.19)", BLUE, (1.0, 10.1937)),
        (8.05, "METRIX adaptive T=0.70  (cov 0.92, MAE 8.20)", RED, (0.9167, 8.2005)),
    ]
    for ylab, text, col, (px, py) in callouts:
        ax.annotate(text, xy=(px, py), xytext=(1.065, ylab), textcoords="data",
                    ha="left", va="center", fontsize=8.6, color=col,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.9, alpha=0.65, shrinkA=0, shrinkB=2))
    ax.axhline(5, color="black", ls=":", lw=1.1)
    ax.text(0.195, 5.35, "5 pp tolerance", fontsize=8.5, color="#333333")
    ax.set_xlim(0.18, 1.62)
    ax.set_ylim(0, 17.2)
    ax.set_xlabel("Coverage = accepted fraction of ROIs (macro over specimens)")
    ax.set_ylabel("Accepted-only fraction MAE (percentage points, macro over specimens)")
    ax.set_title("METRIX v1 risk-coverage operating curve (post-hoc threshold sensitivity)\nT = 0.70 was frozen on training-only inner validation; all thresholds shown for transparency")
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.6, frameon=True)
    fig.tight_layout()
    fig.savefig(OUT / "risk_coverage.png", dpi=180)
    plt.close(fig)


def fig_per_specimen():
    summary = json.load((OUT / "summary.json").open(encoding="utf-8"))
    policies = ["training_mean", "METRIX_fixed_low", "METRIX_se_calibrated", "METRIX_pair", "METRIX_high_pair", "METRIX_adaptive"]
    labels = ["training\nmean", "fixed\nlow BSE", "SE cal\nonly", "pair\nlow+SE", "high\npair", "adaptive\nT=0.70"]
    colors = [GREY, "#a8b0bb", BLUE, NAVY, PURPLE, RED]
    specimens = ["AsCast", "Q980_0h_WC", "Q980_9h_AC"]
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 5.2), sharey=True)
    for ax, spec in zip(axes, specimens):
        vals, covs = [], []
        for p in policies:
            entry = next(x for x in summary["policies"][p]["per_specimen"] if x["specimen"] == spec)
            vals.append(entry["mae_pp"] if entry["mae_pp"] is not None else 0.0)
            covs.append(entry["coverage"])
        x = np.arange(len(policies))
        bars = ax.bar(x, vals, color=colors, edgecolor="white", linewidth=0.8, width=0.72)
        for i, (b, v, c) in enumerate(zip(bars, vals, covs)):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
            ax.text(b.get_x() + b.get_width() / 2, 0.35, f"cov {c:.2f}", ha="center", va="bottom", fontsize=7.6, color="white", fontweight="bold")
        ax.axhline(5, color="black", ls="--", lw=1.0)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.4)
        ax.set_title(spec, fontsize=12, color=NAVY, fontweight="bold")
        ax.grid(True, axis="y", ls=":", alpha=0.35)
        ax.set_ylim(0, 21.5)
    axes[0].set_ylabel("Accepted-only fraction MAE (pp)\nmacro = mean over held-out specimens")
    axes[2].text(0.99, 0.965, "dashed line = 5 pp tolerance\nlower is better; coverage shown in bars", transform=axes[2].transAxes,
                 ha="right", va="top", fontsize=8.3, color="#33415c", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#c9d1dc", alpha=0.9))
    fig.suptitle("METRIX v1 per-specimen performance: the same gate behaves differently on each unseen specimen", fontsize=13.5, color=NAVY, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "per_specimen_performance.png", dpi=180)
    plt.close(fig)


def fig_decision_examples():
    rows = {(r["policy"], r["roi"]): r for r in read_rows("rows.csv")}
    cases = [
        ("Success: accepted at low+SE", "AsCast_Detail_Vilella", TEAL),
        ("Failure: accepted with systematic bias", "Q980_9h_AC_Detail_Vilella", RED),
        ("Gate works: escalated, then abstained", "AsCast_Detail_Nital", BLUE),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 7.0))
    for ax, (title, roi, color) in zip(axes, cases):
        r = rows[("METRIX_adaptive", roi)]
        ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
        ax.set_title(title, fontsize=11.6, color=color, fontweight="bold", pad=8)
        def box(x0, y0, w, h, text, fc="#f7f9fc", ec="#c9d1dc", tc="#101828", fs=8.3, weight="normal"):
            ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.10,rounding_size=0.18", fc=fc, ec=ec, lw=1.1))
            ax.text(x0 + w / 2, y0 + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight=weight, linespacing=1.45)
        def arrow(y0, y1, label):
            ax.add_patch(FancyArrowPatch((5.0, y0), (5.0, y1), arrowstyle="-|>", mutation_scale=14, lw=1.4, color="#475467"))
            ax.text(5.0, (y0 + y1) / 2, label, ha="center", va="center", fontsize=8.1, color="#33415c",
                    bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="none", alpha=0.96))
        low = float(r["low_pred"]) * 100
        se_raw = float(r["se_raw"]) * 100
        se_cal = float(r["se_pred"]) * 100
        high = float(r["high_pred"]) * 100
        fused_low = float(r["fused_low_se"]) * 100
        fused_high = float(r["fused_high_se"]) * 100
        ref = float(r["reference_fraction"]) * 100
        err = float(r["error_pp"])
        dlow = float(r["mask_risk_low_se"])
        dhigh = float(r["mask_risk_high_se"])
        cost = float(r["cost_proxy"])
        box(0.35, 8.22, 9.3, 1.22,
            f"Initial views: BSE low = {low:.1f}%   |   SE raw = {se_raw:.1f}%\nSE calibrated with training-only offset = {se_cal:.1f}%",
            fc="#eef4fb", ec=BLUE, fs=8.6, weight="bold")
        arrow(8.14, 7.36, "offset fitted on training specimens only")
        box(0.35, 6.05, 9.3, 1.22,
            f"Cheap pair fusion = ({low:.1f} + {se_cal:.1f}) / 2 = {fused_low:.1f}%\nD_low = 1 - IoU(BSE-low mask, SE mask) = {dlow:.3f}",
            fs=8.7)
        if dlow <= 0.70:
            arrow(5.98, 5.18, "D_low <= 0.70  ->  STOP and ACCEPT")
            box(0.35, 3.72, 9.3, 1.38,
                f"Reported fraction = {fused_low:.1f}%   (reference {ref:.1f}%)\nError = {err:.1f} pp   |   requested: bse_low + se_low\nCumulative cost proxy = {cost:,.0f}",
                fc="#eaf7f2" if err <= 5 else "#fdecec", ec=color, fs=8.5, weight="bold")
            if err > 5:
                ax.text(5.0, 2.75, "Both detectors share the same specimen-level bias:\nlow disagreement does not mean the fraction is right.",
                        ha="center", va="center", fontsize=8.5, color="#8a1c1c", style="italic")
            else:
                ax.text(5.0, 2.75, "Detectors agree enough; fused estimate lands within tolerance.\nNo high-dwell view was needed.",
                        ha="center", va="center", fontsize=8.5, color="#14532d", style="italic")
        else:
            arrow(5.98, 5.18, "D_low > 0.70  ->  ESCALATE: acquire BSE high")
            box(0.35, 3.58, 9.3, 1.44,
                f"High BSE = {high:.1f}%   ->   re-fuse = ({high:.1f} + {se_cal:.1f}) / 2 = {fused_high:.1f}%\nD_high = 1 - IoU(BSE-high mask, SE mask) = {dhigh:.3f}",
                fs=8.6)
            arrow(3.50, 2.78, "D_high > 0.70  ->  ABSTAIN (no fraction reported)")
            box(0.35, 1.26, 9.3, 1.32,
                f"Withheld candidate = {fused_high:.1f}% vs reference {ref:.1f}%\n(error {err:.1f} pp)   |   cumulative cost proxy = {cost:,.0f}",
                fc="#eaf1fb", ec=color, fs=8.5, weight="bold")
        ax.text(0.4, 0.45, f"ROI: {roi}", fontsize=8.3, color="#475467")
    fig.suptitle("METRIX v1 decision-trace examples: one accurate stop, one wrong stop, one abstention", fontsize=14.0, color=NAVY, fontweight="bold")
    fig.text(0.5, 0.012, "All numbers are frozen outer rows (3 specimen-held-out folds, 12 ROIs). Cost proxy = dwell x pixels; not acquisition time or electron dose. Outer test is not pristine.",
             ha="center", fontsize=8.6, color="#33415c")
    fig.tight_layout(rect=(0, 0.035, 1, 0.94))
    fig.savefig(OUT / "decision_trace_examples.png", dpi=180)
    plt.close(fig)


def main():
    ev = derive_selected_masks()
    fig_overlays(ev)
    fig_risk_coverage()
    fig_per_specimen()
    fig_decision_examples()
    for name in ["segmentation_overlays.png", "risk_coverage.png", "per_specimen_performance.png", "decision_trace_examples.png"]:
        p = OUT / name
        print("wrote", p, p.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
