"""Figures from results/: error-cost, error-coverage, bound check, examples."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from know_when_to_stop import STARTER, START  # noqa: E402
from reliable_sem.core import Dataset  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = RES / "figures"
SPEC_COLORS = {"AsCast": "#1f77b4", "Q980_0h_WC": "#ff7f0e", "Q980_9h_AC": "#2ca02c"}
SHORT = {"bse_low": "BL", "bse_high": "BH", "se_low": "SL", "se_high": "SH"}


def short(views):
    return "+".join(SHORT[v] for v in views.split("+"))


def main(res=None):
    global RES, FIG
    if res:
        RES = HERE / res
        FIG = RES / "figures"
    FIG.mkdir(parents=True, exist_ok=True)
    s = json.loads((RES / "summary.json").read_text())
    pol = s["policies"]
    starter = {}
    for method in ("public", "public_otsu"):
        p = STARTER / "results" / method / "summary.json"
        if p.exists():
            starter[method] = json.loads(p.read_text())["policies"]

    # 1. Error vs cost (full coverage policies).
    fig, ax = plt.subplots(figsize=(7.5, 5))
    fixed = {k: v for k, v in pol.items() if k.startswith("fixed:")}
    for k, v in fixed.items():
        ax.scatter(v["cost_proxy"], v["mae_pp"], color="0.4", s=30, zorder=3)
        ax.annotate(short(k[6:]), (v["cost_proxy"], v["mae_pp"]), fontsize=8,
                    xytext=(4, 3), textcoords="offset points", color="0.3")
    sweep = sorted(((float(k.split("@")[1]), v) for k, v in pol.items()
                    if k.startswith("stop_forced@") and "max" not in k), key=lambda x: -x[0])
    ax.plot([v["cost_proxy"] for _, v in sweep], [v["mae_pp"] for _, v in sweep],
            "-o", color="C3", label="Stop rule, forced decision (tolerance 30 → 1 pp)",
            zorder=4)
    h = pol["stop_forced@5"]
    ax.scatter(h["cost_proxy"], h["mae_pp"], s=140, facecolor="none", edgecolor="C3",
               lw=2, zorder=5, label="Stop rule at 5 pp")
    rows = list(csv.DictReader((RES / "random_plan_rows.csv").open()))
    seeds = sorted({r["policy"] for r in rows})
    for i, sd in enumerate(seeds):
        sel = [r for r in rows if r["policy"] == sd]
        by = {}
        for r in sel:
            by.setdefault(r["specimen"], []).append(r)
        mae = np.mean([np.mean([float(r["error_pp"]) for r in g]) for g in by.values()])
        cost = np.mean([np.mean([float(r["cost_proxy"]) for r in g]) for g in by.values()])
        ax.scatter(cost, mae, marker="x", color="C0", alpha=0.6, s=25,
                   label="Same plans, random regions (20 seeds)" if i == 0 else None)
    ax.axhline(pol["training_mean"]["mae_pp"], color="k", ls="--", lw=1,
               label=f"Training mean ({pol['training_mean']['mae_pp']:.1f} pp)")
    if "public_otsu" in starter:
        st = starter["public_otsu"]
        ax.scatter([st["always_low"]["cost_proxy"], st["always_high"]["cost_proxy"]],
                   [st["always_low"]["mae_pp"], st["always_high"]["mae_pp"]],
                   marker="s", color="C7", label="Starter Otsu: always low / high")
    ax.set_xscale("log")
    ax.set_xlabel("Mean acquisition cost proxy per region (dwell µs × pixels, log)")
    ax.set_ylabel("Carbide-fraction MAE (pp), all regions")
    ax.set_title("Error vs acquisition cost, 3 specimen-held-out folds\n"
                 "BL/BH = BSE low/high dwell, SL/SH = SE low/high dwell")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "error_vs_cost.png", dpi=160)
    plt.close(fig)

    # 2. Error vs accepted coverage (with abstention).
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ab = sorted(((float(k.split("@")[1]), v) for k, v in pol.items()
                 if k.startswith("stop_abstain@") and "max" not in k), key=lambda x: x[0])
    cov = [v["coverage"] for _, v in ab]
    mae = [v["mae_pp"] if v["mae_pp"] is not None else np.nan for _, v in ab]
    ax[0].plot(cov, mae, "-o", color="C3", label="Stop rule with abstention")
    for (tol, v), c, m in zip(ab, cov, mae):
        if not np.isnan(m):
            ax[0].annotate(f"{tol:g}", (c, m), fontsize=7, xytext=(3, 3),
                           textcoords="offset points")
    ax[0].axhline(pol["training_mean"]["mae_pp"], color="k", ls="--", lw=1,
                  label="Training mean (coverage 1)")
    ax[0].set(xlabel="Accepted coverage (share of regions accepted)",
              ylabel="MAE of accepted regions (pp)", xlim=(-0.05, 1.05),
              title="Error vs coverage (labels: tolerance, pp)")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    ws = [v["wrong_stop_fraction_of_all"] for _, v in ab]
    ax[1].plot([t for t, _ in ab], ws, "-o", color="C1",
               label="Wrong stops / all regions")
    ax[1].plot([t for t, _ in ab], cov, "-s", color="C2", label="Coverage")
    ax[1].set(xscale="log", xlabel="Declared tolerance (pp)", ylabel="Share of regions",
              title="Wrong stops (accepted but error > 5 pp)")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "error_vs_coverage.png", dpi=160)
    plt.close(fig)

    # 3. Bound vs actual error on held-out measurements.
    t = list(csv.DictReader((RES / "heldout_viewset_table.csv").open()))
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for spec, col in SPEC_COLORS.items():
        sel = [r for r in t if r["specimen"] == spec]
        ax.scatter([float(r["bound_pp"]) for r in sel], [float(r["error_pp"]) for r in sel],
                   s=18, color=col, alpha=0.8, label=spec)
    lim = max(max(float(r["bound_pp"]) for r in t), max(float(r["error_pp"]) for r in t))
    ax.plot([0, lim], [0, lim], "k--", lw=1, label="error = bound")
    ax.axvline(5, color="C3", lw=1, ls=":")
    ax.axhline(5, color="C3", lw=1, ls=":")
    d = s["diagnostics"]
    ax.set(xlabel="Predicted error bound (pp)", ylabel="Actual |error| (pp)",
           title=f"Held-out bound check: {d['bound_coverage']:.0%} within bound "
                 f"(nominal 80%)\nSpearman ρ = {d['spearman_bound_vs_error']:.2f}, "
                 f"all 8 view sets × 12 regions")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "bound_vs_error.png", dpi=160)
    plt.close(fig)

    # 4. Examples: largest improvement from extra views, and worst accepted error.
    ds = Dataset(STARTER / "data" / "processed")
    head = {r["roi"]: r for r in csv.DictReader((RES / "roi_results.csv").open())
            if r["policy"] == "stop_abstain@5"}
    tab = {(r["roi"], r["views"]): r for r in t}
    gains = sorted(head.values(), key=lambda r: float(tab[(r["roi"], START)]["error_pp"])
                   - float(r["error_pp"]), reverse=True)
    examples = [("Extra view helped", gains[0])]
    acc_err = [r for r in head.values() if r["accepted"] == "True"]
    if acc_err:
        examples.append(("Accepted, largest error",
                         max(acc_err, key=lambda r: float(r["error_pp"]))))
    abst = [r for r in head.values() if r["accepted"] != "True"]
    if abst:
        examples.append(("Abstained", max(abst, key=lambda r: float(r["error_pp"]))))
    fig, axes = plt.subplots(len(examples), 5, figsize=(16, 3.4 * len(examples)))
    axes = np.atleast_2d(axes)
    for row_axes, (title, r) in zip(axes, examples):
        roi, final = r["roi"], r["requested"]
        truth = ds.label(roi)
        shape = truth.shape
        def load_mask(vs):
            bits = np.unpackbits(np.load(RES / "masks" / f"{roi}__{vs}.npy"))
            shp = shape if bits.size >= shape[0] * shape[1] else (shape[0] // 2,
                                                                  shape[1] // 2)
            return bits[: shp[0] * shp[1]].reshape(shp).astype(bool)
        b0, bf = tab[(roi, START)], tab[(roi, final)]
        panels = [
            (ds.image(roi, "bse_low"), "gray", f"{roi}\nBSE low dwell"),
            (ds.image(roi, "se_low"), "gray", "SE low dwell"),
            (load_mask(START), "magma",
             f"Pred. from BL: {100*float(b0['fraction']):.1f}%\n"
             f"err {float(b0['error_pp']):.1f} pp, bound {float(b0['bound_pp']):.1f} pp"),
            (load_mask(final), "magma",
             f"Pred. from {short(final)}: {100*float(bf['fraction']):.1f}%\n"
             f"err {float(bf['error_pp']):.1f} pp, bound {float(bf['bound_pp']):.1f} pp"),
            (truth, "magma", f"Reference: {100*truth.mean():.1f}%"),
        ]
        for a, (img, cmap, lab) in zip(row_axes, panels):
            a.imshow(img, cmap=cmap)
            a.set_title(lab, fontsize=9)
            a.axis("off")
        row_axes[0].text(-0.08, 0.5, title, transform=row_axes[0].transAxes,
                         rotation=90, va="center", ha="right", fontsize=11,
                         fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "examples.png", dpi=110)
    plt.close(fig)
    print("figures in", FIG)


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)
