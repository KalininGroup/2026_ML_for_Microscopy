"""Post-run analysis for METRIX-U1: comparison table, identifiability decomposition, figure.

Usage: python claude_u1/analyze_u1.py [--res claude_u1/results]
Reads only files written by run_u1_outer.py (evaluation-side artefacts).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPEC_COLOR = {"AsCast": "#257de0", "Q980_0h_WC": "#f47230", "Q980_9h_AC": "#00b894"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=str(HERE / "results"))
    res = Path(ap.parse_args().res)
    S = json.loads((res / "u1_summary.json").read_text())
    D = list(csv.DictReader(open(res / "u1_decision_traces.csv")))
    T = list(csv.DictReader(open(res / "u1_training_crossfit_records.csv")))
    f = lambda r, k: float(r[k])  # noqa: E731

    # ---------------- comparison table
    cols = ["policy", "semantics", "coverage", "n_accepted", "all_region_macro_mae_pp", "accepted_macro_mae_pp",
            "pooled_accepted_mae_pp", "wrong_stops_5pp", "wrong_stop_all_5pp", "wrong_stop_accepted_5pp",
            "total_cost_proxy", "cost_pct_of_v1_adaptive", "n_acquisitions", "interval_inclusion", "mean_half_width_pp"]
    v1cost = S["comparators"]["frozen_METRIX_adaptive_v1"]["total_cost_proxy"]
    out = []
    for name, c in S["comparators"].items():
        out.append({"policy": name, "semantics": "frozen comparator (from results/v1_outer)",
                    "coverage": c.get("coverage"), "n_accepted": c.get("n_accepted"),
                    "all_region_macro_mae_pp": c.get("all_region_macro_mae_pp"),
                    "accepted_macro_mae_pp": c.get("accepted_macro_mae_pp"),
                    "pooled_accepted_mae_pp": c.get("pooled_accepted_mae_pp"),
                    "wrong_stops_5pp": c.get("wrong_stops"), "wrong_stop_all_5pp": c.get("wrong_stop_all"),
                    "wrong_stop_accepted_5pp": c.get("wrong_stop_accepted"), "total_cost_proxy": c["total_cost_proxy"],
                    "cost_pct_of_v1_adaptive": 100 * c["total_cost_proxy"] / v1cost, "n_acquisitions": c.get("n_acquisitions")})
    for key, u in S["u1"].items():
        tau = float(key.split("_")[1])
        rows = [r for r in D if float(r["tau_pp"]) == tau]
        acc = [r for r in rows if r["accepted"] == "True"]
        w5 = sum(f(r, "error_pp") > 5 for r in acc)
        out.append({"policy": f"METRIX-U1_tau{tau:g}", "semantics": ("PRE-REGISTERED primary" if tau == 5 else "descriptive tolerance sweep")
                    + "; accept = certified within tau under training bias envelope",
                    "coverage": u["coverage"], "n_accepted": u["n_accepted"],
                    "all_region_macro_mae_pp": u["all_region_macro_mae_pp"], "accepted_macro_mae_pp": u["accepted_macro_mae_pp"],
                    "pooled_accepted_mae_pp": u["pooled_accepted_mae_pp"], "wrong_stops_5pp": w5,
                    "wrong_stop_all_5pp": w5 / len(rows), "wrong_stop_accepted_5pp": (w5 / len(acc)) if acc else None,
                    "total_cost_proxy": u["total_cost_proxy"], "cost_pct_of_v1_adaptive": 100 * u["total_cost_proxy"] / v1cost,
                    "n_acquisitions": u["n_acquisitions"], "interval_inclusion": u["u1_interval_inclusion"],
                    "mean_half_width_pp": u["mean_u1_half_width_pp"]})
    p5 = [r for r in D if float(r["tau_pp"]) == 5.0]
    out.append({"policy": "image_only_measurement_interval (U1 component, no bias term)",
                "semantics": "interval only; f +/- max(u_sens,u_det)", "interval_inclusion": float(np.mean([r["meas_interval_includes_truth"] == "True" for r in p5])),
                "mean_half_width_pp": float(np.mean([f(r, "u_meas_pp") for r in p5]))})
    with open(res / "u1_comparison.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(out)

    # ---------------- identifiability / common-mode decomposition (training cross-fit only)
    c_tr = np.array([-(f(x, "res_bse_low") + f(x, "res_se_cal")) / 2 for x in T])     # fused error == common mode
    d_tr = np.array([abs(f(x, "res_bse_low") - f(x, "res_se_cal")) / 2 for x in T])   # observable disagreement
    fused_err = np.array([-f(x, "res_stage1") for x in T])
    R = np.array([[f(x, k) for k in ("res_bse_low", "res_se_cal", "res_bse_high")] for x in T])
    m = R.mean(1)
    grp = np.array([x["specimen"] + "|" + x["outer_held_out"] for x in T])
    between = sum((grp == g).sum() * m[grp == g].mean() ** 2 for g in set(grp))
    # specimen-level exchangeability check (descriptive): outer specimen mean signed error vs envelope
    spec_check = []
    for fold in S["folds"]:
        sp = fold["held_out"]
        errs = [f(r, "signed_error_pp") for r in p5 if r["specimen"] == sp]
        spec_check.append({"held_out": sp, "outer_mean_signed_error_pp": float(np.mean(errs)),
                           "training_envelope_B_pp": fold["bias_envelope_pp"]["stage1"],
                           "exceeds_envelope": bool(abs(np.mean(errs)) > fold["bias_envelope_pp"]["stage1"])})
    e_out = np.array([f(r, "error_pp") for r in p5])
    ident = {
        "n_training_crossfit_records": len(T),
        "identity_check_max_abs(fused_error - common_mode)": float(np.abs(c_tr - fused_err).max()),
        "train_corr_abs_common_vs_abs_differential": float(np.corrcoef(np.abs(c_tr), d_tr)[0, 1]),
        "train_spearman_abs_common_vs_abs_differential": spearman(np.abs(c_tr), d_tr),
        "train_rms_common_mode_pp": float(100 * np.sqrt((c_tr ** 2).mean())),
        "train_rms_differential_mode_pp": float(100 * np.sqrt((d_tr ** 2).mean())),
        "train_frac_3view_residual_energy_common_mode": float(3 * (m ** 2).sum() / (R ** 2).sum()),
        "train_frac_common_mode_energy_at_specimen_model_level": float(between / (m ** 2).sum()),
        "train_corr_res_bse_low_vs_bse_high": S["voi"]["training_crossfit_corr_res_bse_low_vs_bse_high"],
        "outer_spearman_abs_error_vs_mask_D_retro": spearman(e_out, np.array([f(r, "mask_disagreement_D") for r in p5])),
        "outer_spearman_abs_error_vs_u_det_retro": spearman(e_out, np.array([f(r, "u_det_pp") for r in p5])),
        "outer_spearman_abs_error_vs_u_sens_retro": spearman(e_out, np.array([f(r, "u_sens_pp") for r in p5])),
        "specimen_level_envelope_check_retro": spec_check,
        "exchangeability_rank_bound": "P(|b_new| <= max(|b_1|,|b_2|)) <= 2/3 for exchangeable continuous specimen biases (n=2)",
    }
    (res / "u1_identifiability.json").write_text(json.dumps(ident, indent=2))

    # ---------------- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 5.9), gridspec_kw={"width_ratios": [1.35, 1]})
    order = sorted(p5, key=lambda r: (r["specimen"], r["roi"]))
    for i, r in enumerate(order):
        y = len(order) - 1 - i
        col = SPEC_COLOR[r["specimen"]]
        est, ref = 100 * f(r, "estimate"), 100 * f(r, "reference_fraction")
        a1.plot([100 * f(r, "interval_lo"), 100 * f(r, "interval_hi")], [y, y], color=col, lw=2, alpha=0.45, solid_capstyle="round")
        a1.plot([100 * f(r, "meas_interval_lo"), 100 * f(r, "meas_interval_hi")], [y, y], color=col, lw=6, solid_capstyle="round")
        a1.plot(est, y, "o", ms=6, mfc="white", mec=INK, mew=1.4, zorder=4)
        a1.plot(ref, y, "D", ms=6, color=INK, zorder=5)
    a1.set_yticks(range(len(order)))
    a1.set_yticklabels([r["roi"].replace("_Detail", " Det").replace("_Overview", " Ovw") for r in order][::-1], fontsize=7.5)
    a1.set_xlabel("Eutectic-carbide area fraction (%)")
    a1.grid(axis="x", color=GRID, lw=0.8); a1.set_axisbelow(True)
    for s in ("top", "right"):
        a1.spines[s].set_visible(False); a2.spines[s].set_visible(False)
    inc_u = sum(r["u1_interval_includes_truth"] == "True" for r in p5)
    inc_m = sum(r["meas_interval_includes_truth"] == "True" for r in p5)
    a1.set_title(f"A  Image-only range holds the reference in {inc_m}/12 ROIs;\n"
                 f"   adding the training bias envelope: {inc_u}/12 (retrospective)", loc="left", fontsize=10, color=INK)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=INK2, lw=6, label="image-only range  f ± u_meas"),
         Line2D([], [], color=INK2, lw=2, alpha=0.45, label="U1 range  f ± (B_train + u_meas)"),
         Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="estimate f (frozen v1 pair)"),
         Line2D([], [], marker="D", ls="", color=INK, label="reference annotation")]
    h += [Line2D([], [], color=c, lw=6, label=s) for s, c in SPEC_COLOR.items()]
    a1.legend(handles=h, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.11), ncol=4)

    a2.scatter(100 * d_tr, 100 * np.abs(c_tr), s=40, color="#257de0", edgecolor="white", lw=1.2,
               label=f"training cross-fit (n={len(T)})", zorder=3)
    u_det_o = np.array([f(r, "u_det_pp") for r in p5])
    a2.scatter(u_det_o, e_out, s=44, facecolor="none", edgecolor="#f47230", lw=1.4,
               label="outer ROIs (retrospective)", zorder=3)
    lim = max(100 * np.abs(c_tr).max(), e_out.max()) * 1.05
    a2.plot([0, lim], [0, lim], color=INK2, lw=1, ls="--")
    xmax = max(25, 100 * d_tr.max() * 1.1)
    a2.text(xmax * 0.97, xmax * 0.97 + 1.0, "|error| = disagreement", ha="right", color=INK2, fontsize=7.5)
    a2.axhline(5, color=INK2, lw=0.8, ls=":"); a2.text(xmax * 0.97, 5.6, "5 pp tolerance", ha="right", color=INK2, fontsize=7.5)
    a2.set_xlim(0, xmax); a2.set_ylim(0, lim)
    a2.set_xlabel("Detector disagreement |y_BSE − y_SE,cal| / 2  (pp)  [observable]")
    a2.set_ylabel("|Fused-estimate error| = common-mode error (pp)  [hidden]")
    a2.grid(color=GRID, lw=0.8); a2.set_axisbelow(True)
    a2.set_title(f"B  Agreement sees only the differential mode\n   training Spearman ρ = {ident['train_spearman_abs_common_vs_abs_differential']:.2f};"
                 f" {100 * ident['train_frac_3view_residual_energy_common_mode']:.0f}% of\n   3-view error energy is common-mode",
                 loc="left", fontsize=10, color=INK)
    a2.legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.text(0.01, 0.005, "METRIX-U1 (Claude, experimental). Standard Starter data, specimen-held-out folds; outer test previously exposed → retrospective/exploratory. "
             "U1 ranges are non-probabilistic (not confidence intervals).", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(res / "u1_figure_uncertainty_vs_agreement.png", dpi=200)
    print(json.dumps(ident, indent=1))


if __name__ == "__main__":
    main()
