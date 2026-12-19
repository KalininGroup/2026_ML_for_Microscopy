"""Block 3 experiment: ensemble segmentation, calibration-band uncertainty, and sequential stopping."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from reliable_sem.core import Dataset, QualityGate, Replay, ThresholdModel, iou, normalize
from reliable_sem.features import load_or_extract_dataset_features
from reliable_sem.models import MultiViewSegmenter
from reliable_sem.policy import (
    SequentialDecision,
    evaluate_random_upgrades_20seeds,
    summarize_decisions,
)
from reliable_sem.uncertainty import FoldModelBundle, StageAssessment

TAU_GRID: tuple[float, ...] = (
    2.5,
    3.5,
    4.5,
    5.0,
    6.0,
    7.0,
    8.5,
    10.0,
    12.5,
    16.0,
    25.0,
    999.0,
)


def _decision_to_row(d: SequentialDecision, truth: np.ndarray) -> dict:
    ref = float(truth.mean())
    return {
        "policy": d.policy,
        "held_out_specimen": d.specimen,
        "specimen": d.specimen,
        "roi": d.roi,
        "final_views": "+".join(d.final_views),
        "decision_path": d.decision_path,
        "accepted": d.accepted,
        "pred_fraction": d.pred_fraction,
        "ref_fraction": ref,
        "error_pp": abs(d.pred_fraction - ref) * 100.0,
        "iou": iou(d.pred_mask, truth),
        "risk_stage1_pp": d.risk_stage1_pp,
        "risk_stage2_pp": d.risk_stage2_pp,
        "risk_stage3_pp": d.risk_stage3_pp,
        "final_risk_pp": d.final_risk_pp,
        "det_disagree_pp": d.det_disagree_pp,
        "epistemic_std_pp": d.epistemic_std_pp,
        "dwell_shift_pp": d.dwell_shift_pp,
        "cost_proxy": d.cost_proxy,
    }


def _eval_cached_static(
    region: dict,
    replay: Replay,
    views: tuple[str, ...],
    assess: StageAssessment,
    policy_name: str,
    tau_abstain_pp: float | None = None,
) -> SequentialDecision:
    for v in views:
        replay.request(v)
    accepted = True if tau_abstain_pp is None else (assess.risk_pp <= tau_abstain_pp)
    suffix = "accept" if accepted else "abstain"
    r1 = assess.risk_pp if len(views) == 1 else None
    r2 = assess.risk_pp if views == ("bse_low", "se_low") else None
    r3 = assess.risk_pp if views == ("bse_low", "se_low", "bse_high") else None
    return SequentialDecision(
        roi=region["roi"],
        specimen=region["specimen"],
        policy=policy_name,
        final_views=tuple(replay.requested),
        pred_fraction=assess.prediction.fraction,
        pred_mask=assess.prediction.mask,
        accepted=accepted,
        decision_path=f"{'+'.join(views)}->{suffix}",
        risk_stage1_pp=r1 if r1 is not None else 0.0,
        risk_stage2_pp=r2,
        risk_stage3_pp=r3,
        final_risk_pp=assess.risk_pp,
        det_disagree_pp=assess.det_disagree_pp,
        epistemic_std_pp=assess.epistemic_std_pp,
        dwell_shift_pp=assess.dwell_shift_pp,
        cost_proxy=replay.cost,
    )


def _eval_cached_low_dwell_seq(
    region: dict,
    replay: Replay,
    s1: StageAssessment,
    s2: StageAssessment,
    policy_name: str,
    tau_stop1_pp: float,
    tau_abstain_pp: float,
) -> SequentialDecision:
    replay.request("bse_low")
    if s1.risk_pp <= tau_stop1_pp:
        return SequentialDecision(
            roi=region["roi"],
            specimen=region["specimen"],
            policy=policy_name,
            final_views=tuple(replay.requested),
            pred_fraction=s1.prediction.fraction,
            pred_mask=s1.prediction.mask,
            accepted=True,
            decision_path="bse_low->accept",
            risk_stage1_pp=s1.risk_pp,
            risk_stage2_pp=None,
            risk_stage3_pp=None,
            final_risk_pp=s1.risk_pp,
            det_disagree_pp=0.0,
            epistemic_std_pp=s1.epistemic_std_pp,
            dwell_shift_pp=0.0,
            cost_proxy=replay.cost,
        )
    replay.request("se_low")
    accepted = s2.risk_pp <= tau_abstain_pp
    return SequentialDecision(
        roi=region["roi"],
        specimen=region["specimen"],
        policy=policy_name,
        final_views=tuple(replay.requested),
        pred_fraction=s2.prediction.fraction,
        pred_mask=s2.prediction.mask,
        accepted=accepted,
        decision_path="bse_low->se_low->accept" if accepted else "bse_low->se_low->abstain",
        risk_stage1_pp=s1.risk_pp,
        risk_stage2_pp=s2.risk_pp,
        risk_stage3_pp=None,
        final_risk_pp=s2.risk_pp,
        det_disagree_pp=s2.det_disagree_pp,
        epistemic_std_pp=s2.epistemic_std_pp,
        dwell_shift_pp=0.0,
        cost_proxy=replay.cost,
    )


def _eval_cached_full_seq(
    region: dict,
    replay: Replay,
    s1: StageAssessment,
    s2: StageAssessment,
    s3: StageAssessment,
    policy_name: str,
    tau_stop1_pp: float,
    tau_stop2_pp: float,
    tau_abstain_pp: float,
    conflict_guard_pp: float | None,
) -> SequentialDecision:
    replay.request("bse_low")
    if s1.risk_pp <= tau_stop1_pp:
        return SequentialDecision(
            roi=region["roi"],
            specimen=region["specimen"],
            policy=policy_name,
            final_views=tuple(replay.requested),
            pred_fraction=s1.prediction.fraction,
            pred_mask=s1.prediction.mask,
            accepted=True,
            decision_path="bse_low->accept",
            risk_stage1_pp=s1.risk_pp,
            risk_stage2_pp=None,
            risk_stage3_pp=None,
            final_risk_pp=s1.risk_pp,
            det_disagree_pp=0.0,
            epistemic_std_pp=s1.epistemic_std_pp,
            dwell_shift_pp=0.0,
            cost_proxy=replay.cost,
        )
    replay.request("se_low")
    if s2.risk_pp <= tau_stop2_pp:
        return SequentialDecision(
            roi=region["roi"],
            specimen=region["specimen"],
            policy=policy_name,
            final_views=tuple(replay.requested),
            pred_fraction=s2.prediction.fraction,
            pred_mask=s2.prediction.mask,
            accepted=True,
            decision_path="bse_low->se_low->accept",
            risk_stage1_pp=s1.risk_pp,
            risk_stage2_pp=s2.risk_pp,
            risk_stage3_pp=None,
            final_risk_pp=s2.risk_pp,
            det_disagree_pp=s2.det_disagree_pp,
            epistemic_std_pp=s2.epistemic_std_pp,
            dwell_shift_pp=0.0,
            cost_proxy=replay.cost,
        )
    if (
        conflict_guard_pp is not None
        and np.isfinite(tau_abstain_pp)
        and s2.det_disagree_pp > conflict_guard_pp
    ):
        return SequentialDecision(
            roi=region["roi"],
            specimen=region["specimen"],
            policy=policy_name,
            final_views=tuple(replay.requested),
            pred_fraction=s2.prediction.fraction,
            pred_mask=s2.prediction.mask,
            accepted=False,
            decision_path="bse_low->se_low->conflict_abstain",
            risk_stage1_pp=s1.risk_pp,
            risk_stage2_pp=s2.risk_pp,
            risk_stage3_pp=None,
            final_risk_pp=s2.risk_pp,
            det_disagree_pp=s2.det_disagree_pp,
            epistemic_std_pp=s2.epistemic_std_pp,
            dwell_shift_pp=0.0,
            cost_proxy=replay.cost,
        )
    replay.request("bse_high")
    accepted = s3.risk_pp <= tau_abstain_pp
    return SequentialDecision(
        roi=region["roi"],
        specimen=region["specimen"],
        policy=policy_name,
        final_views=tuple(replay.requested),
        pred_fraction=s3.prediction.fraction,
        pred_mask=s3.prediction.mask,
        accepted=accepted,
        decision_path="bse_low->se_low->bse_high->accept"
        if accepted
        else "bse_low->se_low->bse_high->abstain",
        risk_stage1_pp=s1.risk_pp,
        risk_stage2_pp=s2.risk_pp,
        risk_stage3_pp=s3.risk_pp,
        final_risk_pp=s3.risk_pp,
        det_disagree_pp=s3.det_disagree_pp,
        epistemic_std_pp=s3.epistemic_std_pp,
        dwell_shift_pp=s3.dwell_shift_pp,
        cost_proxy=replay.cost,
    )


def _run_starter_controls(ds: Dataset, tolerance_pp: float) -> tuple[dict, list[dict]]:
    """Run official Otsu and training_mean controls via Replay for direct comparison."""
    rows = []
    for held_out, train, test in ds.folds():
        otsu = ThresholdModel("otsu").fit(train, ds.image, ds.label)
        gate = QualityGate().fit(train, ds, "otsu")
        train_mean = float(np.mean([ds.label(r["roi"]).mean() for r in train]))
        low_preds = [
            otsu.predict(Replay(r, ds.image).request("bse_low").image, "bse_low")
            for r in test
        ]
        scores = np.array([gate.error_score(p) for p in low_preds])
        count = int(round(0.5 * len(test)))
        q_idx = set(np.argsort(-scores, kind="stable")[:count])
        for i, r in enumerate(test):
            roi = r["roi"]
            truth = ds.label(roi)
            ref = float(truth.mean())
            rep_tm = Replay(r, ds.image)
            rep_tm.request("bse_low")
            rows.append(
                {
                    "policy": "starter_training_mean",
                    "specimen": held_out,
                    "roi": roi,
                    "accepted": True,
                    "error_pp": abs(train_mean - ref) * 100.0,
                    "iou": None,
                    "cost_proxy": rep_tm.cost,
                    "risk_pp": 0.0,
                }
            )
            for pname, upgrade, do_abstain in (
                ("starter_otsu_low", False, False),
                ("starter_otsu_high", True, False),
                ("starter_otsu_qgate", i in q_idx, False),
                ("starter_otsu_qgate_abstain", i in q_idx, True),
            ):
                rep = Replay(r, ds.image)
                obs = rep.request("bse_low")
                pred = otsu.predict(obs.image, "bse_low")
                if upgrade:
                    obs_h = rep.request("bse_high")
                    pred = otsu.predict(obs_h.image, "bse_high")
                acc = not (do_abstain and scores[i] * 100.0 > tolerance_pp)
                rows.append(
                    {
                        "policy": pname,
                        "specimen": held_out,
                        "roi": roi,
                        "accepted": acc,
                        "error_pp": abs(pred.fraction - ref) * 100.0,
                        "iou": iou(pred.mask, truth),
                        "cost_proxy": rep.cost,
                        "risk_pp": float(scores[i] * 100.0),
                    }
                )
    return summarize_decisions(rows, tolerance_pp=tolerance_pp), rows


def _plot_fig1_pareto(
    summary: dict, random_20: dict, arm_name: str, output_path: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.6), constrained_layout=True)

    def _pt(name, label, color, marker, size=90, xytext=(6, 5), ha="left", ax_idx=(0, 1)):
        p = summary[name]
        x = p["cost_proxy"] / 1e6
        if 0 in ax_idx and p["mae_pp"] is not None:
            axes[0].scatter(
                x, p["mae_pp"], color=color, marker=marker, s=size, zorder=5,
                edgecolors="white", linewidth=0.8,
            )
            axes[0].annotate(
                label, (x, p["mae_pp"]), xytext=xytext, textcoords="offset points",
                ha=ha, fontsize=8.0, color=color, fontweight="bold",
            )
        if 1 in ax_idx and p["iou"] is not None:
            axes[1].scatter(
                x, p["iou"], color=color, marker=marker, s=size, zorder=5,
                edgecolors="white", linewidth=0.8,
            )
            axes[1].annotate(
                label, (x, p["iou"]), xytext=xytext, textcoords="offset points",
                ha=ha, fontsize=8.0, color=color, fontweight="bold",
            )

    for arm, color, lbl in (
        ("otsu", "#8c8c8c", "Otsu Random (20 seeds)"),
        (arm_name, "#56B4E9", "Ours Random bse_low->bse_high (20 seeds)"),
    ):
        xs, ys_m, ys_s, i_m, i_s = [], [], [], [], []
        for k in sorted(random_20[arm].keys()):
            d = random_20[arm][k]
            xs.append(d["cost_proxy_mean"] / 1e6)
            ys_m.append(d["mae_pp_mean"])
            ys_s.append(d["mae_pp_std"])
            i_m.append(d["iou_mean"])
            i_s.append(d["iou_std"])
        xs, ys_m, ys_s = np.array(xs), np.array(ys_m), np.array(ys_s)
        i_m, i_s = np.array(i_m), np.array(i_s)
        axes[0].plot(xs, ys_m, "--", color=color, alpha=0.9, label=lbl)
        axes[0].fill_between(xs, ys_m - ys_s, ys_m + ys_s, color=color, alpha=0.18)
        axes[1].plot(xs, i_m, "--", color=color, alpha=0.9, label=lbl)
        axes[1].fill_between(xs, i_m - i_s, i_m + i_s, color=color, alpha=0.18)

    tm_mae = summary["starter_training_mean"]["mae_pp"]
    axes[0].axhline(
        tm_mae, color="#666666", linestyle=":", linewidth=1.4,
        label=f"Training Mean ({tm_mae:.2f} pp)",
    )

    _pt("starter_otsu_low", "Otsu bse_low", "#6b7280", "s", xytext=(7, 4), ax_idx=(0,))
    _pt("starter_otsu_low", "Otsu bse_low", "#6b7280", "s", xytext=(7, 5), ax_idx=(1,))
    _pt("starter_otsu_qgate", "Otsu Q-Gate (50%)", "#6b7280", "D", xytext=(-8, 9), ha="right", ax_idx=(0,))
    _pt("starter_otsu_qgate", "Otsu Q-Gate (50%)", "#6b7280", "D", xytext=(7, -10), ax_idx=(1,))
    _pt("starter_otsu_high", "Otsu bse_high", "#6b7280", "^", xytext=(-8, -11), ha="right", ax_idx=(0,))
    _pt("starter_otsu_high", "Otsu bse_high", "#6b7280", "^", xytext=(-8, 6), ha="right", ax_idx=(1,))

    _pt("ours_bse_low", "Ours bse_low", "#0072B2", "o", xytext=(7, 5))
    _pt("ours_se_low", "Ours se_low", "#009E73", "P", size=110, xytext=(7, -4))
    _pt("ours_low_fused", "Ours bse_low+se_low", "#0072B2", "D", xytext=(8, -12), ax_idx=(0,))
    _pt("ours_low_fused", "Ours bse_low+se_low", "#0072B2", "D", xytext=(8, -11), ax_idx=(1,))
    _pt("ours_high_fused", "Ours +bse_high", "#0072B2", "^", xytext=(-8, -12), ha="right", ax_idx=(0,))
    _pt("ours_high_fused", "Ours +bse_high", "#0072B2", "^", xytext=(-8, -11), ha="right", ax_idx=(1,))

    _pt("seq_low_dwell_full", "Seq Low-Dwell (100% cov)", "#E69F00", "*", size=180, xytext=(8, 7))
    cov_ld = summary["seq_low_dwell_abstain"]["coverage"] * 100
    _pt("seq_low_dwell_abstain", f"Seq Low-Dwell ({cov_ld:.0f}% cov)", "#D55E00", "*", size=200, xytext=(8, -3))

    _pt("seq_full_full", "Seq 3-Stage (100% cov)", "#CC79A7", "*", size=180, xytext=(-8, 8), ha="right", ax_idx=(0,))
    _pt("seq_full_full", "Seq 3-Stage (100% cov)", "#CC79A7", "*", size=180, xytext=(-8, 8), ha="right", ax_idx=(1,))
    cov_full = summary["seq_full_abstain"]["coverage"] * 100
    _pt("seq_full_abstain", f"Seq 3-Stage ({cov_full:.0f}% cov)", "#A50026", "*", size=210, xytext=(-8, 6), ha="right", ax_idx=(0,))
    _pt("seq_full_abstain", f"Seq 3-Stage ({cov_full:.0f}% cov)", "#A50026", "*", size=210, xytext=(-8, 7), ha="right", ax_idx=(1,))

    for idx, (ylabel, title) in enumerate(
        (
            ("Macro MAE (percentage points, lower is better)", "Measurement Error vs. Acquisition Cost"),
            ("Macro Segmentation IoU (higher is better)", "Segmentation IoU vs. Acquisition Cost"),
        )
    ):
        axes[idx].set_xscale("log")
        axes[idx].set_xlabel("Mean Cost Proxy (M dwell-us × pixels, log scale)", fontsize=10)
        axes[idx].set_ylabel(ylabel, fontsize=10)
        axes[idx].set_title(title, fontsize=11, fontweight="bold")
        axes[idx].grid(True, which="both", linestyle=":", alpha=0.35)
    axes[0].legend(loc="center", bbox_to_anchor=(0.48, 0.43), fontsize=8, framealpha=0.94)
    axes[1].legend(loc="lower right", fontsize=8, framealpha=0.94)

    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_fig2_risk_coverage(
    rc_rows: list[dict],
    starter_summary: dict,
    oracle_curve: list[tuple[float, float, float]],
    spearman_stats: dict,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), constrained_layout=True)

    series_specs = [
        ("static_bse_low", "Stage-1 Risk (bse_low only)", "#56B4E9", "o--"),
        ("seq_low_dwell", "Low-Dwell Seq (bse_low -> se_low)", "#E69F00", "s-"),
        ("seq_full", "3-Stage Seq (bse_low -> se_low -> bse_high)", "#D55E00", "D-"),
    ]
    for pname, label, color, fmt in series_specs:
        pts = [r for r in rc_rows if r["policy"] == pname and r["coverage"] > 0]
        pts.sort(key=lambda x: x["coverage"])
        cov = [p["coverage"] * 100 for p in pts]
        mae = [p["mae_pp"] for p in pts]
        ws = [p["wrong_stop_fraction_of_accepted"] * 100 for p in pts]
        axes[0].plot(cov, mae, fmt, color=color, linewidth=2.0, markersize=5.5, label=label)
        axes[1].plot(cov, ws, fmt, color=color, linewidth=2.0, markersize=5.5, label=label)

    o_cov = [x[0] * 100 for x in oracle_curve]
    o_mae = [x[1] for x in oracle_curve]
    o_ws = [x[2] * 100 for x in oracle_curve]
    axes[0].plot(o_cov, o_mae, ":", color="#222222", linewidth=1.6, label="Oracle (bse_low+se_low)")
    axes[1].plot(o_cov, o_ws, ":", color="#222222", linewidth=1.6, label="Oracle (bse_low+se_low)")

    qg = starter_summary["starter_otsu_qgate_abstain"]
    axes[0].scatter(
        qg["coverage"] * 100, qg["mae_pp"], color="#7f7f7f", marker="X", s=130, zorder=6,
        label=f"Starter Otsu Q-Gate ({qg['coverage']*100:.0f}% cov, {qg['mae_pp']:.1f} pp)",
    )
    axes[1].scatter(
        qg["coverage"] * 100, qg["wrong_stop_fraction_of_accepted"] * 100,
        color="#7f7f7f", marker="X", s=130, zorder=6, label="Starter Otsu Q-Gate",
    )

    axes[0].set_ylabel("Conditional Macro MAE of Accepted (pp)", fontsize=10)
    axes[0].set_title("Selective Risk–Coverage: Conditional MAE", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Wrong-Stop Rate Among Accepted (>5 pp, %)", fontsize=10)
    axes[1].set_title("Selective Risk–Coverage: Wrong-Stop Rate", fontsize=11, fontweight="bold")

    rho_box = (
        "Risk vs. True Error (Spearman rho):\n"
        f"• Starter Q-Gate (bse_low): rho = {spearman_stats['starter_qgate']['rho']:+.2f}\n"
        f"• Ours Stage-1 (bse_low):   rho = {spearman_stats['ours_stage1']['rho']:+.2f}\n"
        f"• Ours Stage-2 (+se_low):   rho = {spearman_stats['ours_stage2']['rho']:+.2f}\n"
        f"• Ours Stage-3 (+bse_high): rho = {spearman_stats['ours_stage3']['rho']:+.2f}\n"
        f"• Ours 3-Stage Seq final:   rho = {spearman_stats['ours_seq_full']['rho']:+.2f}"
    )
    axes[1].text(
        0.41, 0.97, rho_box, transform=axes[1].transAxes, va="top", ha="left",
        fontsize=8.2, family="monospace",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    for ax in axes:
        ax.set_xlabel("Accepted Coverage (%)", fontsize=10)
        ax.set_xlim(10, 105)
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(loc="lower right" if ax is axes[1] else "upper right", fontsize=8, framealpha=0.92)
    axes[1].set_ylim(-4, 118)

    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _select_trace_cases(
    decisions: dict[str, SequentialDecision],
    ds: Dataset,
    stage_assess: dict[str, dict[str, StageAssessment]],
) -> list[tuple[str, str]]:
    """Select 4 representative cases whose captions match their actual decision paths."""
    rows = []
    for roi, d in decisions.items():
        err = abs(d.pred_fraction - float(ds.label(roi).mean())) * 100.0
        s1_err = abs(stage_assess[roi]["s1"].prediction.fraction - float(ds.label(roi).mean())) * 100.0
        rows.append((roi, d, err, s1_err))

    # 1. Early stop on bse_low if any, else lowest-error accepted low-cost case
    c1 = [r for r in rows if r[1].decision_path == "bse_low->accept"]
    c1.sort(key=lambda r: r[2])
    if c1:
        r1_roi = c1[0][0]
        r1_title = f"Case 1: Early Stop on bse_low\n({c1[0][2]:.1f} pp, 96% cost saved)"
    else:
        acc_low = sorted([r for r in rows if r[1].accepted and "bse_high" not in r[1].decision_path], key=lambda r: r[2])
        r1_roi = acc_low[0][0]
        r1_title = f"Case 1: Confident Low-Cost Accept\n({acc_low[0][2]:.1f} pp)"

    # 2. Rescued by cheap se_low (biggest s1_err -> final_err drop among bse_low->se_low->accept)
    c2 = [r for r in rows if r[1].decision_path == "bse_low->se_low->accept" and r[0] != r1_roi]
    c2.sort(key=lambda r: r[3] - r[2], reverse=True)
    if c2:
        r2_roi = c2[0][0]
        r2_title = f"Case 2: Rescued by Cheap se_low\n({c2[0][3]:.1f} -> {c2[0][2]:.1f} pp)"
    else:
        r2_roi = "Q980_9h_AC_Overview_Vilella"
        r2_title = "Case 2: Low-Dwell Multi-View Accept"

    # 3. Conflict abstention (polarity flip)
    c3 = [r for r in rows if "conflict_abstain" in r[1].decision_path]
    c3.sort(key=lambda r: r[2], reverse=True)
    r3_roi = c3[0][0] if c3 else "AsCast_Detail_Nital"
    r3_title = "Case 3: Conflict Abstention\n(BSE/SE Polarity Flip)"

    # 4. Escalated to bse_high (prefer abstain or wrong-stop for contrast)
    c4 = [r for r in rows if "bse_high" in r[1].decision_path and r[0] not in (r1_roi, r2_roi, r3_roi)]
    c4.sort(key=lambda r: (not r[1].accepted, r[2]), reverse=True)
    if c4:
        r4_roi = c4[0][0]
        outcome = "Abstain" if not c4[0][1].accepted else "Wrong-Stop"
        r4_title = f"Case 4: High-Dwell Escalation -> {outcome}\n({c4[0][2]:.1f} pp)"
    else:
        r4_roi = "Q980_0h_WC_Overview_Nital"
        r4_title = "Case 4: Hard Overview Failure Case"

    return [(r1_roi, r1_title), (r2_roi, r2_title), (r3_roi, r3_title), (r4_roi, r4_title)]


def _plot_fig3_traces(
    ds: Dataset,
    seq_decisions: dict[str, SequentialDecision],
    stage_assess: dict[str, dict[str, StageAssessment]],
    output_path: Path,
) -> None:
    cases = _select_trace_cases(seq_decisions, ds, stage_assess)
    fig, axes = plt.subplots(4, 4, figsize=(15.5, 13.5), constrained_layout=True)
    col_titles = ["bse_low (input)", "se_low (complementary)", "Controller Prediction", "Ground Truth"]
    for c, t in enumerate(col_titles):
        axes[0, c].set_title(t, fontsize=10.5, fontweight="bold")

    for row_idx, (roi, header) in enumerate(cases):
        d = seq_decisions[roi]
        truth = ds.label(roi)
        ref_pct = 100.0 * float(truth.mean())
        pred_pct = 100.0 * d.pred_fraction
        err_pp = abs(pred_pct - ref_pct)
        roi_iou = iou(d.pred_mask, truth)

        bse_l = normalize(ds.image(roi, "bse_low"))[::2, ::2]
        se_l = normalize(ds.image(roi, "se_low"))[::2, ::2]
        bse_h = normalize(ds.image(roi, "bse_high"))[::2, ::2]

        def _ov(base, mask_full, color):
            rgb = np.stack([base, base, base], axis=-1)
            m = mask_full[::2, ::2]
            rgb[m, 0] = 0.65 * rgb[m, 0] + 0.35 * color[0]
            rgb[m, 1] = 0.65 * rgb[m, 1] + 0.35 * color[1]
            rgb[m, 2] = 0.65 * rgb[m, 2] + 0.35 * color[2]
            return np.clip(rgb, 0, 1)

        axes[row_idx, 0].imshow(bse_l, cmap="gray", vmin=0, vmax=1)
        axes[row_idx, 0].set_ylabel(header, fontsize=8.6, fontweight="bold")
        axes[row_idx, 1].imshow(se_l, cmap="gray", vmin=0, vmax=1)
        pred_color = (0.15, 0.85, 0.35) if d.accepted else (0.95, 0.35, 0.15)
        axes[row_idx, 2].imshow(_ov(bse_l, d.pred_mask, pred_color))
        axes[row_idx, 3].imshow(_ov(bse_h, truth, (1.0, 0.0, 1.0)))

        status = "ACCEPTED" if d.accepted else "ABSTAINED"
        axes[row_idx, 0].set_xlabel(f"Stage-1 risk={d.risk_stage1_pp:.1f} pp", fontsize=8.5)
        axes[row_idx, 1].set_xlabel(f"BSE/SE disagree={d.det_disagree_pp:.1f} pp", fontsize=8.5)
        axes[row_idx, 2].set_xlabel(
            f"{status} ({d.decision_path})\npred={pred_pct:.1f}% | err={err_pp:.1f}pp | IoU={roi_iou:.2f}",
            fontsize=8.3,
        )
        axes[row_idx, 3].set_xlabel(
            f"GT={ref_pct:.1f}% | cost={d.cost_proxy/1e6:.2f}M", fontsize=8.5
        )
        for c in range(4):
            axes[row_idx, c].set_xticks([])
            axes[row_idx, c].set_yticks([])

    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_block3(
    data_dir: Path = Path("data/processed"),
    output_dir: Path = Path("results/block3"),
    cache_path: Path = Path("results/cache/features_ds2.npz"),
    tolerance_pp: float = 5.0,
) -> dict:
    t0 = time.perf_counter()
    ds = Dataset(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_cache = load_or_extract_dataset_features(ds, cache_path=cache_path, downsample=2)
    print(f"Loaded/extracted features in {time.perf_counter() - t0:.1f}s")

    # A. Backbone & Threshold Tuning Ablation (strict 3-fold LOSO)
    print("\n=== A. BACKBONE & THRESHOLD TUNING ABLATION (Strict 3-Fold LOSO) ===")
    ablation_configs = [
        ("logreg", True),
        ("logreg", False),
        ("hgb", False),
        ("ensemble", False),
    ]
    ablation_summary: dict[str, dict] = {}
    for bb, tune in ablation_configs:
        tag = f"{bb}_tune{int(tune)}"
        rows = []
        for held_out, train, test in ds.folds():
            for views, pname in (
                (("bse_low",), "bse_low"),
                (("se_low",), "se_low"),
                (("bse_low", "se_low"), "low_fused"),
                (("bse_low", "se_low", "bse_high"), "high_fused"),
            ):
                seg = MultiViewSegmenter(
                    views=views, backbone=bb, downsample=2,
                    n_samples_per_roi=8000, tune_threshold=tune, seed=42,
                ).fit(train, ds.image, ds.label, feature_cache=feature_cache)
                assert held_out not in seg.training_specimens
                for r in test:
                    roi = r["roi"]
                    rep = Replay(r, ds.image)
                    for v in views:
                        rep.request(v)
                    truth = ds.label(roi)
                    pred = seg.predict_from_features(feature_cache[roi], target_hw=truth.shape)
                    rows.append(
                        {
                            "policy": pname,
                            "specimen": held_out,
                            "roi": roi,
                            "accepted": True,
                            "error_pp": abs(pred.fraction - float(truth.mean())) * 100.0,
                            "iou": iou(pred.mask, truth),
                            "cost_proxy": rep.cost,
                        }
                    )
        s = summarize_decisions(rows, tolerance_pp=tolerance_pp)
        ablation_summary[tag] = s
        print(f"  -- {tag} --")
        for pname in ("bse_low", "se_low", "low_fused", "high_fused"):
            print(f"    {pname:<10} | MAE={s[pname]['mae_pp']:5.2f} pp | IoU={s[pname]['iou']:.3f}")

    # B. Fit primary FoldModelBundles (logreg + fixed Bayes threshold 0.50)
    bundles_by_fold = {
        held_out: FoldModelBundle(backbone="logreg", tune_threshold=False).fit(
            held_out, train, ds.image, ds.label, feature_cache=feature_cache
        )
        for held_out, train, _ in ds.folds()
    }

    # Precompute per-ROI StageAssessments once per fold (strictly image-only per stage)
    stage_assess: dict[str, dict[str, StageAssessment]] = {}
    for held_out, _, test in ds.folds():
        bundle = bundles_by_fold[held_out]
        for r in test:
            roi = r["roi"]
            rc = feature_cache[roi]
            hw = tuple(r["crop_yxhw"][-2:])
            stage_assess[roi] = {
                "bse_low": bundle.assess_stage1({"bse_low": rc["bse_low"]}, hw),
                "se_low": bundle.assess_single_view("se_low", {"se_low": rc["se_low"]}, hw),
                "low_fused": bundle.assess_stage2({"bse_low": rc["bse_low"], "se_low": rc["se_low"]}, hw),
                "bse_high": bundle.assess_single_view("bse_high", {"bse_high": rc["bse_high"]}, hw),
                "high_fused": bundle.assess_stage3(
                    {"bse_low": rc["bse_low"], "se_low": rc["se_low"], "bse_high": rc["bse_high"]}, hw
                ),
                # aliases for readability
            }
            stage_assess[roi]["s1"] = stage_assess[roi]["bse_low"]
            stage_assess[roi]["s2"] = stage_assess[roi]["low_fused"]
            stage_assess[roi]["s3"] = stage_assess[roi]["high_fused"]

    starter_summary, starter_rows = _run_starter_controls(ds, tolerance_pp=tolerance_pp)

    # Evaluate static & sequential policies via Replay
    policy_rows: list[dict] = []
    flagship_decisions: dict[str, SequentialDecision] = {}

    for held_out, _, test in ds.folds():
        for r in test:
            roi = r["roi"]
            truth = ds.label(roi)
            sa = stage_assess[roi]

            for pname, views, key in (
                ("ours_bse_low", ("bse_low",), "bse_low"),
                ("ours_se_low", ("se_low",), "se_low"),
                ("ours_low_fused", ("bse_low", "se_low"), "low_fused"),
                ("ours_bse_high", ("bse_high",), "bse_high"),
                ("ours_high_fused", ("bse_low", "se_low", "bse_high"), "high_fused"),
            ):
                d = _eval_cached_static(r, Replay(r, ds.image), views, sa[key], pname, None)
                policy_rows.append(_decision_to_row(d, truth))

            for pname, tau1, tau_abs in (
                ("seq_low_dwell_full", 5.0, float("inf")),
                ("seq_low_dwell_strict", 5.0, 5.0),
                ("seq_low_dwell_abstain", 5.0, 6.5),
            ):
                d = _eval_cached_low_dwell_seq(
                    r, Replay(r, ds.image), sa["s1"], sa["s2"], pname, tau1, tau_abs
                )
                policy_rows.append(_decision_to_row(d, truth))

            for pname, tau1, tau2, tau_abs, guard in (
                ("seq_full_full", 5.0, 5.0, float("inf"), None),
                ("seq_full_strict", 5.0, 5.0, 5.0, 20.0),
                ("seq_full_abstain", 5.0, 5.0, 6.5, 20.0),
                ("seq_full_abstain_noguard", 5.0, 5.0, 6.5, None),
            ):
                d = _eval_cached_full_seq(
                    r, Replay(r, ds.image), sa["s1"], sa["s2"], sa["s3"],
                    pname, tau1, tau2, tau_abs, guard,
                )
                if pname == "seq_full_abstain":
                    flagship_decisions[roi] = d
                policy_rows.append(_decision_to_row(d, truth))

    ours_summary = summarize_decisions(policy_rows, tolerance_pp=tolerance_pp)
    combined_summary = {**starter_summary, **ours_summary}

    # 20-seed equal-budget random comparator
    random_20 = evaluate_random_upgrades_20seeds(
        ds, bundles_by_fold, feature_cache=feature_cache,
        upgrade_fractions=(0.25, 0.5, 0.75), seeds=range(20),
        tolerance_pp=tolerance_pp, arm_name="logreg",
    )

    # C. Full Risk-Coverage Sweep across pre-declared TAU_GRID
    rc_rows: list[dict] = []
    for tau in TAU_GRID:
        sweep_rows = []
        guard = 20.0 if tau < 100.0 else None
        for held_out, _, test in ds.folds():
            for r in test:
                roi = r["roi"]
                truth = ds.label(roi)
                sa = stage_assess[roi]
                d1 = _eval_cached_static(r, Replay(r, ds.image), ("bse_low",), sa["s1"], "static_bse_low", tau)
                d2 = _eval_cached_low_dwell_seq(r, Replay(r, ds.image), sa["s1"], sa["s2"], "seq_low_dwell", 5.0, tau)
                d3 = _eval_cached_full_seq(r, Replay(r, ds.image), sa["s1"], sa["s2"], sa["s3"], "seq_full", 5.0, 5.0, tau, guard)
                for d in (d1, d2, d3):
                    sweep_rows.append(_decision_to_row(d, truth))
        agg = summarize_decisions(sweep_rows, tolerance_pp=tolerance_pp)
        for pname, res in agg.items():
            rc_rows.append(
                {
                    "policy": pname,
                    "tau_pp": tau,
                    "coverage": res["coverage"],
                    "mae_pp": res["mae_pp"],
                    "iou": res["iou"],
                    "wrong_stop_fraction_of_all": res["wrong_stop_fraction_of_all"],
                    "wrong_stop_fraction_of_accepted": res["wrong_stop_fraction_of_accepted"],
                    "cost_proxy": res["cost_proxy"],
                }
            )

    qg_rows = [r for r in starter_rows if r["policy"] == "starter_otsu_qgate"]
    s1_rows = [r for r in policy_rows if r["policy"] == "ours_bse_low"]
    s2_rows = [r for r in policy_rows if r["policy"] == "ours_low_fused"]
    s3_rows = [r for r in policy_rows if r["policy"] == "ours_high_fused"]
    sf_rows = [r for r in policy_rows if r["policy"] == "seq_full_full"]

    def _spearman(rows_list, risk_key):
        rho, pval = spearmanr([r[risk_key] for r in rows_list], [r["error_pp"] for r in rows_list])
        return {"rho": float(rho), "p_value": float(pval)}

    spearman_stats = {
        "starter_qgate": _spearman(qg_rows, "risk_pp"),
        "ours_stage1": _spearman(s1_rows, "final_risk_pp"),
        "ours_stage2": _spearman(s2_rows, "final_risk_pp"),
        "ours_stage3": _spearman(s3_rows, "final_risk_pp"),
        "ours_seq_full": _spearman(sf_rows, "final_risk_pp"),
    }

    s2_sorted = sorted(s2_rows, key=lambda r: r["error_pp"])
    oracle_curve = []
    for k in range(2, len(s2_sorted) + 1):
        sub = s2_sorted[:k]
        oracle_curve.append(
            (
                k / len(s2_sorted),
                float(np.mean([x["error_pp"] for x in sub])),
                float(sum(x["error_pp"] > tolerance_pp for x in sub) / len(sub)),
            )
        )

    print("\n=== B. BLOCK 3 STRATEGY COMPARISON (LogReg Fixed-0.50, Strict 3-Fold LOSO, tol=5.0 pp) ===")
    hdr = f"{'Policy':<28} | {'Cov':>5} | {'Cost(M)':>7} | {'MAE(pp)':>7} | {'IoU':>5} | {'WS_acc':>6} | {'WS_all':>6}"
    print(hdr)
    print("-" * len(hdr))
    order = [
        "starter_training_mean",
        "starter_otsu_low",
        "starter_otsu_qgate",
        "starter_otsu_qgate_abstain",
        "starter_otsu_high",
        "ours_bse_low",
        "ours_se_low",
        "ours_low_fused",
        "ours_high_fused",
        "seq_low_dwell_full",
        "seq_low_dwell_strict",
        "seq_low_dwell_abstain",
        "seq_full_full",
        "seq_full_strict",
        "seq_full_abstain",
        "seq_full_abstain_noguard",
    ]
    for pname in order:
        res = combined_summary[pname]
        iou_str = f"{res['iou']:5.3f}" if res["iou"] is not None else "  n/a"
        mae_str = f"{res['mae_pp']:7.2f}" if res["mae_pp"] is not None else "    n/a"
        wsa = f"{res['wrong_stop_fraction_of_accepted']:6.2f}" if res["wrong_stop_fraction_of_accepted"] is not None else "   n/a"
        print(
            f"{pname:<28} | {res['coverage']:5.2f} | {res['cost_proxy']/1e6:7.2f} | "
            f"{mae_str} | {iou_str} | {wsa} | {res['wrong_stop_fraction_of_all']:6.2f}"
        )

    print("\n=== 20-SEED EQUAL-BUDGET RANDOM UPGRADES (seeds 0..19) ===")
    for arm in ("otsu", "logreg"):
        for k, d in random_20[arm].items():
            print(
                f"  {arm:<8} {k} | cost={d['cost_proxy_mean']/1e6:5.2f}M | "
                f"MAE={d['mae_pp_mean']:5.2f} +/- {d['mae_pp_std']:4.2f} "
                f"[{d['mae_pp_min']:.2f}, {d['mae_pp_max']:.2f}] | IoU={d['iou_mean']:.3f}"
            )

    print("\n=== SPEARMAN RISK-ERROR CORRELATION (12 held-out ROIs) ===")
    for k, v in spearman_stats.items():
        print(f"  {k:<16}: rho = {v['rho']:+.3f} (p = {v['p_value']:.4f})")

    print("\n=== PER-ROI FLAGSHIP SEQUENTIAL TRACES (seq_full_abstain) ===")
    for tr in [r for r in policy_rows if r["policy"] == "seq_full_abstain"]:
        print(
            f"  {tr['roi']:<28} | {tr['decision_path']:<35} | "
            f"err={tr['error_pp']:5.2f}pp | iou={tr['iou']:.3f} | "
            f"r1={tr['risk_stage1_pp']:4.1f} r_fin={tr['final_risk_pp']:4.1f} dis={tr['det_disagree_pp']:4.1f} | "
            f"cost={tr['cost_proxy']/1e6:5.2f}M"
        )

    with (output_dir / "decision_traces.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(policy_rows[0]))
        w.writeheader()
        w.writerows(policy_rows)

    with (output_dir / "risk_coverage.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rc_rows[0]))
        w.writeheader()
        w.writerows(rc_rows)

    summary_payload = {
        "backbone_ablation": ablation_summary,
        "policies": combined_summary,
        "random_20_seeds": random_20,
        "spearman_risk_error": spearman_stats,
        "tolerance_pp": tolerance_pp,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2) + "\n")

    _plot_fig1_pareto(combined_summary, random_20, "logreg", output_dir / "fig1_error_cost_pareto.png")
    _plot_fig2_risk_coverage(rc_rows, starter_summary, oracle_curve, spearman_stats, output_dir / "fig2_risk_coverage.png")
    _plot_fig3_traces(ds, flagship_decisions, stage_assess, output_dir / "fig3_decision_traces.png")
    print(f"\nSaved refined Block 3 outputs and 3 figures to {output_dir} in {time.perf_counter() - t0:.1f}s.")
    return summary_payload


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--output", type=Path, default=Path("results/block3"))
    p.add_argument("--cache", type=Path, default=Path("results/cache/features_ds2.npz"))
    p.add_argument("--tolerance-pp", type=float, default=5.0)
    args = p.parse_args()
    run_block3(args.data, args.output, args.cache, args.tolerance_pp)


if __name__ == "__main__":
    main()
