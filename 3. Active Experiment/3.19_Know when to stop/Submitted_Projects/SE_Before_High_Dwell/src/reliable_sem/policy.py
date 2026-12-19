"""Strictly Replay-bound sequential acquisition and abstention controllers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .benchmark import budget_matched_random
from .core import Replay, ThresholdModel, iou
from .features import extract_view_features
from .uncertainty import FoldModelBundle


@dataclass(frozen=True)
class SequentialDecision:
    roi: str
    specimen: str
    policy: str
    final_views: tuple[str, ...]
    pred_fraction: float
    pred_mask: np.ndarray
    accepted: bool
    decision_path: str
    risk_stage1_pp: float
    risk_stage2_pp: float | None
    risk_stage3_pp: float | None
    final_risk_pp: float
    det_disagree_pp: float
    epistemic_std_pp: float
    dwell_shift_pp: float
    cost_proxy: float


def _acquire_view_features(
    replay: Replay,
    view: str,
    downsample: int,
    roi_feature_cache: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Request a view through Replay and extract/retrieve ONLY that view's features."""
    obs = replay.request(view)
    target_hw = obs.image.shape
    if roi_feature_cache is not None and view in roi_feature_cache:
        return roi_feature_cache[view], target_hw
    feats, _, _ = extract_view_features(obs.image, downsample=downsample)
    return feats, target_hw


def run_low_dwell_sequential(
    region: dict,
    replay: Replay,
    bundle: FoldModelBundle,
    policy_name: str = "seq_low_dwell",
    tau_stop1_pp: float = 5.0,
    tau_abstain_pp: float = 6.5,
    roi_feature_cache: dict[str, np.ndarray] | None = None,
) -> SequentialDecision:
    """Sequential controller over low-dwell views only: bse_low -> {accept, request se_low -> accept/abstain}."""
    observed: dict[str, np.ndarray] = {}
    f_bse, hw = _acquire_view_features(
        replay, "bse_low", bundle.downsample, roi_feature_cache
    )
    observed["bse_low"] = f_bse
    s1 = bundle.assess_stage1(observed, hw)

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

    f_se, _ = _acquire_view_features(
        replay, "se_low", bundle.downsample, roi_feature_cache
    )
    observed["se_low"] = f_se
    s2 = bundle.assess_stage2(observed, hw)
    accepted = s2.risk_pp <= tau_abstain_pp
    path = "bse_low->se_low->accept" if accepted else "bse_low->se_low->abstain"
    return SequentialDecision(
        roi=region["roi"],
        specimen=region["specimen"],
        policy=policy_name,
        final_views=tuple(replay.requested),
        pred_fraction=s2.prediction.fraction,
        pred_mask=s2.prediction.mask,
        accepted=accepted,
        decision_path=path,
        risk_stage1_pp=s1.risk_pp,
        risk_stage2_pp=s2.risk_pp,
        risk_stage3_pp=None,
        final_risk_pp=s2.risk_pp,
        det_disagree_pp=s2.det_disagree_pp,
        epistemic_std_pp=s2.epistemic_std_pp,
        dwell_shift_pp=0.0,
        cost_proxy=replay.cost,
    )


def run_full_sequential(
    region: dict,
    replay: Replay,
    bundle: FoldModelBundle,
    policy_name: str = "seq_full",
    tau_stop1_pp: float = 5.0,
    tau_stop2_pp: float = 5.0,
    tau_abstain_pp: float = 6.5,
    conflict_guard_pp: float | None = 20.0,
    roi_feature_cache: dict[str, np.ndarray] | None = None,
) -> SequentialDecision:
    """Three-stage sequential controller: bse_low -> se_low -> (guard / bse_high) -> accept/abstain."""
    observed: dict[str, np.ndarray] = {}
    f_bse, hw = _acquire_view_features(
        replay, "bse_low", bundle.downsample, roi_feature_cache
    )
    observed["bse_low"] = f_bse
    s1 = bundle.assess_stage1(observed, hw)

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

    f_se, _ = _acquire_view_features(
        replay, "se_low", bundle.downsample, roi_feature_cache
    )
    observed["se_low"] = f_se
    s2 = bundle.assess_stage2(observed, hw)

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

    # Physics conflict guard: if BSE and SE disagree severely (e.g. polarity inversion),
    # higher BSE dwell cannot fix it -> abstain without wasting 10 us on bse_high.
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

    f_hi, _ = _acquire_view_features(
        replay, "bse_high", bundle.downsample, roi_feature_cache
    )
    observed["bse_high"] = f_hi
    s3 = bundle.assess_stage3(observed, hw)
    accepted = s3.risk_pp <= tau_abstain_pp
    path = (
        "bse_low->se_low->bse_high->accept"
        if accepted
        else "bse_low->se_low->bse_high->abstain"
    )
    return SequentialDecision(
        roi=region["roi"],
        specimen=region["specimen"],
        policy=policy_name,
        final_views=tuple(replay.requested),
        pred_fraction=s3.prediction.fraction,
        pred_mask=s3.prediction.mask,
        accepted=accepted,
        decision_path=path,
        risk_stage1_pp=s1.risk_pp,
        risk_stage2_pp=s2.risk_pp,
        risk_stage3_pp=s3.risk_pp,
        final_risk_pp=s3.risk_pp,
        det_disagree_pp=s3.det_disagree_pp,
        epistemic_std_pp=s3.epistemic_std_pp,
        dwell_shift_pp=s3.dwell_shift_pp,
        cost_proxy=replay.cost,
    )


def run_static_policy(
    region: dict,
    replay: Replay,
    bundle: FoldModelBundle,
    views: tuple[str, ...],
    policy_name: str,
    tau_abstain_pp: float | None = None,
    roi_feature_cache: dict[str, np.ndarray] | None = None,
) -> SequentialDecision:
    """Evaluate a fixed acquisition set through Replay with optional risk abstention."""
    observed: dict[str, np.ndarray] = {}
    hw = None
    for v in views:
        feats, hw = _acquire_view_features(
            replay, v, bundle.downsample, roi_feature_cache
        )
        observed[v] = feats
    assert hw is not None

    if views == ("bse_low",):
        s = bundle.assess_stage1(observed, hw)
        r1, r2, r3 = s.risk_pp, None, None
    elif views == ("bse_low", "se_low"):
        s = bundle.assess_stage2(observed, hw)
        r1, r2, r3 = None, s.risk_pp, None
    elif views == ("bse_low", "se_low", "bse_high"):
        s = bundle.assess_stage3(observed, hw)
        r1, r2, r3 = None, None, s.risk_pp
    elif len(views) == 1:
        s = bundle.assess_single_view(views[0], observed, hw)
        r1, r2, r3 = s.risk_pp, None, None
    else:
        raise ValueError(f"Unsupported static view tuple: {views}")

    accepted = True if tau_abstain_pp is None else (s.risk_pp <= tau_abstain_pp)
    suffix = "accept" if accepted else "abstain"
    return SequentialDecision(
        roi=region["roi"],
        specimen=region["specimen"],
        policy=policy_name,
        final_views=tuple(replay.requested),
        pred_fraction=s.prediction.fraction,
        pred_mask=s.prediction.mask,
        accepted=accepted,
        decision_path=f"{'+'.join(views)}->{suffix}",
        risk_stage1_pp=r1,
        risk_stage2_pp=r2,
        risk_stage3_pp=r3,
        final_risk_pp=s.risk_pp,
        det_disagree_pp=s.det_disagree_pp,
        epistemic_std_pp=s.epistemic_std_pp,
        dwell_shift_pp=s.dwell_shift_pp,
        cost_proxy=replay.cost,
    )


def summarize_decisions(rows: list[dict], tolerance_pp: float = 5.0) -> dict:
    """Aggregate ROI decisions inside each specimen, then macro-average across specimens."""
    result = {}
    for policy in sorted({r["policy"] for r in rows}):
        selected = [r for r in rows if r["policy"] == policy]
        by_specimen = []
        for specimen in sorted({r["specimen"] for r in selected}):
            group = [r for r in selected if r["specimen"] == specimen]
            accepted = [r for r in group if r["accepted"]]
            by_specimen.append(
                {
                    "specimen": specimen,
                    "n_rois": len(group),
                    "coverage": len(accepted) / len(group),
                    "mae_pp": float(np.mean([r["error_pp"] for r in accepted]))
                    if accepted
                    else None,
                    "iou": float(np.mean([r["iou"] for r in accepted]))
                    if accepted and all(r["iou"] is not None for r in accepted)
                    else None,
                    "wrong_stop_fraction_of_all": sum(
                        r["error_pp"] > tolerance_pp for r in accepted
                    )
                    / len(group),
                    "wrong_stop_fraction_of_accepted": sum(
                        r["error_pp"] > tolerance_pp for r in accepted
                    )
                    / len(accepted)
                    if accepted
                    else None,
                    "cost_proxy": float(np.mean([r["cost_proxy"] for r in group])),
                }
            )

        def mean(key):
            vals = [r[key] for r in by_specimen if r[key] is not None]
            return float(np.mean(vals)) if vals else None

        result[policy] = {
            "n_rois": len(selected),
            "per_specimen": by_specimen,
            **{
                k: mean(k)
                for k in (
                    "coverage",
                    "mae_pp",
                    "iou",
                    "wrong_stop_fraction_of_all",
                    "wrong_stop_fraction_of_accepted",
                    "cost_proxy",
                )
            },
        }
    return result


def evaluate_random_upgrades_20seeds(
    dataset,
    bundles_by_fold: dict[str, FoldModelBundle],
    feature_cache: dict[str, dict[str, np.ndarray]] | None = None,
    upgrade_fractions: tuple[float, ...] = (0.25, 0.5, 0.75),
    seeds: range = range(20),
    tolerance_pp: float = 5.0,
    arm_name: str = "ours",
) -> dict[str, dict]:
    """Benchmark equal-budget random bse_low->bse_high upgrades over 20 seeds."""
    # Precompute Otsu models and deterministic per-(roi, view) predictions per fold
    otsu_by_fold = {
        held_out: ThresholdModel("otsu").fit(train, dataset.image, dataset.label)
        for held_out, train, _ in dataset.folds()
    }
    pred_cache: dict[tuple[str, str, str], tuple[float, np.ndarray]] = {}
    for held_out, _, test in dataset.folds():
        bundle = bundles_by_fold[held_out]
        for region in test:
            roi = region["roi"]
            shape = tuple(region["crop_yxhw"][-2:])
            roi_cache = feature_cache[roi] if feature_cache else None
            for v in ("bse_low", "bse_high"):
                po = otsu_by_fold[held_out].predict(dataset.image(roi, v), v)
                pred_cache[("otsu", roi, v)] = (po.fraction, po.mask)
                feats = (
                    roi_cache[v]
                    if roi_cache is not None
                    else extract_view_features(
                        dataset.image(roi, v), downsample=bundle.downsample
                    )[0]
                )
                pl = bundle.models[v].predict_from_features({v: feats}, target_hw=shape)
                pred_cache[(arm_name, roi, v)] = (pl.fraction, pl.mask)

    summary_out: dict[str, dict] = {}
    for arm in ("otsu", arm_name):
        summary_out[arm] = {}
        for frac in upgrade_fractions:
            seed_maes, seed_ious, seed_ws, seed_costs = [], [], [], []
            for seed in seeds:
                rows = []
                for held_out, _, test in dataset.folds():
                    count = int(round(frac * len(test)))
                    costs = [
                        r["views"]["bse_high"]["dwell_s"]
                        * 1e6
                        * np.prod(r["crop_yxhw"][-2:])
                        for r in test
                    ]
                    upgrades = budget_matched_random(costs, set(range(count)), seed)
                    for i, region in enumerate(test):
                        roi = region["roi"]
                        replay = Replay(region, dataset.image)
                        replay.request("bse_low")
                        chosen = "bse_low"
                        if i in upgrades:
                            replay.request("bse_high")
                            chosen = "bse_high"
                        truth = dataset.label(roi)
                        p_frac, p_mask = pred_cache[(arm, roi, chosen)]
                        rows.append(
                            {
                                "policy": "rand",
                                "specimen": held_out,
                                "roi": roi,
                                "accepted": True,
                                "error_pp": abs(p_frac - float(truth.mean())) * 100.0,
                                "iou": iou(p_mask, truth),
                                "cost_proxy": replay.cost,
                            }
                        )
                agg = summarize_decisions(rows, tolerance_pp=tolerance_pp)["rand"]
                seed_maes.append(agg["mae_pp"])
                seed_ious.append(agg["iou"])
                seed_ws.append(agg["wrong_stop_fraction_of_accepted"])
                seed_costs.append(agg["cost_proxy"])

            summary_out[arm][f"frac_{frac:.2f}"] = {
                "upgrade_fraction": frac,
                "n_seeds": len(list(seeds)),
                "cost_proxy_mean": float(np.mean(seed_costs)),
                "mae_pp_mean": float(np.mean(seed_maes)),
                "mae_pp_std": float(np.std(seed_maes)),
                "mae_pp_min": float(np.min(seed_maes)),
                "mae_pp_max": float(np.max(seed_maes)),
                "iou_mean": float(np.mean(seed_ious)),
                "iou_std": float(np.std(seed_ious)),
                "wrong_stop_mean": float(np.mean(seed_ws)),
            }
    return summary_out
