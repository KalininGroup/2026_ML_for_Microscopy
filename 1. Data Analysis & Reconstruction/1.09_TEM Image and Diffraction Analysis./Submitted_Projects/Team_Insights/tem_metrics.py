"""Paired, group-aware descriptive validation; not experimental evidence."""
import numpy as np
import pandas as pd

def paired_validation(df, threshold=0.4, error_tolerance=5.0, seed=2026, n_boot=10000):
    required = ["group", "defocus_AE", "corrected_AE", "score"]
    if not all(c in df for c in required):
        raise ValueError("Validation CSV missing required columns.")
    data = df.copy()
    for col in required[1:]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    good = data["group"].notna()
    good &= np.isfinite(data["defocus_AE"]) & np.isfinite(data["corrected_AE"])
    good &= (data["defocus_AE"] >= 0) & (data["corrected_AE"] >= 0)
    paired = data.loc[good].copy()
    if not len(paired):
        raise ValueError("No valid paired rows.")
    paired["review_required"] = (~np.isfinite(paired["score"]) |
        (paired["score"] < threshold) | (paired["score"] > 1))
    paired["large_error"] = paired["corrected_AE"] > error_tolerance
    groups = paired.groupby("group").agg(
        Images=("defocus_AE", "size"),
        Original_MAE=("defocus_AE", "mean"),
        Corrected_MAE=("corrected_AE", "mean"),
        Flagged=("review_required", "sum"),
        Large_errors=("large_error", "sum"),
    )
    diff = (groups.Original_MAE - groups.Corrected_MAE).to_numpy()
    ci = np.percentile(np.random.default_rng(seed).choice(
        diff, size=(n_boot, len(diff))).mean(axis=1), [2.5, 97.5])
    review, large = paired.review_required, paired.large_error
    accepted = paired.loc[~review]
    out = {
        "paired_simulated_images": len(paired),
        "excluded_unpaired_rows": len(data)-len(paired),
        "independent_groups": len(groups),
        "original_defocus_MAE_nm": float(paired.defocus_AE.mean()),
        "corrected_defocus_MAE_nm": float(paired.corrected_AE.mean()),
        "original_group_mean_AE_nm": float(groups.Original_MAE.mean()),
        "corrected_group_mean_AE_nm": float(groups.Corrected_MAE.mean()),
        "original_group_median_AE_nm": float(groups.Original_MAE.median()),
        "corrected_group_median_AE_nm": float(groups.Corrected_MAE.median()),
        "group_mean_improvement_nm": float(diff.mean()),
        "group_bootstrap_ci95_nm": [float(ci[0]), float(ci[1])],
        "groups_improved": int((diff > 0).sum()),
        "groups_flagged": int((groups.Flagged > 0).sum()),
        "accepted_images": int((~review).sum()),
        "flagged_images": int(review.sum()),
        "coverage_percent": float(100 * (~review).mean()),
        "accepted_mae_nm": float(accepted.corrected_AE.mean()) if len(accepted) else None,
        "true_positives": int((review & large).sum()),
        "true_negatives": int((~review & ~large).sum()),
        "false_positives": int((review & ~large).sum()),
        "false_negatives": int((~review & large).sum()),
        "fit_score_threshold": float(threshold),
        "defocus_tolerance_nm": float(error_tolerance),
        "scope": "Held-out simulations from the calibration simulator only; not validation of the new exploratory fitter or experimental evidence.",
        "screening_scope": "Provisional threshold; its independent selection has not been established. Four large-error images belong to one independent group on this dataset. Screening accuracy is not independently validated.",
    }
    return out, groups, paired
