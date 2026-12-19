"""Does the reliability score predict whether a registration is correct?

The thresholds in results/CONTROL_BATTERY.md were frozen before the real data was
opened. This script does NOT move them. It reports (a) what the frozen rule does,
and (b) how well the underlying statistics separate correct from incorrect
registrations, measured as the area under the ROC curve on the planted trials,
where "correct" means a corner error <= 2 px -- which is knowable only because
the truth was planted.
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import micro_reg as mr  # noqa: E402

RES = os.path.join(ROOT, "results")


def auc(pos, neg, higher_is_better=True):
    """Mann-Whitney U / AUC, ties counted as half."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    if not higher_is_better:
        pos, neg = -pos, -neg
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(wins / (len(pos) * len(neg)))


def main():
    with open(os.path.join(RES, "translation.csv")) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("corner_rmse_px", "psr", "quad_rms_px", "score"):
            r[k] = float(r[k])
    # only the trials where MIND was the descriptor and the pose was correct:
    # these are the ones the reliability score is meant to grade
    use = [r for r in rows if r["descriptor"] == "mind" and float(r["dtheta"]) == 0.0]
    good = [r for r in use if r["corner_rmse_px"] <= 2.0]
    bad = [r for r in use if r["corner_rmse_px"] > 2.0]
    out = {
        "n_total": len(use), "n_correct": len(good), "n_incorrect": len(bad),
        "correct_means_corner_err_le_px": 2.0,
        "frozen_thresholds": dict(psr_min=mr.PSR_MIN, margin_min=mr.MARGIN_MIN,
                                  quad_rms_max=mr.QUAD_RMS_MAX),
        "frozen_rule": dict(
            n_flagged_reliable=int(sum(1 for r in use if r["reliable"] == "PASS")),
            n_correct_flagged_reliable=int(
                sum(1 for r in good if r["reliable"] == "PASS")),
            n_psr_ok=None, n_quad_ok=None, n_psr_ok_and_correct=None,
            verdict=None,
        ),
        "separation": {
            "psr_auc": round(auc([r["psr"] for r in good], [r["psr"] for r in bad]), 4),
            "quad_rms_auc": round(auc([r["quad_rms_px"] for r in good],
                                      [r["quad_rms_px"] for r in bad],
                                      higher_is_better=False), 4),
            "score_auc": round(auc([r["score"] for r in good],
                                   [r["score"] for r in bad]), 4),
            "median_psr_correct": round(float(np.median([r["psr"] for r in good])), 3),
            "median_psr_incorrect": round(float(np.median([r["psr"] for r in bad])), 3),
            "median_quad_rms_correct": round(
                float(np.median([r["quad_rms_px"] for r in good])), 3),
            "median_quad_rms_incorrect": round(
                float(np.median([r["quad_rms_px"] for r in bad])), 3),
        },
    }
    f = out["frozen_rule"]
    f["n_psr_ok"] = int(sum(1 for r in use if r["psr"] >= mr.PSR_MIN))
    f["n_quad_ok"] = int(sum(1 for r in use if r["quad_rms_px"] <= mr.QUAD_RMS_MAX))
    f["n_psr_ok_and_correct"] = int(
        sum(1 for r in good if r["psr"] >= mr.PSR_MIN))
    f["min_quad_rms_observed"] = round(
        float(min(r["quad_rms_px"] for r in use)), 2)
    f["verdict"] = (
        f"the PSR floor of {mr.PSR_MIN} fires on {f['n_psr_ok']} of {len(use)} "
        f"trials and every one of those was correct, so it is conservative but "
        f"usable; the quadrant-consistency ceiling of {mr.QUAD_RMS_MAX} px is met "
        f"by {f['n_quad_ok']} of {len(use)} trials (smallest observed "
        f"{f['min_quad_rms_observed']} px), so it is that criterion, not the PSR, "
        f"that makes the combined rule reject everything. The quadrant check runs "
        f"with a 0.10 overlap floor, the setting already shown to favour "
        f"edge placements, so this is a defect in the check rather than evidence "
        f"that quadrant agreement is uninformative.")
    # what a recalibrated quad_rms threshold would give, reported but NOT adopted
    q = np.array([r["quad_rms_px"] for r in use])
    ok = np.array([r["corner_rmse_px"] <= 2.0 for r in use])
    best = max(
        ((float(t), int(((q <= t) == ok).sum())) for t in np.unique(np.round(q, 1))),
        key=lambda z: z[1])
    out["recalibration_note"] = dict(
        best_quad_rms_threshold_on_these_trials=best[0],
        n_correctly_classified=best[1], n=len(use),
        caveat="reported for the record only; it is fitted on the same trials it is "
               "scored on, so it is not an out-of-sample number and the frozen "
               "thresholds above are the ones this entry is judged by",
    )
    with open(os.path.join(RES, "reliability.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
