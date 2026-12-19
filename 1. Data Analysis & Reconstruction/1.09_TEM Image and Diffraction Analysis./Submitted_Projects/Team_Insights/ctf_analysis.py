"""Estimator-specific defocus correction. Never silently clips live results."""
import json
import math
from pathlib import Path

import numpy as np

MODEL = json.loads(Path(__file__).with_name("bias_model.json").read_text(encoding="utf-8"))
DEFOCUS_RANGE_NM = (-150.0, -20.0)
ASTIGMATISM_RANGE_NM = (0.0, 40.0)
FIT_SCORE_MIN = float(MODEL.get("quality_threshold", 0.4))

def correct_ctf(defocus, astigmatism, angle, *, clip=False, fit_score=None):
    """Apply the historical bias only to original TEM-view fit parameters.

    clip=True reproduces historical challenge-prior clipping explicitly.
    This is not a raw-image fit, or a correction calibrated for other estimators.
    """
    d, a, theta = map(float, (defocus, astigmatism, angle))
    if not all(map(math.isfinite, (d, a, theta))) or a < 0:
        raise ValueError("Finite parameters and nonnegative astigmatism are required.")
    corrected = d - float(MODEL["defocus_bias_nm"])
    if not math.isfinite(corrected):
        raise ValueError("Corrected defocus is not finite.")
    outside_d = not DEFOCUS_RANGE_NM[0] <= corrected <= DEFOCUS_RANGE_NM[1]
    outside_a = not ASTIGMATISM_RANGE_NM[0] <= a <= ASTIGMATISM_RANGE_NM[1]
    out_d = float(np.clip(corrected, *DEFOCUS_RANGE_NM)) if clip else corrected
    out_a = float(np.clip(a, *ASTIGMATISM_RANGE_NM)) if clip else a
    score = None if fit_score is None else float(fit_score)
    if score is not None and (not math.isfinite(score) or not 0 <= score <= 1):
        raise ValueError("Original fit score must be between 0 and 1.")
    reasons = []
    if score is None:
        reasons.append("Original fit score unavailable; reliability not screened.")
    elif score < FIT_SCORE_MIN:
        reasons.append("Original fit score below provisional screening threshold.")
    if outside_d or outside_a:
        reasons.append("Values outside historical challenge-prior ranges; inspect the original fit.")
    return {
        "defocus_nm": out_d,
        "astigmatism_nm": out_a,
        "astigmatism_deg": theta % 180,
        "raw_defocus_nm": d,
        "raw_astigmatism_nm": a,
        "unclipped_defocus_nm": corrected,
        "unclipped_astigmatism_nm": a,
        "defocus_clipped": out_d != corrected,
        "astigmatism_clipped": out_a != a,
        "outside_challenge_defocus_range": outside_d,
        "outside_challenge_astigmatism_range": outside_a,
        "legacy_challenge_clipping": bool(clip),
        "fit_score": score,
        "fit_score_threshold": FIT_SCORE_MIN,
        "requires_review": bool(reasons),
        "review_reasons": reasons,
        "astigmatism_ratio_caution": a > 0.75 * abs(d),
    }
