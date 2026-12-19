"""Scoring.  Every accuracy number comes from the organizer evaluator (kit/starter_kit/evaluate.py,
compute_metrics); this module only adds interval width / interval score next to its coverage_90 and
checks that measured pixels were returned unchanged, and copies the evaluator's whole-frame numbers."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

KIT = Path(__file__).resolve().parents[1] / "kit" / "starter_kit"
if str(KIT) not in sys.path:
    sys.path.insert(0, str(KIT))
import evaluate  # noqa: E402  (organizer code)

Z90 = 1.645
KEYS = ("MSE", "PSNR", "SSIM", "Pearson", "MAE", "NRMSE", "max_error", "gradient_Pearson",
        "distribution_distance", "spectrum_error", "uncertainty_vs_error_Pearson", "coverage_90")


def score(raw, recon, mask, std=None):
    """raw: clean image exactly as the kit reads it (H,W) or (H,W,3); recon/std: (H,W) float;
    mask: True = missing.  Returns the organizer metrics on the missing pixels plus
    changed_observed (must be 0), interval width and interval score (both / data range)."""
    raw = np.asarray(raw)
    g = (raw[..., 0] if raw.ndim == 3 else raw).astype(np.float64)
    recon = np.asarray(recon, np.float64)
    out = {"changed_observed": int(np.count_nonzero(recon[~mask] != g[~mask])),
           "n_missing": int(mask.sum())}
    rec = np.repeat(recon[..., None], raw.shape[-1], -1) if raw.ndim == 3 else recon
    m = evaluate.compute_metrics(raw, rec, mask, std)
    out.update({k: m[k] for k in KEYS if k in m})
    out["missing_fraction"] = m["missing_fraction"]
    # whole-frame versions (organizer code, mask = None).  Two schedules with the same number of rows
    # leave different pixels unmeasured, so missing-pixel SSIM / gradient numbers are taken on different
    # pixel sets; these are on the same pixels for every schedule.
    for k in ("full_PSNR", "full_SSIM", "full_Pearson"):
        out[k] = m[k]
    gg = np.hypot(*np.gradient(evaluate._gray(evaluate._channels_last(raw))))
    gr = np.hypot(*np.gradient(evaluate._gray(evaluate._channels_last(rec))))
    out["full_gradient_Pearson"] = evaluate._corr(gg.ravel(), gr.ravel())
    if std is not None and mask.any():
        rng = float(g.max() - g.min()) or 1.0
        err = np.abs(g - recon)[mask]
        half = Z90 * np.asarray(std, np.float64)[mask]
        out["width_90"] = float(np.mean(2 * half) / rng)
        # Winkler / interval score for a central 90 % interval, normalised by the data range
        out["interval_score_90"] = float(np.mean(2 * half + (2 / 0.10) * np.maximum(err - half, 0)) / rng)
    return out
