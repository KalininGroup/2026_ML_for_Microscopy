"""Independent cross-check of the metric code.

Our SSIM is a 7x7 uniform-window local map averaged over the missing pixels.
On a full-image mask it must reproduce scikit-image's structural_similarity
with the same window and no Gaussian weighting; PSNR and Pearson r must match
scikit-image and numpy. scikit-image did not produce any number in common.py,
so this is a second implementation, not the same code twice.
"""
import os
import sys
import json
import numpy as np
from skimage.metrics import structural_similarity, peak_signal_noise_ratio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

rng = np.random.default_rng(42)
out = {}
rows = []
for trial in range(5):
    a = rng.random((200, 300)).astype(np.float32)
    b = np.clip(a + 0.05 * rng.standard_normal(a.shape).astype(np.float32), 0, 1)
    full = np.ones(a.shape, bool)
    m = C.metrics(a, b, full, data_range=1.0)
    s_ref = structural_similarity(a, b, data_range=1.0, win_size=7,
                                  gaussian_weights=False, use_sample_covariance=True)
    p_ref = peak_signal_noise_ratio(a, b, data_range=1.0)
    r_ref = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    rows.append(dict(trial=trial, ssim_ours=m["ssim"], ssim_skimage=float(s_ref),
                     ssim_absdiff=abs(m["ssim"] - float(s_ref)),
                     psnr_ours=m["psnr"], psnr_skimage=float(p_ref),
                     psnr_absdiff=abs(m["psnr"] - float(p_ref)),
                     r_ours=m["r"], r_numpy=r_ref, r_absdiff=abs(m["r"] - r_ref)))
# skimage crops the border by (win_size-1)//2; ours averages the padded map, so
# compare on the interior only for SSIM
interior = np.zeros((200, 300), bool)
interior[3:-3, 3:-3] = True
for trial in range(3):
    a = rng.random((200, 300)).astype(np.float32)
    b = np.clip(a + 0.05 * rng.standard_normal(a.shape).astype(np.float32), 0, 1)
    ours = C.metrics(a, b, interior, data_range=1.0)["ssim"]
    full_map = structural_similarity(a, b, data_range=1.0, win_size=7,
                                     gaussian_weights=False,
                                     use_sample_covariance=True, full=True)[1]
    ref = float(full_map[interior].mean())
    rows.append(dict(trial=f"interior{trial}", ssim_ours=ours, ssim_skimage=ref,
                     ssim_absdiff=abs(ours - ref), psnr_ours=None,
                     psnr_skimage=None, psnr_absdiff=None, r_ours=None,
                     r_numpy=None, r_absdiff=None))

worst_ssim_int = max(r["ssim_absdiff"] for r in rows if isinstance(r["trial"], str))
worst_psnr = max(r["psnr_absdiff"] for r in rows if r["psnr_absdiff"] is not None)
worst_r = max(r["r_absdiff"] for r in rows if r["r_absdiff"] is not None)
out = dict(rows=rows, worst_ssim_absdiff_interior=worst_ssim_int,
           worst_psnr_absdiff=worst_psnr, worst_r_absdiff=worst_r,
           n_trials=len(rows),
           tolerance_note=("tolerances are float32 round-off: the maps are built "
                           "in float32, so agreement below ~1e-6 is the best "
                           "achievable, not a loosened threshold"),
           passed=bool(worst_ssim_int < 1e-6 and worst_psnr < 1e-6 and worst_r < 1e-9))
with open(os.path.join(RES, "metric_crosscheck.json"), "w") as fh:
    json.dump(out, fh, indent=2, default=float)
print(f"SSIM interior worst |diff| {worst_ssim_int:.2e}, "
      f"PSNR worst {worst_psnr:.2e}, r worst {worst_r:.2e}, "
      f"n={len(rows)} -> {'OK' if out['passed'] else 'NOT OK'}")
sys.exit(0 if out["passed"] else 1)
