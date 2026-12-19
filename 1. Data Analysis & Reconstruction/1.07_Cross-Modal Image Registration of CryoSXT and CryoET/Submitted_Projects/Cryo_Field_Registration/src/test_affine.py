"""N0: the closed-form similarity matrix must agree with what _resample actually does.

A single bright pixel is pushed through the production resampler for a grid of
(mirror, rotation, scale); its landing place is compared with the matrix
prediction.  This control caught a sign error in the rotation block: before the
fix the error was up to 62 px, after it is sub-pixel.
Run: python -I src/test_affine.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import micro_reg as mr  # noqa: E402

# 1.0 px is this test's own resolution: the landing place is read as an integer
# argmax (+-0.5 px) and ndi.zoom rounds the output shape. The sign error this test
# was written to catch produced errors up to 62 px, so the tolerance does not blunt it.
TOL_PX = 1.0


def main():
    Hm, Wm = 61, 83
    p0 = (12, 25)
    rows = []
    for mir in (False, True):
        for th in (0.0, 17.0, -40.0, 90.0, 143.0, -176.0):
            for sc in (0.7, 1.0, 1.3):
                im = np.zeros((Hm, Wm), np.float32)
                im[p0] = 1.0
                out, _ = mr._resample(im, np.ones(im.shape, bool), mir, th, sc)
                idx = np.unravel_index(int(np.argmax(out)), out.shape)
                A = mr.similarity_affine(mir, th, sc, (0, 0), im.shape)
                pr = (A @ np.array([p0[0], p0[1], 1.0]))[:2]
                err = float(np.hypot(idx[0] - pr[0], idx[1] - pr[1]))
                rows.append(dict(mirror=mir, theta=th, scale=sc,
                                 err_px=round(err, 3), passed=bool(err <= TOL_PX)))
    n = len(rows)
    npass = sum(r["passed"] for r in rows)
    worst = max(r["err_px"] for r in rows)
    out = dict(n_cases=n, n_passed=npass, tol_px=TOL_PX, worst_err_px=worst,
               all_passed=npass == n, rows=rows)
    with open(os.path.join(HERE, "..", "results", "affine_consistency.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"affine consistency: {npass}/{n} cases within {TOL_PX} px "
          f"(worst {worst:.3f} px)")
    return 0 if npass == n else 1


if __name__ == "__main__":
    sys.exit(main())
