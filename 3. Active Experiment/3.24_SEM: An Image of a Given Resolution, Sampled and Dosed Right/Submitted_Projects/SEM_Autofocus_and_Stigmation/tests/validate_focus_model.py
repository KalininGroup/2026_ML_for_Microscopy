"""Synthetic validation of the focus fit: 12 cases with known focus and astigmatism.

    python -m tests.validate_focus_model

Prints focus error and astigmatism error per case, their median and maximum, and the
RMS of the z-scores (error / Hessian sigma); an RMS of 1 means calibrated uncertainties.
"""
import math

import numpy as np

from sem_s1.analytical.model import Frames, fit
from tests.test_focus_model import blur, specimen


def main(n=12):
    ez, ea, zz = [], [], []
    for seed in range(n):
        rng = np.random.default_rng(100 + seed)
        dz, ax, ay = rng.uniform(-0.4e-6, 0.4e-6, 3)
        truth_wd, guess = 6.0e-3 + dz, 6.0e-3
        im = specimen(rng)
        frames = Frames(3e-9, 8e-3)
        for wd in (guess - 0.6e-6, guess + 0.6e-6):
            frames.add(rng.poisson(np.maximum(blur(im, wd - truth_wd, ax, ay), 0) * 200.0).astype(float), wd)
        (wd, fx, fy), cov, _ = fit(frames, guess, 1.2e-6, n_grid=49)
        err = np.array([wd - truth_wd, fx - ax, fy - ay])
        sig = np.sqrt(np.maximum(np.diag(cov), 1e-30))
        ez.append(abs(err[0])); ea.append(math.hypot(err[1], err[2])); zz.extend(err / sig)
        print("case %2d  dz %+5.0f nm  A1 (%+4.0f, %+4.0f) nm  focus error %5.1f nm  A1 error %5.1f nm  z %s"
              % (seed, dz * 1e9, ax * 1e9, ay * 1e9, ez[-1] * 1e9, ea[-1] * 1e9, np.round(err / sig, 2)))
    zz = np.array(zz)
    print("focus error: median %.1f nm, max %.1f nm" % (np.median(ez) * 1e9, np.max(ez) * 1e9))
    print("A1 error:    median %.1f nm, max %.1f nm" % (np.median(ea) * 1e9, np.max(ea) * 1e9))
    print("z-score RMS: focus %.2f, A1x %.2f, A1y %.2f" % tuple(np.sqrt(np.mean(zz.reshape(-1, 3) ** 2, 0))))


if __name__ == "__main__":
    main()
