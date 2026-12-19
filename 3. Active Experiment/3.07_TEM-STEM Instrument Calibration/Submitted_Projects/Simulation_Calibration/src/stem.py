"""HAADF calibration using a nominal image followed by direct TEM-view fitting."""

import json
import os
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

DATA = Path(os.environ["CHALLENGE_ROOT"]) / "data/mystery-A"
META = json.loads((DATA / "README.json").read_text())
FIELDS = ("magCal", "scanAspect", "scanShear", "sourceSize")
LOW, HIGH = np.array([META["fit_these"][key]["allowed"] for key in FIELDS]).T
STEP = np.array([2e-5, 2e-5, 0.002, 0.001])
NOMINAL = np.array([1.0, 1.0, 0.0, 0.7])


def simulate(tem, params: np.ndarray, camera: float) -> np.ndarray:
    profile = dict(
        tem.profile(), camLCal=camera, **dict(zip(FIELDS, map(float, params)))
    )
    tem.set_profile(profile)
    tem.set(
        mode="stem",
        specimen="sto",
        detector="haadf",
        kV=200,
        corrector=True,
        fov_nm=5,
        defocus_nm=0,
    )
    if tem.state()["convergence_mrad"] != 22:
        raise ValueError("Unexpected convergence angle")
    return tem.acquire().image.astype(float)


def initial(image: np.ndarray, nominal: np.ndarray) -> np.ndarray:
    # Centre-weighted fit reduces the risk of matching the next unit cell.
    p = NOMINAL[:3].copy()
    for radius in (36, 85):
        y, x = np.mgrid[-radius:radius, -radius:radius]
        obs = image[y + 112, x + 112]

        def residual(q):
            mag, aspect, shear = q
            coords = [
                112 + mag * y * aspect,
                112 + mag * (x + y * np.tan(np.deg2rad(shear))),
            ]
            pred = map_coordinates(nominal, coords, order=1)
            return (
                (pred - pred.mean()) / pred.std() - (obs - obs.mean()) / obs.std()
            ).ravel()

        p = least_squares(residual, p, bounds=(LOW[:3], HIGH[:3])).x
    return np.r_[p, NOMINAL[-1]]


def fit(tem, image: np.ndarray, camera: float) -> dict:
    if (
        image.shape != (224, 224)
        or not np.isfinite(image).all()
        or image.min() < 0
        or image.std() == 0
    ):
        raise ValueError("Expected a finite, nonnegative, textured 224x224 image")
    obs = image.astype(float) / image.mean(dtype=float)
    start = initial(obs, simulate(tem, NOMINAL, camera))
    # Match the coefficient of variation after subtracting Poisson variance.
    contrast = np.sqrt(max(0.0, obs.var() - 1 / image.mean()))
    lo, hi = LOW[-1], HIGH[-1]
    for _ in range(10):
        start[-1] = (lo + hi) / 2
        trial = simulate(tem, start, camera)
        if trial.std() / trial.mean() > contrast:
            lo = start[-1]
        else:
            hi = start[-1]

    def error(p):
        pred = simulate(tem, p, camera)
        return (np.sqrt(pred / pred.mean()) - np.sqrt(obs)).ravel()

    def jac(p):
        r = error(p)
        step = np.where(p + STEP > HIGH, -STEP, STEP)
        return np.column_stack(
            [(error(p + d) - r) / s for d, s in zip(np.diag(step), step)]
        )

    result = least_squares(
        error, start, jac=jac, x_scale=STEP, bounds=(LOW, HIGH), max_nfev=30, ftol=1e-6
    )
    if not result.success:
        raise RuntimeError(result.message)
    pred = simulate(tem, result.x, camera)
    expected = pred * (image.mean() / pred.mean())
    if np.any(expected <= 0):
        raise ValueError("Invalid expected counts")
    return dict(
        params=dict(zip(FIELDS, result.x)),
        initial=start.tolist(),
        pearson_per_pixel=float(np.mean((image - expected) ** 2 / expected)),
        steps=result.nfev,
    )
