"""Where is the zone axis? A band template finds it, the band model refines it.

Taken from src/kikuchi_align/bands.py (template) and forward_fit.py (fit) of the project. The
measured image and the model image pass through the same filter (imaging.Window), so they can be
compared directly.

A theory pattern is placed by: the zone axis [uvw], its pixel (`pole`), the in-plane rotation and
the scale of optics.Geometry. One image fixes only the sum of detector rotation and crystal
azimuth; that sum is the rotation here.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import least_squares

from .bandmodel import BandLibrary
from .crystal import GAAS_A, Crystal
from .imaging import REACH, Observation, Window, paired_edges
from .optics import CALIBRATION, Geometry, rotation_onto

# --- Template of the [110] band pattern, for the first position ---------------------------------

# Bands that contain [110]. The bands along {111} and (002) have the edge spacing of {222} and (004),
# because of multiple scattering; this was checked on the known frames.
TEMPLATE = {"2-22": (2, -2, 2), "-222": (-2, 2, 2), "004": (0, 0, 4), "2-20": (2, -2, 0), "1-13": (1, -1, 3), "-113": (-1, 1, 3)}
_GRID = np.arange(-REACH, REACH + 1.0)
_X, _Y = np.meshgrid(_GRID, _GRID)
_INSIDE = np.hypot(_X, _Y) <= 130


def band_width_px(hkl, lattice: float = GAAS_A) -> float:
    """2 theta_B in pixels at the EMI scale (small angles)."""
    return float(np.linalg.norm(hkl) / (lattice * 0.1) / CALIBRATION)


def template_lines(rotation: float) -> dict[str, tuple[float, float]]:
    """{name: (theta of the band normal in degrees, width in px)}.

    The template counts the rotation in the opposite sense: rotation = -(pattern rotation), modulo 180.
    """
    return {name: ((np.degrees(np.arctan2(l, (h - k) / np.sqrt(2))) + rotation) % 180, band_width_px((h, k, l)))
            for name, (h, k, l) in TEMPLATE.items()}


def _template_score(edge: np.ndarray, rotation: float, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Evidence of the template (two edges per band, averaged) with the zone axis at (x, y) from the beam."""
    total = 0.0
    for theta, width in template_lines(rotation).values():
        t = np.radians(theta)
        total = total + sum(paired_edges(edge, theta, x * np.cos(t) + y * np.sin(t), width)) / 2
    return total


def template_position(edge: np.ndarray, rotation: float) -> dict:
    """Best zone-axis position for a known rotation, px from the beam, and how unique it is."""
    score = np.zeros_like(_X)
    score[:] = _template_score(edge, rotation, _X, _Y)
    work = np.where(_INSIDE, score, -np.inf)
    i, j = np.unravel_index(work.argmax(), work.shape)
    i, j = np.clip(i, 2, len(_GRID) - 3), np.clip(j, 2, len(_GRID) - 3)
    dy, dx = (v.ravel() for v in np.mgrid[-2:3, -2:3])  # least-squares paraboloid over 5 x 5 px
    c = np.linalg.lstsq(np.stack([np.ones(25), dx, dy, dx**2, dx * dy, dy**2], axis=1), score[i - 2:i + 3, j - 2:j + 3].ravel(), rcond=None)[0]
    hessian = np.array([[2 * c[3], c[4]], [c[4], 2 * c[5]]])
    step = np.clip(np.linalg.solve(hessian, -c[1:3]), -2, 2) if np.all(np.linalg.eigvalsh(hessian) < 0) else np.zeros(2)
    x, y, best = float(_GRID[j] + step[0]), float(_GRID[i] + step[1]), float(score[i, j])
    second = np.where(_INSIDE & (np.hypot(_X - x, _Y - y) > 15), score, -np.inf).max()
    return dict(x=x, y=y, score=best, runner_up_ratio=float(second / best))


def template_rotation(edge: np.ndarray) -> float:
    """In-plane rotation (template sense, 0-180 deg) with the best score over all positions."""
    coarse_x, coarse_y = _X[_INSIDE & (_X % 2 == 0) & (_Y % 2 == 0)], _Y[_INSIDE & (_X % 2 == 0) & (_Y % 2 == 0)]
    x, y = _X[_INSIDE], _Y[_INSIDE]
    coarse = np.arange(0, 180, 3.0)
    best = coarse[np.argmax([_template_score(edge, r, coarse_x, coarse_y).max() for r in coarse])]
    fine = best + np.arange(-3, 3.01, 0.25)
    scores = np.array([_template_score(edge, r, x, y).max() for r in fine])
    k = int(np.clip(scores.argmax(), 1, len(fine) - 2))
    a, b, c = scores[k - 1:k + 2]
    bend = a - 2 * b + c
    return float((fine[k] + (0.125 * (a - c) / bend if bend < 0 else 0)) % 180)


# --- Placing a crystal on the detector ------------------------------------------------------------


def theory_frame(crystal: Crystal, uvw) -> np.ndarray:
    """Rows x, y, z of the crystal at rotation 0: z along [uvw], y along minus the part of [001]
    perpendicular to it ([010] if [uvw] is parallel to [001]), x = y cross z.

    For a cubic crystal and [110] this is x = (1-10) normal, y = -[001], z = [110], the frame in which
    the detector was calibrated.
    """
    z = crystal.direction(uvw)
    for reference in ((0, 0, 1), (0, 1, 0)):
        r = crystal.direction(reference)
        y = -(r - (r @ z) * z)
        if np.linalg.norm(y) > 1e-6:
            y = y / np.linalg.norm(y)
            return np.array([np.cross(y, z), y, z])
    raise ValueError("[uvw] must not be [000]")


def orientation(frame: np.ndarray, geometry: Geometry, centre, pole) -> np.ndarray:
    """Crystal-to-lab rotation that puts the zone axis on pixel `pole` (smallest rotation from the beam)."""
    return rotation_onto(geometry.directions(np.asarray(pole, float), centre)) @ frame


def centreline(normal: np.ndarray, turn: np.ndarray, geometry: Geometry, centre) -> tuple[np.ndarray, float]:
    """(unit normal, rho) of a band centre line in image pixels: normal . pixel = rho.

    `normal` is the plane normal in crystal axes, `turn` the crystal-to-lab rotation.
    """
    n = turn @ normal
    across = np.linalg.solve(geometry.matrix.T, n[:2])  # n.(t, 1) = 0 with t = M^-1 (pixel - centre)
    length = np.linalg.norm(across)
    return across / length, float((across @ np.asarray(centre, float) - n[2]) / length)


def model_image(library: BandLibrary, frame: np.ndarray, geometry: Geometry, window: Window, pole) -> np.ndarray:
    """Model intensity in the window, smoothed and filtered like the measurement."""
    directions = geometry.directions(window.pixels[window.needed], window.centre)
    image = np.zeros(window.valid.shape)
    image[window.needed] = library.intensity(directions, orientation(frame, geometry, window.centre, pole))
    return window.flatten(window.smooth(image))


def correlation(observation: Observation, model: np.ndarray) -> float:
    """Correlation of the model with the measured contrast; 0 if the model has no band in the area."""
    data, values = observation.contrast[observation.valid], model[observation.valid]
    if values.std() < 1e-12 or data.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(data, values)[0, 1])


FREE = ("rotation", "scale")
UNITS = {"rotation": 1.0, "scale": 0.02}  # typical size of each parameter


def fit(library: BandLibrary, frame: np.ndarray, observation: Observation, geometry: Geometry, pole, free=()) -> tuple[Geometry, np.ndarray, float]:
    """Least-squares fit of the zone-axis position and, if named in `free`, of rotation and scale.

    The contrast factor is free as well, because the model predicts no absolute contrast.
    Returns (geometry, pole in image px, correlation).
    """
    pole, window, valid = np.asarray(pole, float), observation.window, observation.valid
    data = observation.contrast[valid]

    def unpack(p):
        shared = {n: getattr(geometry, n) + v * UNITS[n] for n, v in zip(free, p)}
        return replace(geometry, **shared), pole + p[len(free):]

    def residual(p):
        g, where = unpack(p)
        m = model_image(library, frame, g, window, where)[valid]
        return (data - m * (m @ data) / max(m @ m, 1e-12)) / np.linalg.norm(data)

    def jacobian(p, step=0.1):  # central differences with a step that is large against the profile table spacing
        return np.stack([(residual(p + step * e) - residual(p - step * e)) / (2 * step) for e in np.eye(len(p))], axis=1)

    result = least_squares(residual, np.zeros(len(free) + 2), jac=jacobian, xtol=1e-5, ftol=1e-7)
    g, where = unpack(result.x)
    return g, where, correlation(observation, model_image(library, frame, g, window, where))
