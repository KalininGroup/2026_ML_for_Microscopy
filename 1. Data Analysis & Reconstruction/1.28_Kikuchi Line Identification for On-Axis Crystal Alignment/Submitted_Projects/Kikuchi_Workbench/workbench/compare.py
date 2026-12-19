"""Compare one measured pattern with the pattern calculated from a crystal structure (CIF).

Measured and calculated image pass through the same filter (imaging.Window) and are compared
inside the annulus of 40-130 px around the direct beam, where bands are visible. The calculated
image is the approximate band model of bandmodel.py: band positions are physical, grey levels are
a guide. Nothing here changes the measured result of analysis.py.

The limits below were set on the known frames with GaAs (README, section "Evidence").
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from . import fitting, stage
from .analysis import Pattern, png
from .bandmodel import flank_width, library
from .calibration import CAL
from .crystal import Crystal
from .imaging import OUTER, SMOOTH, Observation
from .optics import VOLTAGE_V, Geometry, bragg_angle

MAX_BANDS = 30  # strongest bands that are measured one by one
STRONG = 0.20  # bands with at least this share of the strongest |F|^2 decide the verdict
MATCH_R, MATCH_OFFSET = 0.70, 2.5  # a band matches if its profile correlates this well and lies this close (px)
# Known frames, theory placed as measured: r 0.40-0.83, best turned control 0.23-0.59 of r, 80-100% of the strong
# bands matched. Theory placed wrongly on purpose (12 rotations, 4 shifts per frame): at most 62% matched, mean 20%.
LIMIT_R, LIMIT_TURNED, LIMIT_SHARE, LIMIT_NONE = 0.30, 0.65, 0.70, 0.50
MIN_STRONG = 3  # fewer strong bands than this give no verdict


@dataclass(frozen=True)
class Placement:
    """Where the theory pattern lies on the image: zone axis [uvw] at pixel `pole`, turned by `rotation`."""

    uvw: tuple[int, int, int]
    pole: tuple[float, float]
    rotation: float = CAL.pattern.rotation
    scale: float = 1.0
    voltage: float = VOLTAGE_V

    @property
    def geometry(self) -> Geometry:
        """The detector for the calculated pattern. Scale and voltage shape the pattern only: the stage moves
        always use the calibrated angular scale (stage.py), because a fitted scale follows the lattice
        parameter of the structure as much as the camera."""
        return Geometry(self.rotation, self.scale, CAL.pattern.e1, CAL.pattern.e2, self.voltage)

    def turned(self, rotation: float) -> "Placement":
        return replace(self, rotation=float((rotation + 180) % 360 - 180))


def _model(crystal: Crystal, place: Placement, observation: Observation) -> np.ndarray:
    return fitting.model_image(library(crystal, place.voltage), fitting.theory_frame(crystal, place.uvw), place.geometry, observation.window, place.pole)


def _r(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


# --- Rotation ----------------------------------------------------------------------------------------


def find_rotation(pattern: Pattern, crystal: Crystal, place: Placement, step: float = 3.0) -> tuple[Placement, float]:
    """Best in-plane rotation for a fixed zone axis and position: all rotations, then finer steps around the best.

    Rotations that give the same pattern by symmetry fit equally well; the one nearest to the placement is taken.
    """
    half = pattern.observation.half

    def r_at(rotation):
        return fitting.correlation(half, _model(crystal, place.turned(rotation), half))
    coarse = np.arange(0.0, 360.0, step)
    r = np.array([r_at(a) for a in coarse])
    equal = coarse[r > r.max() - 1e-6]
    best = equal[np.abs((equal - place.rotation + 180) % 360 - 180).argmin()]
    fine = best + np.arange(-step, step + 0.01, 0.5)
    r = np.array([r_at(a) for a in fine])
    k = int(np.clip(r.argmax(), 1, len(fine) - 2))
    bend = r[k - 1] - 2 * r[k] + r[k + 1]
    turned = place.turned(fine[k] + (0.25 * (r[k - 1] - r[k + 1]) / bend if bend < 0 else 0.0))
    return turned, r_at(turned.rotation)


def turned_control(pattern: Pattern, crystal: Crystal, place: Placement, step: float = 5.0, gap: float = 10.0) -> dict:
    """How well does the same theory fit at wrong rotations? This is the level that chance reaches.

    Rotations within `gap` degrees of the placement, or of a rotation at which the theory pattern looks
    the same because of its symmetry, are not counted as wrong.
    """
    half = pattern.observation.half
    data, base = half.contrast[half.valid], _model(crystal, place, half)[half.valid]
    turns = np.arange(step, 360.0, step)
    models = [_model(crystal, place.turned(place.rotation + t), half)[half.valid] for t in turns]
    r, same = np.array([_r(m, data) for m in models]), np.array([_r(m, base) for m in models])
    alike = np.append(turns[same > 0.7], 0.0)
    distance = np.abs((turns[:, None] - alike + 180) % 360 - 180).min(axis=1)
    wrong = r[distance > gap]
    return dict(best=float(wrong.max()) if len(wrong) else None, median=float(np.median(wrong)) if len(wrong) else None, count=len(wrong))


# --- Band by band ------------------------------------------------------------------------------------

ACROSS = np.arange(-25.0, 25.01, 0.25)  # px across a band
ALONG = np.arange(-OUTER, OUTER + 1.0)  # px along a band
POLE_GAP = 35.0  # px around the zone axis that are left out, because all its bands cross there
MIN_LENGTH = 40  # px of visible length that a band needs
MAX_OFFSET = 6.0  # px, range in which the measured band is searched


def _cross_profiles(images, observation: Observation, normal: np.ndarray, rho: float, pole) -> tuple[list[np.ndarray], float]:
    """Mean of each image along a band, against the distance from its centre line; NaN where the band is too short."""
    window = observation.window
    centre = np.asarray(window.centre)
    foot = centre + (rho - normal @ centre) * normal
    tangent = np.array([-normal[1], normal[0]])
    x, y = np.moveaxis(foot + ALONG[None, :, None] * tangent + ACROSS[:, None, None] * normal, -1, 0)
    at = np.array([y - window.origin[1], x - window.origin[0]])
    use = (map_coordinates(observation.valid.astype(float), at, order=1) > 0.99) & (np.hypot(x - pole[0], y - pole[1]) > POLE_GAP)
    count = use.sum(axis=1)
    out = []
    for image in images:
        total = np.where(use, map_coordinates(image, at, order=1), 0.0).sum(axis=1)
        out.append(np.where(count >= MIN_LENGTH, total / np.maximum(count, 1), np.nan))
    return out, float(count[len(ACROSS) // 2])


def _match(measured: np.ndarray, theory: np.ndarray, core: np.ndarray) -> dict:
    """Correlation of two cross-profiles as placed, and the sideways shift of the theory that fits best."""
    theory = np.nan_to_num(theory)
    shifts = np.arange(-MAX_OFFSET, MAX_OFFSET + 0.01, 0.25)
    r = np.array([_r(measured[core], np.interp(ACROSS[core] - s, ACROSS, theory)) for s in shifts])
    k = int(r.argmax())
    best = float(shifts[k])
    if 0 < k < len(shifts) - 1:
        bend = r[k - 1] - 2 * r[k] + r[k + 1]
        best += 0.125 * (r[k - 1] - r[k + 1]) / bend if bend < 0 else 0.0
    at_zero = float(r[len(shifts) // 2])
    return dict(r=at_zero, offset_px=best, matched=bool(at_zero >= MATCH_R and abs(best) <= MATCH_OFFSET))


def measure_bands(pattern: Pattern, crystal: Crystal, place: Placement, model: np.ndarray, count: int = MAX_BANDS) -> list[dict]:
    """The strongest bands in the analysed annulus: is each one there, how far is it off, how wide should it be?

    `model` is the calculated contrast in the window, already scaled to the measurement.
    """
    observation = pattern.observation
    centre = np.asarray(observation.window.centre)
    lib, geometry = library(crystal, place.voltage), place.geometry
    turn = fitting.orientation(fitting.theory_frame(crystal, place.uvw), geometry, centre, place.pole)
    near = lib.near(np.array([0.0, 0.0, 1.0]), np.degrees(np.arctan(OUTER / geometry.pixels_per_radian)), turn)
    deg_per_px = np.degrees(1 / geometry.pixels_per_radian)
    lines = {i: fitting.centreline(lib.normals[i], turn, geometry, centre) for i in near}
    crossing = [i for i in near[np.argsort(-lib.strength[near], kind="stable")] if abs(lines[i][1] - lines[i][0] @ centre) < OUTER]
    out = []
    for i in crossing[:count]:
        normal, rho = lines[i]
        width = flank_width(lib.profile(i), SMOOTH * deg_per_px)
        row = dict(hkl=list(lib.rows[i]), strength=float(lib.strength[i] / lib.strength[crossing[0]]),
                   model_px=width / deg_per_px if width else None, r=None, offset_px=None, matched=None)
        (measured, theory), row["length_px"] = _cross_profiles((observation.contrast, model), observation, normal, rho, place.pole)
        core = np.abs(ACROSS) <= (row["model_px"] or 12.0) / 2 + 6
        if row["length_px"] >= MIN_LENGTH and np.isfinite(measured[core]).all():
            row.update(_match(measured, theory, core), profile=dict(measured=measured, theory=theory))
        out.append(row)
    return out


def verdict(r: float, control: dict, bands: list[dict]) -> dict:
    """Does the placed theory describe the image? "match", "partial", "none", or "unclear" with too few strong bands."""
    strong = [b for b in bands if b["matched"] is not None and b["strength"] >= STRONG]
    matched = [b for b in strong if b["matched"]]
    share = len(matched) / len(strong) if strong else 0.0
    ratio = control["best"] / r if control["best"] is not None and r > 0 else None
    if len(strong) < MIN_STRONG:
        result = "unclear"
    elif r < LIMIT_R or share < LIMIT_NONE:
        result = "none"
    elif share >= LIMIT_SHARE and (ratio is None or ratio <= LIMIT_TURNED):
        result = "match"
    else:
        result = "partial"
    offsets = [b["offset_px"] for b in matched]
    return dict(result=result, strong=len(strong), strong_matched=len(matched), turned_ratio=ratio,
                rms_offset_px=float(np.sqrt(np.mean(np.square(offsets)))) if offsets else None)


# --- Pictures ------------------------------------------------------------------------------------------


def _pixel_grid(size: int = 512) -> np.ndarray:
    return np.stack(np.meshgrid(np.arange(float(size)), np.arange(float(size))), axis=-1)


def theory_picture(crystal: Crystal, place: Placement, centre) -> str:
    """Calculated intensity on the full frame, for display only: no background, no direct beam, no noise."""
    turn = fitting.orientation(fitting.theory_frame(crystal, place.uvw), place.geometry, centre, place.pole)
    image = gaussian_filter(library(crystal, place.voltage).intensity(place.geometry.directions(_pixel_grid(), centre), turn), SMOOTH)
    low, high = np.percentile(image, (1, 99.7))
    return png((image - low) / max(high - low, 1e-9) * 235 + 10)


def _contrast_picture(values: np.ndarray, observation: Observation) -> str:
    """Contrast in the window on a grey frame: mid grey = no contrast, the same range as the measured contrast view."""
    out = np.full((512, 512), 128.0)
    x, y = observation.window.origin
    out[y:y + values.shape[0], x:x + values.shape[1]] = np.where(observation.valid, 128 + values / 0.3 * 127, 128)
    return png(out)


# --- The comparison -------------------------------------------------------------------------------------


def _check(pattern: Pattern, crystal: Crystal, place: Placement) -> None:
    if not pattern.beam_found:
        raise ValueError("No direct beam was found in this image, so a calculated pattern cannot be placed on it.")
    if not library(crystal, place.voltage).rows:
        raise ValueError("This structure has no allowed reflection with d of 1 Å or more.")


def run(pattern: Pattern, crystal: Crystal, place: Placement, search: bool = False, free=None, beta_sign: int = 1, current=None) -> dict:
    """Theory against measurement.

    search: first find the best rotation at the given position. free: None keeps the placement; otherwise
    the position and the parameters named in it ("rotation", "scale") are fitted from there. With free=()
    and the measured placement, the tilts come from the bands of this crystal (what the page does first).
    The tilts follow from the position of the zone axis alone; scale and voltage of the placement do not enter.
    """
    _check(pattern, crystal, place)
    observation, start = pattern.observation, place
    if search:
        place, _ = find_rotation(pattern, crystal, place)
    if free is not None:
        g, pole, _ = fitting.fit(library(crystal, place.voltage), fitting.theory_frame(crystal, place.uvw), observation, place.geometry, place.pole, tuple(free))
        if np.hypot(pole[0] - place.pole[0], pole[1] - place.pole[1]) > 40 or not 0.8 <= g.scale <= 1.25:
            raise ValueError("The fit ran away from the placement, so nothing was changed. Move the theory closer to the measured bands first.")
        place = replace(place, pole=(float(pole[0]), float(pole[1])), scale=float(g.scale)).turned(g.rotation)

    model, valid = _model(crystal, place, observation), observation.valid
    measured = observation.contrast
    r = _r(measured[valid], model[valid])
    gain = max(float(model[valid] @ measured[valid] / max(model[valid] @ model[valid], 1e-12)), 0.0)
    alike = model * measured[valid].std() / max(model[valid].std(), 1e-12)  # shown with the same spread as the measurement
    control = turned_control(pattern, crystal, place)
    bands = measure_bands(pattern, crystal, place, model * gain)

    # The stage moves depend on the position of the zone axis alone, with the calibration of the Measured page.
    d_alpha, d_beta = stage.correction(pattern.centre, place.pole, beta_sign, current)
    shown = current if current is not None else (0.0, 0.0)
    u = stage.orientation(CAL, fitting.theory_frame(crystal, place.uvw), pattern.centre, place.pole, place.rotation,
                          stage.user_to_model(*shown, beta_sign))
    return dict(
        place=dict(uvw=list(place.uvw), pole=list(place.pole), rotation=place.rotation, scale=place.scale, kV=place.voltage / 1e3),
        moved_px=float(np.hypot(place.pole[0] - start.pole[0], place.pole[1] - start.pole[1])),
        correlation=r, control=control, verdict=verdict(r, control, bands), deg_per_px=CAL.deg_per_px,  # offsets on the detector: the calibrated scale
        bands=[{k: ({n: _rounded(v) for n, v in x.items()} if k == "profile" else x) for k, x in b.items()} for b in bands], across=ACROSS.tolist(),
        pictures=dict(theory=theory_picture(crystal, place, pattern.centre), theory_contrast=_contrast_picture(alike, observation),
                      difference=_contrast_picture(measured - model * gain, observation)),
        correction=dict(d_alpha=d_alpha, d_beta=d_beta, tilt_deg=stage.tilt_deg(pattern.centre, place.pole)),
        zone_axes=stage.zone_axes(crystal, u, place.uvw, beta_sign, current), widths=_widths(crystal, place),
    )


def _widths(crystal: Crystal, place: Placement) -> list:
    return library(crystal, place.voltage).widths(SMOOTH * float(np.degrees(1 / place.geometry.pixels_per_radian)))


def _rounded(values: np.ndarray) -> list:
    return [round(float(v), 5) if np.isfinite(v) else None for v in values]


def theory_only(crystal: Crystal, place: Placement, centre) -> dict:
    """The calculated picture without a measurement."""
    if not library(crystal, place.voltage).rows:
        raise ValueError("This structure has no allowed reflection with d of 1 Å or more.")
    return dict(picture=theory_picture(crystal, place, centre), widths=_widths(crystal, place))


def rank_axes(pattern: Pattern, crystal: Crystal, place: Placement, count: int = 10) -> dict:
    """The most important zone axes of the crystal, each at the same position and at its best rotation."""
    _check(pattern, crystal, place)
    out = []
    for uvw in crystal.main_axes(count, place.uvw):
        turned, r = find_rotation(pattern, crystal, replace(place, uvw=uvw))
        out.append(dict(uvw=list(uvw), rotation=turned.rotation, r=r, current=uvw == place.uvw))
    return dict(axes=sorted(out, key=lambda a: -a["r"]))
