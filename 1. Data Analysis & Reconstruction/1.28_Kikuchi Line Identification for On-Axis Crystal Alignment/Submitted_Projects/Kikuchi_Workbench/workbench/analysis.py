"""Find the [110] zone axis in one measured frame, and decide whether to trust it.

Steps of the primary method (zone_axis_finder of the project):
  1. direct beam: circle fit to the edge of the central disc
  2. Radon edge map, free in-plane rotation and template position
  3. refinement: least-squares fit of the calculated GaAs band model, only the position free
Each step adds checks; a failed check refuses the frame and no correction is given.

crosscheck() then runs the two methods of the hackathon code on the same frame.
"""

from __future__ import annotations

import base64
import io
import logging
from dataclasses import replace
from functools import cached_property

import numpy as np
from PIL import Image

from . import fitting, imaging, network, solver, stage
from .bandmodel import library
from .calibration import CAL, LIMITS, ROTATION_TOLERANCE
from .crystal import gaas
from .decode import Frame
from .optics import VOLTAGE_V, Geometry

log = logging.getLogger("workbench")
ZONE = (1, 1, 0)
# Bands drawn on the measured image: the six bands of the template, named by their first allowed order.
BANDS = ((1, -1, 1), (1, -1, -1), (0, 0, 2), (2, -2, 0), (1, -1, 3), (1, -1, -3))


class Pattern:
    """One decoded frame with everything that is computed from it only once."""

    def __init__(self, name: str, frame: Frame):
        self.name, self.frame, self.counts = name, frame, frame.counts
        self.beam_found = False  # set by detect(); a calculated pattern can only be placed relative to the beam

    @cached_property
    def beam(self) -> dict:
        return imaging.disc_centre(self.counts)

    @property
    def centre(self) -> tuple[float, float]:
        return self.beam["x"], self.beam["y"]

    @cached_property
    def clean(self) -> np.ndarray:
        return imaging.remove_hot_pixels(self.counts)

    @cached_property
    def contrast(self) -> np.ndarray:
        return imaging.band_contrast(self.clean, self.centre)

    @cached_property
    def edges(self) -> np.ndarray:
        return imaging.edge_map(self.contrast, self.centre)

    @cached_property
    def observation(self) -> imaging.Observation:
        return imaging.observe(self.clean, self.centre)


def _check(checks: list, key: str, value: float, upper: bool, suffix: str = "") -> bool:
    """Record one check against LIMITS[key]; upper=True means the value must not exceed the limit."""
    limit = LIMITS[key]
    ok = bool(np.isfinite(value) and (value <= limit.value if upper else value >= limit.value))
    checks.append(dict(key=key, label=limit.label + suffix, value=round(float(value), 3), limit=limit.value, passed=ok, basis=limit.basis))
    return ok


def detect(pattern: Pattern) -> dict:
    """Detection and checks. On refusal the result holds the reasons and no zone-axis position."""
    counts, beam, centre = pattern.counts, pattern.beam, pattern.centre
    checks, reasons, notes = [], [], []
    out = dict(beam=dict(x=centre[0], y=centre[1], radius=beam["radius"]), beam_found=False, checks=checks, reasons=reasons, notes=notes)

    ok = _check(checks, "disc_radius_low", beam["radius"], upper=False)
    ok &= _check(checks, "disc_radius_high", beam["radius"], upper=True)
    ok &= _check(checks, "disc_edge_error", beam["edge_error"], upper=True)
    if not ok:
        reasons.append("No round direct-beam disc of the expected size was found, so this does not look like a FluCam diffraction frame.")
    margin = min(centre[0], centre[1], counts.shape[1] - 1 - centre[0], counts.shape[0] - 1 - centre[1])
    if not _check(checks, "beam_margin", margin, upper=False):
        reasons.append("The direct beam is too close to the image border for the search.")
    if reasons:
        return out
    out["beam_found"] = pattern.beam_found = True
    if pattern.frame.true_counts:
        ring = imaging.radius_map(counts.shape, *imaging.direct_disc(counts)[:2])
        if not _check(checks, "haadf_field", float(counts[(ring > 80) & (ring < 100)].mean()), upper=False):
            reasons.append("The HAADF detector blocks the field around the direct beam, so the bands are not visible. "
                           "Retract the HAADF detector and record the pattern again.")
            return out

    template_rotation = fitting.template_rotation(pattern.edges)
    template = fitting.template_position(pattern.edges, template_rotation)
    if not _check(checks, "template_score", template["score"], upper=False):
        reasons.append("The [110] band pattern is too weak in this image (template score below the limit).")
    if not _check(checks, "runner_up_ratio", template["runner_up_ratio"], upper=True):
        reasons.append("A second, distant position fits the bands almost as well, so the zone axis is ambiguous.")
    if not _check(checks, "search_edge", float(np.hypot(template["x"], template["y"])), upper=True):
        reasons.append("The best position lies at the edge of the searched area (about 5.6° from the beam). "
                       "The zone axis is probably outside it: tilt closer to [110] first.")
    if reasons:
        return out
    start = (centre[0] + template["x"], centre[1] + template["y"])

    # The template counts the rotation in the opposite sense: pattern rotation = -template (mod 180).
    rotation_gap = (CAL.template_rotation - template_rotation + 90) % 180 - 90
    geometry, free = CAL.pattern, ()
    if abs(rotation_gap) > ROTATION_TOLERANCE:
        geometry, free = replace(CAL.pattern, rotation=(-template_rotation) % 180), ("rotation",)
        notes.append(f"The in-plane rotation differs from the calibration frames by {abs(rotation_gap):.1f}° "
                     "(another specimen or camera setting?). The band model was refitted with a free rotation; "
                     "this case was tested on synthetic frames only.")
    crystal = gaas()
    frame = fitting.theory_frame(crystal, ZONE)
    fitted, pole, correlation = fitting.fit(library(crystal, VOLTAGE_V), frame, pattern.observation, geometry, start, free)
    pole = (float(pole[0]), float(pole[1]))
    if not _check(checks, "model_correlation", correlation, upper=False):
        reasons.append("The fitted band model does not match the image well enough.")
    if not _check(checks, "refine_shift", float(np.hypot(pole[0] - start[0], pole[1] - start[1])), upper=True):
        reasons.append("The template detector and the band-model fit disagree on the zone-axis position.")
    if not _check(checks, "search_edge", float(np.hypot(pole[0] - centre[0], pole[1] - centre[1])), upper=True, suffix=", after the fit"):
        reasons.append("The fitted zone axis lies at the edge of the searched area; tilt closer to [110] first.")
    if reasons:
        return out
    # Positions are returned only for an accepted frame: a refusal carries reasons, not numbers.
    out.update(pole=dict(x=pole[0], y=pole[1]), template=dict(x=start[0], y=start[1], rotation=template_rotation),
               pattern_rotation=float(fitted.rotation), rotation_free=bool(free), correlation=correlation, bands=band_lines(centre, pole, fitted))
    return out


def band_lines(centre, pole, geometry: Geometry) -> list[dict]:
    """Predicted centre lines of the template bands inside the searched circle, as image end points."""
    crystal = gaas()
    turn = fitting.orientation(fitting.theory_frame(crystal, ZONE), geometry, centre, pole)
    out = []
    for hkl in BANDS:
        normal, rho = fitting.centreline(crystal.normal(hkl), turn, geometry, centre)
        offset = rho - normal @ np.asarray(centre)
        if abs(offset) < imaging.OUTER:
            foot = np.asarray(centre) + offset * normal
            half = np.sqrt(imaging.OUTER**2 - offset**2) * np.array([-normal[1], normal[0]])
            ends = sorted(((foot - half).round(2).tolist(), (foot + half).round(2).tolist()), key=lambda e: -np.hypot(e[0] - pole[0], e[1] - pole[1]))
            out.append(dict(hkl=list(hkl), ends=ends))  # the end far from the zone axis first: it takes the label
    return out


def analyse(pattern: Pattern, beta_sign: int = 1, current=None) -> dict:
    """Result of the primary method for the page: status, previews, checks and, if accepted, the stage report."""
    found = detect(pattern)
    found["notes"] = pattern.frame.notes + found["notes"]
    result = dict(file=pattern.name, input=dict(kind=pattern.frame.kind, true_counts=pattern.frame.true_counts),
                  previews=previews(pattern), status="refused" if found["reasons"] else "accepted", **found)
    if not found["reasons"]:
        result["report"] = stage.report(pattern.centre, (found["pole"]["x"], found["pole"]["y"]), found["pattern_rotation"], beta_sign, current)
    return result


def crosscheck(pattern: Pattern) -> dict:
    """The two methods of the hackathon code on the same frame. Tilts use their own calibration, beta as in the labels."""
    out = {}
    for name, method in (("solver", solver.solve), ("network", network.solve)):
        try:
            out[name] = method(pattern.counts)
        except Exception as error:  # e.g. no disc found: one method failing must not hide the other
            log.info("%s failed on %r: %s", name, pattern.name, error)
            out[name] = dict(failed=True)
    return out


def png(grey: np.ndarray) -> str:
    """8-bit grey image as a PNG data URL."""
    buffer = io.BytesIO()
    Image.fromarray(np.clip(grey, 0, 255).astype(np.uint8)).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def log_view(counts: np.ndarray) -> str:
    """Log counts as a picture, for display only."""
    image = np.log1p(np.clip(counts, 0, None))
    low, high = np.percentile(image, (1, 99.8))
    return png((image - low) / max(high - low, 1e-9) * 255)


def previews(pattern: Pattern) -> dict[str, str]:
    """Two pictures for display only: log counts, and the band contrast that the detector sees
    (ring mean and slow background removed; grey outside the used annulus)."""
    contrast = pattern.contrast
    return dict(counts=log_view(pattern.counts),
                contrast=png(np.where(np.isfinite(contrast), 128 + np.nan_to_num(contrast) / 0.3 * 127, 128)))
