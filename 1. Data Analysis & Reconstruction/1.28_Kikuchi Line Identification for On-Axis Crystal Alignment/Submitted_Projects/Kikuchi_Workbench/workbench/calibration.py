"""Every calibrated number and every acceptance limit, with where it comes from.

The numbers were measured on the known frames only, by the project scripts named in `SOURCES`.
They are stored here so that the program runs without the rest of the project; the tests compare
them with the project's result tables when those are present.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .optics import CALIBRATION, DEG_PER_PX, VOLTAGE_V, Geometry

MAX_SCALE = 1.06  # the angular scale may be 0 to 6% above the EMI value


@dataclass(frozen=True)
class Calibration:
    pattern: Geometry  # rotation = detector rotation + crystal azimuth, orients the bands
    detector_rotation: float  # deg, turns image axes into stage axes; used for the tilts
    alpha_gain: float  # size of the alpha labels of the calibration sweep against the images (1 = equal)
    alpha_rms_deg: float
    scatter_px: tuple[float, float]  # (x, y) SD of fitted zone-axis positions against image registration
    deg_per_px: float = DEG_PER_PX

    @property
    def stage(self) -> Geometry:
        """Pattern geometry with the detector rotation: x is the beta direction, y the alpha direction."""
        return replace(self.pattern, rotation=self.detector_rotation)

    @property
    def template_rotation(self) -> float:
        """The pattern rotation in the sense of fitting.template_lines (opposite, modulo 180)."""
        return (-self.pattern.rotation) % 180


CAL = Calibration(
    pattern=Geometry(rotation=8.281074947619729, scale=1.0, e1=0.023053242080017525, e2=0.012183252413557187),
    detector_rotation=-169.43507281190315,
    alpha_gain=0.9886205733049384,
    alpha_rms_deg=0.04278844949118751,
    scatter_px=(0.34604876742604807, 0.42256099293065646),
)
SOURCES = {
    "pattern geometry": "results/physical/tables/calibration_fits.csv, row 'systematic_row, no mirror, stretch' (script 15, two frames nearest [110])",
    "detector rotation": "results/physical/tables/stage_axes.csv, row 'stretch' (alpha sweep of group B)",
    "position scatter": "results/physical/tables/registration_agreement.csv, row 'stretch' (14 known frames)",
    "angular scale": f"EMI value {CALIBRATION} 1/nm per px at {VOLTAGE_V / 1e3:.0f} kV (assumed voltage)",
    "scale range": "0 to +6%, docs/physical_simulation.md, section 5",
}


@dataclass(frozen=True)
class Limit:
    key: str
    label: str
    value: float
    basis: str


# Acceptance limits. "Known" values come from the 14 usable and the 3 HAADF-blocked known frames,
# "synthetic" values from simulated frames made from the radial profile of frame 23:30 (normal band
# contrast), "real-space" from 512 px crops and 8x8 binnings of two HAADF images.
LIMITS = {limit.key: limit for limit in (
    Limit("disc_radius_low", "Direct disc radius, lowest (px)", 27.0,
          "Known frames 29.8-30.8 px. The circle fit searches 25-36 px, so a radius near either end means it failed."),
    Limit("disc_radius_high", "Direct disc radius, highest (px)", 34.0, "As above."),
    Limit("disc_edge_error", "Disc edge scatter, highest (px)", 1.5,
          "Median distance of the edge points from the fitted circle: known frames 0.15-0.85 px, synthetic below 0.2 px, "
          "real-space images 1.1-2.3 px."),
    Limit("haadf_field", "Mean count 80-100 px from the beam, lowest", 5.0,
          "Below 5 counts the inserted HAADF detector hides the bands. Known usable frames 12.0-39.8, blocked frames "
          "1.97-2.24. Only for count data (EMI, restored TIF)."),
    Limit("beam_margin", "Beam distance from the image border, lowest (px)", 135.0,
          "The search and the model window need 134-135 px on every side of the beam (known frames: 253 px)."),
    Limit("template_score", "Template score, lowest", 0.40,
          "Known usable frames 0.71-1.46; HAADF-blocked 0.21-0.23; frames without bands 0.12-0.13; real-space below 0.07. "
          "Synthetic frames with a quarter of the normal band contrast score 0.39-0.46 and their error grows to 2.3 px, so the "
          "limit keeps frames with about the contrast of the known frames, on which the stated scatter was measured."),
    Limit("runner_up_ratio", "Runner-up ratio, highest", 0.60,
          "Best score more than 15 px away divided by the best score. Correct detections 0.28-0.45 (known and synthetic); "
          "zone axis outside the search, no bands, blocked or real-space 0.75-0.99. The limit lies between the two groups."),
    Limit("search_edge", "Zone axis distance from the beam, highest (px)", 126.0,
          "The search ends at 130 px (5.8 deg) and the peak fit uses 2 px around the peak. Known frames reach 122 px; "
          "synthetic axes at 125 px are still found to 1.2 px."),
    Limit("model_correlation", "Band model correlation, lowest", 0.30,
          "Correlation of the fitted band model with the image: known frames 0.40-0.83, synthetic 0.41-0.85; "
          "frames without bands below 0.07, real-space below 0.16."),
    Limit("refine_shift", "Template to model fit distance, highest (px)", 5.0,
          "The template detector and the band-model fit agree to 2.7 px on the known frames and 1.9 px on synthetic ones; "
          "with the axis outside the search they differ by 16-17 px."),
)}
ROTATION_TOLERANCE = 2.0  # deg; known frames differ from the calibrated pattern rotation by at most 0.72 deg
