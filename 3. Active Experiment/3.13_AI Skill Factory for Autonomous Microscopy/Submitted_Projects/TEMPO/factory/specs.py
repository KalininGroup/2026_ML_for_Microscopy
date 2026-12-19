"""Structured task specifications (machine-readable, also rendered into prompts).

``mode``:
  planner  - the model writes ``choose(xs, ys) -> (next_offset_nm, done)`` for the autofocus adapter
  kernel   - the model writes a pure numeric ``choose(xs, ys)`` that a trusted adapter calls
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TaskSpec:
    name: str
    title: str
    mode: str                       # planner | kernel
    adapter: str                    # file under factory/adapters
    success_text: str               # official success criterion (human readable)
    metric_key: str                 # key in the per-seed run record holding the main measurement
    threshold: float
    direction: str                  # lt | le | ge
    unit: str
    kernel_doc: str                 # semantics of xs, ys and the return value (given to the model)
    max_seconds_gate: float         # *engineering gate* used for the "excessive time" diagnosis (not an official limit)
    knobs: tuple = ()               # bounded numeric adapter parameters for parameter repair (name, literal, lo, hi)
    prompt_file: str = ""
    adapter_authorship: str = "human-written adapter"


def passes(spec: TaskSpec, run: dict) -> bool:
    v = run.get(spec.metric_key)
    if v is None:
        return False
    if spec.name == "tem_autofocus" or spec.name == "eucentric_height":
        v = abs(v)
    return v < spec.threshold if spec.direction == "lt" else v <= spec.threshold if spec.direction == "le" else v >= spec.threshold


SPECS: dict[str, TaskSpec] = {s.name: s for s in [
    TaskSpec("tem_autofocus", "TEM autofocus", "planner", "tem_autofocus.py",
             "|defocus| < 50 nm", "defocus_nm", 50.0, "lt", "nm",
             "xs, ys = previous lens offsets (nm, relative to the initial setting) and image contrast (std/mean of a central patch). "
             "Return (next_offset_nm, False) to measure again or (estimated_minimum_nm, True) to finish. Allowed offsets [-3800, 3800]; hard cap 17 frames; never repeat an offset.",
             20.0, prompt_file="generate_tem_autofocus.txt"),
    TaskSpec("eucentric_height", "Eucentric height", "kernel", "eucentric_height.py",
             "|height error| < 0.5 um", "end_um", 0.5, "lt", "um",
             "xs=[row_shift_px, col_shift_px, peak_quality]; ys=[positive_sine_span, pixel_nm]. Return Z correction in nm, 0 for sub-230 nm residuals, sentinel 200000 for unreliable data.",
             30.0, (("first tilt radians", "[.004,", .002, .006), ("blur sigma", "astype(float),1.5", 1., 3.)),
             "generate_eucentric_height.txt"),
    TaskSpec("center_c2_aperture", "C2 aperture centering", "kernel", "center_c2_aperture.py",
             "misalignment metric < 0.01", "end", 0.01, "lt", "metric",
             "xs, ys = pairwise beam-walk slopes per axis. Return signed (dx, dy) corrections in um, each clipped to +/-9.",
             30.0, (("retry magnification", "nominal-8000", 5000, 10000), ("beam threshold fraction", "99.95)*.48", .38, .65)),
             "generate_center_c2_aperture.txt"),
    TaskSpec("find_particles", "Particle detection", "kernel", "find_particles.py",
             "detection F1 >= 0.60", "f1", 0.60, "ge", "F1",
             "xs=[equivalent_diameter_nm, axis_ratio]; ys=[min_size, max_size, min_aspect, max_aspect]. Return bool: is this component a requested particle.",
             90.0, (("large-particle contrast threshold", "threshold=3.5 if", 2.5, 5.5), ("default contrast threshold", "else 5.\n", 3., 8.)),
             "generate_find_particles.txt", "V4 integrated adapter (registration step is human-engineered)"),
    TaskSpec("raster_count", "Raster particle counting", "kernel", "raster_count.py",
             "count relative error <= 15 %", "relative_error", 0.15, "le", "fraction",
             "xs=[row_start,row_stop,col_start,col_stop]; ys=[side_px,nm_per_px,roi_w_nm,roi_h_nm,cos,sin]. Return bool: count this connected component.",
             60.0, (("threshold", "threshold=12.", 7., 17.), ("filter sigma", "sigma=5.", 3., 7.)),
             "generate_raster_count.txt", "Refined-era single-tile adapter (V4 raster stitching is human-engineered and has no kernel slot)"),
]}
