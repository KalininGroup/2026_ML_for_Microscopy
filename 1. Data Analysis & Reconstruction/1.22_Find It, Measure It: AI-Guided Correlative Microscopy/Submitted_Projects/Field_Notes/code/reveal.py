"""Evaluate a visit on the hidden surface in its source pixel frame."""

import math
from common import PITCH, TILE, np, sq
MIN_CU_FRACTION = .60

MIN_LATENT_SQ_UM = .065

MIN_COVERAGE = .80

MAX_OFFSET_PX = 1.5

SQ_ABS_TOL_UM = .010

SQ_REL_TOL = .20

def aligned_patch(acquisition, offset, box):
    # Put pixels back at their true physical locations, using only the commanded box.
    dx, dy = map(int, offset)
    x0, x1, y0, y1 = (box[key] for key in ("x0", "x1", "y0", "y1"))
    gx0, gx1 = max(x0, x0 + dx), min(x1, x1 + dx)
    gy0, gy1 = max(y0, y0 + dy), min(y1, y1 + dy)
    aligned = np.full((TILE, TILE), np.nan)
    if gx1 > gx0 and gy1 > gy0:
        aligned[gy0 - y0:gy1 - y0, gx0 - x0:gx1 - x0] = (
            acquisition[gy0 - dy:gy1 - dy, gx0 - dx:gx1 - dx]
        )
    return aligned

def opportunity(box, hidden):
    region = np.s_[box["y0"]:box["y1"], box["x0"]:box["x1"]]
    surface = hidden["surface"][region]
    true_sq = sq(surface, np.ones_like(surface, dtype=bool))
    chemistry = float(np.mean(hidden["fraction"][region]))
    target = chemistry >= MIN_CU_FRACTION and true_sq >= MIN_LATENT_SQ_UM
    afm, offsets = hidden["afm"], hidden["offsets_xy"]
    offsets_px = [math.hypot(*offset) for offset in offsets]
    located = max(offsets_px) <= MAX_OFFSET_PX
    first, second = [aligned_patch(a, d, box) for a, d in zip(afm, offsets, strict=True)]
    shared = np.isfinite(first) & np.isfinite(second)
    coverage = float(shared.mean())
    covered = coverage >= MIN_COVERAGE
    sq1 = sq(first, shared) if located and covered else None
    sq2 = sq(second, shared) if located and covered else None
    tolerance = max(SQ_ABS_TOL_UM, SQ_REL_TOL * true_sq)
    if sq1 is None or sq2 is None:
        agreement = False
    else:
        agreement = max(abs(sq1 - sq2), abs(sq1 - true_sq), abs(sq2 - true_sq)) <= tolerance
    repeatable = located and covered and agreement
    if not located:
        status = "misregistration"
    elif not covered:
        status = "coverage_loss"
    elif sq1 is None or sq2 is None:
        status = "invalid_fit"
    elif not agreement:
        status = "sq_disagreement"
    elif not target:
        status = "measurable_off_target"
    else:
        status = "success"
    return dict(tile=box["tile"], x0_px=box["x0"], x1_px=box["x1"],
                y0_px=box["y0"], y1_px=box["y1"], survey_coverage=box["coverage"],
                cu_fraction=chemistry, true_sq_um=true_sq, target=int(target),
                dx_trace_px=int(offsets[0, 0]), dy_trace_px=int(offsets[0, 1]),
                dx_retrace_px=int(offsets[1, 0]), dy_retrace_px=int(offsets[1, 1]),
                max_offset_um=max(offsets_px) * PITCH, located=int(located),
                trace_coverage=float(np.isfinite(first).mean()),
                retrace_coverage=float(np.isfinite(second).mean()), shared_coverage=coverage,
                coverage_gate_pass=int(covered), trace_sq_um=sq1, retrace_sq_um=sq2,
                sq_tolerance_um=tolerance, sq_agreement=int(agreement),
                repeatable=int(repeatable), success=int(target and repeatable), status=status)

