"""From a true surface to what the instrument records: tip dilation, then the feedback loop. Common to all
sample classes, so every class yields the same dict with truth, height and error channels.

    out = scan_sample(surface, tips, pixel_size_nm=2.0, line_rate_hz=2.0, noise=..., scan_seed=1)
    world = sample_world(surface, tips, pixel_size_nm=2.0)        # line by line, for control and estimators
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from copilot.contracts import NOMINAL_TIP, TipParams
from copilot.sim.afm_sim import LoopParams, NoiseParams, scan_image
from copilot.sim.dilate import dilate_tips
from copilot.sim.world import SimWorld

__all__ = ["scan_sample", "sample_world", "TipBreak", "break_images"]


@dataclass(frozen=True)
class TipBreak:
    """The tip changes while line `line` is scanned: at pixel `pixel` (position on the line, not time) of the trace
    (left to right) or the retrace (right to left). That pixel and all later ones see the new tip."""
    line: int
    scan_pass: str                                        # "trace" or "retrace"
    pixel: int
    kind: str = ""

    def __post_init__(self):
        if self.scan_pass not in ("trace", "retrace"):
            raise ValueError("scan_pass must be 'trace' or 'retrace'")


def break_images(before, after, brk: TipBreak) -> tuple[np.ndarray, dict]:
    """(contact image of the traces, {line: contact row of the retrace}) for `SimWorld(ideal, retrace_rows=...)`,
    from the contact images of the same surface with the old tip and with the new one."""
    before, after = np.asarray(before, np.float64), np.asarray(after, np.float64)
    n_lines, n_px = before.shape
    if after.shape != before.shape or not (0 <= brk.line < n_lines and 0 <= brk.pixel < n_px):
        raise ValueError("images must have the same shape and hold the break line and pixel")
    k, p = brk.line, brk.pixel
    trace = np.concatenate([before[:k], after[k:]])
    back = after[k].copy()
    if brk.scan_pass == "trace":
        trace[k, :p] = before[k, :p]
    else:
        trace[k] = before[k]
        back[p + 1:] = before[k, p + 1:]
    return trace, {k: back}


def _truth(surface, tips, pixel_size_nm):
    surface = np.asarray(surface, dtype=np.float64)
    ideal, kernels, line_kernel = dilate_tips(surface, tips, pixel_size_nm, return_kernels=True)
    return {"surface": surface, "ideal": ideal, "tips": tips, "kernels": kernels, "line_kernel": line_kernel,
            "pixel_size_nm": float(pixel_size_nm)}


def scan_sample(surface, tips=NOMINAL_TIP, *, pixel_size_nm: float, line_rate_hz: float | None = 1.0,
                loop: LoopParams | None = None, noise: NoiseParams | None = None, scan_seed=0, **kw) -> dict:
    """Scan a whole image. tips: one `TipParams` or one per line. kw goes to `afm_sim.scan_image` (speed,
    dwell, gains, turnaround_s, fixed_line_time).

    Returns the `scan_image` dict (height_trace, height_retrace, error_trace, error_retrace, t_*, lost_*,
    per-line diagnostics) plus truth: surface, ideal (surface dilated by each line's tip = what a perfect
    loop without noise records), tips, kernels (m, k, k), line_kernel (n_lines,), pixel_size_nm.
    """
    truth = _truth(surface, tips, pixel_size_nm)
    out = scan_image(truth["ideal"], pixel_size_nm=pixel_size_nm, line_rate_hz=line_rate_hz, loop=loop, noise=noise,
                     scan_seed=scan_seed, **kw)
    out.update(truth)
    return out


def sample_world(surface, tips: TipParams = NOMINAL_TIP, *, pixel_size_nm: float, meta: dict | None = None,
                 tip_break: TipBreak | None = None, tip_after: TipParams | None = None, **kw) -> SimWorld:
    """The same scan as a `contracts.World`; truth is in `world.truth`. kw goes to `SimWorld` (line_rate_hz,
    loop, noise, scan_seed, scan_id, turnaround_s).
    tip_break with tip_after: `tips` is then the one tip before the break; truth["ideal"] holds the trace rows and
    truth["tips"] the tip at the end of each line."""
    if tip_break is not None:
        if not isinstance(tips, TipParams) or tip_after is None:
            raise ValueError("tip_break needs one TipParams in tips and the new tip in tip_after")
        n, k = len(surface), tip_break.line
        truth = _truth(surface, [tips] * k + [tip_after] * (n - k), pixel_size_nm)
        before = dilate_tips(np.asarray(surface, dtype=np.float64), tips, pixel_size_nm)
        truth["ideal"], rows = break_images(before, truth["ideal"], tip_break)
        truth["tip_break"] = tip_break
        return SimWorld(truth["ideal"], pixel_size_nm=pixel_size_nm, meta=meta, truth=truth, retrace_rows=rows, **kw)
    truth = _truth(surface, tips, pixel_size_nm)
    return SimWorld(truth["ideal"], pixel_size_nm=pixel_size_nm, meta=meta, truth=truth, **kw)
