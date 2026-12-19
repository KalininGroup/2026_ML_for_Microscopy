"""The simulated world behind `contracts.World`: a contact image scanned line by line through `afm_sim`.

    world = SimWorld(ideal, pixel_size_nm=1.0, line_rate_hz=1.0, scan_seed=7)
    while (rec := world.step(action)) is not None: ...      # action: contracts.Action or None

`ideal` is the noise-free contact image (surface already dilated by the tip of each line, see
`copilot.sim.dilate`). `retrace_rows` {line: row} gives the contact heights on the way back for lines where
they differ (the tip changed during the line, `copilot.samples.scan.TipBreak`). `truth` carries whatever the caller knows about the scene (surface, tips per line,
onset) for scoring; estimators never see it.
"""
from __future__ import annotations

from dataclasses import asdict

import numpy as np

from copilot.contracts import Action, LineRecord, ScanHeader
from copilot.sim.afm_sim import AFMSim, LoopParams, NoiseParams

__all__ = ["SimWorld"]

_DIAG = ("out_of_contact_frac", "saturated_frac", "peak_deflection_nm", "mean_speed_nm_s", "setpoint_nm")


class SimWorld:
    """`contracts.World` on top of `AFMSim`. Deterministic for fixed inputs, actions and `scan_seed`."""

    def __init__(self, ideal, *, pixel_size_nm: float, line_rate_hz: float = 1.0, loop: LoopParams | None = None,
                 noise: NoiseParams | None = None, scan_seed: int = 0, scan_id: str = "sim",
                 turnaround_s: float = 0.005, meta: dict | None = None, truth: dict | None = None,
                 retrace_rows: dict | None = None):
        self.ideal = np.ascontiguousarray(ideal, dtype=np.float64)
        if self.ideal.ndim != 2:
            raise ValueError("ideal must be 2D (n_lines, n_px)")
        self.sim = AFMSim(loop, noise, scan_seed=scan_seed, turnaround_s=turnaround_s)
        self.truth = dict(truth or {})
        self._retrace_rows = dict(retrace_rows or {})
        self._rate = float(line_rate_hz)
        self._line = 0
        info = {"loop": asdict(self.sim.loop), "noise": asdict(self.sim.noise), "turnaround_s": float(turnaround_s)}
        info.update(meta or {})
        self.header = ScanHeader(scan_id=scan_id, n_lines=self.ideal.shape[0], n_px=self.ideal.shape[1],
                                 pixel_size_nm=float(pixel_size_nm), line_rate_hz=self._rate, source="afm_sim",
                                 scan_seed=scan_seed, meta=info)

    @property
    def line(self) -> int:
        """Index of the next line to scan."""
        return self._line

    def step(self, action: Action | None = None) -> LineRecord | None:
        k = self._line
        if k >= self.ideal.shape[0]:
            return None
        speed = gains = None
        if action is not None:
            if action.line != k:
                raise ValueError(f"action is for line {action.line}, the next line is {k}")
            if action.line_rate_hz is not None:
                self._rate = float(action.line_rate_hz)
            speed, gains = action.speed, action.gains
        out = self.sim.scan_line(self.ideal[k], pixel_size_nm=self.header.pixel_size_nm, line_rate_hz=self._rate,
                                 speed=speed, gains=gains, h_retrace=self._retrace_rows.get(k))
        self._line = k + 1
        diag = {name: float(out[name]) for name in _DIAG}
        diag["line_rate_hz"] = self._rate
        return LineRecord(line=k, pixel_size_nm=self.header.pixel_size_nm, height_trace=out["height_trace"],
                          height_retrace=out["height_retrace"], error_trace=out["error_trace"],
                          error_retrace=out["error_retrace"], t_start_s=float(out["t_start_s"]),
                          line_duration_s=float(out["line_duration_s"]), diag=diag)
