"""A thin layer over the SmartSEM remote API that applies an instrument profile.

Everything the controller does to the microscope goes through `Scope`, so the
calls it makes are visible in one place: Get, Set, Execute and Grab, plus the
twin-only readbacks: AP_TWIN_ALPHA and AP_TWIN_CS when the profile says
`optics_source: readback`, and AP_PROBE_SIZE for the probe-size check (profile A).
"""
from __future__ import annotations

import numpy as np

from sem_s1.common import grab_img
from sem_s1.profile import Instrument


class Scope:
    def __init__(self, twin, tool: Instrument):
        self.twin, self.tool = twin, tool
        self.wd_start = self.get("AP_WD")
        self.wd_clamped = self.stig_clamped = False      # set when a safety limit cut a requested move
        self.wd_now = self.wd_start
        self.pixel_m = None
        self.record = None                               # a list to keep (image, WD, pixel) of every grab

    # SmartSEM calls
    def get(self, name: str) -> float:
        return float(self.twin.Get(name, 0)[1])

    def get_text(self, name: str) -> str:
        return str(self.twin.Get(name, 0)[1])

    def set(self, name: str, value) -> None:
        code = self.twin.Set(name, value)
        if isinstance(code, tuple):                      # SmartSEM via COM (and option A) answer (code, value)
            code = code[0]
        if code not in (0, None):
            raise RuntimeError("Set %s=%r failed with code %s" % (name, value, code))

    def scan_rate(self, rate: int) -> None:
        self.twin.Execute("CMD_SCANRATE%d" % int(rate))

    def grab(self) -> np.ndarray:
        img = grab_img(self.twin)
        if self.record is not None:
            self.record.append((img, self.wd_now, self.pixel_m))
        return img

    # Profile-aware helpers
    def set_pixel(self, pixel_m: float, width_px: int) -> None:
        """Choose the magnification that gives this pixel size on a store `width_px` wide."""
        self.set("AP_MAG", float(self.tool["reference_width_m"]) / (width_px * pixel_m))
        self.pixel_m = pixel_m

    def set_wd(self, wd_m: float) -> float:
        """Set the working distance, clamped to max_wd_move_m around the starting WD."""
        lim = float(self.tool["max_wd_move_m"])
        wd = float(np.clip(wd_m, self.wd_start - lim, self.wd_start + lim))
        self.wd_clamped |= wd != float(wd_m)
        self.set("AP_WD", wd)
        self.wd_now = wd
        return wd

    def add_stigmation(self, astig_m) -> list[float]:
        """Cancel an image-plane astigmatism (ax, ay in m) with the stigmator; step clamped per axis."""
        step = np.linalg.solve(self.tool.stig_matrix, 2e6 * np.asarray(astig_m, float))   # m -> um separation
        lim = float(self.tool["max_stig_step_pct"])
        self.stig_clamped |= bool(np.any(np.abs(step) > lim))
        step = np.clip(step, -lim, lim)
        out = []
        for axis, d in zip(("AP_STIG_X", "AP_STIG_Y"), step):
            v = self.get(axis) + float(d)
            self.set(axis, v)
            out.append(v)
        return out

    def alpha(self, kv: float) -> float:
        """Probe convergence semi-angle (rad) at the current beam setting."""
        if self.tool["optics_source"] == "readback":
            return self.get("AP_TWIN_ALPHA")
        if self.tool.get("alpha_vs_current") is not None:     # alpha changes with the probe current
            return self.tool.alpha_at_current(kv, self.get("AP_IPROBE"))
        return self.tool.alpha_table(kv)

    def cs_alpha2(self) -> float:
        """Cs * alpha^2 (m) at the current beam setting; twin readback only."""
        return self.get("AP_TWIN_CS") * self.get("AP_TWIN_ALPHA") ** 2
