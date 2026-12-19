"""Search engine: a tuning procedure written as a generator runs inside held scans.

A procedure is a generator ``proc(ctx)``. It yields the scan settings for the next line and
receives that line's statistics (``core.line_stats``, plus the settings used):

    def proc(ctx):
        s = yield {"setpoint_ac": 0.5}          # scan one line with this, get its stats
        ...
        return result                           # the search is over

``run_procedure`` drives it: one held *tuning image* (by default the same scan size, points
and rate as the final image, with the slow axis squeezed so every line crosses nearly the
same ground), restarted when it runs out of lines.  The final image is a separate run.
"""
from __future__ import annotations

import time

import numpy as np

from . import core


class Ctx:
    """What a procedure knows: the instrument, the scan, and every line so far."""

    def __init__(self, inst: core.Instrument, scan: dict, log=print):
        self.inst, self.scan, self.log = inst, scan, log
        self.lines = []          # (settings, stats) per tuning line
        self.settings = {}       # settings in force now (A0 and r tracked in metres/ratio)
        self.A0 = inst.A0_tune
        self.r = 0.8
        self.gain = scan.get("gain", 30.0)
        self.rate = scan.get("scan_rate", 1.0)

    def set(self, A0=None, r=None, gain=None, rate=None) -> dict:
        """Settings for the next line in physical terms."""
        if A0 is not None:
            self.A0 = A0
        if r is not None:
            self.r = r
        if gain is not None:
            self.gain = float(np.clip(gain, 0.0, 100.0))
        if rate is not None:
            self.rate = float(np.clip(rate, 0.01, 40.0))
        return {**self.inst.scan_for(self.A0, self.r), "gain": self.gain, "scan_rate": self.rate}


class _Driver:
    name = "tuning"

    def __init__(self, gen, ctx: Ctx, first: dict):
        self.gen, self.ctx, self.first = gen, ctx, first
        self.done, self.result, self.pending = False, None, first

    def start(self, scan):
        return {**scan, **self.pending}

    def update(self, line):
        st = core.line_stats(line, A_sp=self.ctx.r * self.ctx.A0, A0=self.ctx.A0)
        st.update(A0=self.ctx.A0, r=self.ctx.r, gain=self.ctx.gain, rate=self.ctx.rate)
        self.ctx.lines.append(st)
        try:
            nxt = self.gen.send(st)
        except StopIteration as e:
            self.done, self.result = True, e.value
            return {"stop": True}
        self.pending = nxt
        return dict(nxt)

    def report(self):
        return {}


def run_procedure(twin, ctx: Ctx, proc, lines: int = 64, aspect: str = "8:1",
                  max_images: int = 4, log=print) -> tuple:
    """Run generator procedure ``proc(ctx)`` in held tuning images; returns (result, runs)."""
    gen = proc(ctx)
    first = next(gen)
    runs = []
    pending = first
    for _ in range(max_images):
        scan = {**ctx.scan, "lines": lines, "aspect": aspect}
        drv = _Driver(gen, ctx, pending)
        res = core.run_held(twin, scan, drv, channels=core.CONTROL_CHANNELS, log=log)
        runs.append(dict(run=res["run"], lines=len(res["lines"]), seconds=res["seconds"]))
        if drv.done:
            return drv.result, runs
        pending = drv.pending
        # the image ran out of lines; the last line's stats were never sent: send them now
        last = res["lines"][-1]
        st = core.line_stats(last, A_sp=ctx.r * ctx.A0, A0=ctx.A0)
        st.update(A0=ctx.A0, r=ctx.r, gain=ctx.gain, rate=ctx.rate)
        ctx.lines.append(st)
        try:
            pending = gen.send(st)
        except StopIteration as e:
            return e.value, runs
    gen.close()
    raise RuntimeError("tuning did not finish within max_images tuning images")


# ===================================================================== helpers
def oscillating(prev: dict | None, s: dict) -> bool:
    """Signature of a loop at or past its stability limit, from instrument signals only:
    the amplitude error stops falling as 1/gain, or turns anti-correlated pixel to pixel."""
    if s.get("lag1") is not None and s["lag1"] < -0.15:
        return True
    if prev is None:
        return False
    expected = prev["amp_err_abs"] * prev["gain"] / max(s["gain"], 1e-9)
    return s["amp_err_abs"] > 1.6 * expected + 2e-12
