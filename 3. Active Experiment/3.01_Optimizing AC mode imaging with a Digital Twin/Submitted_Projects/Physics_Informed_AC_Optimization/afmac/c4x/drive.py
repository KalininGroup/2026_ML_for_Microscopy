"""Line driving for C4: a tuning procedure (generator) in held tuning images, or offline
against a toy model; and a final-frame wrapper that records the controller's log.

Each line reaching a procedure is ``features.line_features`` plus the settings actually
applied to that line (A0, r, gain, rate), its index and its instrument time (1/rate).
The settings for line n are chosen after line n-1 is read, so a decision and its measured
response are always one line apart and labelled with the applied values (no misalignment).
"""
from __future__ import annotations

from afmac import core, engine
from afmac.c4x import features

SP_MAX = 4.9
RATE_MIN, RATE_MAX = 0.1, 10.0
GAIN_MIN, GAIN_MAX = 0.5, 100.0


def r_max(inst, A0):
    return SP_MAX * inst.amp_invols / A0


class Ctx(engine.Ctx):
    def set(self, A0=None, r=None, gain=None, rate=None) -> dict:
        if rate is not None:
            rate = min(max(rate, RATE_MIN), RATE_MAX)
        if gain is not None:
            gain = min(max(gain, GAIN_MIN), GAIN_MAX)
        out = super().set(A0=A0, r=r, gain=gain, rate=rate)
        rm = r_max(self.inst, self.A0)
        if self.r > rm:
            self.r = rm
            out = {**self.inst.scan_for(self.A0, self.r), "gain": self.gain, "scan_rate": self.rate}
        return out


def stats(line, ctx):
    st = features.line_features(line, A0=ctx.A0, A_sp=ctx.r * ctx.A0, gain=ctx.gain)
    st.update(A0=ctx.A0, r=ctx.r, gain=ctx.gain, rate=ctx.rate, index=len(ctx.lines), sim_seconds=1.0 / ctx.rate)
    return st


class _Driver:
    name = "tuning-c4x"

    def __init__(self, gen, ctx, first):
        self.gen, self.ctx = gen, ctx
        self.done, self.result, self.pending = False, None, first

    def start(self, scan):
        return {**scan, **self.pending}

    def update(self, line):
        st = stats(line, self.ctx)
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


def run_procedure(twin, ctx, proc, lines=64, aspect="8:1", max_images=4, log=print):
    gen = proc(ctx)
    pending = next(gen)
    runs = []
    for _ in range(max_images):
        scan = {**ctx.scan, "lines": lines, "aspect": aspect}
        drv = _Driver(gen, ctx, pending)
        res = core.run_held(twin, scan, drv, channels=core.CONTROL_CHANNELS, log=log)
        runs.append(dict(run=res["run"], lines=len(res["lines"]), seconds=res["seconds"]))
        if drv.done:
            return drv.result, runs
        st = stats(res["lines"][-1], ctx)
        ctx.lines.append(st)
        try:
            pending = gen.send(st)
        except StopIteration as e:
            return e.value, runs
    gen.close()
    raise RuntimeError("tuning did not finish within max_images tuning images")


def simulate(proc, ctx, model, max_lines=200):
    gen = proc(ctx)
    next(gen)
    for _ in range(max_lines):
        line = model(ctx.A0, ctx.r, ctx.gain, ctx.rate)
        st = stats(line, ctx)
        ctx.lines.append(st)
        try:
            gen.send(st)
        except StopIteration as e:
            return e.value
    raise RuntimeError("procedure did not finish")


def simulate_frame(controller, model, n_lines=32, disturb=None):
    """Offline final frame: ``controller.start``/``update`` against the toy model."""
    controller.start({})
    s = controller.physical()
    lines = []
    for i in range(n_lines):
        if disturb:
            s = disturb(i, dict(s))
        line = model(s["A0"], s["r"], s["gain"], s["rate"], index=i)
        line["applied"] = {"gain": s["gain"], "scan_rate": s["rate"],
                           **controller.inst.scan_for(s["A0"], s["r"])}
        lines.append(line)
        if i == n_lines - 1:
            break
        controller.update(line)
        s = controller.physical()
    return lines
