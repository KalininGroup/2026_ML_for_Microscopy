"""Run a Challenge-3 tuning procedure (a generator) in held tuning images, or offline against
a toy model.  Each measured line reaches the procedure as ``features.line_features`` plus
the settings used and whether they changed for it.  Every line is kept in ``ctx.lines``
with the simulated time it took (1/rate), so tuning cost is accounted in instrument time.
"""
from __future__ import annotations

from afmac import core, engine
from afmac.c3x import features

SP_MAX = 4.9          # V: the twin accepts setpoint_ac in 10 mV .. 5 V
RATE_MIN, RATE_MAX = 0.1, 10.0   # Hz: the twin's scan-rate range


def r_max(inst, A0):
    return SP_MAX * inst.amp_invols / A0


class Ctx(engine.Ctx):
    """engine.Ctx with the twin's setpoint (5 V) and scan-rate (0.1-10 Hz) limits applied;
    the values recorded for a line are the ones applied."""

    def set(self, A0=None, r=None, gain=None, rate=None) -> dict:
        if rate is not None:
            rate = min(max(rate, RATE_MIN), RATE_MAX)
        out = super().set(A0=A0, r=r, gain=gain, rate=rate)
        rm = r_max(self.inst, self.A0)
        if self.r > rm:
            self.r = rm
            out = {**self.inst.scan_for(self.A0, self.r), "gain": self.gain, "scan_rate": self.rate}
        return out


def _stats(line, ctx, state):
    st = features.line_features(line, A0=ctx.A0, A_sp=ctx.r * ctx.A0)
    key = (ctx.A0, ctx.r, ctx.gain, ctx.rate)
    st.update(A0=ctx.A0, r=ctx.r, gain=ctx.gain, rate=ctx.rate, index=len(ctx.lines), sim_seconds=1.0 / ctx.rate)
    st["changed"] = state.get("key") is not None and key != state["key"]
    st["run_start"] = state.get("run_start", False)
    cls, _ = features.classify_nonattractive(line, ctx.A0, ctx.r * ctx.A0, changed=st["changed"],
                                             run_start=st["run_start"])
    st["classes"] = cls
    state["key"], state["run_start"] = key, False
    return st


class _Driver:
    name = "tuning-c3x"

    def __init__(self, gen, ctx, first, state):
        self.gen, self.ctx, self.state = gen, ctx, state
        self.done, self.result, self.pending = False, None, first

    def start(self, scan):
        self.state["run_start"] = True
        return {**scan, **self.pending}

    def update(self, line):
        st = _stats(line, self.ctx, self.state)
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


def run_procedure(twin, ctx, proc, lines: int = 64, aspect: str = "8:1", max_images: int = 4, log=print):
    gen = proc(ctx)
    pending = next(gen)
    runs, state = [], {}
    for _ in range(max_images):
        scan = {**ctx.scan, "lines": lines, "aspect": aspect}
        drv = _Driver(gen, ctx, pending, state)
        res = core.run_held(twin, scan, drv, channels=core.CONTROL_CHANNELS, log=log)
        runs.append(dict(run=res["run"], lines=len(res["lines"]), seconds=res["seconds"]))
        if drv.done:
            return drv.result, runs
        st = _stats(res["lines"][-1], ctx, state)
        ctx.lines.append(st)
        try:
            pending = gen.send(st)
        except StopIteration as e:
            return e.value, runs
    gen.close()
    raise RuntimeError("tuning did not finish within max_images tuning images")


def simulate(proc, ctx, model, max_lines: int = 200):
    """Offline: run ``proc`` against ``model(A0, r, gain, rate) -> line dict``."""
    gen = proc(ctx)
    next(gen)
    state = {"run_start": True}
    for _ in range(max_lines):
        line = model(ctx.A0, ctx.r, ctx.gain, ctx.rate)
        st = _stats(line, ctx, state)
        ctx.lines.append(st)
        try:
            gen.send(st)
        except StopIteration as e:
            return e.value
    raise RuntimeError("procedure did not finish")
