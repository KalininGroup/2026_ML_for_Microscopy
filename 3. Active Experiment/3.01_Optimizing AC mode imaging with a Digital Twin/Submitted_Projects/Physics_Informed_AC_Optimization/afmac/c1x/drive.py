"""Run a tuning procedure (a generator) inside held tuning images, as ``engine.run_procedure``
does, with two additions: every line goes through the force ledger before the procedure
sees it, and the procedure also receives the frozen quality observables of the line.

A procedure ``proc(ctx)`` yields settings (``ctx.set(...)``) and receives, for each measured
line, a dict with the engine's line statistics plus ``obs`` (quality.line_observables) and
``ledger`` (the ledger's verdict: safe / uncertain / violation).

``simulate`` runs the same procedure against an offline model instead of the twin.
"""
from __future__ import annotations

from afmac import core, engine
from afmac.c1x import quality


def _stats(line, ctx, ledger, phase="tuning"):
    st = core.line_stats(line, A_sp=ctx.r * ctx.A0, A0=ctx.A0)
    st.update(A0=ctx.A0, r=ctx.r, gain=ctx.gain, rate=ctx.rate)
    st["obs"] = quality.line_observables(line, ctx.A0, ctx.r * ctx.A0)
    rec = ledger.record(phase, ctx.A0, ctx.r, ctx.gain, ctx.rate, st["fmax"])
    st["ledger"] = ledger.status(st["fmax"])
    st["ledger_index"] = rec["index"]
    return st


class _Driver:
    name = "tuning-c1x"

    def __init__(self, gen, ctx, ledger, first):
        self.gen, self.ctx, self.ledger = gen, ctx, ledger
        self.done, self.result, self.pending = False, None, first

    def start(self, scan):
        return {**scan, **self.pending}

    def update(self, line):
        st = _stats(line, self.ctx, self.ledger)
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


def run_procedure(twin, ctx: engine.Ctx, proc, ledger, lines: int = 64, aspect: str = "8:1",
                  max_images: int = 4, log=print):
    gen = proc(ctx)
    pending = next(gen)
    runs = []
    for _ in range(max_images):
        scan = {**ctx.scan, "lines": lines, "aspect": aspect}
        drv = _Driver(gen, ctx, ledger, pending)
        res = core.run_held(twin, scan, drv, channels=core.CONTROL_CHANNELS, log=log)
        runs.append(dict(run=res["run"], lines=len(res["lines"]), seconds=res["seconds"]))
        if drv.done:
            return drv.result, runs
        st = _stats(res["lines"][-1], ctx, ledger)     # last line of a full image
        ctx.lines.append(st)
        try:
            pending = gen.send(st)
        except StopIteration as e:
            return e.value, runs
    gen.close()
    raise RuntimeError("tuning did not finish within max_images tuning images")


def simulate(proc, ctx, ledger, model, max_lines: int = 400):
    """Offline: run ``proc`` against ``model(A0, r, gain, rate) -> fake line dict``."""
    gen = proc(ctx)
    next(gen)
    for _ in range(max_lines):
        line = model(ctx.A0, ctx.r, ctx.gain, ctx.rate)
        st = _stats(line, ctx, ledger)
        ctx.lines.append(st)
        try:
            gen.send(st)
        except StopIteration as e:
            return e.value
    raise RuntimeError("procedure did not finish")
