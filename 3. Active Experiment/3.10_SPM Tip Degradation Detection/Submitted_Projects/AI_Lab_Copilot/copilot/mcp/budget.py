"""Noise of one pass in nm rms for the error budget, from the recorded heights alone.

    line_noise_nm(height_trace, height_retrace)        # arrays (lines, pixels), None if it cannot be measured

Why not `noise_nm` of `copilot.quality.score`: that value counts every difference of the two passes that does not repeat as noise,
also the one the feedback lag leaves at sharp edges. On the demo scene it reads 0.07 to 0.14 nm where the true noise is 0.03 nm.
For the grade that is harmless (both belong to the error within the lines), for naming the cause it is not.

How: the two passes are compared on the flat half of the pixels only. What the lag leaves there follows the surface, so it
is nearly the same in the next line; noise is not. The covariance of the difference with lines 1 and 2 further down gives,
extrapolated to the line itself (Gaussian fall-off), the part that follows the surface; the rest is noise of both passes.
Noise that both passes of a line share (line offsets) is not seen. Assumes that the surface changes little from one
line to the next.

Self-check (simulation, truth known), from the repo root: `conda run -n microhack python -m copilot.mcp.budget`
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["line_noise_nm"]

EDGE_PX, MIN_PAIRS = 8, 2000


def line_noise_nm(height_trace, height_retrace) -> float | None:
    t, r = (np.asarray(z, np.float64)[:, EDGE_PX:-EDGE_PX] for z in (height_trace, height_retrace))
    if len(t) < 8 or t.shape[1] < 32 or not (np.isfinite(t).all() and np.isfinite(r).all()):
        return None
    d = t - r
    d = d - np.median(d, axis=1, keepdims=True)
    mean = 0.5 * (t + r)
    steep = np.maximum.reduce([np.abs(np.roll(mean, k, axis=1) - mean) for k in (-8, -4, -2, 2, 4, 8)])
    flat = steep <= np.median(steep)
    flat &= np.abs(d) < 6 * 1.4826 * np.median(np.abs(d[flat]))
    x = np.where(flat, d, np.nan)
    pairs = [x[:len(x) - k] * x[k:] for k in (0, 1, 2)]
    if min(int(np.isfinite(p).sum()) for p in pairs) < MIN_PAIRS:
        return None
    c0, c1, c2 = (float(np.nanmean(p)) for p in pairs)
    shared = math.exp((4 * math.log(c1) - math.log(c2)) / 3) if min(c1, c2) > 0 else max(c1, 0.0)
    return math.sqrt(max(c0 - min(max(shared, 0.0), c0), 0.0) / 2)


def _self_check() -> int:
    from dataclasses import replace

    from copilot.mcp.real import spike_surface
    from copilot.samples.scan import sample_world
    from copilot.samples.silicon import silicon_surface
    from copilot.sim.afm_sim import NOISE_OFF, NoiseParams

    n = (200, 512)
    for name, surface in (("spikes", spike_surface(n, 1.0, 5, 3)), ("rough silicon", silicon_surface(n, 1.0, 5, 0.24, 3.7))):
        for factor in (1, 5, 20):
            noise = replace(NoiseParams(), sensor_pm_rthz=factor * NoiseParams().sensor_pm_rthz)
            worlds = [sample_world(surface, pixel_size_nm=1.0, line_rate_hz=3.0, noise=x, scan_seed=1) for x in (noise, NOISE_OFF)]
            (t, r), (t0, r0) = ([np.stack([getattr(q, k) for q in lines]) for k in ("height_trace", "height_retrace")]
                                for lines in ([w.step() for _ in range(n[0])] for w in worlds))
            flat = [(z - z.mean(axis=1, keepdims=True))[:, EDGE_PX:-EDGE_PX] for z in (t - t0, r - r0)]
            true, got = float(np.sqrt(np.mean(np.square(flat)))), line_noise_nm(t, r)
            assert abs(got / true - 1) < 0.25, (name, factor, true, got)
            print(f"ok   {name}, sensor noise x {factor}: {got:.3f} nm, true {true:.3f}")
    assert line_noise_nm(t[:4], r[:4]) is None
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_check())
