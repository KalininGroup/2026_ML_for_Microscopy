"""Improved inverse lithography for TwinLitho: optimise the developed pattern directly.

The baseline fits the exposure to 1.4 inside / 0 outside with squared error. What is scored is the hard developed
pattern (exposure >= 1). We instead minimise a class-balanced logistic loss on the soft developed pattern
sigmoid(c (e - 1)), with a margin (inside: e >= 1 + m, outside: e <= 1 - m), using L-BFGS-B with exact gradients
through the adjoint, and the dose bounds [0, cap] as box constraints. The margin and an optional ensemble over
plausible process variations (gain, core width, drift) make the plan robust to process shift without seeing it.
"""
import sys
from dataclasses import replace
import numpy as np
from scipy.optimize import minimize
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ext" / "TwinLitho"))
from twinlitho import TwinLitho, Process, PRESETS, geometry, metrics, shift  # noqa: E402


def _loss_grad(dose_flat, twins, target, c, margin, w_in, w_out, penalty):
    dose = dose_flat.reshape(target.shape)
    L, G = 0.0, np.zeros_like(dose)
    for tw, wt in twins:
        e = tw.forward(dose)
        # inside: want e >= 1 + margin ; outside: want e <= 1 - margin  (softplus hinge on the logit)
        z_in = c * (1 + margin - e)        # positive when under-exposed inside
        z_out = c * (e - (1 - margin))     # positive when over-exposed outside
        sp_in = np.logaddexp(0, z_in); sp_out = np.logaddexp(0, z_out)
        l = (w_in * target * sp_in + w_out * (1 - target) * sp_out)
        dl_de = (-c * w_in * target * _sig(z_in) + c * w_out * (1 - target) * _sig(z_out))
        L += wt * l.sum(); G += wt * tw.adjoint(dl_de)
    L += penalty * dose.sum(); G += penalty
    n = target.size
    return L / n, G.ravel() / n


def _sig(z):
    return 0.5 * (1 + np.tanh(0.5 * z))


def ensemble(process, kind="nominal"):
    """Planner's model(s): only the nominal process, or a generic uncertainty set around it (not the test shift)."""
    if kind == "nominal":
        return [(TwinLitho(process), 1.0)]
    out = []
    for g in (0.85, 1.0, 1.15):
        for cf in (0.85, 1.0, 1.25):
            for ddx, ddy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                if (ddx or ddy) and (g != 1.0 or cf != 1.0):
                    continue
                p = replace(process, gain=process.gain * g, core=process.core * cf, dx=process.dx + ddx, dy=process.dy + ddy)
                out.append((TwinLitho(p), 1.0))
    w = 1.0 / len(out)
    return [(t, w) for t, _ in out]


def plan(target, process, kind="nominal", margin=0.0, c_schedule=(4, 8, 16, 32, 64), penalty=1e-3, initial=None, maxiter=60):
    target = np.asarray(target, float)
    twins = ensemble(process, kind)
    frac = max(target.mean(), 1e-3)
    w_in, w_out = 0.5 / frac, 0.5 / (1 - frac)
    x = (np.clip(1.6 * target, 0, process.cap) if initial is None else np.clip(initial, 0, process.cap)).ravel()
    bounds = [(0.0, process.cap)] * x.size
    for c in c_schedule:
        r = minimize(_loss_grad, x, args=(twins, target, c, margin, w_in, w_out, penalty), jac=True, method="L-BFGS-B",
                     bounds=bounds, options=dict(maxiter=maxiter))
        x = r.x
    return x.reshape(target.shape)


if __name__ == "__main__":
    import time
    process = replace(PRESETS['SEM', 'PMMA/Si'], dx=2, dy=-1)
    twin = TwinLitho(process)
    shifted = TwinLitho(replace(process, dx=4, dy=0, gain=0.87, core=1.35))
    test_cases = [(f, s) for f in ('lines', 'dots', 'rings') for s in range(100, 104)]
    unseen = [('bowtie', s) for s in range(200, 208)]
    for name, cases, ev in [("held-out", test_cases, twin), ("bowties", unseen, twin), ("shift", test_cases, shifted)]:
        for kind in ("nominal", "robust"):
            ious, ts = [], []
            for fam, sd in cases:
                m = geometry(fam, sd, 80, process.pitch)
                t = time.perf_counter(); d = plan(m, process, kind); ts.append(time.perf_counter() - t)
                ious.append(metrics(ev.forward(d) >= 1, m, process.pitch)["IoU"])
            base = np.mean([metrics(ev.forward(twin.inverse(geometry(f, s, 80, process.pitch))[0]) >= 1, geometry(f, s, 80, process.pitch), process.pitch)["IoU"] for f, s in cases])
            print(f"{name:9s} {kind:8s} IoU {np.mean(ious):.3f}  (baseline physics35 {base:.3f})  {1e3*np.mean(ts):.0f} ms", flush=True)
