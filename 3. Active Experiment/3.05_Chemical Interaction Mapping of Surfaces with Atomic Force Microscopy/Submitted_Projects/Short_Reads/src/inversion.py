"""P17: Sader–Jarvis with forward-model correction (kept out of physics.py, whose hash keys the cache).

SJ (2004, Eq. 9) is an approximation; for a 1 Å exponential force at A = 40 pm it
under-reads the force by ~4.5 % (PHYSICS.md). The exact finite-amplitude forward model
(physics.forward) lets us remove that bias by fixed-point iteration:
    F_0 = SJ(Δf),   F_(i+1) = F_i + SJ(Δf − forward(F_i)).
SJ is a good approximate inverse of forward, so the residual shrinks ~20× per step.
"""
import numpy as np

import physics


def integrate(z_m, force_n):
    """Energy [J]: trapezoid integral of force from z to the last z, zero at the top."""
    z = np.asarray(z_m, dtype=float)
    f = np.asarray(force_n, dtype=float)
    seg = 0.5 * (z[1] - z[0]) * (f[..., 1:] + f[..., :-1])
    out = np.zeros_like(f)
    out[..., :-1] = np.cumsum(seg[..., ::-1], axis=-1)[..., ::-1]
    return out


def invert_refined(z_m, df_hz, f0_hz, amplitude_m, k_n_m, iterations=5):
    """Force [N] and energy [J], zero at the top, with the SJ bias iterated away."""
    df = np.asarray(df_hz, dtype=float)
    force = physics.invert(z_m, df, f0_hz, amplitude_m, k_n_m)[0]
    for _ in range(iterations):
        resid = df - physics.forward(z_m, force, f0_hz, amplitude_m, k_n_m)
        force = force + physics.invert(z_m, resid, f0_hz, amplitude_m, k_n_m)[0]
    return force, integrate(z_m, force)
