"""Optional PI z-feedback inside the Auburn 3.10 tip emulator (challenge 3.10).

Hook point: Auburn `code/simulator/twin.py`, `simulate_scan` (def at line 205) builds the dilated,
z-offset contact image `ideal` (line 229) and then, per channel (trace, retrace), calls
`_parachute(ideal, drop, retrace)` (def at line 172, called at line 237) before adding background,
1/f line offsets and sensor noise. `_parachute` is the only per-channel, scan-direction-aware call on
the dilated image, so this module wraps `twin._parachute`: the wrapper runs the original parachute,
then passes every line (in its scan direction: left->right for trace, right->left for retrace)
through a discrete PI loop. Auburn then continues unchanged (background, offsets, sensor noise).

PI loop, per line, per pixel x in scan order (z = piezo height, h = parachuted contact height):
    e[x] = h[x] + n[x] - z[x-1]        n = controller-side sensor noise (own RNG, default 0)
    I   += e[x] * dt
    z[x] = z[x-1] + kp * e[x] + ki * I
z starts at h of the line's first scanned pixel with I = 0. kp = 1, ki = 0 reproduces h exactly
(n = 0). Gains are per pixel; dt is the per-pixel time in units the caller chooses (default 1, i.e.
ki is per pixel); a physical dt is 1 / (2 * line_rate_hz * nx).

Disabled (default, or `disable()`): `twin._parachute` is the original function object, so scans are
bit-identical to unmodified Auburn. Auburn's own RNG stream is never touched; the controller noise n
comes from a separate generator, so Auburn's sensor noise is still added after the controller (as in
the official code) and n is extra noise seen by the controller only.

Usage:
    import auburn_pid; auburn_pid.enable(kp=0.5, ki=0.05)   # monkeypatches simulator.twin
    scan = twin.simulate_scan(...); auburn_pid.disable()
Composes with auburn_fast.patch() in either order (wraps whatever `_parachute` is current).
Emulator location: env AUBURN_ROOT, else ../HackathonNSF_ext/auburn/src (via auburn_fast).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numba
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from auburn_fast import add_emulator_to_path  # noqa: E402

_state: dict = {}


@numba.njit(cache=True)
def pi_lines(h: np.ndarray, noise: np.ndarray, kp: float, ki: float, dt: float, retrace: bool) -> np.ndarray:
    """Run the PI loop over each row of h (scan direction reversed when retrace); return z."""
    ny, nx = h.shape
    z = np.empty_like(h)
    for r in range(ny):
        x0 = nx - 1 if retrace else 0
        step = -1 if retrace else 1
        zp = h[r, x0]
        integ = 0.0
        x = x0
        for _ in range(nx):
            e = h[r, x] + noise[r, x] - zp
            integ += e * dt
            zp = zp + kp * e + ki * integ
            z[r, x] = zp
            x += step
    return z


def enable(kp: float = 1.0, ki: float = 0.0, dt: float = 1.0, noise_nm: float = 0.0, seed: int = 0) -> None:
    """Wrap simulator.twin._parachute with the PI loop (re-enabling replaces the gains)."""
    add_emulator_to_path()
    from simulator import twin
    disable()
    orig = twin._parachute
    rng = np.random.default_rng(seed)

    def parachute_pi(height, drop, retrace):
        h = np.ascontiguousarray(orig(height, drop, retrace), dtype=np.float64)
        n = noise_nm * rng.standard_normal(h.shape) if noise_nm else np.zeros_like(h)
        return pi_lines(h, n, float(kp), float(ki), float(dt), bool(retrace))

    _state["orig"] = orig
    twin._parachute = parachute_pi


def disable() -> None:
    """Restore the original simulator.twin._parachute (no-op if not enabled)."""
    if "orig" in _state:
        from simulator import twin
        twin._parachute = _state.pop("orig")


if __name__ == "__main__":
    add_emulator_to_path()
    from simulator import twin
    from simulator.surfaces import generate_surface
    from simulator.tips import CLASSES, sample_tip_schedule

    pitch, shape = 1.0, (128, 128)
    S = generate_surface("beads", seed=1, shape=shape, pixel_size_nm=pitch)
    sch, _ = sample_tip_schedule(CLASSES[0], seed=3, n_lines=shape[0], pixel_size_nm=pitch)
    orig_fn = twin._parachute
    ref = twin.simulate_scan(S, sch, pitch, seed=7)

    enable(kp=0.3)
    disable()
    assert twin._parachute is orig_fn
    off = twin.simulate_scan(S, sch, pitch, seed=7)
    for k in ref:
        assert np.array_equal(ref[k], off[k]), k
    print("(a) flag off: bit-identical to official simulate_scan (all 3 channels)")

    def rms(kp: float, ki: float = 0.0, noise_nm: float = 0.0) -> tuple[float, float]:
        enable(kp=kp, ki=ki, noise_nm=noise_nm)
        try:
            s = twin.simulate_scan(S, sch, pitch, seed=7)
        finally:
            disable()
        return tuple(float(np.sqrt(np.mean((s[c].astype(np.float64) - ref[c]) ** 2)))
                     for c in ("height_trace", "height_retrace"))

    relief = float(np.ptp(ref["ideal"]))
    print(f"(c) relief {relief:.2f} nm\n    kp     ki    noise  RMS trace  RMS retrace  [nm]")
    table = {}
    for kp, ki, nn in ((1.0, 0, 0), (0.9, 0.05, 0), (0.5, 0.02, 0), (0.2, 0.01, 0), (0.05, 0.002, 0),
                       (0.9, 0.05, 0.1)):
        table[(kp, ki, nn)] = r = rms(kp, ki, nn)
        print(f"    {kp:<5}  {ki:<5} {nn:<5}  {r[0]:9.4f}  {r[1]:11.4f}")
    assert max(table[(1.0, 0, 0)]) == 0.0
    hi, lo = max(table[(0.9, 0.05, 0)]), min(table[(0.05, 0.002, 0)])
    assert hi < 0.05 * relief, hi
    assert lo > 5 * hi and lo > 0.05 * relief, (lo, hi)
    print(f"(b) high gain RMS {hi:.4f} nm < 5% relief; low gain RMS {lo:.4f} nm > 5x high gain")
