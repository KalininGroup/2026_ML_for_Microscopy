"""AFM feedback loop v2: noise enters the measured deflection BEFORE the controller.

`dt_feedback.py` (v1) stays the reference test bench. Here, per line:

- the tip samples the true surface at the controller clock (constant speed, linear interpolation, as v1),
- a `NoiseEnv` adds detector white noise, 1/f drift and a vibration line (e.g. 50 Hz) to the measured
  error (deflection) signal; the controller acts on it, so noise is fed into z as on a real instrument,
- a swappable controller (`Controller`, gains in `Gains`) drives a damped second-order Z piezo
  (same model and integration as v1's `pi_trace_piezo`),
- pixels are the mean of the samples inside them; optional readout noise is added AFTER the loop.

Controller: c = c0 - Kp e - Ki int(e) - Kd D(e), D = derivative low-passed at `fd` Hz. Kd = 0 gives the
PI that is identical to v1's real-time piezo PI. Anti-windup: the command is clamped to [zmin, zmax]
(z-range of the scanner) and the integrator is frozen while the command is saturated (conditional
integration). Pure numpy/Python (no numba), so keep lines short (~1e4 samples) in loops.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Gains:
    """Controller gains. Kp dimensionless, Ki in 1/s, Kd in s, fd = derivative low-pass (Hz)."""
    Kp: float = 0.0
    Ki: float = 3000.0
    Kd: float = 0.0
    fd: float = 5e3
    zmin: float = -np.inf
    zmax: float = np.inf


class Controller:
    """PID with filtered derivative and anti-windup; Kd = 0 is the v1 PI. Call `step(err)` per sample."""

    def __init__(self, g: Gains, dt: float, c0: float):
        self.g, self.dt, self.c0 = g, dt, c0
        self.integ = 0.0
        self.d = 0.0
        self.e_prev: float | None = None
        self.a = dt / (dt + 1.0 / (2 * np.pi * g.fd))          # first-order low-pass coefficient

    def step(self, err: float) -> float:
        """Return the piezo command for the measured error `err` (m)."""
        g = self.g
        if g.Kd:
            raw = 0.0 if self.e_prev is None else (err - self.e_prev) / self.dt
            self.d += self.a * (raw - self.d)
            self.e_prev = err
        integ = self.integ + err * self.dt
        c = self.c0 - g.Kp * err - g.Ki * integ - g.Kd * self.d
        if g.zmin <= c <= g.zmax:
            self.integ = integ                                  # integrate only when not saturated
        else:
            c = min(max(c, g.zmin), g.zmax)
        return c


@dataclass
class NoiseEnv:
    """Noise in the measured deflection (before the loop) plus readout noise (after). All std in m."""
    white: float = 0.0          # detector white noise per controller sample
    pink: float = 0.0           # 1/f drift over the line
    vib_amp: float = 0.0        # vibration line amplitude
    vib_freq: float = 50.0      # Hz
    readout: float = 0.0        # white noise on recorded pixels (after feedback)

    def deflection(self, n: int, fs: float, t0: float, rng: np.random.Generator) -> np.ndarray:
        """Noise series (m) added to the measured error, n samples at fs starting at time t0."""
        out = np.zeros(n)
        if self.white:
            out += rng.normal(0, self.white, n)
        if self.pink:
            F = np.fft.rfft(rng.standard_normal(n)); f = np.fft.rfftfreq(n)
            F[0] = 0; F[1:] /= np.sqrt(f[1:])
            x = np.fft.irfft(F, n); out += self.pink * x / x.std()
        if self.vib_amp:
            out += self.vib_amp * np.sin(2 * np.pi * self.vib_freq * (t0 + np.arange(n) / fs))
        return out


def run_loop(surf: np.ndarray, gains: Gains, noise: np.ndarray, fs: float, dz: float = 0.0,
             f0: float = 1e4, zeta: float = 0.1, vmax: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Closed loop over sampled surface heights; returns (piezo z, measured error) per sample.

    Same discretisation as v1 `pi_trace_piezo` (error at sample i sets the command for i -> i+1).
    """
    dt = 1.0 / fs; w = 2 * np.pi * f0
    nsub = max(1, int(np.ceil(20 * f0 / fs))); h = dt / nsub
    z = surf[0] + dz; v = 0.0
    ctl = Controller(gains, dt, z)
    zs = np.empty(len(surf)); es = np.empty(len(surf))
    zs[0] = z
    for i in range(len(surf)):
        err = z - surf[i] - dz + noise[i]
        es[i] = err
        if i == len(surf) - 1:
            break
        c = ctl.step(err)
        for _ in range(nsub):
            v += (w * w * (c - z) - 2 * zeta * w * v) * h
            if vmax > 0:
                v = min(max(v, -vmax), vmax)
            z += v * h
        zs[i + 1] = z
    return zs, es


def scan_line(row: np.ndarray, gains: Gains | None = None, env: NoiseEnv | None = None,
              line_time: float = 0.1, fs: float = 1e5, rng: np.random.Generator | int | None = None,
              **piezo) -> dict[str, np.ndarray]:
    """Trace and retrace of one line. Returns true, z_trace, z_retrace, err_trace, err_retrace (per pixel).

    row: true heights (m). piezo: dz, f0, zeta, vmax for `run_loop`. Retrace starts right after the trace
    (noise time continues; controller restarts at the retrace's first pixel).
    """
    gains = gains or Gains(); env = env or NoiseEnv(); rng = np.random.default_rng(rng)
    row = np.asarray(row, float); n = len(row)
    m = int(round(line_time * fs))
    t = (np.arange(m) + 0.5) / fs
    pix = np.minimum((t / line_time * n).astype(int), n - 1)
    x = pix - 0.5 + (t / line_time * n - pix)                  # pixel units, centres at 0..n-1 (as v1)
    cnt = np.bincount(pix, minlength=n)
    res = {"true": row}
    for k, (name, r) in enumerate((("trace", row), ("retrace", row[::-1]))):
        surf = np.interp(x, np.arange(n), r)
        z, e = run_loop(surf, gains, env.deflection(m, fs, k * line_time, rng), fs, **piezo)
        zp = np.bincount(pix, z, n) / cnt; ep = np.bincount(pix, e, n) / cnt
        if env.readout:
            zp = zp + rng.normal(0, env.readout, n)
        if name == "retrace":
            zp, ep = zp[::-1], ep[::-1]
        res[f"z_{name}"], res[f"err_{name}"] = zp, ep
    return res


def rms(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(a))))


if __name__ == "__main__":  # self-check against v1
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from dt_feedback import pid_line

    step = np.zeros(256); step[100:140] = 50e-9
    common = dict(line_time=0.1, sample_rate=1e5, f0=1e4, zeta=0.1)
    PI = Gains(Kp=0.0, Ki=3000.0)
    PID = Gains(Kp=0.3, Ki=3000.0, Kd=2e-5, fd=5e3, zmin=-1e-6, zmax=1e-6)

    # (a) noise off, PI == v1 real-time piezo PI on the same line
    v1 = pid_line(step, Ki=3000.0, Kp=0.0, **common)
    v2 = scan_line(step, PI, line_time=0.1, fs=1e5, f0=1e4, zeta=0.1)["z_trace"]
    da = np.abs(v1 - v2).max()
    assert da < 1e-12, da
    v1p = pid_line(step, Ki=2000.0, Kp=0.2, dz=3e-9, **common)
    v2p = scan_line(step, Gains(Kp=0.2, Ki=2000.0), line_time=0.1, fs=1e5, f0=1e4, dz=3e-9)["z_trace"]
    assert np.abs(v1p - v2p).max() < 1e-12, "PI with Kp and dz matches v1"

    # (b) sensor noise before the loop raises topography error vs truth
    base = rms(v2 - step)
    noisy = scan_line(step, PI, NoiseEnv(white=2e-9), rng=0, f0=1e4)
    assert rms(noisy["z_trace"] - step) > base, "noise before loop must raise error"
    flat = np.zeros(256)
    fz = scan_line(flat, PI, NoiseEnv(white=2e-9), rng=0, f0=1e4)["z_trace"]
    assert rms(fz) > 1e-12, "noise must reach z through the controller"

    # (c) PID stable on a step: bounded, settles, no worse than PI
    r = scan_line(step, PID, f0=1e4)
    zt = r["z_trace"]
    assert np.all(np.isfinite(zt)) and np.abs(zt).max() < 1e-7, "bounded"
    assert np.abs(zt[160:] - step[160:]).max() < 1e-10, "settles after the step"
    assert rms(zt - step) <= base, (rms(zt - step), base)
    # anti-windup: tight z-range clamps the command (piezo may ring ~0.1 % past it), recovers after
    aw = scan_line(step, Gains(Ki=3000.0, zmin=-1e-6, zmax=20e-9), f0=1e4)["z_trace"]
    assert aw.max() <= 20.2e-9 and np.abs(aw[200:]).max() < 1e-10, "clamp + no windup"

    print(f"ok: (a) PI == v1 max diff {da:.1e} m; (b) noise raises RMS; (c) PID stable")
    print(f"{'controller':<10} {'noise':<28} {'RMS(z-true) nm':>15} {'RMS(tr-retr) nm':>16}")
    envs = {"off": NoiseEnv(), "white 0.5nm": NoiseEnv(white=0.5e-9),
            "white 2nm": NoiseEnv(white=2e-9),
            "2nm+pink1nm+50Hz 1nm": NoiseEnv(white=2e-9, pink=1e-9, vib_amp=1e-9),
            "+readout 0.2nm": NoiseEnv(white=2e-9, pink=1e-9, vib_amp=1e-9, readout=0.2e-9)}
    for cname, g in (("PI", PI), ("PID", PID)):
        for ename, env in envs.items():
            r = scan_line(step, g, env, rng=1, f0=1e4)
            print(f"{cname:<10} {ename:<28} {rms(r['z_trace'] - step) * 1e9:15.3f} "
                  f"{rms(r['z_trace'] - r['z_retrace']) * 1e9:16.3f}")
