"""Attempts to break the result. Writes checks.json.   python checks.py [processes]
1. Is the oscillation of the loop in the AlScN scans a numerical artefact? Smaller time steps, no noise, and the same loop with every oscillation of the lever integrated (without the loss at touch).
2. Does the averaging over one cycle hold for the FITTED samples? With the loss written as a pull that holds the tip back over the first nm of its way out.
3. Does loop_gain.py find the gain back in lines made by the twin, also when the loop oscillates?"""
import json, pathlib, sys
from multiprocessing import Pool
import numpy as np
from numba import njit
from dataclasses import replace
from alscn_scans import FREE, GAIN, NOISE, NOM, P, PHASE0, PIEZO, RATE, SCALE, SP, SPEED, SURF
from data import LEVER_CURVES, LEVER_GRATING, LEVER_SCANS
from fit_curves import best, detuning, load, sample
from loop_gain import slope
from twin import Loop, Twin, f_unit, full_ode, run, table

HERE = pathlib.Path(__file__).parent; GAIN = GAIN / SCALE; COND = [(r, d, s) for r in (1, 2, 3, 4) for d in (2, 6, 10) for s in (1, 3, 5)]


def size(a):
    """rms of the recorded amplitude (pixel averages, nm as recorded)."""
    (r, d, s), surf, dt, quiet, kw = a; t = Twin(LEVER_SCANS, sample(P), Loop(**{**dict(gain=GAIN, noise=0. if quiet else NOISE, f_piezo=PIEZO), **kw}), dt=dt, seed=d * 8 + s)
    return float(t.scan(surf, NOM[d] * FREE * SCALE, SP[s] / FREE, RATE[r] * SPEED, thermal=not quiet, detune=detuning(PHASE0, LEVER_SCANS))["amplitude"].std(1).mean() / SCALE)


@njit(cache=True)
def loop_ode(c0, c1, c2, c3, gap, rng, k, Q, w, F0, A0, target, gi, fd, fp, z, per, T, every):
    """Feedback on a flat surface with every oscillation integrated (Runge-Kutta 4) and a two-phase lock-in. No averaging over the cycle, no force table, no noise. Returns the true amplitude, 1 value every `every` cycles."""
    m = k / w ** 2; dt = 2 * np.pi / w / per; n = int(T / dt); x = 0.; v = A0 * w; zi = zp = z; I = 0.; J = A0; kd = 1 - np.exp(-2 * np.pi * fd * dt); kp = 1 - np.exp(-2 * np.pi * fp * dt); out = np.zeros(n // (per * every)); hi = -1e9; lo = 1e9; j = 0
    def acc(x, v, t, z):
        a, b, g, h = f_unit(z + x, gap, rng); return (F0 * np.cos(w * t) + c0 * a + c1 * b - c2 * g * v + c3 * h - k * x - m * w / Q * v) / m
    for i in range(n):
        t = i * dt; a1 = acc(x, v, t, zp); a2 = acc(x + .5 * dt * v, v + .5 * dt * a1, t + .5 * dt, zp); a3 = acc(x + .5 * dt * (v + .5 * dt * a1), v + .5 * dt * a2, t + .5 * dt, zp); a4 = acc(x + dt * (v + .5 * dt * a2), v + dt * a3, t + dt, zp)
        x += dt * (v + dt / 6 * (a1 + a2 + a3)); v += dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4); t += dt
        I += kd * (2 * x * np.cos(w * t) - I); J += kd * (2 * x * np.sin(w * t) - J); zi += gi * (target - np.sqrt(I * I + J * J)) * dt; zp += kp * (zi - zp); hi = max(hi, x); lo = min(lo, x)
        if (i + 1) % (per * every) == 0 and j < len(out): out[j] = (hi - lo) / 2; hi = -1e9; lo = 1e9; j += 1
    return out


def both(a):
    """rms and frequency of the oscillation on a flat surface, at fixed gain: averaged model against every oscillation."""
    d, s, g = a; L, S = LEVER_SCANS, replace(sample(P), loss=0.); A0 = NOM[d] * FREE * SCALE; q = SP[s] / FREE; t = Twin(L, S, Loop(gain=g), dt=1e-6); w, w0, F0 = t._drive(A0); every = 4; T = .3; dw = every / L.f0; n = int(T / dw)
    e = run(table(S), np.zeros(n), np.tile(S.row, (n, 1)), dw, L.k, L.Q, w, w0, F0, A0 * q + 1.5, 0., A0 * q, g, 0., 5000., PIEZO, 0., 0., 0., 1e-6, 0, True, (0., -A0))[0][:, 4]
    o = loop_ode(*S.strength, S.gap, S.range, L.k, L.Q, w, F0, A0, A0 * q, g, 5000., PIEZO, A0 * q + 1.5, 200, T, every)
    def look(y): y = y[len(y) // 2:]; y = y - y.mean(); f = np.abs(np.fft.rfft(y * np.hanning(len(y)))); return [float(y.std() / SCALE), float(np.fft.rfftfreq(len(y), dw)[f.argmax()])]
    return [d, s, g, *look(e), *look(o)]


def fitted(a):
    """Amplitude and phase at one distance: averaged model against every oscillation. The tip comes from far in 10 Q cycles and waits 10 Q more."""
    which, A0, free, q = a; p = best(which)["p"]; L = LEVER_GRATING if which == "grating" else LEVER_CURVES; S = sample(p); A0 *= p[3]; zc = q * A0 + 1; w, w0, F0 = Twin(L, S)._drive(A0, detuning(free, L)); cyc = int(10 * L.Q); pts = 60; far = 1.2 * A0 + 12; dw = cyc / L.f0 / pts; cs = np.tile(S.row, (pts, 1))
    _, a, _ = run(table(S), np.zeros(pts), cs, dw, L.k, L.Q, w, w0, F0, far, (zc - far) / dw / pts, 0., 0., 0., 5e3, 2e3, 0., 0., 0., 1e-6, 0, False, (0., -A0)); e, *_ = run(table(S), np.zeros(pts), cs, dw, L.k, L.Q, w, w0, F0, zc, 0., 0., 0., 0., 5e3, 2e3, 0., 0., 0., 1e-6, 0, False, a)
    A, ph, *_ = full_ode(*S.strength, S.gap, S.range, zc, L.k, L.Q, w, w0, F0, 2 * cyc, 600, 0., A0 * w, far, cyc, S.loss, S.reach); return [A0, zc, A / A0, e[-1, 4] / A0, ph, e[-1, 2]]


def recover(a):
    (r, d, s), g = a; q = Twin(LEVER_SCANS, sample(P), Loop(gain=g / SCALE, noise=NOISE, f_piezo=PIEZO), dt=2e-6, seed=d * 8 + s).scan(SURF[1], NOM[d] * FREE * SCALE, SP[s] / FREE, RATE[r] * SPEED, detune=detuning(PHASE0, LEVER_SCANS)); h, a = q["height"], q["amplitude"] / SCALE
    return slope([h[0], h[1][::-1]], [a[0], a[1][::-1]], .5 / RATE[r] / SPEED / 256)


if __name__ == "__main__":
    out = {}; flat = np.zeros(256); table(sample(P)); med = lambda v: {float(RATE[r]): round(float(np.median([x for x, c in zip(v, COND) if c[0] == r])), 4) for r in (1, 2, 3, 4)}
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pool:
        o = out["recorded error (nm), median per rate"] = {}
        for name, surf, dt, quiet, kw in [(f"{n}, step {dt * 1e6:g} us", s, dt, False, {}) for n, s in (("rough", SURF[1]), ("flat", flat)) for dt in (2e-6, 1e-6, 5e-7)] + [
                ("flat, no noise at all", flat, 1e-6, True, {})] + [(f"flat, gain {g:g}, no noise", flat, 1e-6, True, dict(gain=g)) for g in (4000, 8000, 12000, 16000, 20000)]:
            o[name] = med(pool.map(size, [(c, surf, dt, quiet, kw) for c in COND])); print(name, o[name], flush=True)
        a = np.array(pool.map(both, [(d, s, g) for d in (2, 6, 10) for s in (1, 3, 5) for g in (8000., GAIN)], chunksize=1)); out["closed loop, flat: drive, setpoint, gain, rms and Hz averaged model, rms and Hz every oscillation"] = a.tolist(); print(a.round(4), flush=True)
        for which in ("grating", "alscn"):
            C = load(which, False)[0]; a = np.array(pool.map(fitted, [(which, c["A0"], c["free"], q) for c in C[::2] for q in (.2, .35, .5, .65, .8, .95)], chunksize=1)); o = out["fitted sample, " + which] = dict(n=len(a), amp_median=float(np.median(abs(a[:, 2] - a[:, 3]))), amp_95=float(np.quantile(abs(a[:, 2] - a[:, 3]), .95)), phase_median=float(np.median(abs(a[:, 4] - a[:, 5]))), phase_95=float(np.quantile(abs(a[:, 4] - a[:, 5]), .95)), same_regime=int(((a[:, 4] > 90) == (a[:, 5] > 90)).sum())); print(which, o, flush=True)
        for g in (1300., 4000., 6400., GAIN * SCALE):
            for r in (2, 4): a = np.median(pool.map(recover, [((r, d, s), g) for d in (2, 6, 10) for s in (1, 4)]), 0); out[f"gain {g:.0f} put in, {RATE[r]:g} lines/s"] = a.tolist(); print(f"gain {g:.0f} put in, {RATE[r]:g} lines/s: found {a[0]:.0f}, explained {a[1]:.2f}", flush=True)
    (HERE / "checks.json").write_text(json.dumps(out))
