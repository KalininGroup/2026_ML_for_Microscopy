"""Feedback-loop (PI) artefact for DTMicroscope scans, without Fourier resampling ringing.

Upstream `afm_artefacts.real_PI` resamples each line with `scipy.signal.resample` (Fourier, periodic).
At sharp edges that adds Gibbs ringing before the feedback loop, so the tip rises before reaching a step,
plateaus overshoot ~15 % and flat areas dip. This version:

- upsamples the surface with linear interpolation (no new extrema),
- lets the tip speed vary along the line (per-pixel relative speed, same total line time),
- records each pixel as the mean of the controller samples taken while the tip is inside that pixel.

The controller itself is the same as upstream (`pi_trace_fast` == `afm_artefacts.PI_trace`, checked by
`dt_server.check_equivalence`).

Optional Z-piezo model (`f0` given): a real-time PI controller (position form, `Kp` dimensionless,
`Ki` in 1/s, so results do not depend on `sample_rate` beyond discretisation) drives a damped second-order
piezo (resonance `f0`, damping `zeta`, optional slew limit `vmax`). The recorded height is the piezo
position, as a real AFM's Z sensor reports it. The error is linear (err = z - surface - dz, contact-like
deflection), without upstream's "tip never below surface" clamp.

Why not upstream's controller with a piezo: upstream adds I/1e4 * (sum of the last 40 errors) to the height
every sample, a windowed double integrator. It is only stable because of that clamp; without it, it diverges
for I >~ 50 whatever the piezo does (tested). Its gains also count per sample: to change `sample_rate` with
the same loop strength, scale `I` by (2000 / sample_rate)**2 and `buffer_length` by sample_rate / 2000.

Noise (all off by default; the DTMicroscope twin itself has none): per line, `loop_noise` (detector noise
in the error signal, filtered by the loop) and `sensor_noise` (white, on the recorded pixels); per scan,
`drift` (x/y in pixels/s, z in m/s), `pink` (1/f noise on the recorded height across the whole scan) and
`line_jump` (random per-line offsets). Pass `rng` (Generator or seed) for reproducible noise.

Tip (`tip_dilate`): sphere-capped cone in physical units (radius, half-angle, pixel size in m), applied to
the true surface by grey dilation before `pid_scan`. Works on any height array, e.g. synthetic surfaces.
Needs numpy, numba and scipy only; DTMicroscope is optional (used in the self-check if installed).
"""
from __future__ import annotations

import numba
import numpy as np


@numba.njit(cache=True)
def pi_trace_fast(trace: np.ndarray, P: float = 0.0, I: float = 10.0, length: int = 40,
                  dz: float = 0.0) -> np.ndarray:
    """Same PI controller as DTMicroscope's ``afm_artefacts.PI_trace``, O(1) per sample."""
    out = np.empty_like(trace)
    out[0] = trace[0]
    buf = np.zeros(length)
    acc = 0.0
    k = 0
    for i in range(len(trace) - 1):
        err = out[i] - trace[i] - dz
        acc += err - buf[k]
        buf[k] = err
        k = (k + 1) % length
        out[i + 1] = max(trace[i + 1], out[i] - P * err - I / 1e4 * acc)
    return out


@numba.njit(cache=True)
def pi_trace_noisy(trace, P, I, length, dz, noise):
    """`pi_trace_fast` with `noise[i]` (m) added to the error the controller sees.

    The surface clamp uses the true surface: the noise is in the detector, not in the sample.
    """
    out = np.empty_like(trace)
    out[0] = trace[0]
    buf = np.zeros(length)
    acc = 0.0
    k = 0
    for i in range(len(trace) - 1):
        err = out[i] - trace[i] - dz + noise[i]
        acc += err - buf[k]
        buf[k] = err
        k = (k + 1) % length
        out[i + 1] = max(trace[i + 1], out[i] - P * err - I / 1e4 * acc)
    return out


@numba.njit(cache=True)
def pi_trace_piezo(trace, Kp, Ki, dz, f0, zeta, vmax, fs, nsub, noise):
    """Real-time PI controller driving a second-order Z piezo; returns the piezo position per sample.

    Command c = c0 - Kp*e - Ki*integral(e dt); piezo z'' = w0^2 (c - z) - 2 zeta w0 z', integrated with
    `nsub` semi-implicit Euler substeps per controller sample. vmax > 0 limits |z'| (m/s).
    noise: detector noise per sample (m), added to the error e.
    """
    out = np.empty_like(trace)
    w = 2 * np.pi * f0; dt = 1.0 / fs; h = dt / nsub
    z = trace[0] + dz; v = 0.0; c0 = z; integ = 0.0
    out[0] = z
    for i in range(len(trace) - 1):
        err = z - trace[i] - dz + noise[i]
        integ += err * dt
        c = c0 - Kp * err - Ki * integ
        for _ in range(nsub):
            v += (w * w * (c - z) - 2 * zeta * w * v) * h
            if vmax > 0:
                v = min(max(v, -vmax), vmax)
            z += v * h
        out[i + 1] = z
    return out


def pid_line(row: np.ndarray, line_time: float = 2.0, speed: np.ndarray | None = None,
             sample_rate: float = 2000.0, I: float = 10.0, P: float = 0.0, dz: float = 0.0,
             buffer_length: int = 40, f0: float | None = None, zeta: float = 0.1,
             vmax: float = 0.0, Ki: float = 1000.0, Kp: float = 0.0, loop_noise: float = 0.0,
             sensor_noise: float = 0.0, rng: np.random.Generator | int | None = None) -> np.ndarray:
    """Recorded heights of one line scanned with PI feedback.

    row: true heights on the pixel grid (m). line_time: seconds per line (= 1 / scan_rate).
    speed: relative tip speed per pixel (any scale; None = constant). Other args as upstream `real_PI`.
    f0: Z-piezo resonance in Hz. None = ideal piezo and upstream controller (uses I, P, buffer_length).
    With f0: real-time PI (Ki in 1/s, Kp) drives the piezo; zeta: damping ratio; vmax: slew limit in m/s
    (0 = none). Use sample_rate >= ~10x the loop bandwidth (real controllers: 100 kHz and up).
    loop_noise: white detector noise std (m) per controller sample, added to the error the loop sees.
    sensor_noise: white Z-sensor noise std (m) per recorded pixel, added after feedback.
    rng: Generator or seed for the noise.
    """
    rng = np.random.default_rng(rng)
    row = np.asarray(row, float)
    n = len(row)
    dwell = 1.0 / (np.ones(n) if speed is None else np.asarray(speed, float))
    dwell *= line_time / dwell.sum()                        # seconds spent in each pixel
    if dwell.min() * sample_rate < 1:
        raise ValueError("tip too fast: a pixel gets less than one controller sample")
    edges = np.concatenate([[0.0], np.cumsum(dwell)])       # time the tip enters each pixel
    t = (np.arange(int(round(line_time * sample_rate))) + 0.5) / sample_rate
    pix = np.searchsorted(edges, t, side="right") - 1       # pixel the tip is in at each sample
    x = pix - 0.5 + (t - edges[pix]) / dwell[pix]           # position in pixel units (centres at 0..n-1)
    surf = np.interp(x, np.arange(n), row)
    noise = rng.normal(0, loop_noise, len(surf)) if loop_noise else np.zeros(len(surf))
    if f0 is None:
        z = pi_trace_noisy(surf, P, I, buffer_length, dz, noise) if loop_noise else \
            pi_trace_fast(surf, P, I, buffer_length, dz)
    else:
        nsub = max(1, int(np.ceil(20 * f0 / sample_rate)))   # >= 20 substeps per piezo period
        z = pi_trace_piezo(surf, float(Kp), float(Ki), float(dz), float(f0), float(zeta), float(vmax),
                           float(sample_rate), nsub, noise)
    out = np.bincount(pix, z, n) / np.bincount(pix, minlength=n)
    return out + rng.normal(0, sensor_noise, n) if sensor_noise else out


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Unit-std 1/f noise of length n (power spectrum ~ 1/f), by FFT shaping of white noise."""
    F = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    F[0] = 0; F[1:] /= np.sqrt(f[1:])
    x = np.fft.irfft(F, n)
    return x / x.std()


def pid_scan(scan: np.ndarray, scan_rate: float = 0.5, speed: np.ndarray | None = None,
             drift: tuple[float, float, float] = (0.0, 0.0, 0.0), pink: float = 0.0, line_jump: float = 0.0,
             line_jump_p: float = 1.0, rng: np.random.Generator | int | None = None,
             trace: str = "forward", **kw) -> np.ndarray:
    """`pid_line` on every line, same orientation as upstream `real_PI` (lines are `scan.T` rows).

    speed: None (constant), 1D (relative speed per pixel along the line; every line takes 1/scan_rate), or
    2D with the scan's shape (speed per pixel relative to nominal, where 1 = 1/(scan_rate * pixels per line)
    per pixel; line times then differ between lines).
    trace: "forward" scans each line from pixel 0, "backward" (retrace) from the last pixel.

    drift: (vx, vy, vz) thermal drift; vx along the line and vy across lines in pixels/s, vz in m/s.
    x/y shift where the tip samples the surface (bilinear, edge values beyond the image); vz adds
    vz * t to the surface, so the loop tracks it. Time t = line index * line_time + time in line
    (pixel times follow `speed` and `trace`).
    pink: std (m) of 1/f noise added to the recorded height, one series over the whole scan in scan order.
    line_jump: std (m) of a random z offset added to each recorded line with probability line_jump_p.
    rng: Generator or seed, shared by all noise sources (also `pid_line`'s).
    """
    if trace not in ("forward", "backward"):
        raise ValueError("trace must be 'forward' or 'backward'")
    rng = np.random.default_rng(rng)
    lines = scan.T.astype(float)
    nl, n = lines.shape
    T = 1.0 / scan_rate
    if speed is None or np.ndim(speed) == 1:                  # dwell (s) per pixel, scan[x, y].T layout
        d = 1.0 / (np.ones(n) if speed is None else np.asarray(speed, float))
        dwell = np.tile(d * T / d.sum(), (nl, 1))
    else:
        dwell = (T / n) / np.asarray(speed, float).T
        if dwell.shape != lines.shape:
            raise ValueError("2D speed must have the scan's shape")
    xs = np.arange(n)
    if trace == "backward":                                   # scan every line from its far end
        lines, dwell, xs = lines[:, ::-1], dwell[:, ::-1], xs[::-1]
    vx, vy, vz = drift
    if vx or vy or vz:
        from scipy.ndimage import map_coordinates
        start = np.concatenate([[0.0], np.cumsum(dwell.sum(1))[:-1]])[:, None]
        t = start + np.cumsum(dwell, 1) - dwell / 2            # time at each pixel centre (s)
        xi, yi = xs[None, :] + vx * t, np.arange(nl)[:, None] + vy * t
        lines = map_coordinates(scan, [xi, yi], order=1, mode="nearest") if vx or vy else lines
        lines = lines + vz * t
    out = np.stack([pid_line(r, w.sum(), 1.0 / w, rng=rng, **kw) for r, w in zip(lines, dwell)])
    if trace == "backward":
        out = out[:, ::-1]
    if pink:
        out += pink * pink_noise(out.size, rng).reshape(out.shape)
    if line_jump:
        out += (rng.normal(0, line_jump, nl) * (rng.random(nl) < line_jump_p))[:, None]
    return out.T


def time_ramp_speeds(n: int, m: int, v_start: float, v_end: float) -> tuple[np.ndarray, np.ndarray]:
    """Speed maps (forward, backward) for a joint trace/retrace scan whose tip speed rises linearly in time.

    Time order: line 0 forward, line 0 backward, line 1 forward, ... (n pixels per line, m lines). Speeds are
    relative to nominal (1 = one pixel per 1/(scan_rate * n) s), as `pid_scan`'s 2D `speed` expects; pass the
    first map with trace="forward" and the second with trace="backward". Each pixel gets its mean speed:
    v(t) = v_start + a t covers s(t) = v_start t + a t^2 / 2 pixels, so pixel k spans t(k)..t(k+1).
    """
    S = 2 * n * m                                             # pixels along the whole path
    a = (v_end ** 2 - v_start ** 2) / (2 * S)                 # from v_end^2 = v_start^2 + 2 a S
    s = np.arange(S + 1.0)
    t = s / v_start if a == 0 else (np.sqrt(v_start ** 2 + 2 * a * s) - v_start) / a
    v = 1.0 / np.diff(t)                                      # mean speed per pixel, in time order
    per_line = v.reshape(m, 2 * n)                            # [line, fwd pixels 0..n-1, bwd pixels n-1..0]
    return per_line[:, :n].T.copy(), per_line[:, n:][:, ::-1].T.copy()


def tip_profile(r: np.ndarray, R: float, half_angle: float) -> np.ndarray:
    """Height (m) of a sphere-capped cone above its apex at lateral distance r (m).

    R: apex radius (m); half_angle: cone half-angle (degrees). The sphere meets the cone tangentially
    at r_t = R cos(theta).
    """
    th = np.radians(half_angle)
    r = np.abs(np.asarray(r, float))
    rt = R * np.cos(th)
    sphere = R - np.sqrt(np.maximum(R * R - np.minimum(r, rt) ** 2, 0.0))
    return np.where(r <= rt, sphere, R * (1 - np.sin(th)) + (r - rt) / np.tan(th))


def tip_dilate(surface: np.ndarray, dx: float, dy: float | None = None, R: float = 10e-9,
               half_angle: float = 20.0) -> np.ndarray:
    """Image of `surface` (heights in m, `scan[x, y]`) taken with a sphere-capped cone tip.

    dx, dy: pixel size (m) along axis 0 and 1 (dy defaults to dx). R: apex radius (m);
    half_angle: cone half-angle (degrees). The tip's apex height at each pixel is the lowest it can sit
    without touching the surface (grey dilation with the inverted tip); it never lies below the surface.
    Only the part of the tip within the surface's height range can touch, so the kernel is cut there.
    """
    from scipy.ndimage import grey_dilation
    dy = dx if dy is None else dy
    surface = np.asarray(surface, float)
    reach = np.ptp(surface)                                   # deeper tip parts can't touch anything
    r = np.linspace(0, max(surface.shape) * max(dx, dy), 4096)
    r_max = r[min(np.searchsorted(tip_profile(r, R, half_angle), reach), len(r) - 1)] if reach > 0 else 0.0
    kx = min(int(np.ceil(r_max / dx)), surface.shape[0] - 1)
    ky = min(int(np.ceil(r_max / dy)), surface.shape[1] - 1)
    u, v = np.meshgrid(np.arange(-kx, kx + 1) * dx, np.arange(-ky, ky + 1) * dy, indexing="ij")
    rr = np.hypot(u, v)
    return grey_dilation(surface, footprint=rr <= r_max + 1e-15,
                         structure=-tip_profile(rr, R, half_angle), mode="nearest")


if __name__ == "__main__":  # self-check
    try:
        from DTMicroscope.base.afm_artefacts import real_PI
    except ImportError:                                       # optional: upstream comparison only
        real_PI = None

    step = np.zeros(256); step[100:140] = 50e-9
    out = pid_line(step)
    # pixel 99 legitimately sees the start of the linear ramp between pixel centres 99 and 100
    assert np.all(out[:99] == 0), "causality: tip must not rise before the step"
    assert out.max() <= 50e-9 + 1e-18 and out.min() >= 0, "no overshoot / undershoot from resampling"
    assert np.allclose(pid_line(np.full(256, 7e-9)), 7e-9), "flat surface is recorded exactly"
    slow = np.ones(256); slow[90:150] = 0.25
    e_uni, e_slow = [np.sqrt(np.mean((pid_line(step, speed=s) - step)[90:150] ** 2)) for s in (None, slow)]
    assert e_slow < e_uni, "slowing down over the step must reduce its error"
    x = np.linspace(0, 2 * np.pi, 256, endpoint=False)
    smooth = np.tile(20e-9 * np.sin(3 * x), (4, 1)).T       # smooth periodic lines: both methods agree
    d = np.abs(pid_scan(smooth) - real_PI(smooth)).max() if real_PI else float("nan")
    assert not d >= 0.5e-9, d
    # piezo model
    fl = pid_line(np.full(256, 7e-9), f0=1e4, dz=5e-9, sample_rate=1e5)
    assert np.allclose(fl, 12e-9, atol=1e-15), "flat surface: piezo settles at surface + dz"
    r = lambda **k: np.sqrt(np.mean((pid_line(step, sample_rate=1e5, **k) - step) ** 2))
    e_lo, e_hi = r(f0=1e4, Ki=300.0), r(f0=1e4, Ki=3000.0)
    assert e_hi < e_lo, "more integral gain must track a step better (stable regime)"
    lim = 2 * 0.05 * 2 * np.pi * 1e3                         # Routh limit for I control: Ki < 2 zeta w0
    with np.errstate(over="ignore", invalid="ignore"):
        e_in, e_out = r(f0=1e3, zeta=0.05, Ki=0.8 * lim), r(f0=1e3, zeta=0.05, Ki=1.1 * lim)
    assert e_in < 5e-9 and not e_out < 1e-6, "loop must be stable below and diverge above Ki = 2 zeta w0"
    a = pid_line(step, sample_rate=1e5, f0=1e4, Ki=3000.0); b = pid_line(step, sample_rate=4e5, f0=1e4, Ki=3000.0)
    assert np.abs(a - b).max() < 0.5e-9, "real-time gains: result must not depend on the controller clock"
    print(f"ok: piezo step RMSE Ki 300 {e_lo*1e9:.2f} nm, Ki 3000 {e_hi*1e9:.2f} nm; "
          f"f0 1 kHz/zeta 0.05: stable at 0.8x Routh limit ({e_in*1e9:.2f} nm), diverges at 1.1x; clock 100 vs 400 kHz "
          f"{np.abs(a-b).max()*1e9:.3f} nm")
    # noise options
    s = np.cumsum(np.random.default_rng(1).normal(0, 1e-9, (64, 16)), 0)
    for k in ({}, dict(sample_rate=1e5, f0=1e4, Ki=1000.0)):
        assert np.array_equal(pid_scan(s, **k), pid_scan(s, drift=(0, 0, 0), pink=0, line_jump=0, loop_noise=0,
                                                         sensor_noise=0, rng=3, **k)), "noise off: unchanged"
    nz = dict(loop_noise=1e-9, sensor_noise=1e-10, pink=1e-10, line_jump=1e-10, drift=(1.0, 0.5, 1e-10))
    assert np.array_equal(pid_scan(s, rng=5, **nz), pid_scan(s, rng=5, **nz)), "same seed: same scan"
    assert not np.array_equal(pid_scan(s, rng=5, **nz), pid_scan(s, rng=6, **nz)), "other seed: other scan"
    flat = np.zeros((256, 64)); sn = 1e-9
    # loop noise: the loop follows its error, so the recorded height moves by -noise low-passed to the loop
    # bandwidth (~Ki/2pi = 160 Hz: std ~ sn*sqrt(pi*160/1e5) = 0.07 sn), then averaged per pixel (7.8 ms,
    # ~8 loop time constants): expect a few % of sn, assert 0.01-0.5 sn
    lp = pid_scan(flat, sample_rate=1e5, f0=1e4, Ki=1000.0, loop_noise=sn, rng=0).std()
    li = pid_scan(flat, loop_noise=sn, rng=0)
    assert 0.01 * sn < lp < 0.5 * sn, lp / sn
    assert 0 < li.std() < 3 * sn and li.min() >= 0, "ideal path: noisy but never below the surface clamp"
    se = pid_scan(flat, sensor_noise=sn, rng=0).std()
    assert abs(se / sn - 1) < 0.1, se / sn                  # added once per pixel, so std = sn
    T = 2.0; ridge = np.zeros((256, 64)); ridge[100] = 1e-9  # ridge at x = 100 on every line
    pos = pid_scan(ridge, drift=(0.25, 0, 0)).argmax(0)     # sampled at x + vx t: appears at 100 - vx t
    sx = pos[0] - pos[-1]; ex = 0.25 * 63 * T
    assert abs(sx - ex) <= 1, (sx, ex)
    jumps = pid_scan(flat, line_jump=sn, rng=0).mean(0)
    assert abs(jumps.std() / sn - 1) < 0.3, jumps.std() / sn   # 64 lines: sample std within ~20 %
    sparse = pid_scan(flat, line_jump=sn, line_jump_p=0.2, rng=0).mean(0)
    assert 0.05 < np.mean(sparse != 0) < 0.4, "sparse line jumps"
    pn = pink_noise(2 ** 16, np.random.default_rng(0))
    f = np.fft.rfftfreq(len(pn))[1:]; psd = np.abs(np.fft.rfft(pn)[1:]) ** 2
    slope = np.polyfit(np.log(f), np.log(psd), 1)[0]
    assert -1.2 < slope < -0.8, slope
    print(f"ok: noise off bit-identical; seeds; loop noise 1 nm -> recorded std piezo {lp*1e9:.3f} nm, "
          f"ideal {li.std()*1e9:.3f} nm; sensor {se/sn:.3f} x std; drift shift {sx} px (exp {ex:.1f}); "
          f"line jumps std {jumps.std()/sn:.2f} x; pink slope {slope:.2f}")
    # tip
    dx, dy, R, th = 2e-9, 3e-9, 5e-9, 20.0
    flat_t = np.full((40, 30), 3e-9)
    assert np.array_equal(tip_dilate(flat_t, dx, dy, R, th), flat_t), "flat surface unchanged"
    spike = np.zeros((81, 61)); H = 40e-9; spike[40, 30] = H   # a needle images the (inverted) tip
    img = tip_dilate(spike, dx, dy, R, th)
    u, v = np.meshgrid((np.arange(81) - 40) * dx, (np.arange(61) - 30) * dy, indexing="ij")
    assert np.allclose(img, np.maximum(H - tip_profile(np.hypot(u, v), R, th), 0), atol=1e-18), "needle = tip"
    stepT = np.zeros((200, 4)); stepT[100:] = 100e-9          # tall step: cone broadens it by H tan(theta)
    imgT = tip_dilate(stepT, 1e-9, 1e-9, 1e-9, th)
    w = np.sum((imgT[:, 0] > 0) & (imgT[:, 0] < 100e-9)); ew = 100 * np.tan(np.radians(th))
    assert abs(w - ew) <= 2, (w, ew)
    assert np.all(imgT >= stepT), "image never below the surface"
    xs = np.arange(256) * 5e-9; wave = np.tile(5e-9 * np.sin(2 * np.pi * xs / 1e-6), (4, 1)).T
    dw = np.abs(tip_dilate(wave, 5e-9, 5e-9, 5e-9, th) - wave).max()   # curvature radius >> R
    assert dw < 0.05e-9, dw
    # 2D speed and retrace
    s2 = np.cumsum(np.random.default_rng(2).normal(0, 1e-9, (64, 8)), 0)
    assert np.allclose(pid_scan(s2, speed=np.ones((64, 8))), pid_scan(s2), atol=1e-18), "2D ones = constant"
    sp = np.linspace(1, 3, 64)
    assert np.allclose(pid_scan(s2, speed=np.tile(sp, (8, 1)).T, scan_rate=0.5 * (1 / sp).mean()),
                       pid_scan(s2, speed=sp), atol=1e-18), "2D speed with equal rows = 1D speed, same line time"
    flipped = pid_scan(s2[::-1], trace="backward")[::-1]
    assert np.allclose(flipped, pid_scan(s2), atol=1e-18), "retrace of the mirrored surface = trace"
    st = np.zeros((128, 4)); st[40:80] = 30e-9
    fw, bw = pid_scan(st)[:, 0], pid_scan(st, trace="backward")[:, 0]
    assert fw[81] > bw[81] and bw[38] > fw[38], "lag trails in the scan direction"
    vf, vb = time_ramp_speeds(50, 6, 2.0, 10.0)
    seq = np.concatenate([np.concatenate([vf[:, j], vb[::-1, j]]) for j in range(6)])   # time order
    assert np.all(np.diff(seq) > 0) and abs(seq[0] - 2) < 0.1 and abs(seq[-1] - 10) < 0.1, "monotonic 2 -> 10"
    assert np.isclose((1 / seq).sum(), 2 * 600 / (2 + 10), rtol=1e-9), "total time = distance / mean speed"
    assert np.allclose(time_ramp_speeds(50, 6, 3.0, 3.0)[0], 3.0), "v_start = v_end: constant"
    print(f"ok: tip: flat unchanged, needle reproduces tip, step broadened {w} px (exp {ew:.1f}), "
          f"smooth wave max change {dw*1e12:.1f} pm")
    print(f"ok: step RMSE uniform {e_uni*1e9:.2f} nm, slowed {e_slow*1e9:.2f} nm; "
          f"smooth vs upstream max diff {d*1e9:.3f} nm")
