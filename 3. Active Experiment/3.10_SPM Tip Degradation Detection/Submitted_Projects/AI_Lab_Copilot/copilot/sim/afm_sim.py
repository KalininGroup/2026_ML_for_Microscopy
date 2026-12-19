"""One-world contact-mode AFM line-scan simulator: time-domain z feedback loop in nm and seconds.

Replaces the three prototype loops (`dt_feedback.py`, `afm_loop.py`, `auburn_pid.py`) as the single model
of what the feedback loop does to a contact image. Input per line is the noise-free contact height row
h(x) in nm (surface already dilated by the tip, e.g. Auburn's `ideal`); output is what the instrument
records: height and error channel, trace and retrace, plus per-line diagnostics.

Physics (per controller sample, period dt = 1 / sample_rate_hz)
    gap  = h(x(t)) + dist(t) - z            z = Z-piezo position, dist = distance disturbance
    d    = clip(gap, 0, d_max_nm)           cantilever deflection: 0 = contact lost, d_max = detector range
    e    = d + sensor_noise - setpoint_nm   measured error
    c    = Kp e + Ki int(e dt) + Kd D(e)    position-form PID, D = derivative low-passed at fd_hz
    c   -> clamp to [z_min, z_max], rate limit slew_nm_s (anti-windup: conditional integration)
    z   <- second-order piezo (f0_hz, zeta) driven by c, exact zero-order-hold step (f0_hz = 0: z = c)
- Kp is dimensionless, Ki in 1/s, Kd in s: the result does not depend on the sample rate beyond
  discretisation. With Kp = 0 the linear loop is first order with time constant 1 / Ki.
- Parachuting is not a rule: off the surface d = 0, so e = -setpoint and z can only fall at
  Ki * setpoint_nm (nm/s). Contact loss, the tail behind a steep descent and the deflection (force)
  spike on a steep ascent all follow from gains, setpoint and speed. Auburn's equivalent descent limit is
  parachute_nm_per_px (its 2 Hz reference value) = Ki * setpoint_nm / (4 * nx).
- State is continuous: z, piezo velocity, integrator, derivative filter, 1/f noise state and the clock
  carry over between pixels, through the turnaround, and from line to line. Only the first line after
  `reset` starts in contact (in equilibrium).
- One global clock (s). Vibration lines and drift/1/f noise are functions of global time and enter as
  `dist`, so the loop follows them like topography. White sensor noise (pm/sqrt(Hz), one-sided, converted
  with the sample rate) enters before the controller. Optional white readout noise is added to the
  recorded height after the loop, independently for trace and retrace.

Wave mode (opt-in, LoopParams(mode="wave")): an off-resonance oscillating mode such as Nanosurf's WaveMode.
The default mode="contact" is the model above and is not affected. Once per oscillation cycle (wave_hz) the
wave's lowest point meets the surface; that is the only moment at which the loop sees the sample:
    trunc = clip(h + dist - z, 0, 2 * wave_amp_nm)        z = piezo position expressed as the height of the free
                                                          wave's lowest point (centre minus amplitude)
    e     = wave_scale * trunc + sensor_noise - setpoint_nm
    the same PID as above, with the cycle time in place of dt; the new command is applied at the start of
    the next cycle (half a cycle later) and held for one cycle; the piezo moves at the controller clock.
- Error channel in wave mode: cantilever deflection at the lowest point of the last cycle minus the
  setpoint, in nm of deflection, held between cycles and averaged over the pixel. With wave_scale = 1,
  height + error = contact height (plus noise), as in contact mode; in general
  height + error / wave_scale = contact height.
- Off the surface trunc = 0, so the error saturates at -setpoint_nm; the largest error is
  wave_scale * 2 * wave_amp_nm - setpoint_nm. d_max_nm is not used.
- lost_* and out_of_contact_frac count samples in cycles that never touch the surface (the tip is off the
  surface for most of every cycle in any case); saturated_frac counts cycles at trunc = 2 * wave_amp_nm;
  peak_deflection_nm is the largest wave_scale * trunc.
- The sensor noise keeps its density, with one sample per cycle (std = density * sqrt(wave_hz / 2)).
- The command is a staircase with one step per cycle. A lightly damped piezo resonance at or near wave_hz
  (the default f0_hz = 10 kHz is exactly there) is driven by it, and z at the touch then differs from the
  mean z by about 1.3 * dz/dt / wave_hz. Use f0_hz = 0 or a resonance well away from wave_hz.
- Simplifications: the surface is rigid, the waveform itself, the cantilever dynamics and the baseline
  correction are not simulated. What WaveMode does inside a cycle is not documented; this is a generic
  off-resonance loop (see `copilot/samples/silicon_wave.py` for the comparison with real data).

Timeline of one line (all at the controller clock, sample i at local time i * dt):
    slow-axis step (turnaround_s): h moves linearly from the previous line's x = 0 to this line's x = 0
    trace:  pixels 0 .. n-1; inside pixel p the tip moves from p - 0.5 to p + 0.5, h is linear between
            pixel centres (constant beyond the first and last centre)
    turnaround (turnaround_s): tip waits at the far end
    retrace: pixels n-1 .. 0
`line_rate_hz` counts trace/retrace pairs per second (Auburn's convention): each direction takes
0.5 / line_rate_hz, and a line lasts 1 / line_rate_hz + 2 * turnaround_s (rounded up to the sample grid).
A pixel value is the mean of the samples taken inside the pixel; both directions are stored by position.
The height channel is z + (setpoint at the start of the scan), so perfect tracking gives h; a later
setpoint change shows up as the physical height offset.

Randomness: every draw comes from `np.random.SeedSequence(scan_seed)` children addressed by spawn key
(scan level: (0, source); line k: (1, k, source)), generated in numpy and passed into the numba kernel.
No global RNG, no hidden RNG state: line k depends only on scan_seed, k, the inputs and the carried
`LoopState`. The kernel is serial (the loop state is a recurrence), so the numba thread count cannot
change a result.

Usage
    sim = AFMSim(LoopParams(), NoiseParams())
    sim.reset(scan_seed=7)
    for row in ideal:                                    # a controller may change speed/gains per line
        out = sim.scan_line(row, pixel_size_nm=1.0, line_rate_hz=1.0, speed=None, gains=None)
    img = AFMSim().scan_image(ideal, pixel_size_nm=1.0, line_rate_hz=1.0, scan_seed=7)
    scan = auburn_generate("beads", "gradual_blunting", surface_seed=1, tip_seed=3, scan_seed=7)

Needs numpy and numba. The Auburn helpers also need the emulator (env AUBURN_ROOT, see
`scripts/auburn_fast.py`); they call its functions and never patch them.
Self-check, from the repo root: `conda run -n microhack python -m copilot.sim.afm_sim`.
Moved here unchanged from `scripts/afm_sim.py` (2026-12-15); only the lookup of `scripts/` changed.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field, fields, replace
from functools import lru_cache
from pathlib import Path

import numba
import numpy as np

__all__ = ["LoopParams", "NoiseParams", "NOISE_OFF", "LoopState", "AFMSim", "scan_image", "pixel_mean",
           "auburn_ideal", "auburn_scan", "auburn_generate"]


# ----------------------------------------------------------------------------------------------------------
# parameters
# ----------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LoopParams:
    """Feedback loop and Z actuator. Defaults: an I-dominant loop, well tuned for 1 Hz line rate, 1024 px.

    Kp (dimensionless), Ki (1/s), Kd (s), fd_hz: derivative low-pass corner (Hz).
    setpoint_nm: deflection setpoint (5 nm = 1 nN at 0.2 N/m). Descent limit = Ki * setpoint_nm (nm/s).
    d_max_nm: deflection where the detector saturates. Ascent limit = Ki * (d_max_nm - setpoint_nm).
    f0_hz, zeta: Z-piezo resonance and damping ratio (f0_hz = 0: ideal actuator, z = command).
        Stability with Kp = 0 needs Ki < 2 * zeta * 2 pi f0 (default: 32 % of that limit). Kp and Kd
        act on the resonance (gain 1 / (2 zeta) there): at the defaults the loop rings from about
        Kp = 0.3; the exact limit depends on the controller clock, as on a real digital controller.
    slew_nm_s: rate limit of the command (0 = none). z_min_nm, z_max_nm: command range.
    sample_rate_hz: controller clock. Every pixel needs at least one sample.
    mode: "contact" (default) or "wave" (module docstring, "Wave mode"); fixed during a scan. The other
        fields are used in wave mode only:
    wave_hz: oscillation frequency = update rate of the loop; sample_rate_hz must be a multiple (>= 2) of it.
    wave_amp_nm: free amplitude A; the truncation is limited to 2 A.
    wave_scale: nm of measured deflection per nm of truncation. 1 = a rigid, ideally calibrated lever. Any
        other value is an empirical fit, not a model of a known effect. The loop gain is Ki * wave_scale.
    """
    Kp: float = 0.0
    Ki: float = 4000.0
    Kd: float = 0.0
    fd_hz: float = 2000.0
    setpoint_nm: float = 5.0
    d_max_nm: float = 200.0
    f0_hz: float = 10e3
    zeta: float = 0.1
    slew_nm_s: float = 0.0
    z_min_nm: float = -math.inf
    z_max_nm: float = math.inf
    sample_rate_hz: float = 50e3
    mode: str = "contact"
    wave_hz: float = 10e3
    wave_amp_nm: float = 15.0
    wave_scale: float = 1.0

    def __post_init__(self):
        v = {f.name: float(getattr(self, f.name)) for f in fields(self) if f.name != "mode"}
        if any(math.isnan(x) for x in v.values()):
            raise ValueError("loop parameters must not be NaN")
        if min(v["Kp"], v["Ki"], v["Kd"], v["f0_hz"], v["slew_nm_s"]) < 0 or v["zeta"] <= 0:
            raise ValueError("Kp, Ki, Kd, f0_hz, slew_nm_s must be >= 0 and zeta > 0")
        if not (0 < v["setpoint_nm"] < v["d_max_nm"]):
            raise ValueError("need 0 < setpoint_nm < d_max_nm")
        if not (v["sample_rate_hz"] > 0 and v["fd_hz"] > 0 and v["z_min_nm"] < v["z_max_nm"]):
            raise ValueError("sample_rate_hz and fd_hz must be positive, z_min_nm < z_max_nm")
        if self.mode not in ("contact", "wave"):
            raise ValueError('mode must be "contact" or "wave"')
        if self.mode == "wave":
            if not (min(v["wave_hz"], v["wave_amp_nm"], v["wave_scale"]) > 0
                    and v["setpoint_nm"] < 2 * v["wave_amp_nm"] * v["wave_scale"] < math.inf):
                raise ValueError("wave mode needs wave_hz, wave_amp_nm, wave_scale > 0 and "
                                 "setpoint_nm < 2 * wave_amp_nm * wave_scale")
            ratio = v["sample_rate_hz"] / v["wave_hz"]
            if not (ratio > 1.5 and abs(ratio - round(ratio)) < 1e-9 * ratio):
                raise ValueError("wave mode needs sample_rate_hz = a whole multiple (>= 2) of wave_hz")


@dataclass(frozen=True)
class NoiseParams:
    """Noise environment. Defaults: a quiet research instrument (about 35 pm total height noise).

    sensor_pm_rthz: white deflection-sensor noise, one-sided density in pm/sqrt(Hz); enters before the
        controller (per-sample std = density * sqrt(sample_rate / 2)). Height noise grows with the loop
        bandwidth: about density * sqrt(Ki / 4) before pixel averaging (Kp = 0).
    readout_nm: white noise std on the recorded height, after the loop, independent per direction.
    vibration: (amplitude_nm, freq_hz, phase_rad) per sinusoid of the tip-sample distance, in global time;
        phase None = drawn from the scan seed.
    drift_nm_s: linear distance drift (thermal), in global time.
    flicker_nm: rms of 1/f distance noise within flicker_band_hz (sum of Ornstein-Uhlenbeck processes,
        two per decade, updated at 10x the upper band edge and interpolated linearly in between).
    """
    sensor_pm_rthz: float = 0.5
    readout_nm: float = 0.005
    vibration: tuple = ((0.02, 50.0, 0.0),)
    drift_nm_s: float = 0.002
    flicker_nm: float = 0.03
    flicker_band_hz: tuple = (1e-3, 100.0)

    def __post_init__(self):
        vib = tuple((float(a), float(f), None if p is None else float(p)) for a, f, p in self.vibration)
        object.__setattr__(self, "vibration", vib)
        object.__setattr__(self, "flicker_band_hz", tuple(float(x) for x in self.flicker_band_hz))
        lo, hi = self.flicker_band_hz
        if min(self.sensor_pm_rthz, self.readout_nm, self.flicker_nm) < 0 or not 0 < lo < hi:
            raise ValueError("noise levels must be >= 0 and the flicker band 0 < f_lo < f_hi")
        if not math.isfinite(self.drift_nm_s) or any(f <= 0 for _, f, _ in vib):
            raise ValueError("drift must be finite and vibration frequencies positive")


NOISE_OFF = NoiseParams(sensor_pm_rthz=0.0, readout_nm=0.0, vibration=(), drift_nm_s=0.0, flicker_nm=0.0)


@dataclass
class LoopState:
    """Everything a line inherits from the past. `x` = [z, piezo velocity, command, integrator,
    derivative filter, previous error]; `flicker` = 1/f component values (nm); `h_last` = contact height
    under the tip when the previous line ended (NaN: nothing scanned yet); `height_ref_nm` = offset added
    to z for the height channel; `wave` (wave mode only) = [samples into the current cycle, held error,
    held command, held flags cycle lost / cycle saturated]."""
    scan_seed: int = 0
    line: int = 0
    t: float = 0.0
    h_last: float = math.nan
    height_ref_nm: float = 0.0
    x: np.ndarray = field(default_factory=lambda: np.zeros(6))
    flicker: np.ndarray = field(default_factory=lambda: np.zeros(0))
    vib_phase: np.ndarray = field(default_factory=lambda: np.zeros(0))
    wave: np.ndarray = field(default_factory=lambda: np.zeros(5))

    def copy(self) -> "LoopState":
        return replace(self, x=self.x.copy(), flicker=self.flicker.copy(), vib_phase=self.vib_phase.copy(),
                       wave=self.wave.copy())


# ----------------------------------------------------------------------------------------------------------
# kernels
# ----------------------------------------------------------------------------------------------------------
@numba.njit(cache=True)
def _line_kernel(b, t0, inv_dur, hl, hc, hr, dt, Kp, Ki, Kd, a_d, sp, dmax, ideal, p00, p01, p10, p11,
                 slew_step, zmin, zmax, x, noise, sigma, drift0, drift_step, vamp, vs, vc, vsd, vcd,
                 fl, fl_scale, zseg, eseg, nlost):
    """Run the loop over one line given as time segments (dwell, trace pixels, dwell, retrace pixels).

    Segment s holds samples b[s] .. b[s+1]-1, starts at local time t0[s], lasts 1 / inv_dur[s] and has
    contact heights hl, hc, hr at its start, middle and end. x is the loop state (updated in place).
    Writes per-segment means of z and e and the out-of-contact sample count; returns
    (peak deflection, samples at detector saturation).
    """
    z = x[0]; v = x[1]; clim = x[2]; integ = x[3]; deriv = x[4]; e_prev = x[5]
    nv = vamp.size
    use_fl = fl.size > 1
    inv_dt = 1.0 / dt
    dpk = 0.0
    nsat = 0
    for s in range(b.size - 1):
        zs = 0.0; es = 0.0; nl = 0
        a = hl[s]; m = hc[s]; r = hr[s]
        ts = t0[s]; iv = inv_dur[s]
        for i in range(b[s], b[s + 1]):
            u = (i * dt - ts) * iv
            if u < 0.5:
                h = a + (m - a) * (2.0 * u)
            else:
                h = m + (r - m) * (2.0 * u - 1.0)
            dist = drift0 + drift_step * i
            for k in range(nv):                       # vibration lines: phasors anchored to global time
                dist += vamp[k] * vs[k]
                sn = vs[k] * vcd[k] + vc[k] * vsd[k]
                vc[k] = vc[k] * vcd[k] - vs[k] * vsd[k]
                vs[k] = sn
            if use_fl:
                pos = i * fl_scale
                j = int(pos)
                dist += fl[j] + (fl[j + 1] - fl[j]) * (pos - j)
            gap = h + dist - z
            if gap <= 0.0:                            # contact lost
                d = 0.0
                nl += 1
            elif gap >= dmax:                         # detector saturated
                d = dmax
                nsat += 1
            else:
                d = gap
            if d > dpk:
                dpk = d
            e = d - sp
            if sigma > 0.0:
                e += sigma * noise[i]
            zs += z
            es += e
            if Kd != 0.0:
                deriv += a_d * ((e - e_prev) * inv_dt - deriv)
            e_prev = e
            di = Ki * e * dt
            craw = Kp * e + integ + di + Kd * deriv
            c = craw
            if c > zmax:
                c = zmax
            elif c < zmin:
                c = zmin
            if slew_step > 0.0:
                if c > clim + slew_step:
                    c = clim + slew_step
                elif c < clim - slew_step:
                    c = clim - slew_step
            if c == craw or (craw > c and di < 0.0) or (craw < c and di > 0.0):
                integ += di                           # integrate unless that pushes further into the limit
            clim = c
            if ideal:
                z = c
            else:
                dz = z - c
                zn = c + p00 * dz + p01 * v
                v = p10 * dz + p11 * v
                z = zn
        cnt = b[s + 1] - b[s]
        if cnt > 0:
            zseg[s] = zs / cnt
            eseg[s] = es / cnt
        else:
            zseg[s] = np.nan
            eseg[s] = np.nan
        nlost[s] = nl
    x[0] = z; x[1] = v; x[2] = clim; x[3] = integ; x[4] = deriv; x[5] = e_prev
    return dpk, nsat


@numba.njit(cache=True)
def _wave_kernel(b, t0, inv_dur, hl, hc, hr, dt, ncyc, Kp, Ki, Kd, a_d, sp, scale, tmax, ideal, p00, p01, p10,
                 p11, slew_step, zmin, zmax, x, w, noise, sigma, drift0, drift_step, vamp, vs, vc, vsd, vcd,
                 fl, fl_scale, zseg, eseg, nlost):
    """`_line_kernel` for wave mode: same segments, disturbances and outputs, but the surface is sensed at
    one sample per cycle of `ncyc` samples (number ncyc // 2) and the command changes at the cycle start.
    a_d and slew_step are per cycle, noise holds one value per cycle, w is `LoopState.wave`. x[2] is the
    latest computed command, w[2] the one the piezo is following.
    """
    z = x[0]; v = x[1]; clim = x[2]; integ = x[3]; deriv = x[4]; e_prev = x[5]
    ph = int(w[0]); e_held = w[1]; c_out = w[2]; lost = int(w[3]); sat = int(w[4])
    if ph >= ncyc:
        ph = 0
    touch = ncyc // 2
    tc = ncyc * dt
    nv = vamp.size
    use_fl = fl.size > 1
    dpk = 0.0
    nsat = 0
    m_noise = 0
    for s in range(b.size - 1):
        zs = 0.0; es = 0.0; nl = 0
        a = hl[s]; m = hc[s]; r = hr[s]
        ts = t0[s]; iv = inv_dur[s]
        for i in range(b[s], b[s + 1]):
            if ph == touch:                           # lowest point of the wave: the only look at the surface
                u = (i * dt - ts) * iv
                if u < 0.5:
                    h = a + (m - a) * (2.0 * u)
                else:
                    h = m + (r - m) * (2.0 * u - 1.0)
                dist = drift0 + drift_step * i
                for k in range(nv):
                    dist += vamp[k] * vs[k]
                if use_fl:
                    pos = i * fl_scale
                    j = int(pos)
                    dist += fl[j] + (fl[j + 1] - fl[j]) * (pos - j)
                trunc = h + dist - z
                lost = 0; sat = 0
                if trunc <= 0.0:                      # this cycle does not reach the surface
                    trunc = 0.0; lost = 1
                elif trunc >= tmax:                   # the whole wave is blocked
                    trunc = tmax; sat = 1
                d = scale * trunc
                if d > dpk:
                    dpk = d
                e = d - sp
                if sigma > 0.0:
                    e += sigma * noise[m_noise]
                    m_noise += 1
                e_held = e
                if Kd != 0.0:
                    deriv += a_d * ((e - e_prev) / tc - deriv)
                e_prev = e
                di = Ki * e * tc
                craw = Kp * e + integ + di + Kd * deriv
                c = min(max(craw, zmin), zmax)
                if slew_step > 0.0:
                    c = min(max(c, clim - slew_step), clim + slew_step)
                if c == craw or (craw > c and di < 0.0) or (craw < c and di > 0.0):
                    integ += di
                clim = c
            for k in range(nv):                       # vibration phasors advance on every sample
                sn = vs[k] * vcd[k] + vc[k] * vsd[k]
                vc[k] = vc[k] * vcd[k] - vs[k] * vsd[k]
                vs[k] = sn
            zs += z
            es += e_held
            nl += lost
            nsat += sat
            ph += 1
            if ph == ncyc:                            # next sample starts a cycle: apply the new command
                ph = 0
                c_out = clim
            if ideal:
                z = c_out
            else:
                dz = z - c_out
                zn = c_out + p00 * dz + p01 * v
                v = p10 * dz + p11 * v
                z = zn
        cnt = b[s + 1] - b[s]
        if cnt > 0:
            zseg[s] = zs / cnt
            eseg[s] = es / cnt
        else:
            zseg[s] = np.nan
            eseg[s] = np.nan
        nlost[s] = nl
    x[0] = z; x[1] = v; x[2] = clim; x[3] = integ; x[4] = deriv; x[5] = e_prev
    w[0] = ph; w[1] = e_held; w[2] = c_out; w[3] = lost; w[4] = sat
    return dpk, nsat


@numba.njit(cache=True)
def _ou_knots(x, a, s, xi, out):
    """Advance the Ornstein-Uhlenbeck components x (in place) over xi.shape[0] steps; out = their sum at
    every knot (out[0] = value before the first step)."""
    m = x.size
    acc = 0.0
    for k in range(m):
        acc += x[k]
    out[0] = acc
    for j in range(xi.shape[0]):
        acc = 0.0
        for k in range(m):
            x[k] = a[k] * x[k] + s[k] * xi[j, k]
            acc += x[k]
        out[j + 1] = acc


@lru_cache(maxsize=256)
def _piezo_step(f0_hz: float, zeta: float, dt: float) -> tuple:
    """Exact one-sample transition of z'' = w^2 (c - z) - 2 zeta w z' for a constant command c:
    [z - c, v] -> [[p00, p01], [p10, p11]] [z - c, v]. Returns (ideal, p00, p01, p10, p11)."""
    if not f0_hz > 0 or math.isinf(f0_hz):
        return True, 0.0, 0.0, 0.0, 0.0
    w = 2 * math.pi * f0_hz
    s = zeta * w
    ex = math.exp(-s * dt)
    if zeta < 1:
        wd = w * math.sqrt(1 - zeta * zeta)
        cs, sn = math.cos(wd * dt), math.sin(wd * dt) / wd
    elif zeta == 1:
        cs, sn = 1.0, dt
    else:
        wd = w * math.sqrt(zeta * zeta - 1)
        cs, sn = math.cosh(wd * dt), math.sinh(wd * dt) / wd
    return False, ex * (cs + s * sn), ex * sn, -w * w * ex * sn, ex * (cs - s * sn)


# ----------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------
_SCAN, _LINE = 0, 1                                     # first spawn-key element
_SRC_SENSOR, _SRC_READ_TRACE, _SRC_READ_RETRACE, _SRC_FLICKER = 0, 1, 2, 3
_SRC_FLICKER_INIT, _SRC_VIB_PHASE = 0, 1
_EMPTY = np.zeros(0)


def _rng(scan_seed, *key: int) -> np.random.Generator:
    """Generator of the SeedSequence(scan_seed) child with spawn key `key`. Identical to walking
    `.spawn()` down the tree, but needs no spawn counter, so any line can be drawn in any order."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(scan_seed, spawn_key=key)))


def _dwell_times(n: int, line_rate_hz, dwell, speed, fixed_line_time: bool) -> np.ndarray:
    """Seconds per pixel, shape (2, n): row 0 trace, row 1 retrace, both indexed by position."""
    if dwell is not None:
        if line_rate_hz is not None or speed is not None:
            raise ValueError("give either dwell, or line_rate_hz with an optional speed profile")
        d = np.array(np.broadcast_to(np.asarray(dwell, dtype=np.float64), (2, n)))
    else:
        if line_rate_hz is None or not (line_rate_hz > 0 and math.isfinite(line_rate_hz)):
            raise ValueError("line_rate_hz must be positive (or give dwell)")
        t_dir = 0.5 / float(line_rate_hz)
        if speed is None:
            d = np.full((2, n), t_dir / n)
        else:
            v = np.broadcast_to(np.asarray(speed, dtype=np.float64), (2, n))
            if not (np.isfinite(v).all() and (v > 0).all()):
                raise ValueError("speed must be positive and finite")
            d = (t_dir / n) / v
            if fixed_line_time:
                d = d * (t_dir / d.sum(axis=1, keepdims=True))
    if not (np.isfinite(d).all() and (d > 0).all()):
        raise ValueError("dwell times must be positive and finite")
    return d


def pixel_mean(h_row: np.ndarray) -> np.ndarray:
    """What a perfect loop records: the mean of the piecewise-linear h over each pixel (along the last
    axis). Equals h on smooth rows; differs at sharp edges (an edge is a one-pixel ramp)."""
    h = np.asarray(h_row, dtype=np.float64)
    p = np.concatenate([h[..., :1], h, h[..., -1:]], axis=-1)
    return 0.125 * p[..., :-2] + 0.75 * h + 0.125 * p[..., 2:]


# ----------------------------------------------------------------------------------------------------------
# simulator
# ----------------------------------------------------------------------------------------------------------
class AFMSim:
    """Stateful line-by-line contact-mode scan simulator (see module docstring)."""

    def __init__(self, loop: LoopParams | None = None, noise: NoiseParams | None = None, *,
                 scan_seed=0, turnaround_s: float = 0.005):
        self.loop = loop or LoopParams()
        self.noise = noise or NoiseParams()
        self.turnaround_s = float(turnaround_s)
        self.reset(scan_seed)

    # -- state ---------------------------------------------------------------------------------------------
    def reset(self, scan_seed=None, *, loop: LoopParams | None = None, noise: NoiseParams | None = None,
              t0: float = 0.0) -> None:
        """Start a new scan: clock at t0, line counter 0, next line starts in contact.

        scan_seed (int or sequence of ints; None keeps the current one) fixes all noise of the scan.
        loop / noise replace the current parameters if given.
        """
        if loop is not None:
            self.loop = loop
        if noise is not None:
            self.noise = noise
        seed = self._state.scan_seed if scan_seed is None else scan_seed
        nz = self.noise
        if nz.flicker_nm > 0:
            lo, hi = nz.flicker_band_hz
            m = max(1, int(round(2 * math.log10(hi / lo))) + 1)
            self._fl_tau = 1.0 / (2 * np.pi * np.geomspace(lo, hi, m))
            self._fl_sig = np.full(m, nz.flicker_nm / math.sqrt(m))
            self._fl_dt = 1.0 / (10.0 * hi)
            flicker = self._fl_sig * _rng(seed, _SCAN, _SRC_FLICKER_INIT).standard_normal(m)
        else:
            self._fl_tau = self._fl_sig = _EMPTY
            self._fl_dt = 1.0
            flicker = np.zeros(0)
        self._vib_amp = np.array([a for a, _, _ in nz.vibration], dtype=np.float64)
        self._vib_w = 2 * np.pi * np.array([f for _, f, _ in nz.vibration], dtype=np.float64)
        rnd = _rng(seed, _SCAN, _SRC_VIB_PHASE).uniform(0, 2 * np.pi, len(nz.vibration))
        phase = np.array([rnd[k] if p is None else p for k, (_, _, p) in enumerate(nz.vibration)],
                         dtype=np.float64)
        self._state = LoopState(scan_seed=seed, t=float(t0), flicker=flicker, vib_phase=phase)

    def get_state(self) -> LoopState:
        """Copy of the carried state (pass to `set_state` to continue from this point)."""
        return self._state.copy()

    def set_state(self, state: LoopState) -> None:
        """Continue from a state returned by `get_state` (same noise parameters assumed)."""
        if state.flicker.size != self._fl_sig.size or state.vib_phase.size != self._vib_amp.size:
            raise ValueError("state does not match this simulator's noise parameters")
        self._state = state.copy()

    def set_loop(self, gains) -> None:
        """Change loop parameters from the next sample on (LoopParams, or a dict of fields to replace).
        A Kp/Kd change is bumpless: the integrator absorbs the jump of the proportional term."""
        new = replace(self.loop, **gains) if isinstance(gains, dict) else gains
        if not isinstance(new, LoopParams):
            raise TypeError("gains must be a LoopParams or a dict of LoopParams fields")
        if new.mode != self.loop.mode and not math.isnan(self._state.h_last):
            raise ValueError("the feedback mode cannot change during a scan; call reset first")
        x = self._state.x
        x[3] += (self.loop.Kp - new.Kp) * x[5] + (self.loop.Kd - new.Kd) * x[4]
        self.loop = new

    # -- one line ------------------------------------------------------------------------------------------
    def scan_line(self, h_row, *, pixel_size_nm: float, line_rate_hz: float | None = None, dwell=None,
                  speed=None, gains=None, fixed_line_time: bool = True,
                  turnaround_s: float | None = None, h_retrace=None) -> dict:
        """Scan one line (slow-axis step, trace, turnaround, retrace) and advance the state.

        h_row: contact heights (nm) on the pixel grid. pixel_size_nm: used for the reported tip speed only
            (the loop sees h against time; the row and the dwell times fix everything else).
        h_retrace: contact heights seen on the way back, by position, if they differ from h_row (the tip
            changed during this line, `copilot.samples.scan.TipBreak`); None: the same row both ways.
        Timing, one of:
            line_rate_hz (trace/retrace pairs per second) with optional `speed`, the relative tip speed
            per pixel, shape (n,) for both directions or (2, n) = (trace, retrace), by position.
            fixed_line_time=True rescales so each direction still takes 0.5 / line_rate_hz;
            False takes speed relative to nominal (speed 2 = half the nominal dwell).
            dwell: absolute seconds per pixel, scalar, (n,) or (2, n).
        gains: LoopParams or dict of fields; becomes the current setting (kept for later lines).
        turnaround_s: overrides the simulator's dwell before the trace and before the retrace.

        Returns a dict: height_trace, height_retrace (nm), error_trace, error_retrace (nm, measured
        error = deflection + sensor noise - setpoint), lost_trace, lost_retrace (fraction of each pixel's
        samples out of contact), t_trace, t_retrace (global time of each pixel centre, s), all (n,) by
        position; scalars line_index, t_start_s, line_duration_s, n_samples, out_of_contact_frac and
        saturated_frac (of all samples of the line, dwells included), peak_deflection_nm,
        mean_speed_nm_s, setpoint_nm.
        """
        row = np.ascontiguousarray(h_row, dtype=np.float64)
        if row.ndim != 1 or row.size < 2 or not np.isfinite(row).all():
            raise ValueError("h_row must be a finite 1D array with at least 2 pixels")
        back = row if h_retrace is None else np.ascontiguousarray(h_retrace, dtype=np.float64)
        if back.shape != row.shape or not np.isfinite(back).all():
            raise ValueError("h_retrace must be finite and as long as h_row")
        if not (pixel_size_nm > 0 and math.isfinite(pixel_size_nm)):
            raise ValueError("pixel_size_nm must be positive")
        if gains is not None:
            self.set_loop(gains)
        p, nz, st = self.loop, self.noise, self._state
        n = row.size
        fs = float(p.sample_rate_hz)
        dt = 1.0 / fs
        wave = p.mode == "wave"
        dw = _dwell_times(n, line_rate_hz, dwell, speed, fixed_line_time)
        if dw.min() * fs < 1.0:
            raise ValueError("tip too fast: a pixel gets less than one controller sample")
        tt = self.turnaround_s if turnaround_s is None else float(turnaround_s)
        if not tt >= 0:
            raise ValueError("turnaround_s must be >= 0")

        # timeline: segment 0 slow-axis step, 1..n trace pixels, n+1 turnaround, n+2..2n+1 retrace pixels
        nseg = 2 * n + 2
        dur = np.empty(nseg)
        dur[0] = tt; dur[1:n + 1] = dw[0]; dur[n + 1] = tt; dur[n + 2:] = dw[1, ::-1]
        edges = np.empty(nseg + 1)
        edges[0] = 0.0
        np.cumsum(dur, out=edges[1:])
        b = np.ceil(edges * fs - 1e-6).astype(np.int64)   # first sample i with i * dt >= edge
        nsamp = int(b[-1])
        inv_dur = np.zeros(nseg)
        np.divide(1.0, dur, out=inv_dur, where=dur > 0)

        first = math.isnan(st.h_last)
        h_prev = row[0] if first else st.h_last
        left = np.empty(n); left[0] = row[0]; left[1:] = 0.5 * (row[:-1] + row[1:])   # h at p - 0.5
        right = np.empty(n); right[-1] = row[-1]; right[:-1] = left[1:]               # h at p + 0.5
        hl = np.empty(nseg); hc = np.empty(nseg); hr = np.empty(nseg)
        hl[0] = h_prev; hc[0] = 0.5 * (h_prev + row[0]); hr[0] = row[0]
        hl[1:n + 1] = left; hc[1:n + 1] = row; hr[1:n + 1] = right
        if back is not row:
            left = np.empty(n); left[0] = back[0]; left[1:] = 0.5 * (back[:-1] + back[1:])
            right = np.empty(n); right[-1] = back[-1]; right[:-1] = left[1:]
        hl[n + 1] = row[-1]; hc[n + 1] = 0.5 * (row[-1] + back[-1]); hr[n + 1] = back[-1]
        hl[n + 2:] = right[::-1]; hc[n + 2:] = back[::-1]; hr[n + 2:] = left[::-1]

        # disturbance in global time
        t_line = st.t
        k = st.line
        seed = st.scan_seed
        ph = self._vib_w * t_line + st.vib_phase
        vs, vc = np.sin(ph), np.cos(ph)
        vsd, vcd = np.sin(self._vib_w * dt), np.cos(self._vib_w * dt)
        drift0 = nz.drift_nm_s * t_line
        if first:                                       # only the first line starts in contact
            sp_h = p.setpoint_nm / p.wave_scale if wave else p.setpoint_nm       # setpoint in nm of height
            z0 = row[0] + drift0 + float(np.sum(self._vib_amp * vs)) + float(st.flicker.sum()) - sp_h
            st.x[:] = (z0, 0.0, z0, z0, 0.0, 0.0)
            st.wave[:] = (0.0, 0.0, z0, 0.0, 0.0)
            st.height_ref_nm = sp_h
        if self._fl_sig.size:
            n_int = max(1, math.ceil(nsamp * dt / self._fl_dt))
            step = nsamp * dt / n_int
            a = np.exp(-step / self._fl_tau)
            s = self._fl_sig * np.sqrt(-np.expm1(-2.0 * step / self._fl_tau))
            xi = _rng(seed, _LINE, k, _SRC_FLICKER).standard_normal((n_int, a.size))
            fl = np.empty(n_int + 1)
            _ou_knots(st.flicker, a, s, xi, fl)
            fl_scale = n_int / nsamp
        else:
            fl, fl_scale = _EMPTY, 0.0
        ncyc = round(fs / p.wave_hz) if wave else 1           # samples per feedback update
        sigma = nz.sensor_pm_rthz * 1e-3 * math.sqrt(0.5 * (p.wave_hz if wave else fs))
        n_noise = nsamp // ncyc + 1 if wave else nsamp
        noise = _rng(seed, _LINE, k, _SRC_SENSOR).standard_normal(n_noise) if sigma > 0 else _EMPTY

        ideal, p00, p01, p10, p11 = _piezo_step(float(p.f0_hz), float(p.zeta), dt)
        a_d = ncyc * dt / (ncyc * dt + 1.0 / (2 * math.pi * p.fd_hz))
        zseg = np.empty(nseg); eseg = np.empty(nseg); nlost = np.empty(nseg, dtype=np.int64)
        if wave:
            dpk, nsat = _wave_kernel(b, edges[:-1], inv_dur, hl, hc, hr, dt, ncyc, float(p.Kp), float(p.Ki),
                                     float(p.Kd), a_d, float(p.setpoint_nm), float(p.wave_scale),
                                     2.0 * p.wave_amp_nm, ideal, p00, p01, p10, p11,
                                     float(p.slew_nm_s) * ncyc * dt, float(p.z_min_nm), float(p.z_max_nm),
                                     st.x, st.wave, noise, sigma, drift0, nz.drift_nm_s * dt, self._vib_amp,
                                     vs, vc, vsd, vcd, fl, fl_scale, zseg, eseg, nlost)
        else:
            dpk, nsat = _line_kernel(b, edges[:-1], inv_dur, hl, hc, hr, dt, float(p.Kp), float(p.Ki),
                                     float(p.Kd), a_d, float(p.setpoint_nm), float(p.d_max_nm), ideal,
                                     p00, p01, p10, p11, float(p.slew_nm_s) * dt, float(p.z_min_nm),
                                     float(p.z_max_nm), st.x, noise, sigma, drift0, nz.drift_nm_s * dt,
                                     self._vib_amp, vs, vc, vsd, vcd, fl, fl_scale, zseg, eseg, nlost)
        st.t = t_line + nsamp * dt
        st.line = k + 1
        st.h_last = float(back[0])

        cnt = np.diff(b)
        ht = zseg[1:n + 1] + st.height_ref_nm
        hb = zseg[n + 2:][::-1] + st.height_ref_nm
        if nz.readout_nm > 0:
            ht = ht + nz.readout_nm * _rng(seed, _LINE, k, _SRC_READ_TRACE).standard_normal(n)
            hb = hb + nz.readout_nm * _rng(seed, _LINE, k, _SRC_READ_RETRACE).standard_normal(n)
        mid = t_line + 0.5 * (edges[:-1] + edges[1:])
        return {
            "height_trace": np.ascontiguousarray(ht),
            "height_retrace": np.ascontiguousarray(hb),
            "error_trace": eseg[1:n + 1].copy(),
            "error_retrace": eseg[n + 2:][::-1].copy(),
            "lost_trace": nlost[1:n + 1] / cnt[1:n + 1],
            "lost_retrace": (nlost[n + 2:] / cnt[n + 2:])[::-1].copy(),
            "t_trace": mid[1:n + 1].copy(),
            "t_retrace": mid[n + 2:][::-1].copy(),
            "line_index": k,
            "t_start_s": t_line,
            "line_duration_s": nsamp * dt,
            "n_samples": nsamp,
            "out_of_contact_frac": float(nlost.sum()) / nsamp,
            "saturated_frac": nsat / nsamp,
            "peak_deflection_nm": float(dpk),
            "mean_speed_nm_s": 2 * n * float(pixel_size_nm) / float(dw.sum()),
            "setpoint_nm": float(p.setpoint_nm),
        }

    # -- whole image ---------------------------------------------------------------------------------------
    def scan_image(self, ideal, *, pixel_size_nm: float, line_rate_hz: float | None = None, dwell=None,
                   speed=None, gains=None, fixed_line_time: bool = True, turnaround_s: float | None = None,
                   scan_seed=None, reset: bool = True) -> dict:
        """`scan_line` on every row of `ideal` (ny, nx), in order; returns stacked arrays.

        speed / dwell: None, (nx,) for all lines, (ny, nx) per line, or (ny, 2, nx) per line and direction
        (dwell may also be a scalar). gains: one LoopParams/dict, or a sequence with one entry per line.
        reset=True starts a new scan with `scan_seed` (None: keep the simulator's seed); reset=False
        continues from the current state (e.g. a second frame).
        Returns (ny, nx) float64 arrays height_trace, height_retrace, error_trace, error_retrace, t_trace,
        t_retrace, float32 lost_trace, lost_retrace, and (ny,) arrays line_duration_s,
        out_of_contact_frac, saturated_frac, peak_deflection_nm, mean_speed_nm_s, setpoint_nm.
        """
        img = np.asarray(ideal, dtype=np.float64)
        if img.ndim != 2:
            raise ValueError("ideal must be 2D (ny, nx)")
        ny, nx = img.shape
        if reset:
            self.reset(scan_seed)

        def per_line(a, y):
            if a is None or np.ndim(a) <= 1:
                return a
            a = np.asarray(a)
            if a.shape[0] != ny:
                raise ValueError("2D/3D speed or dwell needs one entry per line")
            return a[y]

        per_line_gains = isinstance(gains, (list, tuple))
        if per_line_gains and len(gains) != ny:
            raise ValueError("a gains sequence needs one entry per line")
        img2d = ("height_trace", "height_retrace", "error_trace", "error_retrace", "t_trace", "t_retrace")
        lost = ("lost_trace", "lost_retrace")
        diag = ("line_duration_s", "out_of_contact_frac", "saturated_frac", "peak_deflection_nm",
                "mean_speed_nm_s", "setpoint_nm")
        out = {k: np.empty((ny, nx)) for k in img2d}
        out.update({k: np.empty((ny, nx), dtype=np.float32) for k in lost})
        out.update({k: np.empty(ny) for k in diag})
        for y in range(ny):
            g = gains[y] if per_line_gains else (gains if y == 0 else None)
            r = self.scan_line(img[y], pixel_size_nm=pixel_size_nm, line_rate_hz=line_rate_hz,
                               dwell=per_line(dwell, y), speed=per_line(speed, y), gains=g,
                               fixed_line_time=fixed_line_time, turnaround_s=turnaround_s)
            for k in img2d + lost:
                out[k][y] = r[k]
            for k in diag:
                out[k][y] = r[k]
        return out


def scan_image(ideal, *, pixel_size_nm: float, line_rate_hz: float | None = 1.0, loop: LoopParams | None = None,
               noise: NoiseParams | None = None, scan_seed=0, turnaround_s: float = 0.005, **kw) -> dict:
    """One-call form: `AFMSim(loop, noise).scan_image(ideal, ...)` for a fresh scan."""
    if kw.get("dwell") is not None:
        line_rate_hz = None
    sim = AFMSim(loop, noise, scan_seed=scan_seed, turnaround_s=turnaround_s)
    return sim.scan_image(ideal, pixel_size_nm=pixel_size_nm, line_rate_hz=line_rate_hz, **kw)


# ----------------------------------------------------------------------------------------------------------
# Auburn emulator: its surface, tip schedule and dilation; our loop on its `ideal` image
# ----------------------------------------------------------------------------------------------------------
_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"   # prototypes kept there: auburn_fast, dt_feedback


def _scripts_on_path() -> None:
    if str(_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS))


def _auburn():
    _scripts_on_path()
    import auburn_fast
    auburn_fast.add_emulator_to_path()
    from simulator import surfaces, tips, twin
    return auburn_fast, surfaces, tips, twin


def auburn_ideal(surface, schedule, pixel_size_nm: float, *, scan_angle_deg=0, fast: bool = True) -> np.ndarray:
    """Auburn's noise-free contact image `ideal` (float32, nm): per-line tip dilation + z offset per line.

    fast=False takes `ideal` straight from the official `twin.simulate_scan` (all confounders off).
    fast=True (default) calls `auburn_fast`'s numba dilation, which wraps the emulator's own kernel
    functions, and adds each line's `z_offset_nm`; the result is bit-identical (self-check (h)).
    Neither path modifies the emulator module.
    """
    auburn_fast, _, _, twin = _auburn()
    if not fast:
        return twin.simulate_scan(surface, schedule, pixel_size_nm, seed=0, confounders=twin.NO_CONFOUNDERS,
                                  line_rate_hz=1.0, scan_angle_deg=scan_angle_deg)["ideal"]
    dil = auburn_fast.make_dilate_rows(twin)(surface, schedule, pixel_size_nm, scan_angle_deg=scan_angle_deg)
    z_off = np.array([s.z_offset_nm for s in schedule], dtype=np.float64)
    return (dil + z_off[:, None]).astype(np.float32)


def auburn_scan(surface, schedule, pixel_size_nm: float, *, line_rate_hz: float | None = 1.0,
                loop: LoopParams | None = None, noise: NoiseParams | None = None, scan_seed=0,
                scan_angle_deg=0, fast: bool = True, **kw) -> dict:
    """Scan an Auburn surface with an Auburn tip schedule through our loop.

    Auburn supplies the dilated `ideal` image; everything after it (feedback, noise) is ours, and none of
    Auburn's confounders (parachute rule, tilt, bow, drift, line offsets, sensor noise) is added.
    kw goes to `scan_image` (speed, dwell, gains, turnaround_s, fixed_line_time).
    Returns the `scan_image` dict plus `ideal` (float32).
    """
    ideal = auburn_ideal(surface, schedule, pixel_size_nm, scan_angle_deg=scan_angle_deg, fast=fast)
    out = scan_image(ideal, pixel_size_nm=pixel_size_nm, line_rate_hz=line_rate_hz, loop=loop, noise=noise,
                     scan_seed=scan_seed, **kw)
    out["ideal"] = ideal
    return out


def auburn_generate(kind: str = "beads", tip_class: str = "gradual_blunting", *, surface_seed: int = 1,
                    tip_seed: int = 3, scan_seed=7, shape=(1024, 1024), pixel_size_nm: float = 1.0,
                    **kw) -> dict:
    """Generate a surface and a tip schedule with Auburn's own functions, then `auburn_scan`.

    Returns the `auburn_scan` dict plus surface (float32), schedule (list of TipState), tip_meta (labels
    from `sample_tip_schedule`: class, onset_line, tip_params) and radius_nm (per line).
    """
    _, surfaces, tips, _ = _auburn()
    surface = surfaces.generate_surface(kind, seed=surface_seed, shape=tuple(shape), pixel_size_nm=pixel_size_nm)
    schedule, meta = tips.sample_tip_schedule(tip_class, seed=tip_seed, pixel_size_nm=pixel_size_nm,
                                              n_lines=shape[0])
    out = auburn_scan(surface, schedule, pixel_size_nm, scan_seed=scan_seed, **kw)
    out.update(surface=surface, schedule=schedule, tip_meta=meta, radius_nm=tips.radius_per_line(schedule))
    return out


# ----------------------------------------------------------------------------------------------------------
# self-check
# ----------------------------------------------------------------------------------------------------------
def _rms(a) -> float:
    return float(np.sqrt(np.mean(np.square(a))))


def _rough(shape, rms_nm: float, corr_px: float, seed: int) -> np.ndarray:
    """Random rough rows (Gaussian correlation along x, independent lines), for the self-check."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
    half = int(4 * corr_px)
    kern = np.exp(-0.5 * (np.arange(-half, half + 1) / corr_px) ** 2)
    white = rng.standard_normal((shape[0], shape[1] + 2 * half))
    out = np.stack([np.convolve(r, kern, mode="valid") for r in white])
    return out * (rms_nm / out.std())


def _self_check() -> int:
    import time

    t_all = time.perf_counter()
    fails: list[str] = []

    def report(tag: str, ok: bool, text: str) -> None:
        print(f"{'ok  ' if ok else 'FAIL'} ({tag}) {text}", flush=True)
        if not ok:
            fails.append(tag)

    def same(r1: dict, r2: dict) -> bool:
        return all(np.array_equal(np.asarray(r1[k]), np.asarray(r2[k])) for k in r1)

    n = 1024
    x = np.arange(n)
    LP = LoopParams()
    px_s = 2 * n * 1.0                                   # pixels per second at 1 Hz

    # (a) noise off, default gains, smooth surface ---------------------------------------------------------
    h = 5.0 * np.sin(2 * np.pi * x / 512) + 2.0 * np.sin(2 * np.pi * x / 300 + 1.0)
    r = AFMSim(LP, NOISE_OFF).scan_line(h, pixel_size_nm=1.0, line_rate_hz=1.0)
    err_t, err_r = r["height_trace"] - h, r["height_retrace"] - h
    lag = np.gradient(h) * px_s / LP.Ki                   # first-order lag: z trails h by (dh/dt) / Ki
    e_max = max(np.abs(err_t).max(), np.abs(err_r).max())
    e_ch = max(np.abs(r["error_trace"]).max(), np.abs(r["error_retrace"]).max())
    e_lag = max(np.abs(err_t + lag)[8:-8].max(), np.abs(err_r - lag)[8:-8].max())
    e_sym = np.abs(0.5 * (err_t + err_r))[8:-8].max()
    report("a", e_max < 0.06 and e_ch < 0.06 and e_lag < 0.004 and e_sym < 0.004 and r["out_of_contact_frac"] == 0,
           f"smooth 7 nm surface, noise off: max|height-h| {e_max:.4f} nm (tol 0.06 = max slope rate / Ki), "
           f"max|error| {e_ch:.4f} nm; after removing the predicted lag (dh/dt)/Ki {e_lag:.4f} nm (tol 0.004); "
           f"mean(trace,retrace)-h {e_sym:.4f} nm")

    # (b) steps: parachute tail and deflection peak ---------------------------------------------------------
    mesa = np.zeros(n); mesa[400:600] = 100.0
    mesa_px = pixel_mean(mesa)                            # what a perfect loop records (edge = 1 px ramp)

    def tails(line_rate, **g):
        q = AFMSim(replace(LP, **g), NOISE_OFF).scan_line(mesa, pixel_size_nm=1.0, line_rate_hz=line_rate)
        dt_, dr_ = q["height_trace"] - mesa_px, q["height_retrace"] - mesa_px
        return (int((dt_[600:] > 1).sum()), int((dr_[:400] > 1).sum()), int((dt_[:400] > 1).sum()),
                int((dr_[600:] > 1).sum()), q["out_of_contact_frac"],
                int((q["lost_trace"][600:] > 0.5).sum()), int((q["lost_retrace"][:400] > 0.5).sum()))

    b1, b2, bk = tails(1.0), tails(2.0), tails(1.0, Ki=8000.0)
    pred = (100.0 - LP.setpoint_nm) / (LP.Ki * LP.setpoint_nm) * px_s
    ok = (b1[0] > 5 and b1[1] > 5 and b1[2] == 0 and b1[3] == 0 and b2[0] > 1.6 * b1[0] and b2[1] > 1.6 * b1[1]
          and bk[0] < 0.7 * b1[0] and bk[1] < 0.7 * b1[1] and b1[4] > 0 and abs(b1[5] - pred) < 2)
    report("b1", ok,
           f"100 nm mesa (px 400-599), tail = px more than 1 nm above h: trace right of mesa {b1[0]} px, retrace "
           f"left of mesa {b1[1]} px, on the approach sides {b1[2]}/{b1[3]} px; 2 Hz: {b2[0]}/{b2[1]} px; Ki 8000: "
           f"{bk[0]}/{bk[1]} px; out of contact {b1[5]} px (predicted fall {pred:.1f} px), fraction of line "
           f"{100 * b1[4]:.2f} % (1 Hz), {100 * b2[4]:.2f} % (2 Hz), {100 * bk[4]:.2f} % (Ki 8000)")
    up = np.zeros(n); up[512:] = 100.0
    pk = [AFMSim(LP, NOISE_OFF).scan_line(up, pixel_size_nm=1.0, line_rate_hz=f)["peak_deflection_nm"]
          for f in (0.5, 1.0, 2.0, 4.0)]
    tall = np.zeros(n); tall[512:] = 2000.0
    sat = AFMSim(LP, NOISE_OFF).scan_line(tall, pixel_size_nm=1.0, line_rate_hz=1.0)
    climb = np.diff(sat["height_trace"]).max() * px_s
    climb_lim = LP.Ki * (LP.d_max_nm - LP.setpoint_nm)
    report("b2", all(np.diff(pk) > 1) and pk[0] > LP.setpoint_nm and pk[-1] < LP.d_max_nm
           and sat["peak_deflection_nm"] == LP.d_max_nm and sat["saturated_frac"] > 0
           and 0.9 < climb / climb_lim < 1.05,
           "100 nm upward step, peak deflection (setpoint 5 nm) at 0.5/1/2/4 Hz: "
           + "/".join(f"{v:.1f}" for v in pk) + f" nm; 2 um step at 1 Hz: detector saturates at "
           f"{sat['peak_deflection_nm']:.0f} nm ({100 * sat['saturated_frac']:.2f} % of samples), climb rate "
           f"{climb / 1e3:.0f} um/s from pixel differences (limit Ki (d_max - setpoint) = {climb_lim / 1e3:.0f} um/s)")

    # (c) determinism ---------------------------------------------------------------------------------------
    rough = _rough((10, 256), 2.0, 4.0, seed=5)
    nz = NoiseParams(vibration=((0.02, 50.0, None), (0.01, 87.0, 0.4)))
    run = lambda seed: AFMSim(LP, nz).scan_image(rough, pixel_size_nm=1.0, line_rate_hz=4.0, scan_seed=seed)
    r1, r2, r3 = run(11), run(11), run(12)
    nthr = numba.config.NUMBA_NUM_THREADS
    numba.set_num_threads(1)
    r1t = run(11)
    numba.set_num_threads(nthr)
    sim = AFMSim(LP, nz)
    sim.reset(11)
    lines = [sim.scan_line(rough[y], pixel_size_nm=1.0, line_rate_hz=4.0) for y in range(9)]
    saved = sim.get_state()
    line9 = sim.scan_line(rough[9], pixel_size_nm=1.0, line_rate_hz=4.0)
    sim.reset(99)                                         # unrelated scan in between
    sim.scan_image(_rough((5, 300), 9.0, 2.0, seed=77), pixel_size_nm=3.0, line_rate_hz=7.0, reset=False)
    sim.reset(11)
    sim.set_state(saved)
    line9b = sim.scan_line(rough[9], pixel_size_nm=1.0, line_rate_hz=4.0)
    root = np.random.SeedSequence(11)
    walked = root.spawn(2)[1].spawn(10)[9].spawn(4)[3]
    direct = np.random.SeedSequence(11, spawn_key=(_LINE, 9, _SRC_FLICKER))
    ok = (same(r1, r2) and same(r1, r1t) and same(line9, line9b)
          and np.array_equal(line9["height_trace"], r1["height_trace"][9])
          and np.array_equal(lines[3]["error_retrace"], r1["error_retrace"][3])
          and not np.array_equal(r1["height_trace"], r3["height_trace"])
          and not np.array_equal(r1["error_trace"][3] - r1["error_trace"][3].mean(),
                                 r1["error_trace"][4] - r1["error_trace"][4].mean())
          and np.array_equal(walked.generate_state(4), direct.generate_state(4)))
    report("c", ok, f"two runs bit-identical; 1 thread == {nthr} threads (kernel is serial by design); line 9 "
                    "after an unrelated scan (state restored) bit-identical to line 9 of the straight run; "
                    "line-by-line == scan_image; other seed differs; spawn keys == SeedSequence.spawn tree")

    # (d) vibration in global time --------------------------------------------------------------------------
    amp, fv, ph0 = 0.5, 50.0, 0.3
    nzv = replace(NOISE_OFF, vibration=((amp, fv, ph0),))
    rate = 1.1
    v = AFMSim(LP, nzv).scan_image(np.zeros((6, n)), pixel_size_nm=1.0, line_rate_hz=rate)
    w = 2 * np.pi * fv
    dwell = 0.5 / rate / n
    gain = np.sinc(fv * dwell) / math.hypot(1.0, w / LP.Ki)     # pixel average x first-order loop
    lagph = math.atan(w / LP.Ki)

    def predict(t):
        return amp * gain * np.sin(w * t + ph0 - lagph)

    res = max(np.abs(v["height_trace"] - predict(v["t_trace"])).max(),
              np.abs(v["height_retrace"] - predict(v["t_retrace"])).max()) / amp
    phases = []
    for y in range(6):                                    # phase of the 50 Hz line against line-local time
        tl = v["t_trace"][y] - v["t_trace"][y, 0]
        a_s, a_c = np.linalg.lstsq(np.stack([np.sin(w * tl), np.cos(w * tl)], 1), v["height_trace"][y],
                                   rcond=None)[0]
        phases.append(math.atan2(a_c, a_s))
    adv = np.degrees(np.angle(np.exp(1j * np.diff(phases))))
    period = v["line_duration_s"][0]
    exp_adv = math.degrees(math.remainder(w * period, 2 * math.pi))
    stripe = np.abs(v["height_trace"][1] - v["height_trace"][0]).max()
    report("d", res < 0.02 and np.abs(adv - exp_adv).max() < 0.5 and abs(exp_adv) > 5 and stripe > 0.1 * amp
           and (period / 0.02) % 1 > 1e-3,
           f"50 Hz, 0.5 nm, line period {period * 1e3:.2f} ms ({period / 0.02:.3f} periods): phase advance per line "
           f"{adv.mean():.2f} deg (expected {exp_adv:.2f}), max line-to-line difference {stripe:.3f} nm; trace and "
           f"retrace both equal one sinusoid of global time through the loop response, max residual "
           f"{100 * res:.2f} % of the amplitude")

    # (e) the 1.12 trade-off: gain vs noise vs tracking ------------------------------------------------------
    flat = np.zeros((8, n))
    si = _rough((8, n), 0.15, 3.0, seed=3)
    nzs = replace(NOISE_OFF, sensor_pm_rthz=1.0)
    rows = []
    for Ki in (500.0, 2000.0, 8000.0):
        g = replace(LP, Ki=Ki)
        noise_rms = np.std(scan_image(flat, pixel_size_nm=1.0, loop=g, noise=nzs, scan_seed=1)["height_trace"])
        track = _rms(scan_image(si, pixel_size_nm=1.0, loop=g, noise=NOISE_OFF)["height_trace"] - si)
        total = _rms(scan_image(si, pixel_size_nm=1.0, loop=g, noise=nzs, scan_seed=1)["height_trace"] - si)
        tau = 1.0 / Ki                                  # first-order loop noise, then mean over one pixel dwell T
        ratio = (0.5 / n) / tau
        pred_n = 1e-3 * math.sqrt(Ki / 4) * math.sqrt(2 / ratio * (1 - (1 - math.exp(-ratio)) / ratio))
        rows.append((Ki, noise_rms, pred_n, track, total))
    ok = (rows[0][1] < rows[1][1] < rows[2][1] and rows[0][3] > rows[1][3] > rows[2][3]
          and all(abs(q[1] / q[2] - 1) < 0.15 for q in rows))
    report("e", ok, "sensor 1 pm/rtHz, flat vs rough (0.15 nm rms, 3 px correlation); Ki: flat height noise rms "
                    "(first-order prediction) | rough tracking RMSE noise off | rough RMSE noise on [pm]: "
           + "; ".join(f"Ki {q[0]:.0f}: {1e3 * q[1]:.1f} ({1e3 * q[2]:.1f}) | {1e3 * q[3]:.1f} | {1e3 * q[4]:.1f}"
                       for q in rows))

    # (f) linear regime vs dt_feedback's piezo PI -----------------------------------------------------------
    _scripts_on_path()
    from dt_feedback import pid_line
    nf = 1000                                             # 0.5 ms per pixel = whole samples at both clocks
    gentle = 20.0 * np.sin(2 * np.pi * np.arange(nf) / 250) + _rough((1, nf), 1.0, 3.0, seed=9)[0]
    raw, res = [], []
    for fs in (50e3, 200e3):
        for Kp in (0.0, 0.15):
            lin = replace(LP, Kp=Kp, setpoint_nm=1e3, d_max_nm=1e9, sample_rate_hz=fs)
            q = AFMSim(lin, NOISE_OFF).scan_line(gentle, pixel_size_nm=1.0, line_rate_hz=1.0)
            ref = pid_line(gentle, line_time=0.5, sample_rate=fs, f0=LP.f0_hz, zeta=LP.zeta, Ki=LP.Ki, Kp=Kp)
            assert q["out_of_contact_frac"] == 0 and q["saturated_frac"] == 0
            half = np.gradient(q["height_trace"]) * (2 * nf) * (0.5 / fs)   # dz/dt x half a sample
            raw.append(np.abs(ref - q["height_trace"]).max())
            res.append(np.abs(ref - q["height_trace"] - half)[2:-2].max())
    report("f", max(raw[:2]) < 0.03 and max(raw[2:]) < 0.008 and max(res) < 0.002,
           f"saturation never reached (setpoint 1000 nm), 22 nm surface, trace vs dt_feedback.pid_line (piezo PI): "
           f"max diff {raw[0]:.4f} nm (Kp 0) / {raw[1]:.4f} nm (Kp 0.15) at 50 kHz, {raw[2]:.4f} / {raw[3]:.4f} nm "
           f"at 200 kHz. Cause: dt_feedback reads h half a sample later than z (ours reads both at the sample "
           f"instant); after shifting ours by half a sample the difference is {res[0]:.5f} / {res[1]:.5f} nm at "
           f"50 kHz and {res[2]:.5f} / {res[3]:.5f} nm at 200 kHz (tol 0.03 / 0.008 raw, 0.002 shifted). Left over: "
           f"dt_feedback integrates the piezo with Euler substeps of fixed length 1 / (20 f0), ours is exact")
    gentle = 20.0 * np.sin(2 * np.pi * x / 256) + _rough((1, n), 1.0, 3.0, seed=9)[0]

    # (i) sample-rate independence, state continuity, variable speed, limits, low-frequency noise ------------
    a50 = AFMSim(LP, NOISE_OFF).scan_line(mesa + gentle, pixel_size_nm=1.0, line_rate_hz=1.0)
    a200 = AFMSim(replace(LP, sample_rate_hz=200e3), NOISE_OFF).scan_line(mesa + gentle, pixel_size_nm=1.0,
                                                                         line_rate_hz=1.0)
    dmax_fs = np.abs(a50["height_trace"] - a200["height_trace"]).max()
    drms_fs = _rms(a50["height_trace"] - a200["height_trace"])
    n50 = np.std(scan_image(flat, pixel_size_nm=1.0, loop=LP, noise=nzs, scan_seed=2)["height_trace"])
    n200 = np.std(scan_image(flat, pixel_size_nm=1.0, loop=replace(LP, sample_rate_hz=200e3), noise=nzs,
                             scan_seed=2)["height_trace"])
    report("i", dmax_fs < 2.5 and drms_fs < 0.15 and abs(n50 / n200 - 1) < 0.1,
           f"50 kHz vs 200 kHz controller clock: 100 nm mesa + waves max diff {dmax_fs:.3f} nm (at the mesa "
           f"edges), rms {drms_fs:.4f} nm; sensor-noise height rms {1e3 * n50:.2f} vs {1e3 * n200:.2f} pm")

    cliff = np.zeros(n); cliff[:1020] = 100.0             # trace falls off 4 px before the line end
    c0 = AFMSim(LP, NOISE_OFF, turnaround_s=0.0).scan_line(cliff, pixel_size_nm=1.0, line_rate_hz=1.0)
    c5 = AFMSim(LP, NOISE_OFF, turnaround_s=0.005).scan_line(cliff, pixel_size_nm=1.0, line_rate_hz=1.0)
    start = np.zeros(n); start[4:] = 100.0                # retrace falls off 4 px before x = 0
    s0 = AFMSim(LP, NOISE_OFF, turnaround_s=0.0).scan_image(np.stack([start, start]), pixel_size_nm=1.0,
                                                           line_rate_hz=1.0)
    up_first, up_next = s0["height_trace"][0, 0], s0["height_trace"][1, 0]
    report("j", c0["height_retrace"][-1] > 20 and abs(c5["height_retrace"][-1]) < 0.5 and abs(up_first) < 1e-9
           and up_next > 20 and s0["lost_trace"][1, 0] > 0.5,
           f"state carries over: cliff 4 px before the line end, retrace starts {c0['height_retrace'][-1]:.1f} nm "
           f"above the surface with no turnaround dwell, {c5['height_retrace'][-1]:.3f} nm after a 5 ms dwell; cliff "
           f"4 px before x = 0, the next line starts {up_next:.1f} nm above the surface (first line of a scan: "
           f"{up_first:.1e})")

    slow = np.ones(n); slow[590:630] = 0.25; slow[370:410] = 0.25
    u = AFMSim(LP, NOISE_OFF).scan_line(mesa, pixel_size_nm=1.0, line_rate_hz=1.0)
    s = AFMSim(LP, NOISE_OFF).scan_line(mesa, pixel_size_nm=1.0, line_rate_hz=1.0, speed=slow)
    d_abs = AFMSim(LP, NOISE_OFF).scan_line(mesa, pixel_size_nm=1.0, dwell=np.full(n, 0.5 / n))
    rel = AFMSim(LP, NOISE_OFF).scan_line(mesa, pixel_size_nm=1.0, line_rate_hz=1.0, speed=np.full(n, 2.0),
                                          fixed_line_time=False)
    two = AFMSim(LP, NOISE_OFF).scan_line(mesa, pixel_size_nm=1.0, line_rate_hz=2.0)
    tail_u = int(((u["height_trace"] - mesa)[600:] > 1).sum())
    tail_s = int(((s["height_trace"] - mesa)[600:] > 1).sum())
    report("k", tail_s < 0.5 * tail_u and u["line_duration_s"] == s["line_duration_s"] and same(u, d_abs)
           and np.array_equal(rel["height_trace"], two["height_trace"]),
           f"variable speed: 4x slower over the mesa edges at the same line time ({s['line_duration_s']:.3f} s) "
           f"cuts the tail from {tail_u} to {tail_s} px; absolute dwell == line rate; speed 2 without "
           f"renormalising == 2 Hz")

    sl = AFMSim(replace(LP, slew_nm_s=1e4), NOISE_OFF).scan_line(up, pixel_size_nm=1.0, line_rate_hz=1.0)
    rise = np.diff(sl["height_trace"]).max() * px_s
    clamp = AFMSim(replace(LP, z_max_nm=40.0), NOISE_OFF).scan_line(mesa, pixel_size_nm=1.0, line_rate_hz=1.0)
    after = np.abs(clamp["height_trace"] - mesa)[650:].max()
    target = mesa + gentle
    pid = AFMSim(replace(LP, Kp=0.1, Kd=1e-5), NOISE_OFF).scan_line(target, pixel_size_nm=1.0, line_rate_hz=1.0)
    ring = AFMSim(replace(LP, Kp=0.5), NOISE_OFF).scan_line(mesa, pixel_size_nm=1.0, line_rate_hz=1.0)
    quiet = AFMSim(replace(LP, Kp=0.1, Kd=1e-5), NOISE_OFF).scan_line(mesa, pixel_size_nm=1.0, line_rate_hz=1.0)
    e_ring, e_quiet = np.abs(ring["error_trace"][700:]).max(), np.abs(quiet["error_trace"][700:]).max()
    r_pid, r_pi = _rms(pid["height_trace"] - target), _rms(a50["height_trace"] - target)
    report("l", rise < 1.02e4 and sl["height_trace"].max() < 100.5 and clamp["height_trace"].max() < 45.5
           and after < 0.01 and clamp["saturated_frac"] == 0 and np.isfinite(pid["height_trace"]).all()
           and r_pid < r_pi and e_quiet < 1e-9 and e_ring > 0.1 and np.isfinite(ring["height_trace"]).all(),
           f"limits: slew 10 um/s gives a max rise of {rise:.0f} nm/s and no overshoot (max "
           f"{sl['height_trace'].max():.2f} nm on a 100 nm step); z range clamp at 40 nm holds (max height "
           f"{clamp['height_trace'].max():.2f} nm = clamp + setpoint) and recovers without windup ({after:.1e} nm, "
           f"50 px after the mesa); PID (Kp 0.1, Kd 10 us) stable, RMSE {r_pid:.3f} vs PI {r_pi:.3f} nm; Kp 0.5 "
           f"drives the 10 kHz piezo resonance: error channel keeps ringing at {e_ring:.2f} nm on the flat part "
           f"(Kp 0.1: {e_quiet:.0e} nm)")

    nzf = replace(NOISE_OFF, flicker_nm=1.0)
    f_img = AFMSim(LP, nzf, turnaround_s=0.0).scan_image(np.zeros((32, n)), pixel_size_nm=1.0, line_rate_hz=1.0,
                                                        scan_seed=4)
    series = np.concatenate([np.concatenate([f_img["height_trace"][y], f_img["height_retrace"][y, ::-1]])
                             for y in range(32)])          # uniform in time: 2048 px/s for 32 s
    fpx = px_s
    spec = np.abs(np.fft.rfft((series - series.mean()) * np.hanning(series.size))) ** 2
    spec *= 2.0 / (fpx * np.sum(np.hanning(series.size) ** 2))
    freq = np.fft.rfftfreq(series.size, 1 / fpx)
    band = (freq > 0.5) & (freq < 30)
    slope = np.polyfit(np.log(freq[band]), np.log(spec[band]), 1)[0]
    simf = AFMSim(LP, nzf)
    model = sum(4 * sg ** 2 * tau / (1 + (2 * np.pi * freq[band] * tau) ** 2)
                for sg, tau in zip(simf._fl_sig, simf._fl_tau))
    power = float(np.sum(spec[band]) / np.sum(model))
    dr = AFMSim(LP, replace(NOISE_OFF, drift_nm_s=0.05)).scan_image(np.zeros((6, 256)), pixel_size_nm=1.0,
                                                                   line_rate_hz=2.0)
    dfit = np.polyfit(dr["t_trace"].ravel(), dr["height_trace"].ravel(), 1)[0]
    ro = scan_image(flat, pixel_size_nm=1.0, noise=replace(NOISE_OFF, readout_nm=0.1), scan_seed=6)
    ro_std = np.std(ro["height_trace"])
    ro_corr = float(np.corrcoef(ro["height_trace"].ravel(), ro["height_retrace"].ravel())[0, 1])
    report("m", -1.25 < slope < -0.75 and 0.6 < power < 1.6 and abs(dfit / 0.05 - 1) < 0.01
           and abs(ro_std / 0.1 - 1) < 0.03 and abs(ro_corr) < 0.04 and np.all(ro["error_trace"] == 0),
           f"1/f distance noise (1 nm rms in 1 mHz-100 Hz): height PSD slope {slope:.2f} over 0.5-30 Hz, band power "
           f"{power:.2f} x the model; drift 0.05 nm/s recovered as {dfit:.4f} nm/s; readout 0.1 nm: height std "
           f"{ro_std:.4f} nm, trace-retrace correlation {ro_corr:+.3f}, error channel untouched")

    # (n) wave mode ------------------------------------------------------------------------------------------
    WV = LoopParams(mode="wave", setpoint_nm=1.5, f0_hz=0.0)
    tc = 1.0 / WV.wave_hz
    rate_h = np.abs(np.gradient(h)).max() * px_s          # fastest surface change, nm/s
    tol_trk, tol_sum = rate_h * (1 / WV.Ki + 1.5 * tc), 0.6 * rate_h * tc   # lag + delay; age of the held error
    cyc = round(WV.sample_rate_hz / WV.wave_hz)
    wv = AFMSim(WV, NOISE_OFF).scan_line(h, pixel_size_nm=1.0, line_rate_hz=1.0)
    w_flat = AFMSim(WV, NOISE_OFF).scan_line(np.full(n, 3.0), pixel_size_nm=1.0, line_rate_hz=1.0)
    w_trk = max(np.abs(wv["height_trace"] - h).max(), np.abs(wv["height_retrace"] - h).max())
    w_sum = np.abs(wv["height_trace"] + wv["error_trace"] - h)[8:-8].max()
    w_still = max(np.abs(w_flat["height_trace"] - 3.0).max(), np.abs(w_flat["error_trace"]).max())
    drop = np.zeros(n); drop[:512] = 100.0                # falls off a 100 nm cliff
    w_off = AFMSim(WV, NOISE_OFF).scan_line(drop, pixel_size_nm=1.0, line_rate_hz=1.0)
    off_px = w_off["lost_trace"] == 1.0
    fall = -np.diff(w_off["height_trace"][off_px]) * px_s
    w_up = AFMSim(WV, NOISE_OFF).scan_line(up, pixel_size_nm=1.0, line_rate_hz=1.0)
    # one pixel = one controller sample, ideal piezo: the height channel shows every command change
    step = np.zeros(1000); step[503:] = 1.0
    w_raw = AFMSim(WV, NOISE_OFF, turnaround_s=0.0).scan_line(
        step, pixel_size_nm=1.0, dwell=1.0 / WV.sample_rate_hz)
    moves = np.nonzero(np.abs(np.diff(w_raw["height_trace"])) > 1e-12)[0] + 1
    reads = np.nonzero(np.abs(np.diff(w_raw["error_trace"])) > 1e-12)[0] + 1
    w_once = (moves[0] == 510 and reads[0] == 507 and np.all(np.diff(moves[:40]) == cyc)
              and np.all(np.diff(reads[:40]) == cyc))
    wrun = lambda seed: AFMSim(WV, nz).scan_image(rough, pixel_size_nm=1.0, line_rate_hz=3.7, scan_seed=seed)
    w1, w2, w3 = wrun(11), wrun(11), wrun(12)
    sim = AFMSim(WV, nz, scan_seed=11)
    for y in range(9):
        sim.scan_line(rough[y], pixel_size_nm=1.0, line_rate_hz=3.7)
    saved = sim.get_state()
    sim.scan_line(rough[0], pixel_size_nm=1.0, line_rate_hz=3.7)
    sim.set_state(saved)
    w9 = sim.scan_line(rough[9], pixel_size_nm=1.0, line_rate_hz=3.7)
    w_det = (same(w1, w2) and not np.array_equal(w1["height_trace"], w3["height_trace"])
             and np.array_equal(w9["height_trace"], w1["height_trace"][9])
             and np.array_equal(w9["error_retrace"], w1["error_retrace"][9]))
    s2 = AFMSim(replace(WV, wave_scale=2.0, Ki=WV.Ki / 2), NOISE_OFF).scan_line(h, pixel_size_nm=1.0, line_rate_hz=1.0)
    w_scale = max(np.abs(s2["height_trace"] - wv["height_trace"]).max(),
                  np.abs(s2["error_trace"] - 2 * wv["error_trace"]).max())
    report("n", w_trk < tol_trk and w_sum < tol_sum and w_still < 1e-9 and wv["out_of_contact_frac"] == 0
           and off_px.sum() > 10 and np.all(w_off["error_trace"][off_px] == -WV.setpoint_nm)
           and np.abs(fall / (WV.Ki * WV.setpoint_nm) - 1).max() < 0.05
           and w_up["peak_deflection_nm"] == 2 * WV.wave_amp_nm and w_once and w_det and w_scale < 1e-9,
           f"wave mode ({WV.wave_hz / 1e3:g} kHz): smooth surface max|height-h| {w_trk:.4f} nm (tol {tol_trk:.3f}), "
           f"|height+error-h| {w_sum:.4f} nm (tol {tol_sum:.3f}), flat surface {w_still:.0e} nm; after a 100 nm cliff the error is exactly "
           f"-{WV.setpoint_nm} nm in all {off_px.sum()} lost pixels, fall {fall.mean():.0f} nm/s (Ki * setpoint = "
           f"{WV.Ki * WV.setpoint_nm:.0f}); 100 nm step up: truncation stops at 2 A = {w_up['peak_deflection_nm']:g} nm; "
           f"sample by sample the error and the command each change every {cyc} samples only, the command "
           f"{moves[0] - reads[0]} samples after the reading; same seed bit-identical, state restore too; "
           f"wave_scale 2 with Ki / 2: same height, doubled error")

    # (g) speed --------------------------------------------------------------------------------------------
    big = _rough((1, n), 5.0, 6.0, seed=21)[0] + np.where((x // 128) % 2 == 0, 0.0, 30.0)
    big = np.tile(big, (n, 1)) + np.linspace(0, 10, n)[:, None]
    sim = AFMSim()
    sim.scan_image(big[:2], pixel_size_nm=1.0, line_rate_hz=1.0)          # JIT warm-up
    t = time.perf_counter()
    full = sim.scan_image(big, pixel_size_nm=1.0, line_rate_hz=1.0, scan_seed=1)
    t_full = time.perf_counter() - t
    t = time.perf_counter()
    AFMSim(noise=NOISE_OFF).scan_image(big, pixel_size_nm=1.0, line_rate_hz=1.0)
    t_quiet = time.perf_counter() - t
    nsmp = full["line_duration_s"].sum() * LP.sample_rate_hz
    report("g", t_full < 5.0,
           f"1024 x 1024 trace + retrace at 1 Hz, 50 kHz, default noise, after JIT warm-up: {t_full:.2f} s "
           f"({nsmp / 1e6:.1f} M samples, {1e9 * t_full / nsmp:.1f} ns/sample, one core); all noise off: "
           f"{t_quiet:.2f} s (the difference is mostly drawing one Gaussian per sample in numpy)")

    # (h) Auburn path --------------------------------------------------------------------------------------
    try:
        _, surfaces, tips, twin = _auburn()
    except (FileNotFoundError, ImportError) as exc:
        twin = None
        print(f"SKIP (h) Auburn emulator not available ({exc}); set AUBURN_ROOT", flush=True)
    if twin is not None:
        orig = (twin.dilate_rows, twin._parachute, twin.simulate_scan)
        shape = (1024, 1024)
        S = surfaces.generate_surface("beads", seed=1, shape=shape, pixel_size_nm=1.0)
        sch, meta = tips.sample_tip_schedule("gradual_blunting", seed=3, pixel_size_nm=1.0, n_lines=shape[0])
        before = twin.simulate_scan(S, sch, 1.0, seed=7)
        t = time.perf_counter()
        scan = auburn_generate("beads", "gradual_blunting", surface_seed=1, tip_seed=3, scan_seed=7,
                               shape=shape, pixel_size_nm=1.0, line_rate_hz=1.0)
        t_gen = time.perf_counter() - t
        numba.set_num_threads(1)
        ideal_1 = auburn_ideal(S, sch, 1.0)
        numba.set_num_threads(nthr)
        after_scan = twin.simulate_scan(S, sch, 1.0, seed=7)
        untouched = (twin.dilate_rows, twin._parachute, twin.simulate_scan) == orig and not getattr(
            twin, "_auburn_fast", False)
        official_same = all(np.array_equal(before[k], after_scan[k]) for k in before)
        slow_ideal = auburn_ideal(S[:96], sch[:96], 1.0, fast=False)
        ideal_same = (np.array_equal(scan["ideal"], before["ideal"]) and np.array_equal(ideal_1, scan["ideal"])
                      and np.array_equal(slow_ideal, auburn_ideal(S[:96], sch[:96], 1.0)))
        idl = scan["ideal"].astype(np.float64)
        dif = scan["height_trace"] - idl
        rm_t, rm_r = _rms(dif), _rms(scan["height_retrace"] - idl)
        rm_lev = _rms(dif - dif.mean(axis=1, keepdims=True))   # line offsets (drift, 1/f) removed
        quick = auburn_scan(S, sch, 1.0, line_rate_hz=4.0, noise=NOISE_OFF)
        q_rm = _rms(quick["height_trace"] - idl)
        ok = (untouched and official_same and ideal_same and np.isfinite(scan["height_trace"]).all()
              and np.array_equal(scan["surface"], S) and rm_lev < 0.02 * np.ptp(idl)
              and quick["out_of_contact_frac"].mean() > scan["out_of_contact_frac"].mean() and q_rm > rm_lev)
        report("h", ok,
               f"Auburn beads 1024^2, 1 nm/px, gradual blunting (onset {meta['onset_line']}, R to "
               f"{scan['radius_nm'].max():.1f} nm), 1 Hz: end to end {t_gen:.2f} s (surface + schedule + dilation "
               f"+ loop); relief {np.ptp(idl):.1f} nm, RMSE vs ideal trace {rm_t:.3f} / retrace {rm_r:.3f} nm "
               f"(mostly the 2 nm drift; {rm_lev:.3f} nm after removing line means), out of contact "
               f"{100 * scan['out_of_contact_frac'].mean():.3f} % of samples, peak deflection "
               f"{scan['peak_deflection_nm'].max():.1f} nm; at 4 Hz, noise off: RMSE {q_rm:.3f} nm, out of contact "
               f"{100 * quick['out_of_contact_frac'].mean():.2f} %, peak deflection "
               f"{quick['peak_deflection_nm'].max():.1f} nm; our ideal == official ideal (bit-identical, also with "
               f"1 thread); official simulate_scan before == after (3 channels bit-identical), twin functions "
               f"untouched")

    dt_all = time.perf_counter() - t_all
    if fails:
        print(f"FAILED: {', '.join(fails)} ({dt_all:.0f} s)")
        return 1
    print(f"all checks passed{'' if twin is not None else ' (h skipped: no Auburn emulator)'} ({dt_all:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(_self_check())
