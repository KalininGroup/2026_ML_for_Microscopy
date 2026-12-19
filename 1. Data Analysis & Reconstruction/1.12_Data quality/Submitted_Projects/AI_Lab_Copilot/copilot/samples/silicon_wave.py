"""Rough silicon scanned in the simulator's wave mode (`LoopParams(mode="wave")`, see `copilot.sim.afm_sim`),
with loop and noise presets set against Nanosurf's "Roughness silicon" data, which was recorded in WaveMode.
Same surface, tip and height statistics as `copilot.samples.silicon`; new here is the error channel.

    out = silicon_wave_scan(seed=1)                                  # same dict as silicon_scan
    err = error_statistics(out["height_trace"], out["height_retrace"], out["error_trace"], out["error_retrace"])

Units: nm, s, Hz; arrays [row y = slow axis, column x = fast axis]. Frequencies use the nominal pixel rate
2 * line_rate * nx (2000 px/s for the data); the files report 10 % overscan, so real frequencies may be about
10 % higher. Real and simulated scans are treated alike.

Measured in the 40 files with `error_statistics` (error = Z-controller input - setpoint, converted with each
file's deflection sensitivity):
- The topography is the pure time integral of the error: at all fast-axis frequencies up to about 800 Hz the
  error leads the height by 90 deg and their ratio is proportional to frequency. The integral gain is the same
  in all files, 2.4506e5 nm/(V s) within 0.03 %. In nm of deflection that is Ki = 656 (Albert), 850 (Bob),
  1213 (Clara), 1374 1/s (Diana), because the sensitivities differ (373, 288, 202, 178 nm/V).
- With those sensitivities the setpoint is 1.36-1.56 nm and the amplitude 11.3-16.8 nm in every session. That
  the mV values convert this way is an assumption; Nanosurf does not document it in the files.
- Trace and retrace error are anticorrelated (-0.69 to -0.82 at 1-2 px shift). g, the factor that makes
  height + g * error agree best between the passes, is 0.42-0.64.

What the model says about g and about the scale of the error channel:
- In the simulator height + error = contact height + sensor noise exactly, yet g comes out near 0.7, not 1:
  the sensor noise is in the error channel and dilutes the regression. So g below 1 is not by itself evidence
  of a wrong scale.
- The phase between trace and retrace height is not affected by uncorrelated noise. With the measured Ki and an
  error of 1 nm per nm of height error, a first-order loop would lag more than the data does. Fits to that
  phase over 40-600 Hz, rms residual in deg, (as is | loop faster by a fitted factor | constant lateral offset
  between the passes): Albert 16 | 4.6 (x 1.47) | 8.9; Bob 16 | 3.2 (x 1.42) | 6.6; Clara 30 | 1.1 (x 1.83) |
  13; Diana 32 | 1.1 (x 1.91) | 13. So a factor describes the data better than an offset, clearly for Clara
  and Diana; for Albert and Bob a mixture fits best. Read as a scale, this is 1.4-1.9 nm of measured
  deflection per nm of height. The cause is unknown.
Presets
- `SILICON_WAVE_LOOP`, `SILICON_WAVE_NOISE`, `SILICON_WAVE_SCAN_SQ_NM` (defaults of `silicon_wave_scan`): no
  scale factor. They meet the gated targets. Not matched: g, the trace/retrace error correlation, the
  300 Hz height phase, and the error density: up to 8 % below the smallest real value in 200-600 Hz and
  15 % above the largest in 800-1000 Hz (the sensor noise is white in the model, the data falls off).
- `SILICON_WAVE_LOOP_SCALED`, `SILICON_WAVE_NOISE_SCALED`, `SILICON_WAVE_SCALED_SQ_NM`: wave_scale = 1.9 with
  Clara's measured Ki. The scale is a FIT to the phase, not an explanation; reported, never gated.
      silicon_wave_scan(0, loop=SILICON_WAVE_LOOP_SCALED, noise=SILICON_WAVE_NOISE_SCALED,
                        sq_nm=SILICON_WAVE_SCALED_SQ_NM)
The piezo is ideal (f0_hz = 0) in both: its resonance is not in the files, and the simulator's default lies
exactly at the wave frequency (see the note in `afm_sim`).

Self-check, from the repo root, about 5 s, does not need the data:

    conda run -n microhack python -m copilot.samples.silicon_wave
"""
from __future__ import annotations

import math
import sys

import numpy as np

from copilot.samples.silicon import SILICON_NOISE, SILICON_TARGETS, scan_statistics, silicon_scan
from copilot.sim.afm_sim import LoopParams, NoiseParams

__all__ = ["silicon_wave_scan", "error_statistics", "SILICON_WAVE_LOOP", "SILICON_WAVE_NOISE",
           "SILICON_WAVE_SCAN_SQ_NM", "SILICON_WAVE_LOOP_SCALED", "SILICON_WAVE_NOISE_SCALED",
           "SILICON_WAVE_SCALED_SQ_NM", "REAL_ERROR_RANGES", "REAL_ERROR_ASD", "ERROR_BANDS_HZ"]

# P = D = 0 as in the files. Ki lies inside the measured range (656-1374 1/s); setpoint and amplitude are
# mid-range values of the converted file settings (module docstring).
SILICON_WAVE_LOOP = LoopParams(mode="wave", Ki=1100.0, setpoint_nm=1.5, wave_hz=10e3, wave_amp_nm=13.0, f0_hz=0.0)
SILICON_WAVE_LOOP_SCALED = LoopParams(mode="wave", Ki=1213.0, setpoint_nm=1.54, wave_hz=10e3, wave_amp_nm=15.2,
                                      f0_hz=0.0, wave_scale=1.9)


def _noise(sensor_pm_rthz: float) -> NoiseParams:
    """`SILICON_NOISE` (readout floor, slow line wander, drift) with another sensor noise density."""
    n = SILICON_NOISE
    return NoiseParams(sensor_pm_rthz=sensor_pm_rthz, readout_nm=n.readout_nm, vibration=n.vibration,
                       drift_nm_s=n.drift_nm_s, flicker_nm=n.flicker_nm, flicker_band_hz=n.flicker_band_hz)


# sensor noise set so that the trace/retrace difference of the height matches the data
SILICON_WAVE_NOISE = _noise(3.5)
SILICON_WAVE_NOISE_SCALED = _noise(4.5)
# rms of the TRUE surface: a little rougher than in contact mode (0.24), because this loop is slower
SILICON_WAVE_SCAN_SQ_NM = 0.28
SILICON_WAVE_SCALED_SQ_NM = 0.24

# Real data: smallest and largest value of `error_statistics` over all 40 files (four sessions, 2026-12-15),
# and whether the self-check requires the simulation to lie inside.
REAL_ERROR_RANGES = {
    "peak_hz": (165.0, 273.0, True),
    "half_power_low_hz": (70.0, 133.0, True),
    "half_power_high_hz": (334.0, 480.0, True),
    "error_pair_corr": (-0.824, -0.694, False),
    "error_pair_shift_px": (1.0, 2.0, False),
    "error_gain_g": (0.424, 0.640, False),
    "ki_from_spectra": (656.0, 1374.1, False),
    "height_phase_100hz_deg": (-66.8, -24.0, False),
    "height_phase_300hz_deg": (-128.6, -68.7, False),
}
# Amplitude spectral density of the real error channel, pm/sqrt(Hz), per band: min, median, max over 40 files.
ERROR_BANDS_HZ = (8.0, 40.0, 120.0, 200.0, 300.0, 440.0, 600.0, 800.0, 1000.0)
REAL_ERROR_ASD = np.array([[1.63, 5.17, 8.29, 8.91, 7.13, 4.68, 2.93, 2.24],
                           [2.43, 7.13, 10.14, 10.14, 8.18, 5.17, 3.30, 2.51],
                           [3.65, 10.16, 13.02, 11.87, 9.22, 6.57, 4.19, 2.96]])


def silicon_wave_scan(seed=0, **kw) -> dict:
    """`silicon_scan` in wave mode: same arguments and return dict, with the presets of this module as
    defaults for `loop`, `noise` and `sq_nm`. error_trace / error_retrace are the cantilever deflection at
    the wave's lowest point minus the setpoint, nm (see `afm_sim`, "Wave mode")."""
    kw = {"loop": SILICON_WAVE_LOOP, "noise": SILICON_WAVE_NOISE, "sq_nm": SILICON_WAVE_SCAN_SQ_NM, **kw}
    out = silicon_scan(seed, **kw)
    out["meta"]["sample"] = "silicon_wave"
    return out


def error_statistics(height_trace, height_retrace, error_trace, error_retrace, *, line_rate_hz: float = 2.0,
                     crop_px: int = 8, max_shift_px: int = 5) -> dict:
    """Fast-axis statistics of the error channel of one frame, images in nm, stored by position. Every line is
    cropped by `crop_px` on both sides and its mean removed; spectra use a Hann window, are one-sided and
    averaged over all lines and both passes.

      peak_hz: maximum of the error power spectrum above 8 Hz after a 9-bin (37 Hz) running mean.
      half_power_low_hz, half_power_high_hz: outermost frequencies with at least half the peak power.
      error_asd: amplitude spectral density per band of `ERROR_BANDS_HZ`, pm/sqrt(Hz), shape (8,).
      ki_from_spectra: median of 2 pi f |height| / |error| over 40-400 Hz = integral gain of an I-only loop.
      error_pair_corr, error_pair_shift_px: most negative correlation of trace and retrace error over integer
        shifts up to `max_shift_px`, and that shift.
      error_gain_g: least-squares g for which height + g * error agrees between trace and retrace.
      height_phase_100hz_deg, height_phase_300hz_deg: phase of the trace x retrace height cross-spectrum near
        100 and 300 Hz (a lag makes it negative; uncorrelated noise does not change it).
    """
    nx = np.shape(height_trace)[1]
    imgs = [np.asarray(a, dtype=np.float64)[:, crop_px:nx - crop_px]
            for a in (height_trace, height_retrace, error_trace, error_retrace)]
    ht, hr, et, er = (a - a.mean(axis=1, keepdims=True) for a in imgs)
    n = ht.shape[1]
    fs = 2.0 * line_rate_hz * nx
    f = np.fft.rfftfreq(n, 1.0 / fs)
    win = np.hanning(n)
    norm = math.sqrt(2.0 / (fs * float(win @ win)))
    fht, fhr, fet, fer = (np.fft.rfft(a * win, axis=1) * norm for a in (ht, hr, et, er))
    p_e = 0.5 * (np.abs(fet) ** 2 + np.abs(fer) ** 2).mean(axis=0)
    p_h = 0.5 * (np.abs(fht) ** 2 + np.abs(fhr) ** 2).mean(axis=0)
    cross = (fht * fhr.conj()).mean(axis=0)
    smooth = np.where(f >= ERROR_BANDS_HZ[0], np.convolve(np.pad(p_e, 4, mode="edge"), np.ones(9) / 9, "valid"), 0.0)
    above = np.nonzero(smooth >= 0.5 * smooth.max())[0]
    mid = (f >= 40.0) & (f <= 400.0)

    def phase(lo: float, hi: float) -> float:
        return math.degrees(np.angle(cross[(f > lo) & (f < hi)].sum()))

    corr = {s: float(np.corrcoef(et[:, max(s, 0):n + min(s, 0)].ravel(),
                                 er[:, max(-s, 0):n + min(-s, 0)].ravel())[0, 1])
            for s in range(-max_shift_px, max_shift_px + 1)}
    shift = min(corr, key=corr.get)
    de = et - er
    return {
        "peak_hz": float(f[int(np.argmax(smooth))]),
        "half_power_low_hz": float(f[above[0]]),
        "half_power_high_hz": float(f[above[-1]]),
        "error_pair_corr": corr[shift],
        "error_pair_shift_px": float(shift),
        "error_gain_g": -float(((ht - hr) * de).sum() / (de * de).sum()),
        "ki_from_spectra": float(2 * np.pi * np.median(f[mid] * np.sqrt(p_h[mid] / p_e[mid]))),
        "height_phase_100hz_deg": phase(80.0, 120.0),
        "height_phase_300hz_deg": phase(270.0, 330.0),
        "error_asd": 1e3 * np.sqrt(np.array([p_e[(f >= lo) & (f < hi)].mean()
                                             for lo, hi in zip(ERROR_BANDS_HZ[:-1], ERROR_BANDS_HZ[1:])])),
    }


def _self_check() -> int:
    import time

    t_all = time.perf_counter()
    fails: list[str] = []

    def report(tag: str, ok: bool, text: str) -> None:
        print(f"{'ok  ' if ok else 'FAIL'} ({tag}) {text}", flush=True)
        if not ok:
            fails.append(tag)

    # (a) interface and determinism ----------------------------------------------------------------------------
    small = dict(shape=(24, 160))
    r1, r2, r3 = (silicon_wave_scan(sd, **small) for sd in (5, 5, 6))
    ref = silicon_scan(5, **small)
    keys = ("surface", "ideal", "height_trace", "height_retrace", "error_trace", "error_retrace")
    ok = (set(r1) == set(ref) and all(np.array_equal(r1[k], r2[k]) for k in keys)
          and not np.array_equal(r1["height_trace"], r3["height_trace"]) and r1["meta"]["loop"]["mode"] == "wave"
          and ref["meta"]["loop"]["mode"] == "contact")
    report("a", ok, "same keys as silicon_scan; same seed bit-identical, other seed differs; mode recorded in meta")

    # (b) against the real data ---------------------------------------------------------------------------------
    seeds = (0, 1, 2)
    scaled = dict(loop=SILICON_WAVE_LOOP_SCALED, noise=SILICON_WAVE_NOISE_SCALED, sq_nm=SILICON_WAVE_SCALED_SQ_NM)
    runs = [(sd, {}) for sd in seeds] + [(0, scaled)]
    stats, lost = [], 0.0
    for sd, kw in runs:
        o = silicon_wave_scan(sd, **kw)
        chans = [o[k] for k in ("height_trace", "height_retrace", "error_trace", "error_retrace")]
        stats.append({**scan_statistics(*chans[:3], pixel_size_nm=o["pixel_size_nm"]), **error_statistics(*chans)})
        lost = max(lost, float(o["out_of_contact_frac"].max()))
    gates = {k: (lo, hi, gated or k == "error_rms_nm") for k, (lo, hi, _, gated) in SILICON_TARGETS.items()}
    gates.update(REAL_ERROR_RANGES)
    print("\nsilicon_wave_scan against the range of the 40 real files; last column: preset with the fitted scale\n"
          f"  {'statistic':24s}" + "".join(f"{'seed ' + str(sd):>10s}" for sd in seeds) + f"   {'real':17s}"
          f"{'result':18s}{'scaled (fit)':>12s}")
    bad = []
    for name, (lo, hi, gated) in gates.items():
        vals = [s[name] for s in stats]
        inside = all(lo <= v <= hi for v in vals[:-1])
        if gated and not inside:
            bad.append(name)
        mark = ("ok" if inside else "OUT") if gated else ("in" if inside else "out") + " (not gated)"
        print(f"  {name:24s}" + "".join(f"{v:10.3f}" for v in vals[:-1]) + f"   {f'{lo:g} to {hi:g}':17s}{mark:18s}"
              f"{vals[-1]:12.3f}{'' if lo <= vals[-1] <= hi else ' out'}")
    print("\n  error spectrum, pm/sqrt(Hz)    band Hz  seed 0-2 mean   real min / median / max   scaled (fit)")
    mean_asd = np.mean([s["error_asd"] for s in stats[:-1]], axis=0)
    for j, v in enumerate(mean_asd):
        lo, med, hi = REAL_ERROR_ASD[:, j]
        print(f"  {'':24s}{ERROR_BANDS_HZ[j]:6.0f}-{ERROR_BANDS_HZ[j + 1]:<6.0f}{v:10.2f}{'' if lo <= v <= hi else ' out':4s}"
              f"{lo:11.2f} / {med:5.2f} / {hi:5.2f}{stats[-1]['error_asd'][j]:14.2f}")
    print()
    n_gated = sum(g for _, _, g in gates.values())
    report("b", not bad and lost == 0.0,
           f"{len(seeds)} seeds, {n_gated} gated statistics inside the real range"
           + ("" if not bad else f" EXCEPT {', '.join(bad)}") + f"; cycles without contact {100 * lost:.2f} %")

    dt_all = time.perf_counter() - t_all
    if fails:
        print(f"FAILED: {', '.join(fails)} ({dt_all:.0f} s)")
        return 1
    print(f"({dt_all:.0f} s)")
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(_self_check())
