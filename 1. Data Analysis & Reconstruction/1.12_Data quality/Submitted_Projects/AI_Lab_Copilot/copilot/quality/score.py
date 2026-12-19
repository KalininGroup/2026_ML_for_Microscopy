"""Quality score of one scan: the parts, one combined number, and what limits the image (packages Q1d and B3).

Parts
    within   error inside the lines (noise and feedback lag), from `metrics.analyse`; no reference needed.
             This is the part the scan settings can change.
    tip      what the tip costs on this kind of sample: reference surfaces of the operator's sample class are
             imaged (grey dilation) with the estimated tip and with a fresh tip. Needs a tip (true, or
             estimated by track A or T) and at least one reference surface; otherwise it is not assessed.
    wander   common line offsets in nm. Reported, not combined: line levelling removes them, and the estimate
             also counts real structure that runs along the lines.
    lambda   smallest trustworthy wavelength in nm. Reported, not combined: it is long for a smooth sample,
             for poor settings and for a blunt tip alike.
    raw_ok   False if the heights were filtered after the scan (`raw_ratio` below RAW_RATIO_MIN), None if
             there is no error channel to check it with.

Common scale: for each combined part r = (rms error of that part) / (rms height of the structure), both after
removing each line's mean, and grade = 1 / (1 + r). 1 = perfect, 0.5 = the error is as high as the structure.
Heights and not variances, because on tall structures a variance ratio stays near 1 whatever the error.
    combined = the smallest grade of the assessed parts; NaN if raw_ok is False.
`noise_grade` and `lag_grade` are the two contributions to `within` graded alone: noise differs between the passes and
asks for averaging or a quieter instrument, lag asks for lower speed or higher gain. Reported, not combined. noise_nm also
counts pass differences that a lag leaves at sharp edges: on spikes at 9 Hz it reads 0.052 nm where 0.025 is true, beside 0.5 nm of
lag (`results/track_q/noise_lag_truth.py`). Read the two together; where lag is the larger one, lower it first.
From heights alone the lag is fitted on frequencies both passes share. If there are too few of them, lag_assessed is False,
lag_grade is NaN and `within` holds the noise only, so it is an upper limit. mostly_noise is True if the noise is as high as
the structure (noise_grade below 0.5); two unrelated images end up there too.
The grade is relative to the sample: the same error in nm costs more on a flat sample.

Smooth images: a smooth sample keeps both grades. A slow loop lowers `within` and raises `lag_px`. A blunt tip lowers
`tip`, and on a flat sample also `within` (it shrinks the structure the error is compared with), but not the lag.
So `within` alone does not tell settings from tip, and no image statistic here separates a blunt tip from a smooth
sample. A speed or gain controller should use `within_error_nm`, not the grade.

Error scale: the recorded error may not be in nm of height (WaveMode: nm of deflection). `fit_error_scale` finds the
factor g that makes height + g * error the same surface in both passes, together with a constant lateral offset
between the passes (scanner). It uses cross-spectra between the passes only, so sensor noise does not bias it
(the regression `error_gain_fit` in `candidates` is biased low by noise). It needs a visible feedback lag.
In the WaveMode-like simulation (1 seed) the fit reads 5-9 % low.

What the within error leaves out: a pixel records the mean height over its width. The difference to the height at the
pixel centre is a resolution loss that no scan setting changes and that both passes share, so it is not seen. It
matters for structure near the pixel size (silicon preset, 3.7 nm at 2 nm/px: 0.023 nm rms) and at steep edges
(microstructure: 0.03-0.13 nm rms, measured by track B).

Self-check (simulation, true tip), from the repo root: `conda run -n microhack python -m copilot.quality.score`.
"""
from __future__ import annotations

import math
import sys

import numpy as np

from copilot.contracts import TipParams
from copilot.quality import metrics

__all__ = ["RAW_RATIO_MIN", "FRESH_TIP", "grade", "tip_part", "fit_error_scale", "quality_score"]

RAW_RATIO_MIN = 0.15                       # frozen 2026-12-15, same value as in `bench`
FRESH_TIP = TipParams(radius_nm=10.0)


def grade(error_nm: float, signal_nm: float) -> float:
    """1 / (1 + error / signal); 0 without signal, NaN if either is unknown."""
    if math.isnan(error_nm) or math.isnan(signal_nm):
        return math.nan
    return signal_nm / (signal_nm + error_nm) if signal_nm > 0 else 0.0


def tip_part(tip: TipParams, references, pixel_size_nm: float, fresh_tip: TipParams = FRESH_TIP) -> dict:
    """Images of the reference surfaces (nm, same pixel size as the scan) with `tip` against `fresh_tip`:
    tip_error_nm, tip_signal_nm (rms over all references, line means removed) and the tip grade. A tip that
    images a reference at least as well as the fresh one (a sharper tip) costs nothing there."""
    from copilot.sim.dilate import dilate_tips

    err2, sig2 = [], []
    for surface in references:
        worn, fresh = (dilate_tips(surface, t, pixel_size_nm) for t in (tip, fresh_tip))
        worn, fresh, true = (a - a.mean(axis=1, keepdims=True) for a in (worn, fresh, np.asarray(surface, float)))
        closer = np.mean((worn - true) ** 2) <= np.mean((fresh - true) ** 2)      # sharper than fresh: no loss
        err2.append(0.0 if closer else float(np.mean((worn - fresh) ** 2)))
        sig2.append(float(np.mean(fresh ** 2)))
    if not err2:
        raise ValueError("tip_part needs at least one reference surface")
    err, sig = math.sqrt(np.mean(err2)), math.sqrt(np.mean(sig2))
    return {"tip_error_nm": err, "tip_signal_nm": sig, "tip": grade(err, sig)}


def fit_error_scale(height_trace, height_retrace, error_trace, error_retrace, *, edge_px: int = 8) -> dict:
    """error_scale g, offset_px s (trace against retrace), residual (cost over the cost at g = 0, same s).

    Over wavelengths above about 5 px: least squares on Im(exp(i k s) <(T + g E_T) conj(R + g E_R)>) = 0, s on a
    grid of 0.02 px within +- 3 px."""
    chans = metrics._images((height_trace, height_retrace, error_trace, error_retrace), edge_px, 1.0)
    n = chans[0].shape[1]
    win = metrics._hann(n)
    ft, fr, fet, fer = (metrics._line_fft(a, win) for a in chans)
    k = 2 * np.pi * np.arange(1, n // 2 + 1) / n
    sel = k < 1.2
    k = k[sel]
    c0, c1, c2 = (c[sel] for c in (metrics._cross(ft, fr), metrics._cross(ft, fer) + metrics._cross(fet, fr),
                                   metrics._cross(fet, fer)))
    best = (math.inf, math.nan, math.nan, math.nan)
    for s in np.arange(-3.0, 3.001, 0.02):
        turn = np.exp(1j * k * s)
        a, b, c = (np.imag(x * turn) for x in (c0, c1, c2))
        g = -float(a @ b) / float(b @ b)
        for _ in range(10):
            r, j = a + g * b + g * g * c, b + 2 * g * c
            g -= float(r @ j) / float(j @ j)
        cost = float(np.sum((a + g * b + g * g * c) ** 2))
        if cost < best[0]:
            best = (cost, g, float(s), cost / float(a @ a))
    return {"error_scale": best[1], "offset_px": best[2], "residual": best[3]}


def quality_score(height_trace, height_retrace, error_trace=None, error_retrace=None, *, pixel_size_nm: float,
                  tip: TipParams | None = None, references=(), fresh_tip: TipParams = FRESH_TIP,
                  edge_px: int = 8, error_scale: float = 1.0) -> dict:
    """Score of one scan (images in nm, by position). Returns grades `within`, `tip`, `combined`; `limited_by`
    ("within", "tip" or "invalid"); the numbers behind them; `raw_ok`; `tip_assessed`; `lag_assessed`; `mostly_noise`.
    error_scale: nm of height per unit of the error channels (see `fit_error_scale`)."""
    if error_trace is not None and error_retrace is not None:
        error_trace, error_retrace = (error_scale * np.asarray(e, dtype=np.float64) for e in (error_trace, error_retrace))
    m = metrics.analyse(height_trace, height_retrace, error_trace, error_retrace, pixel_size_nm=pixel_size_nm,
                        edge_px=edge_px)
    have_error = error_trace is not None and error_retrace is not None
    if have_error:
        err, sig, lam = m["err_est_nolines_nm"], m["signal_rms_nm"], m["lambda_nm"]
        tracking = m["tracking_rms_nm"]
    else:
        tracking = math.nan if math.isnan(m["lag_px"]) else m["tracking_h_rms_nm"]      # no lag fitted: not assessed
        err = math.hypot(m["noise_rms_nm"], 0.0 if math.isnan(tracking) else tracking)
        sig, lam = m["signal_h_rms_nm"], m["lambda_h_nm"]
    ratio = m["raw_ratio"]
    raw_ok = None if math.isnan(ratio) else ratio >= RAW_RATIO_MIN
    out = {"within": grade(err, sig), "within_error_nm": err, "signal_nm": sig, "noise_nm": m["noise_rms_nm"],
           "tracking_nm": tracking, "lag_px": m["lag_px"], "wander_nm": m["line_common_rms_nm"],
           "lambda_nm": lam, "raw_ratio": ratio, "raw_ok": raw_ok, "tip": math.nan, "tip_error_nm": math.nan}
    out.update(noise_grade=grade(out["noise_nm"], sig), lag_grade=grade(tracking, sig),
               lag_assessed=not math.isnan(tracking))
    out["mostly_noise"] = out["noise_grade"] < 0.5
    references = list(references)
    out["tip_assessed"] = tip is not None and bool(references)
    if out["tip_assessed"]:
        part = tip_part(tip, references, pixel_size_nm, fresh_tip)
        out.update(tip=part["tip"], tip_error_nm=part["tip_error_nm"])
    parts = {k: out[k] for k in ("within", "tip") if not math.isnan(out[k])}
    if raw_ok is False or math.isnan(out["within"]):
        out.update(combined=math.nan, limited_by="invalid")
    else:
        worst = min(parts, key=parts.get)
        out.update(combined=parts[worst], limited_by=worst)
    return out


def _self_check() -> int:
    from scipy import ndimage

    from copilot.samples.microstructure import microstructure_surface
    from copilot.samples.silicon import SILICON_NOISE, silicon_surface
    from copilot.sim.afm_sim import LoopParams, NoiseParams, pixel_mean, scan_image
    from copilot.sim.dilate import dilate_tips

    px, shape, fails = 2.0, (300, 300), []

    def surface(cls, smooth, seed):
        if cls == "silicon":
            return silicon_surface(shape, px, seed, 0.24, 12.0 if smooth else 3.7)
        return microstructure_surface(shape, px, seed, "lines", height_nm=20.0, pitch_nm=300.0 if smooth else 60.0,
                                      sidewall_deg=70.0, angle_deg=80.0, roughness_nm=0.2)

    def run(cls, smooth=False, radius=10.0, ki=8000.0, sigma=0.0, seed=1):
        tip = TipParams(radius_nm=radius)
        noise, rate = (SILICON_NOISE, 2.0) if cls == "silicon" else (NoiseParams(), 1.0)
        s = scan_image(dilate_tips(surface(cls, smooth, seed), tip, px), pixel_size_nm=px, line_rate_hz=rate,
                       loop=LoopParams(Ki=ki), noise=noise, scan_seed=seed)
        heights = [ndimage.gaussian_filter(s[k], sigma) if sigma else s[k] for k in ("height_trace", "height_retrace")]
        return quality_score(*heights, s["error_trace"], s["error_retrace"], pixel_size_nm=px, tip=tip,
                             references=[surface(cls, smooth, 1000 + seed)])

    def report(tag, ok, text):
        print(f"{'ok  ' if ok else 'FAIL'} ({tag}) {text}", flush=True)
        if not ok:
            fails.append(tag)

    def show(q):
        return (f"within {q['within']:.3f}, tip {q['tip']:.3f}, combined {q['combined']:.3f} ({q['limited_by']}), lag "
                f"{q['lag_px']:.2f} px, lambda {q['lambda_nm']:.1f} nm, wander {q['wander_nm']:.2f} nm")

    for cls in ("silicon", "structured"):
        good, smooth = run(cls), run(cls, smooth=True)
        slow, blunt, filtered = run(cls, ki=1200.0), run(cls, radius=80.0), run(cls, sigma=1.5)
        report(f"{cls} good", good["raw_ok"] and good["tip"] == 1.0 and good["limited_by"] == "within", show(good))
        report(f"{cls} a", smooth["within"] > good["within"] - 0.05 and smooth["tip"] == 1.0,
               "smooth sample keeps its grades: " + show(smooth))
        report(f"{cls} b", slow["within"] < good["within"] - 0.005 and slow["tip"] == 1.0
               and slow["lag_px"] > 3 * good["lag_px"] and slow["lag_grade"] < good["lag_grade"], "slow loop lowers within, raises the lag: " + show(slow))
        report(f"{cls} c", blunt["tip"] < 0.75 and blunt["limited_by"] == "tip"
               and abs(blunt["lag_px"] - good["lag_px"]) < 0.1, "blunt tip limits by the tip grade, lag unchanged: "
               + show(blunt))
        report(f"{cls} filtered", filtered["raw_ok"] is False and math.isnan(filtered["combined"]),
               f"smoothed after the scan: raw_ratio {filtered['raw_ratio']:.2g}, {filtered['limited_by']}")
    from copilot.samples.silicon_wave import SILICON_WAVE_LOOP, SILICON_WAVE_LOOP_SCALED, silicon_wave_scan
    for tag, loop in (("1", SILICON_WAVE_LOOP), ("scaled", SILICON_WAVE_LOOP_SCALED)):
        d = silicon_wave_scan(1, loop=loop)
        ch = [d[k] for k in ("height_trace", "height_retrace", "error_trace", "error_retrace")]
        off = [ch[0], np.roll(ch[1], -1, 1), ch[2], np.roll(ch[3], -1, 1)]        # plus a 1 px scanner offset
        f, fo, true = fit_error_scale(*ch), fit_error_scale(*off), 1.0 / loop.wave_scale
        q0, q1 = (quality_score(*ch, pixel_size_nm=px, error_scale=g) for g in (1.0, f["error_scale"]))
        seen = np.array([pixel_mean(row) for row in d["ideal"]])           # what a pixel can record at best
        err = metrics.truth(*ch[:2], seen, pixel_size_nm=px)["true_err_ideal_lines_nm"]
        report(f"error scale, wave_scale {tag}", abs(f["error_scale"] / true - 1) < 0.1
               and abs(fo["error_scale"] / true - 1) < 0.1 and abs(q1["within_error_nm"] / err - 1) < 0.1,
               f"true {true:.3f}, fit {f['error_scale']:.3f}, with 1 px offset {fo['error_scale']:.3f} (offset "
               f"{f['offset_px']:+.2f} -> {fo['offset_px']:+.2f} px); within error unscaled {q0['within_error_nm']:.3f}, "
               f"scaled {q1['within_error_nm']:.3f}, true {err:.3f} nm")
    g = [tip_part(TipParams(radius_nm=r), [surface("silicon", False, 5)], px)["tip"] for r in (5.0, 9.0, 10.0, 11.0, 20.0)]
    report("tip grade", g[:3] == [1.0] * 3 and 1 > g[3] > g[4], "radius 5, 9, 10, 11, 20 nm against fresh 10 nm: "
           + ", ".join(f"{v:.3f}" for v in g))
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 0.1, (2, *shape))
    q = quality_score(a, b, pixel_size_nm=px)
    report("heights only, noise", q["raw_ok"] is None and not q["tip_assessed"] and q["combined"] < 0.3, show(q))
    report("heights only, lag not measurable", not q["lag_assessed"] and math.isnan(q["lag_grade"]) and q["mostly_noise"],
           f"two unrelated images: lag grade {q['lag_grade']}, noise grade {q['noise_grade']:.3f}")
    one = surface("silicon", False, 5)
    s = scan_image(one, pixel_size_nm=px, line_rate_hz=2.0, loop=LoopParams(Ki=1200.0), noise=SILICON_NOISE, scan_seed=1)
    q = quality_score(s["height_trace"], s["height_retrace"], pixel_size_nm=px)
    report("heights only, lag measurable", q["lag_assessed"] and 0.5 < q["lag_grade"] < 0.95 and not q["mostly_noise"],
           f"lag grade {q['lag_grade']:.3f}, noise grade {q['noise_grade']:.3f}")
    if fails:
        print(f"FAILED: {', '.join(fails)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(_self_check())
