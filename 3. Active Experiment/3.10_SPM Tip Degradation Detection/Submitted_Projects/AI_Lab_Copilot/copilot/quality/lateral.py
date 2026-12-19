"""Error budget in lateral size: which detail of one scan is limited by what? Sizes are in nm along the scan line, from one bump to the next (one period).

    lateral_limits(height_trace, height_retrace, error_trace, error_retrace, pixel_size_nm=..., error_scale=...)      # noise, feedback, both
    tip_limit(height_trace, height_retrace, pixel_size_nm)                          # largest tip radius the image allows, and the size it would limit

From height to size. At every size the structure of the surface has some height, and so has each error. Slow feedback follows wide bumps and flattens narrow
ones, so its error grows against the structure as detail gets finer. (Not because wide structure is the tallest: in the 40 silicon scans the structure is tallest at
widths of about 15 to 25 nm.) The limit is the size at which the mean square error reaches LIMIT = half of the mean square structure (error height 0.7 of the structure height). For
the feedback this is the usual -3 dB bandwidth of a first-order loop. Each error is taken alone, then noise and feedback together. The spectra are those of
`metrics` (forward against backward pass, error signal). Structure coarser than MAX_NM is left out: there slow line wander counts as noise.

Not the same as `repeat.trusted_nm`. That is the size down to which a second scan shows the same again: it knows the noise only, because slow feedback
repeats its error.

Checked against the truth on simulated rough silicon (72 scans, three loop models, gain x 0.5 to 3, noise x 0.35 to 2): estimate over truth, median per model:
noise 1.00, feedback 0.85 to 0.98, both 0.88 to 0.98; single scans 0.74 to 1.19. So it tends to read a little too fine.

Tip. An image made with a tip of radius R does not change when it is opened (eroded and dilated) with that tip or a sharper one. A real scan also changes by
its noise, so each candidate radius is compared with an image that this tip could have made plus the noise of this scan (half the difference of the passes,
shifted). A radius is excluded if the scan changes EXCLUDE times as much, and every larger one too. The smallest excluded radius is an upper bound; a sharper tip cannot be told
apart, because on a flat sample only the last half nanometre of the tip touches. 960 simulated scans of rough silicon on seeds not used for the rule (tips 5 to
85 nm): no bound below the true radius. Only for pixels up to 2.5 nm and structure below 1 nm rms, nothing else was tested.
The size this worst tip would limit is computed on the cleaned image in place of the unknown surface; that read up to 1.34 times too fine on silicon with a
correlation length of 3.7 nm or more, so it is multiplied by TIP_MARGIN. On surfaces finer than that (2.5 nm) it does not hold.

Self-check: conda run -n microhack python -m copilot.quality.lateral"""
from __future__ import annotations

import math
import sys

import numpy as np

from copilot.quality import metrics

__all__ = ["lateral_limits", "tip_limit", "MAX_NM", "LIMIT"]

LIMIT, MAX_NM = 0.5, 200.0
RADII_NM = (40.0, 60.0, 80.0, 120.0)        # below 40 nm single pixels of 2 nm decide, the test was wrong there
EXCLUDE, TIP_MARGIN = 2.5, 1.35


def _size(error, structure, n: int, px: float) -> float:
    """Coarsest size where sum(error) / sum(structure) per band (16, log-spaced) reaches LIMIT; 2 pixels if never, MAX_NM if at once."""
    j = np.arange(1, len(error) + 1)
    keep = n * px / j <= MAX_NM
    j, a, b = j[keep], np.asarray(error)[keep], np.asarray(structure)[keep]
    if j.size < 4 or not (np.isfinite(a).all() and np.isfinite(b).all()) or not b.sum() > 0:
        return math.nan
    edge = np.unique(np.round(np.geomspace(j[0], j[-1] + 1, 17)).astype(int)) - j[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.nan_to_num(np.add.reduceat(a, edge[:-1]) / np.add.reduceat(b, edge[:-1]), nan=np.inf)
    hit = np.flatnonzero(ratio >= LIMIT)
    if not hit.size:
        return 2.0 * px
    i = int(hit[0])
    if i == 0:
        return MAX_NM
    at = [float(np.log(j[x:y]).mean()) for x, y in zip(edge[i - 1:], edge[i:i + 2])]
    low, high = max(ratio[i - 1], 1e-12), ratio[i]
    t = math.log(LIMIT / low) / math.log(high / low) if math.isfinite(high) else 1.0
    return n * px / math.exp(at[0] + t * (at[1] - at[0]))


def lateral_limits(height_trace, height_retrace, error_trace=None, error_retrace=None, *, pixel_size_nm: float, error_scale: float = 1.0, edge_px: int = 8) -> dict:
    """noise_nm, feedback_nm, both_nm: size limited by each alone and by both. finest_nm: two pixels, the finest value possible ("at most")."""
    have = error_trace is not None and error_retrace is not None
    err = [error_scale * np.asarray(e, dtype=float) for e in (error_trace, error_retrace)] if have else [None, None]
    _, s = metrics._core(height_trace, height_retrace, *err, pixel_size_nm, edge_px)
    out = {"noise_nm": math.nan, "feedback_nm": math.nan, "both_nm": math.nan, "finest_nm": 2.0 * pixel_size_nm}
    if s is None:
        return out
    n, (lag, structure) = s["T"].shape[1], (s["Trk"], s["S_true"]) if have else (s["Trk_h"], s["S_true_h"])
    for key, error in (("noise_nm", s["N"]), ("feedback_nm", lag), ("both_nm", s["N"] + lag)):
        out[key] = _size(error, structure, n, pixel_size_nm)
    return out


def _opened(image, radius_nm: float, px: float):
    from copilot.contracts import TipParams
    from copilot.sim.dilate import dilate_tips
    tip = TipParams(radius_nm=radius_nm)                                           # symmetric, so erosion = - dilation of the negative
    return dilate_tips(-dilate_tips(-image, tip, px), tip, px)


def tip_limit(height_trace, height_retrace, pixel_size_nm: float, *, edge_px: int = 8) -> dict:
    """radius_nm: the tip is not blunter than this (inf: no bound found). size_nm: a tip this blunt would limit the detail to about this size at most."""
    from scipy.ndimage import gaussian_filter

    from copilot.contracts import TipParams
    from copilot.quality.repeat import _turn, combine, level, pass_phase
    from copilot.sim.dilate import dilate_tips

    px, inner = pixel_size_nm, (slice(12, -12), slice(12, -12))
    phase = pass_phase(height_trace, height_retrace)
    a, b = (_turn(level(z), phase, part)[:, edge_px:-edge_px] for z, part in ((height_trace, -0.5), (height_retrace, 0.5)))
    noise = (a - b) / 2
    noise = np.roll(noise - np.median(noise, axis=1, keepdims=True), (noise.shape[0] // 3, noise.shape[1] // 3), (0, 1))
    image, radius = gaussian_filter((a + b) / 2, 1.0), math.inf

    def change(z, r):
        return float((z - _opened(z, r, px))[inner].std())
    for r in RADII_NM[::-1]:
        if not change(image, r) > EXCLUDE * change(gaussian_filter(_opened(image, r, px) + noise, 1.0), r):
            break
        radius = r
    if math.isinf(radius):
        return {"radius_nm": radius, "size_nm": math.nan}
    surface = gaussian_filter(combine(height_trace, height_retrace, phase), 0.7)[:, edge_px:-edge_px]
    window = metrics._hann(surface.shape[1])
    error, structure = (metrics._power(metrics._line_fft(z - z.mean(axis=1, keepdims=True), window)) for z in
                        (dilate_tips(surface, TipParams(radius_nm=radius), px) - surface, surface))
    return {"radius_nm": radius, "size_nm": TIP_MARGIN * _size(error, structure, surface.shape[1], px)}


def _self_check() -> int:
    from dataclasses import replace

    from copilot.contracts import TipParams
    from copilot.samples.silicon import SILICON_LOOP, SILICON_NOISE, silicon_scan
    from copilot.sim.afm_sim import NOISE_OFF, pixel_mean

    ok, px, keys = True, 2.0, ("height_trace", "height_retrace", "error_trace", "error_retrace")

    def report(name: str, good: bool, text: str) -> None:
        nonlocal ok
        ok &= bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {name}: {text}", flush=True)

    for gain, loud in ((1.0, 1.0), (0.5, 1.0), (2.5, 2.0)):
        loop, noise = replace(SILICON_LOOP, Ki=SILICON_LOOP.Ki * gain), replace(SILICON_NOISE, sensor_pm_rthz=SILICON_NOISE.sensor_pm_rthz * loud)
        s, quiet = (silicon_scan(21, loop=loop, noise=x) for x in (noise, NOISE_OFF))
        got = lateral_limits(*(s[k] for k in keys), pixel_size_nm=px)
        h = pixel_mean(np.asarray(s["ideal"], float))[:, 8:-8]
        window = metrics._hann(h.shape[1])
        power = lambda z: metrics._power(metrics._line_fft(z, window))                            # noqa: E731
        true = {"noise_nm": sum(power((s[k] - quiet[k])[:, 8:-8]) for k in keys[:2]) / 2, "feedback_nm": sum(power(quiet[k][:, 8:-8] - h) for k in keys[:2]) / 2,
                "both_nm": sum(power(s[k][:, 8:-8] - h) for k in keys[:2]) / 2}
        true = {k: _size(v, power(h), h.shape[1], px) for k, v in true.items()}
        report(f"gain x {gain}, noise x {loud}", all(abs(got[k] / v - 1) < 0.25 for k, v in true.items()),
               ", ".join(f"{k[:-3]} {got[k]:.1f} (true {v:.1f})" for k, v in true.items()) + " nm")
        low = lateral_limits(s[keys[0]], s[keys[1]], pixel_size_nm=px)
        report("   heights alone", abs(low["both_nm"] / true["both_nm"] - 1) < 0.25, f"both {low['both_nm']:.1f} nm")
    for r in (5.0, 50.0):
        s = silicon_scan(22, tip=TipParams(radius_nm=r))
        t = tip_limit(s[keys[0]], s[keys[1]], px)
        report(f"tip {r:g} nm", t["radius_nm"] >= r and (r > 10 or t["radius_nm"] <= 60), f"not blunter than {t['radius_nm']:g} nm, size at most {t['size_nm']:.1f} nm")
    print("all checks passed" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(_self_check())
