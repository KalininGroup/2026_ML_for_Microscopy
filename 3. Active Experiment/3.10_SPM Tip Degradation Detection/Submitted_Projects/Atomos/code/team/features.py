"""Tip camera: per-line numbers that change when the AFM tip is damaged.

Contract (agreed in the master plan):
    FEATURE_NAMES                      short names, one per number
    line_features(row_trace, row_retrace, pixel_size_nm) -> np.ndarray
        one float per name; nan means "this line tells us nothing".
Rules: uses only the line it is given; deterministic; fast (aim < 5 ms/line);
never reads sample_category / sample_source / tip_params.

History-based comparisons (e.g. "ghost curve now vs the healthy first lines",
or the across-lines ghost) need earlier lines, so they live in the detector.
ghost_curve() is exported for that purpose.
"""

import numpy as np
from scipy.signal import find_peaks, peak_widths

from evaluation.baseline import apparent_log_radius, combine_channels

FEATURE_NAMES = [
    "log_radius",    # log apparent apex radius (nm): bluntest tip consistent with the sharpest bump; nan if none
    "mismatch",      # log robust spread of trace - retrace
    "roughness",     # log mean |2nd difference| of the levelled line
    "ghost_u",       # max self-similarity of the line's slopes at shifts 2 .. 40 nm/pitch
    "ghost_u_shift", # the shift (pixels) where that maximum sits
    "log_bump_R",    # log 10th percentile of bump radius R = w^2/(4h) (Eryn's T1) on the averaged trace+retrace line, nm; nan if no bump
    "n_bumps",       # number of bumps that passed the prominence test (Eryn's T6, informativeness)
    "lopsided",      # Eryn's T5: prominence-weighted |left-right| width asymmetry of strong bumps, 30% below the top
    "n_strong",      # number of strong bumps used for "lopsided"
]

GHOST_MAX_NM = 40.0    # second apex sits 5-40 nm from the main one (simulator, tips.py)
GHOST_MIN_PX = 2       # skip shifts 0 and 1: a line always matches itself there


def level_line(z):
    """Remove the line's offset, tilt and bow (quadratic fit): background only."""
    z = np.asarray(z, dtype=np.float64)
    x = np.linspace(-1.0, 1.0, z.size)
    return z - np.polyval(np.polyfit(x, z, 2), x)


def ghost_shifts(pixel_size_nm):
    """Pixel shifts searched for a sideways ghost at this pitch."""
    k_max = max(GHOST_MIN_PX, int(np.ceil(GHOST_MAX_NM / float(pixel_size_nm))))
    return np.arange(GHOST_MIN_PX, k_max + 1)


def ghost_curve(line, pixel_size_nm):
    """Normalised self-similarity of the line's slopes at each shift in
    ghost_shifts(): correlation of slope[i] with slope[i + k], scaled so that
    shift 0 would score 1. Returns nan values for a featureless line."""
    slope = np.diff(level_line(line))
    slope -= slope.mean()
    n = slope.size
    power = np.abs(np.fft.rfft(slope, 2 * n)) ** 2     # all shifts at once
    auto = np.fft.irfft(power, 2 * n)[:n]
    shifts = ghost_shifts(pixel_size_nm)
    if auto[0] <= 0:
        return np.full(shifts.size, np.nan)
    return auto[shifts] / auto[0]


def bump_radii(line, pixel_size_nm):
    """Eryn's T1 on one line: apparent tip radius of every clear bump.

    A round tip of radius R draws a bump of prominence h with width
    w = 2*sqrt(R*h) at half its prominence, so R = w^2 / (4h). Steps: subtract
    the median, smooth over 3 pixels, keep bumps with prominence >= P =
    max(5 * noise, 0.3 nm) (0.3 nm = the organisers' visibility threshold),
    measure each width at half prominence (scipy, interpolated), convert to nm.
    Returns an array of R in nm (empty if no bump passes)."""
    z = np.asarray(line, dtype=np.float64)
    z = z - np.median(z)
    noise = 1.4826 * np.median(np.abs(np.diff(z))) / np.sqrt(2.0)
    smooth = np.convolve(z, np.ones(3) / 3.0, mode="same")
    peaks, props = find_peaks(smooth, prominence=max(5.0 * noise, 0.3))
    if peaks.size == 0:
        return np.empty(0)
    prom = props["prominences"]
    widths = peak_widths(smooth, peaks, rel_height=0.5,
                         prominence_data=(prom, props["left_bases"], props["right_bases"]))[0]
    w_nm = widths * float(pixel_size_nm)
    return w_nm ** 2 / (4.0 * prom)


def lopsidedness(row_trace, row_retrace):
    """Eryn's T5 on one line. Average the median-removed trace and retrace
    (parachuting tails sit on opposite sides in the two passes and cancel; a
    lopsided tip keeps the same side in both). Keep strong bumps (prominence
    >= 3P), measure the left and right widths 30% below each top (where a
    merged double-tip copy or debris lump forms a shoulder), and return the
    prominence-weighted mean of |w_left - w_right| / (w_left + w_right) and the
    number of strong bumps. Size only, not sign (neighbouring features make
    single bumps lopsided either way). Differences from Eryn's script: strong =
    3P from this line's own noise (she also uses 30% of the baseline's 95th
    percentile prominence, which needs earlier lines), and pooling over recent
    lines is left to the detector / fingerprint."""
    t = np.asarray(row_trace, dtype=np.float64)
    r = np.asarray(row_retrace, dtype=np.float64)
    z = 0.5 * ((t - np.median(t)) + (r - np.median(r)))
    noise = 1.4826 * np.median(np.abs(np.diff(z))) / np.sqrt(2.0)
    smooth = np.convolve(z, np.ones(3) / 3.0, mode="same")
    peaks, props = find_peaks(smooth, prominence=3.0 * max(5.0 * noise, 0.3))
    if peaks.size == 0:
        return np.nan, 0
    prom = props["prominences"]
    _, _, left, right = peak_widths(smooth, peaks, rel_height=0.3,
                                    prominence_data=(prom, props["left_bases"], props["right_bases"]))
    w_left, w_right = peaks - left, right - peaks
    total = w_left + w_right
    ok = total > 0
    if not ok.any():
        return np.nan, 0
    a = np.abs(w_left[ok] - w_right[ok]) / total[ok]
    return float(np.sum(a * prom[ok]) / np.sum(prom[ok])), int(ok.sum())


def line_features(row_trace, row_retrace, pixel_size_nm):
    t = np.asarray(row_trace, dtype=np.float64)
    r = np.asarray(row_retrace, dtype=np.float64)
    out = np.full(len(FEATURE_NAMES), np.nan)
    if not (np.isfinite(t).all() and np.isfinite(r).all()) or t.size < 16:
        return out

    # 1. apparent tip radius (the organisers' baseline measure, per line)
    out[0] = apparent_log_radius(t, r, pixel_size_nm)

    # 2. trace/retrace mismatch (median absolute deviation of the difference)
    d = t - r
    out[1] = np.log(np.median(np.abs(d - np.median(d))) + 1e-6)

    # 3. roughness of the parachuting-free line (pointwise min of the channels)
    line, _ = combine_channels(t, r)
    out[2] = np.log(np.mean(np.abs(np.diff(level_line(line), n=2))) + 1e-6)

    # 4-5. sideways ghost: best self-match away from shift 0
    curve = ghost_curve(line, pixel_size_nm)
    if np.isfinite(curve).all():
        best = int(np.argmax(curve))
        out[3] = curve[best]
        out[4] = ghost_shifts(pixel_size_nm)[best]

    # 6-7. Eryn's T1 bump radius and bump count, on the AVERAGE of trace and
    # retrace: parachuting tails sit on opposite sides in the two passes and
    # cancel, and noise peaks shrink (more damaged scans rise than with the
    # min-of-both line: 24/28/11/25 vs 21/25/9/19 of the visible blunting/
    # fracture/double/debris scans, all 200 scans tested, 17 Dec).
    averaged = 0.5 * ((t - np.median(t)) + (r - np.median(r)))
    radii = bump_radii(averaged, pixel_size_nm)
    out[6] = radii.size
    if radii.size:
        out[5] = np.log(max(np.percentile(radii, 10), 1e-3))

    # 8-9. Eryn's T5 lopsidedness (trace and retrace averaged)
    out[7], out[8] = lopsidedness(t, r)
    return out
