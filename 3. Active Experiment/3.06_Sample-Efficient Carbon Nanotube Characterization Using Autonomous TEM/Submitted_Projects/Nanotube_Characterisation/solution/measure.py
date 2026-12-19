"""Image-only paired-wall measurements in a calibrated microscope frame."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter, gaussian_filter1d, map_coordinates, rotate
from scipy.signal import find_peaks

from physics import DEFAULT_VISIBILITY_MODEL


@dataclass(frozen=True)
class Tube:
    diameter_nm: float  # apparent fringe spacing (raw detector output)
    visible_length_nm: float
    length_censored: bool
    confidence: float
    x_px: float
    y_px: float
    angle_deg: float
    # Physics layer (defaults keep legacy construction working):
    apparent_diameter_nm: float = 0.0
    physics_diameter_nm: float = 0.0
    ctf_correction_nm: float = 0.0
    detection_probability: float = 0.0
    pixel_nm: float = 0.0
    magnification: float = 0.0
    defocus_nm: float = 0.0
    exposure_s: float = 0.0
    # Literature protocol fields (all default to the legacy detector's values):
    inner_diameter_nm: float = 0.0
    outer_minima_diameter_nm: float = 0.0
    fft_diameter_nm: float = 0.0
    background_ratio: float = 0.0
    straight: bool = False
    suspended: bool = False
    fft_ok: bool = False
    protocol: bool = False


def _optics_value(optics, name, default=0.0):
    if optics is None:
        return default
    if isinstance(optics, dict):
        return optics.get(name, default)
    return getattr(optics, name, default)


def measure(image, pixel_nm, bright=False, optics=None, physics=None):
    """Find persistent parallel fringes. Return projected visible lengths and apparent outer diameters."""
    image = np.asarray(image, dtype=float)
    if image.ndim != 2 or not (np.isfinite(pixel_nm) and pixel_nm > 0):
        raise ValueError("expected a 2D image and a positive pixel size in nm")
    if min(image.shape) < 32 or not np.isfinite(image).all():
        return []
    image = -image if not bright else image
    image -= np.median(image)
    noise = np.median(np.abs(np.diff(image, axis=1))) / 0.954
    if noise <= 0:
        return []
    image /= noise
    image = np.clip(image, -8, 8)
    h, w = image.shape
    cy, cx = (h - 1) / 2, (w - 1) / 2
    # Crop the rotation to the original detector. Rotate a support mask the same way.
    mask = np.ones_like(image)
    margin = max(3, round(0.7 / pixel_nm))
    width_lo = max(3, int(np.ceil(0.55 / pixel_nm)))
    width_hi = min(h // 2, int(32 / pixel_nm))
    if width_lo > width_hi:
        return []
    lengths = sorted({min(w - 2 * margin, max(24, int(nm / pixel_nm))) for nm in (12, 24, 42)})
    candidates = []
    for angle in range(0, 180, 5):
        a = np.deg2rad(angle)
        rr = rotate(image, angle, reshape=False, order=1, prefilter=False)
        valid = rotate(mask, angle, reshape=False, order=0, prefilter=False) > 0
        # Contrast at a wall, suppressing slow intensity variation and residual pixel noise.
        fine = gaussian_filter1d(rr, 0.7, axis=0)
        feature = fine - gaussian_filter1d(rr, max(2, 0.8 / pixel_nm), axis=0)
        for span in lengths:
            step = max(8, span // 2)
            for x0 in range(margin, w - margin - span + 1, step):
                x1 = x0 + span
                counts = valid[:, x0:x1].sum(axis=1)
                ok = counts == span
                profile = feature[:, x0:x1].mean(axis=1)
                usable = profile[ok]
                if len(usable) < 16:
                    continue
                floor = max(0.30 / np.sqrt(span), 1.4826 * np.median(np.abs(usable - np.median(usable))))
                peaks, props = find_peaks(profile, prominence=2.7 * floor, distance=2)
                peaks = peaks[np.argsort(props["prominences"])[-14:]]
                peaks = sorted(y for y in peaks if margin <= y < h - margin and ok[y])
                for i, lo in enumerate(peaks):
                    for hi in peaks[i + 1:i + 4]:
                        distance = hi - lo
                        if not width_lo <= distance <= width_hi or not ok[lo:hi + 1].all():
                            continue
                        border = max(2, min(distance // 3, 5))
                        if lo < border or hi + border >= h:
                            continue
                        if not ok[lo - border:hi + border + 1].all():
                            continue
                        middle = fine[lo + distance // 3:hi - distance // 3 + 1].mean(axis=0)
                        upper = fine[lo] - 0.5 * (fine[lo - border:lo].mean(axis=0) + middle)
                        lower = fine[hi] - 0.5 * (fine[hi + 1:hi + border + 1].mean(axis=0) + middle)
                        wall = np.array([upper, lower])
                        signal = wall[:, x0:x1].mean(axis=1)
                        if signal.min() < 3.2 * floor or signal.min() < 0.33 * signal.max():
                            continue
                        split = np.array([part.mean(axis=1) for part in np.array_split(wall[:, x0:x1], 3, axis=1)])
                        stability = np.min(split, axis=0) / signal
                        if stability.min() < 0.22:
                            continue
                        # Extend from the matched segment until either wall fades or touches the image edge.
                        smooth = gaussian_filter1d(wall, max(2, min(span / 10, 1.0 / pixel_nm)), axis=1)
                        present = (smooth > (0.5 * signal[:, None])).all(axis=0)
                        support = valid[lo - border:hi + border + 1].all(axis=0)
                        present &= support
                        seed = x0 + int(np.argmax(smooth[:, x0:x1].min(axis=0)))
                        if not present[seed]:
                            continue
                        left, right = seed, seed + 1
                        while left > 0 and present[left - 1]:
                            left -= 1
                        while right < w and present[right]:
                            right += 1
                        if min(right, x1) - max(left, x0) < 0.60 * span:
                            continue
                        y, x = (lo + hi) / 2 - cy, (left + right - 1) / 2 - cx
                        ox, oy = x * np.cos(a) - y * np.sin(a) + cx, x * np.sin(a) + y * np.cos(a) + cy
                        strength = signal.min() / floor
                        score = strength * np.sqrt(span) * min(1.0, stability.min() + 0.2)
                        confidence = float(np.clip((strength - 2) / 7, 0.1, 1.0))
                        # Parabolic peak interpolation removes most of the integer pixel bias.
                        def vertex(j):
                            l, c, r = profile[j - 1:j + 2]
                            return j + np.clip(0.5 * (l - r) / min(-1e-9, l - 2 * c + r), -0.5, 0.5)
                        apparent = float((vertex(hi) - vertex(lo)) * pixel_nm)
                        defocus_nm = float(_optics_value(optics, "defocus_nm", 0.0))
                        if physics is not None:
                            physics_d = float(physics.physical_diameter(apparent, defocus_nm))
                        else:
                            physics_d = apparent
                        exposure_kwargs = _optics_value(optics, "exposure_s", None)
                        detection_p = (DEFAULT_VISIBILITY_MODEL.probability(
                            physics_d, float(pixel_nm), exposure_kwargs)
                            if optics is not None else 0.0)
                        tube = Tube(
                            apparent,
                            (right - left) * pixel_nm,
                            bool(left == 0 or right == w or not support[left - 1] or not support[right]),
                            confidence, float(ox), float(oy), float(angle),
                            apparent_diameter_nm=apparent,
                            physics_diameter_nm=physics_d,
                            ctf_correction_nm=float(physics_d - apparent),
                            detection_probability=float(detection_p),
                            pixel_nm=float(pixel_nm),
                            magnification=float(_optics_value(optics, "magnification", 0.0)),
                            defocus_nm=defocus_nm,
                            exposure_s=float(exposure_kwargs or 0.0),
                        )
                        if confidence >= 0.48 and tube.visible_length_nm >= 8.0:
                            candidates.append((score, tube))
    selected = []
    for _, tube in sorted(candidates, key=lambda item: -item[0]):
        if all(not overlaps(tube, other, pixel_nm) for other in selected):
            selected.append(tube)
        if len(selected) == 6:
            break
    return selected


def overlaps(tube, other, pixel_nm):
    delta = abs(tube.angle_deg - other.angle_deg)
    if min(delta, 180 - delta) > 17:
        return False
    a = np.deg2rad(other.angle_deg)
    x, y = tube.x_px - other.x_px, tube.y_px - other.y_px
    transverse = abs(x * np.sin(a) - y * np.cos(a)) * pixel_nm
    longitudinal = abs(x * np.cos(a) + y * np.sin(a)) * pixel_nm
    return (transverse < max(1.1, 0.65 * max(tube.diameter_nm, other.diameter_nm))
            and longitudinal < (tube.visible_length_nm + other.visible_length_nm) / 2 + 6)


# ---------------------------------------------------------------------------
# Literature protocol: inner/outer wall measurement with quality checks
# ---------------------------------------------------------------------------

def _parabolic_vertex(profile, j):
    if j <= 0 or j >= len(profile) - 1:
        return float(j)
    l, c, r = float(profile[j - 1]), float(profile[j]), float(profile[j + 1])
    den = l - 2.0 * c + r
    if den >= 0:
        return float(j)
    return float(j + np.clip(0.5 * (l - r) / den, -0.5, 0.5))


def _flat_noise(values):
    d = np.diff(values)
    if len(d) == 0:
        return 0.0
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2.0))


def _autocorr_spacing_nm(values, pixel_nm, min_lag_nm=0.4, max_lag_nm=16.0):
    """Dominant repeat distance from the FFT autocorrelation of a profile."""
    x = np.asarray(values, float)
    if len(x) < 8:
        return float("nan")
    x = x - np.mean(x)
    x = x * np.hanning(len(x))
    nfft = 1 << int(np.ceil(np.log2(max(16, len(x) * 16))))
    spectrum = np.fft.rfft(x, nfft)
    ac = np.fft.irfft(spectrum * np.conj(spectrum), nfft)[:len(x)]
    if ac[0] <= 0:
        return float("nan")
    ac = ac / ac[0]
    lo = max(1, int(np.floor(min_lag_nm / pixel_nm)))
    hi = min(len(x) - 2, int(np.floor(max_lag_nm / pixel_nm)))
    if hi <= lo:
        return float("nan")
    j = int(np.argmax(ac[lo:hi + 1])) + lo
    if j <= lo or j >= hi:
        return float("nan")
    if not (ac[j] >= ac[j - 1] and ac[j] >= ac[j + 1]):
        return float("nan")
    return float(_parabolic_vertex(ac, j) * pixel_nm)


def measure_profile(values, pixel_nm, left_hint_px=None, right_hint_px=None,
                    min_diameter_nm=0.5, max_diameter_nm=16.0,
                    outer_search_nm=None, check_fft=True):
    """Measure inner and outer diameters from one transverse (inverted) profile.

    ``values`` is the brightness profile across the tube with dark regions
    positive (the negated image).  The wall bands are located as the two
    strongest dark minima; their centre-to-centre spacing is the inner
    diameter.  The outer diameter is the spacing between the outer edges of
    those wall bands, at the steepest rise into the bright Fresnel fringe
    outside each wall.  Also records the next dark minima outside the walls
    ("outermost minima") when both walls have one, and an FFT autocorrelation
    cross-check of the wall-to-wall repeat distance.
    """
    p = np.asarray(values, dtype=float)
    if p.ndim != 1 or len(p) < 8 or not np.isfinite(p).all():
        return None
    p = p - np.median(p)
    sigma_px = max(0.6, min(1.5, 0.10 / float(pixel_nm)))
    s = gaussian_filter1d(p, sigma_px, mode="nearest")
    noise = max(_flat_noise(s), 1e-9)
    min_sep_px = max(2, int(round(0.25 / pixel_nm)))
    peaks, props = find_peaks(s, prominence=2.5 * noise, distance=min_sep_px)
    if len(peaks) < 2:
        return None
    prominences = props["prominences"]
    min_px = int(round(min_diameter_nm / pixel_nm))
    max_px = int(round(max_diameter_nm / pixel_nm))

    def best_near(hint, window_px):
        if hint is None:
            return None
        candidates = [k for k, j in enumerate(peaks) if abs(j - hint) <= window_px]
        if not candidates:
            return None
        k = max(candidates, key=lambda k: prominences[k])
        return int(peaks[k]), float(prominences[k])

    left = right = None
    if left_hint_px is not None and right_hint_px is not None:
        sep = abs(right_hint_px - left_hint_px)
        # The search window must not be wide enough to jump onto the opposite
        # wall when the two walls are close (thin SWCNTs at high magnification).
        window_px = max(1.5, min(max(1.5 / pixel_nm, 0.22 * sep), 0.45 * sep))
        left = best_near(left_hint_px, window_px)
        right = best_near(right_hint_px, window_px)
        if left is not None and right is not None and left[0] >= right[0]:
            left = right = None
    if left is None or right is None:
        best = None
        for a in range(len(peaks)):
            for b in range(a + 1, len(peaks)):
                sep = peaks[b] - peaks[a]
                if min_px <= sep <= max_px:
                    score = prominences[a] + prominences[b]
                    if best is None or score > best[0]:
                        best = (score, a, b)
        if best is None:
            return None
        _, a, b = best
        left = (int(peaks[a]), float(prominences[a]))
        right = (int(peaks[b]), float(prominences[b]))
    jl, pl = left
    jr, pr = right
    if jr <= jl:
        return None
    vl = _parabolic_vertex(s, jl)
    vr = _parabolic_vertex(s, jr)
    inner_d = float((vr - vl) * pixel_nm)
    if not (min_diameter_nm <= inner_d <= max_diameter_nm):
        return None
    wall_prom = float(min(pl, pr))
    if wall_prom < 4.0 * noise:
        return None

    span_nm = max(2.0, 0.15 * inner_d + 1.8) if outer_search_nm is None else float(outer_search_nm)
    search_px = max(2, int(round(span_nm / pixel_nm)))
    grad = np.gradient(s)
    fringe_margin = max(1, int(round(0.8 / pixel_nm)))
    r0 = min(len(s) - 2, jr + 1)
    r1 = min(len(s) - 1 - fringe_margin, jr + search_px)
    if r1 <= r0:
        return None
    j_fr_r = r0 + int(np.argmin(s[r0:r1 + 1]))
    # The outer edge is the steepest descent into the bright fringe, searched
    # on the wall side of the fringe minimum only (thick tubes can have a dark
    # outer-wall shoulder whose inner flank is steeper).
    edge_window_px = max(1, int(round(0.8 / pixel_nm)))
    a_r = max(jr + 1, j_fr_r - edge_window_px)
    if j_fr_r > a_r:
        e_r = a_r + int(np.argmin(grad[a_r:j_fr_r + 1]))
    elif j_fr_r > jr + 1:
        e_r = jr + int(np.argmin(grad[jr:j_fr_r + 1]))
    else:
        e_r = jr + int(np.argmin(grad[jr:r1 + 1]))
    e_r = _parabolic_vertex(-grad, int(e_r)) if 0 < e_r < len(grad) - 1 else float(e_r)
    l1 = max(0, jl - 1)
    l0 = max(1 + fringe_margin, jl - search_px)
    if l1 <= l0:
        return None
    j_fr_l = l0 + int(np.argmin(s[l0:l1 + 1]))
    b_l = min(jl - 1, j_fr_l + edge_window_px)
    if b_l > j_fr_l:
        e_l = j_fr_l + int(np.argmax(grad[j_fr_l:b_l + 1]))
    elif j_fr_l < jl - 1:
        e_l = j_fr_l + int(np.argmax(grad[j_fr_l:jl + 1]))
    else:
        e_l = l0 + int(np.argmax(grad[l0:jl + 1]))
    e_l = _parabolic_vertex(grad, int(e_l)) if 0 < e_l < len(grad) - 1 else float(e_l)
    outer_d = float((e_r - e_l) * pixel_nm)
    if not (inner_d - 0.25 <= outer_d <= max_diameter_nm + 2.5):
        return None

    # Next dark minima outside the bright fringe ("outermost minima" reading).
    outer_minima = []
    for side in ("left", "right"):
        if side == "right":
            a = min(len(s) - 2, j_fr_r + 1)
            b = min(len(s) - 2, j_fr_r + int(round(3.5 / pixel_nm)))
        else:
            b = max(1, j_fr_l - 1)
            a = max(1, j_fr_l - int(round(3.5 / pixel_nm)))
        if b - a < 2:
            outer_minima.append(None)
            continue
        sub = s[a:b + 1]
        pks, prp = find_peaks(sub, prominence=max(2.5 * noise, 0.10 * wall_prom))
        if len(pks) == 0:
            outer_minima.append(None)
        else:
            k = int(pks[np.argmax(prp["prominences"])])
            outer_minima.append(float((a + _parabolic_vertex(sub, k)) * pixel_nm))
    outer_minima_d = (float(outer_minima[1] - outer_minima[0])
                      if outer_minima[0] is not None and outer_minima[1] is not None else 0.0)

    # FFT cross-check of the wall-to-wall spacing on a window around the walls.
    if check_fft:
        margin_px = int(round(max(1.2, 0.22 * inner_d) / pixel_nm))
        w0 = max(0, int(np.floor(vl)) - margin_px)
        w1 = min(len(p), int(np.ceil(vr)) + margin_px + 1)
        window = p[w0:w1]
        fft_d = _autocorr_spacing_nm(window, pixel_nm,
                                     min_lag_nm=max(0.4, 0.55 * inner_d),
                                     max_lag_nm=min(max_diameter_nm, 1.6 * inner_d))
        fft_ok = bool(np.isfinite(fft_d) and abs(fft_d - inner_d) <= max(0.35, 0.18 * inner_d))
    else:
        fft_d = float("nan")
        fft_ok = False
    return {
        "left_px": float(vl), "right_px": float(vr),
        "left_edge_px": float(e_l), "right_edge_px": float(e_r),
        "inner_diameter_nm": inner_d, "outer_diameter_nm": outer_d,
        "inner_prominence_nm_sigma": wall_prom / noise,
        "outer_minima_diameter_nm": outer_minima_d,
        "fft_diameter_nm": float(fft_d) if np.isfinite(fft_d) else 0.0,
        "fft_ok": fft_ok,
        "fringe_dip_right": float(s[jr] - s[j_fr_r]),
        "fringe_dip_left": float(s[jl] - s[j_fr_l]),
    }


def _robust_variance(values):
    if len(values) == 0:
        return 0.0
    med = np.median(values)
    return float((1.4826 * np.median(np.abs(values - med))) ** 2)


_TEXTURE_BASELINES = {}

# Reference raw texture ratios measured on clean vacuum/hole frames in the
# tem_sim simulator at 80 kV (85k, 120k, 170k magnification).
_TEXTURE_HOLE_REFERENCE = [
    (0.117647, 0.2139),
    (0.166667, 0.6033),
    (0.235294, 8.3245),
]


def _texture_hole_reference(pixel_nm):
    px = float(pixel_nm)
    if px <= 0:
        return 1.0
    pts = sorted(_TEXTURE_HOLE_REFERENCE)
    if px <= pts[0][0]:
        x = np.log(px / pts[0][0] + 1e-12)
        slope = (np.log(pts[1][1]) - np.log(pts[0][1])) / (np.log(pts[1][0]) - np.log(pts[0][0]))
        return float(pts[0][1] * np.exp(slope * (np.log(px) - np.log(pts[0][0]))))
    if px >= pts[-1][0]:
        slope = (np.log(pts[-1][1]) - np.log(pts[-2][1])) / (np.log(pts[-1][0]) - np.log(pts[-2][0]))
        return float(pts[-1][1] * np.exp(slope * (np.log(px) - np.log(pts[-1][0]))))
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if x0 <= px <= x1:
            t = (np.log(px) - np.log(x0)) / (np.log(x1) - np.log(x0))
            return float(np.exp(np.log(y0) + t * (np.log(y1) - np.log(y0))))
    return 1.0


def _texture_ratio_raw(arr, pixel_nm, mask=None):
    """Background texture energy in the carbon-film band relative to shot noise."""
    arr = np.asarray(arr, dtype=float)
    if arr.ndim != 2 or min(arr.shape) < 32 or not (pixel_nm and pixel_nm > 0):
        return 0.0
    if mask is None:
        mask = np.ones_like(arr, dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool) & np.isfinite(arr)
    if mask.sum() < 64:
        return 0.0
    x = arr - np.median(arr[mask])
    mf = mask.astype(float)

    def smooth_at(sigma_nm):
        s = max(1e-3, float(sigma_nm) / float(pixel_nm))
        num = gaussian_filter(x * mf, s, mode="constant")
        den = gaussian_filter(mf, s, mode="constant")
        return num / np.maximum(den, 1e-9)

    # Carbon-film speckle band (q ~ 0.5-1.4 /nm) and a high-q reference
    # band (q > ~1.6 /nm, mostly detector shot noise).
    band_signal = smooth_at(0.11) - smooth_at(0.32)
    band_high = x - smooth_at(0.10)
    eroded = binary_erosion(mask, iterations=max(1, int(round(1.5 / pixel_nm))))
    core = eroded if eroded.sum() >= 200 else mask
    var_high = _robust_variance(band_high[core])
    if var_high <= 0:
        return 0.0
    return float(_robust_variance(band_signal[core]) / var_high)


def background_texture_score(image, pixel_nm, mask=None):
    """Dimensionless excess background texture (positive means film-like).

    Normalises the band ratio by the same ratio measured on deterministic
    white noise at this pixel size, so the score is comparable across
    magnifications.  Clean vacuum/hole background has score near zero;
    amorphous support film adds correlated contrast in the 0.5-1.4 /nm band.
    """
    arr = np.asarray(image, dtype=float)
    if arr.ndim != 2 or min(arr.shape) < 32 or not (pixel_nm and pixel_nm > 0):
        return 0.0
    baseline = _texture_hole_reference(pixel_nm)
    if baseline <= 0:
        return 0.0
    return float(_texture_ratio_raw(arr, pixel_nm, mask) / baseline - 1.0)


# Background texture score above which a frame is flagged as supported by film.
SUSPENDED_TEXTURE_THRESHOLD = 0.020


def is_suspended(image, pixel_nm, mask=None, threshold=SUSPENDED_TEXTURE_THRESHOLD):
    """Return (suspended, background_texture_score)."""
    score = background_texture_score(image, pixel_nm, mask)
    return bool(score <= threshold), score


def _straightness_check(rr, x0, x1, match, pixel_nm, min_diameter_nm, max_diameter_nm):
    """Check that both walls run straight across the matched segment.

    The segment is split into three longitudinal blocks; each block is
    measured again with the full-segment wall positions as hints.  A straight
    tube keeps the same inner/outer diameters and wall centre in every block.
    """
    columns = np.arange(x0, x1)
    if len(columns) < 6:
        return False
    inner = float(match["inner_diameter_nm"])
    outer = float(match["outer_diameter_nm"])
    tol_inner = max(0.35, 0.15 * inner)
    tol_outer = max(0.45, 0.18 * outer)
    tol_center = max(0.35, 0.10 * outer)
    center0 = 0.5 * (match["left_px"] + match["right_px"]) * pixel_nm
    blocks = []
    for cols in np.array_split(columns, 3):
        profile = rr[:, cols].mean(axis=1)
        sub = measure_profile(
            profile, pixel_nm,
            left_hint_px=match["left_px"], right_hint_px=match["right_px"],
            min_diameter_nm=min_diameter_nm, max_diameter_nm=max_diameter_nm,
            check_fft=False)
        if sub is None:
            return False
        if (abs(sub["inner_diameter_nm"] - inner) > tol_inner
                or abs(sub["outer_diameter_nm"] - outer) > tol_outer
                or abs(0.5 * (sub["left_px"] + sub["right_px"]) * pixel_nm - center0) > tol_center):
            return False
        blocks.append(sub)
    return len(blocks) == 3


def measure_protocol(image, pixel_nm, bright=False, optics=None, physics=None, *,
                     min_diameter_nm=0.5, max_diameter_nm=32.0,
                     require_straight=True, require_fft=False,
                     require_suspended=False, min_confidence=0.20,
                     min_length_nm=8.0):
    """Literature-protocol CNT diameter detector.

    Measures the distance between the two innermost dark wall minima (inner
    tube diameter) and between the outer edges of the wall contrast next to
    the bright Fresnel fringes / outermost dark minima (outer tube diameter).
    Each detection is checked for a straight, uniform wall pair along its
    length, cross-checked by FFT autocorrelation of the wall spacing, and
    flagged for suspended-over-hole background (clean vacuum texture rather
    than amorphous support film).  ``Tube.diameter_nm`` reports the outer
    diameter; both diameters and all quality flags are stored on the Tube.
    """
    image = np.asarray(image, dtype=float)
    if image.ndim != 2 or not (np.isfinite(pixel_nm) and pixel_nm > 0):
        raise ValueError("expected a 2D image and a positive pixel size in nm")
    if min(image.shape) < 32 or not np.isfinite(image).all():
        return []
    dark = -image if not bright else image
    dark = dark - np.median(dark)
    noise = np.median(np.abs(np.diff(dark, axis=1))) / 0.954
    if noise <= 0:
        return []
    dark = np.clip(dark / noise, -8.0, 8.0)
    h, w = dark.shape
    cy, cx = (h - 1) / 2, (w - 1) / 2
    mask = np.ones_like(dark)
    margin = max(3, round(0.7 / pixel_nm))
    width_lo = max(3, int(np.ceil(min_diameter_nm / pixel_nm)))
    width_hi = min(h // 2, int(max_diameter_nm / pixel_nm))
    if width_lo > width_hi:
        return []
    lengths = sorted({min(w - 2 * margin, max(24, int(nm / pixel_nm))) for nm in (12, 24, 42)})
    candidates = []
    for angle in range(0, 180, 5):
        a = np.deg2rad(angle)
        rr = rotate(dark, angle, reshape=False, order=1, prefilter=False)
        valid = rotate(mask, angle, reshape=False, order=0, prefilter=False) > 0
        fine = gaussian_filter1d(rr, 0.7, axis=0)
        feature = fine - gaussian_filter1d(rr, max(2, 0.8 / pixel_nm), axis=0)
        for span in lengths:
            step = max(8, span // 2)
            for x0 in range(margin, w - margin - span + 1, step):
                x1 = x0 + span
                counts = valid[:, x0:x1].sum(axis=1)
                ok = counts == span
                if ok.sum() < 16:
                    continue
                profile = feature[:, x0:x1].mean(axis=1)
                usable = profile[ok]
                floor = max(0.30 / np.sqrt(span),
                            1.4826 * np.median(np.abs(usable - np.median(usable))))
                peaks, props = find_peaks(profile, prominence=2.5 * floor, distance=2)
                if len(peaks) < 2:
                    continue
                keep = np.argsort(props["prominences"])[-10:]
                peaks = np.sort(peaks[keep])
                peaks = peaks[(peaks >= margin) & (peaks < h - margin) & ok[peaks]]
                if len(peaks) < 2:
                    continue
                raw_profile = rr[:, x0:x1].mean(axis=1)
                best_match = None
                for i, lo in enumerate(peaks):
                    for hi in peaks[i + 1:i + 4]:
                        distance = hi - lo
                        if not width_lo <= distance <= width_hi or not ok[lo:hi + 1].all():
                            continue
                        if lo < 2 or hi + 2 >= h or not ok[lo - 2:hi + 3].all():
                            continue
                        wall = np.array([feature[lo], feature[hi]])
                        signal = wall[:, x0:x1].mean(axis=1)
                        if signal.min() < 3.2 * floor or signal.min() < 0.33 * signal.max():
                            continue
                        split = np.array([part.mean(axis=1) for part in
                                          np.array_split(wall[:, x0:x1], 3, axis=1)])
                        stability = np.min(split, axis=0) / signal
                        if stability.min() < 0.22:
                            continue
                        match = measure_profile(
                            raw_profile, pixel_nm, left_hint_px=lo, right_hint_px=hi,
                            min_diameter_nm=min_diameter_nm,
                            max_diameter_nm=max_diameter_nm, check_fft=False)
                        if match is None:
                            continue
                        straight = _straightness_check(
                            rr, x0, x1, match, pixel_nm,
                            min_diameter_nm, max_diameter_nm)
                        if require_straight and not straight:
                            continue
                        score = (match["inner_prominence_nm_sigma"] * np.sqrt(span)
                                 * (1.0 + 0.3 * straight))
                        if best_match is None or score > best_match[0]:
                            best_match = (score, match, straight, lo, hi, profile, floor)
                if best_match is None:
                    continue
                score, match, straight, lo, hi, profile, floor = best_match
                match_full = measure_profile(
                    raw_profile, pixel_nm, left_hint_px=lo, right_hint_px=hi,
                    min_diameter_nm=min_diameter_nm,
                    max_diameter_nm=max_diameter_nm, check_fft=True)
                if match_full is None:
                    continue
                match = match_full
                if require_fft and not match["fft_ok"]:
                    continue
                score = (match["inner_prominence_nm_sigma"] * np.sqrt(span)
                         * (1.0 + 0.3 * straight + 0.2 * match["fft_ok"]))
                # Extend the paired wall signal along the tube to estimate the
                # visible segment length.
                wall = np.array([feature[lo], feature[hi]])
                signal = wall[:, x0:x1].mean(axis=1)
                if signal.min() <= 0:
                    continue
                smooth = gaussian_filter1d(wall, max(2, min(span / 10, 1.0 / pixel_nm)), axis=1)
                present = (smooth > (0.5 * signal[:, None])).all(axis=0)
                support = valid[lo - 2:hi + 3].all(axis=0)
                present &= support
                seed = x0 + int(np.argmax(smooth[:, x0:x1].min(axis=0)))
                if not present[seed]:
                    continue
                left, right = seed, seed + 1
                while left > 0 and present[left - 1]:
                    left -= 1
                while right < w and present[right]:
                    right += 1
                if min(right, x1) - max(left, x0) < 0.60 * span:
                    continue
                y, x = (lo + hi) / 2 - cy, (left + right - 1) / 2 - cx
                ox, oy = x * np.cos(a) - y * np.sin(a) + cx, x * np.sin(a) + y * np.cos(a) + cy
                strength = float(match["inner_prominence_nm_sigma"])
                stability = 1.0 if straight else 0.5
                confidence = float(np.clip((strength - 3.0) / 12.0, 0.05, 1.0)
                                   * stability
                                   * (1.0 if match["fft_ok"] else 0.85))
                outer_d = float(match["outer_diameter_nm"])
                inner_d = float(match["inner_diameter_nm"])
                defocus_nm = float(_optics_value(optics, "defocus_nm", 0.0))
                if physics is not None:
                    physics_d = float(physics.physical_diameter(outer_d, defocus_nm))
                else:
                    physics_d = outer_d
                exposure_kwargs = _optics_value(optics, "exposure_s", None)
                detection_p = (DEFAULT_VISIBILITY_MODEL.probability(
                    physics_d, float(pixel_nm), exposure_kwargs)
                    if optics is not None else 0.0)
                tube = Tube(
                    outer_d,
                    (right - left) * pixel_nm,
                    bool(left == 0 or right == w or not support[left - 1] or not support[right]),
                    confidence, float(ox), float(oy), float(angle),
                    apparent_diameter_nm=outer_d,
                    physics_diameter_nm=physics_d,
                    ctf_correction_nm=float(physics_d - outer_d),
                    detection_probability=float(detection_p),
                    pixel_nm=float(pixel_nm),
                    magnification=float(_optics_value(optics, "magnification", 0.0)),
                    defocus_nm=defocus_nm,
                    exposure_s=float(exposure_kwargs or 0.0),
                    inner_diameter_nm=inner_d,
                    outer_minima_diameter_nm=float(match["outer_minima_diameter_nm"]),
                    fft_diameter_nm=float(match["fft_diameter_nm"]),
                    background_ratio=0.0,
                    straight=bool(straight),
                    suspended=True,
                    fft_ok=bool(match["fft_ok"]),
                    protocol=True,
                )
                if confidence >= min_confidence and tube.visible_length_nm >= min_length_nm:
                    candidates.append((score, tube))
    selected = []
    for _, tube in sorted(candidates, key=lambda item: -item[0]):
        if all(not overlaps(tube, other, pixel_nm) for other in selected):
            selected.append(tube)
        if len(selected) == 6:
            break
    if selected:
        # Frame-level suspended check: geometrically mask out detected tube
        # strips so wall/fringe contrast does not leak into the background
        # texture spectrum.
        mask = np.ones((h, w), dtype=bool)
        yy, xx = np.indices((h, w))
        for tube in selected:
            angle = np.deg2rad(tube.angle_deg)
            dxp = xx - tube.x_px
            dyp = yy - tube.y_px
            along = dxp * np.cos(angle) + dyp * np.sin(angle)
            across = -dxp * np.sin(angle) + dyp * np.cos(angle)
            half_len = 0.5 * tube.visible_length_nm / pixel_nm + 3.0 / pixel_nm
            half_w = 0.5 * tube.diameter_nm / pixel_nm + 1.5 / pixel_nm
            mask &= ~((np.abs(along) <= half_len) & (np.abs(across) <= half_w))
        if mask.sum() < 200:
            mask = np.ones((h, w), dtype=bool)
        suspended, score = is_suspended(image, pixel_nm, mask=mask)
        calibrated = []
        for tube in selected:
            if require_suspended and not suspended:
                continue
            calibrated.append(_replace_tube(tube, background_ratio=float(score),
                                            suspended=bool(suspended)))
        selected = calibrated
    return selected


def _replace_tube(tube, **changes):
    from dataclasses import replace
    return replace(tube, **changes)


def survey_lengths(image, pixel_nm, min_length_nm=40.0):
    """Trace elongated features in a low-mag survey frame (review rec 5).

    Returns a list of dicts ``{length_nm, censored, x_px, y_px, angle_deg}``.
    A feature is marked ``censored`` when it touches the frame edge, i.e. the
    true tube is longer than the visible projected segment.  Works by building
    a dark-stroke mask, labelling connected components, and measuring each
    component's major-axis extent (via its covariance eigenvectors).  This runs
    on survey frames where whole tubes are visible, unlike the high-mag
    detector which only sees short wall segments.
    """
    from scipy.ndimage import label, binary_dilation

    arr = np.asarray(image, dtype=float)
    if arr.ndim != 2 or not (np.isfinite(pixel_nm) and pixel_nm > 0):
        return []
    h, w = arr.shape
    cy, cx = (h - 1) / 2, (w - 1) / 2
    yy, xx = np.indices(arr.shape)
    disc = (yy - cy) ** 2 + (xx - cx) ** 2 < (0.40 * min(h, w)) ** 2
    if not disc.any():
        return []
    p1, p99 = np.percentile(arr[disc], [1, 99])
    if p99 <= p1:
        return []
    dark = -np.clip(arr, p1, p99)  # tubes are dark strokes -> bright here
    # Ridge response: narrow minus wide blur highlights thin strokes.
    ridge = gaussian_filter1d(gaussian_filter1d(dark, 0.8, axis=0), 0.8, axis=1) \
        - gaussian_filter1d(gaussian_filter1d(dark, 3.5, axis=0), 3.5, axis=1)
    vals = ridge[disc]
    med = np.median(vals)
    sigma = 1.4826 * np.median(np.abs(vals - med))
    if sigma <= 0:
        return []
    mask = (ridge > med + 2.5 * sigma) & disc
    mask = binary_dilation(mask, iterations=1)
    labels, n = label(mask)
    min_px = max(6, int(min_length_nm / pixel_nm))
    results = []
    for lab in range(1, n + 1):
        ys, xs = np.where(labels == lab)
        if len(xs) < min_px:
            continue
        # Major-axis length from the component's covariance (elongation).
        pts = np.column_stack([xs - xs.mean(), ys - ys.mean()])
        cov = pts.T @ pts / len(pts)
        evals, evecs = np.linalg.eigh(cov)
        major = evecs[:, -1]
        proj = pts @ major
        length_px = float(proj.max() - proj.min())
        if length_px * pixel_nm < min_length_nm:
            continue
        # Elongation filter: skip round blobs (support holes, contamination).
        if evals[-1] <= 0 or evals[0] / max(evals[-1], 1e-9) > 0.35:
            continue
        ox, oy = float(xs.mean()), float(ys.mean())
        angle = float(np.degrees(np.arctan2(major[1], major[0])) % 180)
        touch = bool(xs.min() <= 1 or xs.max() >= w - 2 or ys.min() <= 1 or ys.max() >= h - 2)
        # Also censored if the component runs off the illuminated disc.
        on_edge = (~disc) & binary_dilation(labels == lab, iterations=2)
        censored = bool(touch or on_edge.any())
        results.append({"length_nm": float(length_px * pixel_nm), "censored": censored,
                        "x_px": ox, "y_px": oy, "angle_deg": angle})
    results.sort(key=lambda r: -r["length_nm"])
    return results[:30]


def scout_targets(image, pixel_nm):
    """Return well-separated candidate image-shift offsets (m) from a coarse TEM frame."""
    arr = np.asarray(image, dtype=float)
    h, w = arr.shape
    cy, cx = (h - 1) / 2, (w - 1) / 2
    yy, xx = np.indices(arr.shape)
    # The illuminated disc edge is often the strongest line in a survey.
    mask = (yy - cy) ** 2 + (xx - cx) ** 2 < (0.34 * min(h, w)) ** 2
    p1, p99 = np.percentile(arr[mask], [1, 99])
    if p99 <= p1:
        return []
    arr = -np.clip(arr, p1, p99)
    span = max(15, round(100 / pixel_nm))
    candidates = []
    for angle in range(0, 180, 8):
        a = np.deg2rad(angle)
        rr = rotate(arr, angle, reshape=False, order=1, prefilter=False)
        # Match dark strokes of a few pixels against nearby parallel background.
        narrow = gaussian_filter1d(rr, 0.8, axis=0)
        line = narrow - gaussian_filter1d(rr, 3.2, axis=0)
        matched = gaussian_filter1d(line, span / 4, axis=1)
        core = (yy - cy) ** 2 + (xx - cx) ** 2 < (0.34 * min(h, w) - span / 2) ** 2
        values = matched[core]
        if not len(values):
            continue
        median = np.median(values)
        sigma = 1.4826 * np.median(np.abs(values - median))
        if sigma <= 0:
            continue
        evidence = np.where(core, (matched - median) / sigma, -np.inf)
        for _ in range(4):
            row, col = np.unravel_index(evidence.argmax(), evidence.shape)
            score = evidence[row, col]
            if score < 5.2:
                break
            half = span // 2
            thirds = np.array_split(line[row, col - half:col + half + 1], 3)
            if all(part.mean() > 1.3 * sigma for part in thirds):
                y, x = row - cy, col - cx
                ox, oy = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
                candidates.append((score, np.array([ox, oy]) * pixel_nm * 1e-9))
            evidence[max(0, row - 5):row + 6, max(0, col - span):col + span + 1] = -np.inf
    offsets = []
    for _, xy in sorted(candidates, key=lambda item: -item[0]):
        if all(np.linalg.norm(xy - prev) > 160e-9 for prev in offsets):
            offsets.append(xy)
        if len(offsets) == 3:
            break
    return offsets
