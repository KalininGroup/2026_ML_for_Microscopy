"""Eucentric height by beam-tilt focusing with the stage Z (self-checking two-lens version).

1. survey() first. Beam recovery ladder, each step verified with one small frame: unblank, screen retract /
   camera insert, look at low magnification (20 kx, 5 kx), beam-shift search, intensity steps, long exposure.
   A found beam is centred with a calibrated beam shift.
2. One measurement = beam-tilt pairs (+-t in x and y) at two lens defoci. v(L) = c0 (L + e) u, c0 = 2t/pixel.
   The difference between two lenses gives u (sign/rotation free) and checks the scale (ratio ~ 1).
   Lenses whose correlation is weak (near focus -> no phase contrast, low q) are replaced by extra lens values.
   First round: lenses +30/-30 um (large |L+e| whatever the start error), extras 0/-15.
3. Move stage Z by -e (sign checked: if the error grows after a large move, flip). Coarse at 20 kx, fine at 50 kx.
"""
import math

import numpy as np
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point, StagePosition
# ---- skillkit (inlined) ----
"""Helpers a skill may import (`from skillkit import ...`); the bundler inlines this file into every delivered skill,
so it obeys the skill rules: numpy / scipy / scikit-image / math only, no I/O, no call to the twin console.

Image metrics (perception). The same functions run in two places:
  - in a skill, to decide what to do next (`diagnose`, cheap);
  - in the factory, on every frame the skill acquired (`frame_metrics(full=True)`), stored with the twin's ground
    truth in runs/<run>/metrics.jsonl, to check which metric really tracks focus, height, beam centring...

Image functions take a 2-D array (any dtype); work is done on a copy binned to <= 512 px for speed.

Instrument primitives (kit_*, end of file): proven routines copied from frozen skills (eucentric height, pixel->stage
anchor, beam centring), so lessons that worked live on as code (decision 0015)."""
import math

import numpy as np
from scipy import ndimage as ndi

KIT_VERSION = 3


def _bin(a, size=512):
    """Float32 copy binned by an integer factor so that the long side is <= size; returns (image, factor)."""
    a = np.asarray(a, dtype=np.float32)
    f = max(1, int(math.ceil(max(a.shape) / float(size))))
    if f > 1:
        h, w = (a.shape[0] // f) * f, (a.shape[1] // f) * f
        a = a[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3))
    return a, f


def intensity_stats(a):
    """Mean, spread, contrast, saturation and dark fraction of the raw frame."""
    a = np.asarray(a)
    x = a.astype(np.float32, copy=False)
    mean, std = float(x.mean()), float(x.std())
    hi = float(x.max())
    p1, p50, p99 = (float(v) for v in np.percentile(x[::4, ::4], [1, 50, 99]))
    sat = float(np.mean(x >= hi)) if hi > 0 and np.mean(x >= hi) > 0.001 else 0.0
    return {"mean": mean, "std": std, "contrast": std / max(abs(mean), 1e-9), "p1": p1, "median": p50, "p99": p99,
            "max": hi, "saturated_frac": sat, "dark_frac": float(np.mean(x <= p1 + 0.02 * (p99 - p1)))}


def sharpness(a):
    """Focus-type measures: normalised Laplacian variance, Tenengrad (gradient energy), Brenner."""
    b, _ = _bin(a)
    m = max(float(b.mean()), 1e-9)
    lap = ndi.laplace(ndi.gaussian_filter(b, 0.7))
    gx, gy = ndi.sobel(b, 1), ndi.sobel(b, 0)
    return {"laplacian_var": float(lap.var()) / m ** 2,
            "tenengrad": float(np.mean(gx * gx + gy * gy)) / m ** 2,
            "brenner": float(np.mean((b[:, 2:] - b[:, :-2]) ** 2)) / m ** 2}


def _power(b):
    w = np.hanning(b.shape[0])[:, None] * np.hanning(b.shape[1])[None, :]
    f = np.fft.fftshift(np.abs(np.fft.fft2((b - b.mean()) * w)) ** 2)
    cy, cx = b.shape[0] // 2, b.shape[1] // 2
    y, x = np.indices(b.shape)
    r = np.hypot((y - cy) / b.shape[0], (x - cx) / b.shape[1])    # in cycles / pixel (binned), 0..~0.7
    return f, r


def spectrum(a, pixel_nm=None):
    """Power spectrum: high-frequency energy fraction, spectral slope, radial profile and first minimum (Thon)."""
    b, fbin = _bin(a, 256)
    f, r = _power(b)
    tot = float(f[r > 0.01].sum()) or 1e-9
    out = {"hf_frac": float(f[r > 0.25].sum()) / tot, "mf_frac": float(f[(r > 0.08) & (r <= 0.25)].sum()) / tot}
    bins = np.linspace(0.02, 0.5, 49)
    idx = np.digitize(r.ravel(), bins)
    prof = np.array([f.ravel()[idx == i].mean() if np.any(idx == i) else np.nan for i in range(1, len(bins))])
    ok = np.isfinite(prof) & (prof > 0)
    if ok.sum() > 5:
        k = np.polyfit(np.log(bins[1:][ok]), np.log(prof[ok]), 1)[0]
        out["spectral_slope"] = float(k)
        lp = np.log(prof[ok])
        res = lp - np.polyval(np.polyfit(np.log(bins[1:][ok]), lp, 2), np.log(bins[1:][ok]))
        sm = np.convolve(res, np.ones(3) / 3, mode="same")
        mins = [i for i in range(2, len(sm) - 2) if sm[i] < sm[i - 1] and sm[i] < sm[i + 1] and sm[i] < -0.1]
        if mins:
            fq = float(bins[1:][ok][mins[0]]) / fbin            # cycles per original pixel
            out["thon_first_min_cyc_px"] = fq
            if pixel_nm:
                out["thon_first_min_per_nm"] = fq / pixel_nm
    return out


def beam(a):
    """Illuminated region: lit fraction, centroid offset from the frame centre (fraction of half-size),
    ellipse axes and eccentricity, whether it touches the frame edge."""
    raw = np.asarray(a, dtype=np.float32)
    b, _ = _bin(a, 256)
    s = ndi.gaussian_filter(b, 2)
    lo, hi = np.percentile(s, [2, 98])
    # dose: a frame dominated by counting noise (variance ~ mean, no structure survives smoothing) has no beam on it
    sub = raw[::2, ::2]
    mean, var = float(sub.mean()), float(sub.var())
    struct = float(ndi.gaussian_filter(sub, 2).std()) / max(math.sqrt(var), 1e-9)
    out0 = {"counts_mean": mean, "var_over_mean": var / max(mean, 1e-9), "structure": struct}
    if hi <= 0 or (mean < 100 and struct < 0.3):
        return dict(out0, lit_frac=0.0, beam_visible=False, uniform=True)
    if (hi - lo) / abs(hi) < 0.5:                      # no lit/dark edge in the field: the beam covers the frame
        return dict(out0, lit_frac=1.0, beam_visible=True, uniform=True)
    thr = lo + 0.5 * (hi - lo)
    mask = s > thr
    lit = float(mask.mean())
    out = dict(out0, lit_frac=lit, beam_visible=bool(0.005 < lit), uniform=bool(lit > 0.97))
    if 0.005 < lit < 0.97:
        lab, n = ndi.label(mask)
        sizes = ndi.sum(mask, lab, range(1, n + 1))
        mk = lab == (int(np.argmax(sizes)) + 1)
        y, x = np.nonzero(mk)
        cy, cx = (b.shape[0] - 1) / 2.0, (b.shape[1] - 1) / 2.0
        out["centre_dx"] = float((x.mean() - cx) / cx)
        out["centre_dy"] = float((y.mean() - cy) / cy)
        out["centre_off"] = float(math.hypot(out["centre_dx"], out["centre_dy"]))
        cov = np.cov(np.vstack([x - x.mean(), y - y.mean()]))
        ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
        out["axis_major_frac"] = float(4 * math.sqrt(max(ev[0], 0)) / max(b.shape))
        out["axis_minor_frac"] = float(4 * math.sqrt(max(ev[1], 0)) / max(b.shape))
        out["eccentricity"] = float(math.sqrt(max(0.0, 1 - ev[1] / max(ev[0], 1e-9))))
        out["touches_edge"] = bool(mk[0].any() or mk[-1].any() or mk[:, 0].any() or mk[:, -1].any())
    return out


def particles(a, pixel_nm=None, min_px=3):
    """Compact dark objects on the lit background (bright-field TEM): count, size, aspect.
    Background removed by a large Gaussian; threshold at k robust sigmas."""
    b, f = _bin(a)
    bg = ndi.gaussian_filter(b, 12)
    d = bg - b
    lit = ndi.gaussian_filter(b, 2) > np.percentile(b, 5) + 0.3 * (np.percentile(b, 95) - np.percentile(b, 5))
    if lit.mean() < 0.02:
        return {"n_particles": 0}
    mad = float(np.median(np.abs(d[lit] - np.median(d[lit])))) * 1.4826 or 1e-9
    mask = (d > 4 * mad) & lit
    mask = ndi.binary_opening(mask, iterations=1)
    lab, n = ndi.label(mask)
    if n == 0:
        return {"n_particles": 0}
    idx = range(1, n + 1)
    area = np.asarray(ndi.sum(mask, lab, idx))
    keep = np.nonzero(area >= min_px)[0]
    if len(keep) == 0:
        return {"n_particles": 0}
    objs = ndi.find_objects(lab)
    aspects = []
    for i in keep:
        sl = objs[i]
        hh, ww = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        aspects.append(max(hh, ww) / max(1, min(hh, ww)))
    diam_px = 2 * np.sqrt(area[keep] / np.pi) * f
    out = {"n_particles": int(len(keep)), "particle_density_per_mpx": float(len(keep) / (b.size * f * f / 1e6)),
           "diam_px_median": float(np.median(diam_px)), "aspect_median": float(np.median(aspects)),
           "particle_area_frac": float(area[keep].sum() / max(lit.sum(), 1))}
    if pixel_nm:
        out["diam_nm_median"] = float(np.median(diam_px) * pixel_nm)
    return out


def image_shift(a, b, upsample=10):
    """Translation of b relative to a (pixels of the original frame) by phase correlation, with peak strength
    (low strength = the shift is not reliable)."""
    x, f = _bin(a)
    y, _ = _bin(b)
    if x.shape != y.shape:
        return {"shift_ok": False}
    w = np.hanning(x.shape[0])[:, None] * np.hanning(x.shape[1])[None, :]
    X, Y = np.fft.fft2((x - x.mean()) * w), np.fft.fft2((y - y.mean()) * w)
    R = X.conj() * Y
    R /= np.abs(R) + 1e-12
    c = np.fft.ifft2(R).real
    i, j = np.unravel_index(int(np.argmax(c)), c.shape)
    peak = float(c[i, j])
    def sub(cm, c0, cp):
        den = cm - 2 * c0 + cp
        return 0.5 * (cm - cp) / den if den != 0 else 0.0
    di = sub(c[i - 1, j], c[i, j], c[(i + 1) % c.shape[0], j])
    dj = sub(c[i, j - 1], c[i, j], c[i, (j + 1) % c.shape[1]])
    dy = (i + di) if i <= c.shape[0] // 2 else (i + di - c.shape[0])
    dx = (j + dj) if j <= c.shape[1] // 2 else (j + dj - c.shape[1])
    return {"shift_dx_px": float(dx * f), "shift_dy_px": float(dy * f), "shift_peak": peak,
            "shift_ok": bool(peak > 5 * float(np.std(c)))}


def frame_metrics(a, prev=None, pixel_nm=None, full=True):
    """All metrics of one frame (flat dict). full=False keeps the cheap ones (for use inside a skill)."""
    out = {"shape_y": int(np.shape(a)[0]), "shape_x": int(np.shape(a)[1])}
    out.update(intensity_stats(a))
    out.update(sharpness(a))
    out.update(beam(a))
    if full:
        out.update(spectrum(a, pixel_nm))
        out.update(particles(a, pixel_nm))
    if prev is not None:
        out.update(image_shift(prev, a))
    return out


def diagnose(a, prev=None):
    """Cheap state of the image for a skill's decisions. Returns the key numbers and a list of flags among:
    no_beam, saturated, beam_off_centre, beam_clipped, empty_field, uniform."""
    m = frame_metrics(a, prev, full=False)
    flags = []
    if not m.get("beam_visible", True):
        flags.append("no_beam")
    if m["saturated_frac"] > 0.01:
        flags.append("saturated")
    if m.get("uniform"):
        flags.append("uniform")
    if m.get("centre_off", 0) > 0.25:
        flags.append("beam_off_centre")
    if m.get("touches_edge") and m.get("lit_frac", 1) < 0.9:
        flags.append("beam_clipped")
    if m["contrast"] < 0.01 and m.get("beam_visible", True) and "no_beam" not in flags:
        flags.append("empty_field")
    m["flags"] = flags
    return m


SURVEY_KEYS = ("mean", "contrast", "saturated_frac", "lit_frac", "beam_visible", "uniform", "centre_dx", "centre_dy",
               "centre_off", "axis_major_frac", "eccentricity", "touches_edge", "laplacian_var", "structure")


def survey(microscope=None, n=512, exposure=0.1, return_image=False, m=None):
    """STEP 1 of every skill: extract the seed's starting state BEFORE choosing any image processing.
    Reads the column (changes nothing) and takes ONE frame at the current settings. Returns a flat dict:
      readings: mag, intensity, defocus_um, beam_shift, beam_tilt, stage_um [x, y, z, alpha_deg], blanked, pixel_nm
      frame:    diagnose() numbers (lit_frac, centre_dx/dy, centre_off, contrast, ...) and `flags`
                (no_beam, saturated, uniform, beam_off_centre, beam_clipped, empty_field)
      specimen: n_particles, diam_px_median, aspect_median... when the beam is on the field.
    Never raises: a failed reading is left out (frame_error says why the frame failed).
    return_image=True returns (state, image) so the frame can be reused."""
    m = microscope if microscope is not None else m
    s, img = {}, None

    def rd(key, f):
        try:
            v = f()
            if v is not None:
                s[key] = v
        except Exception:
            pass

    rd("mag", lambda: float(m.optics.magnification.value.nominal))
    rd("intensity", lambda: float(m.optics.intensity))
    rd("defocus_um", lambda: float(m.optics.focusing.tem.defocus) * 1e6)
    rd("beam_shift", lambda: [float(m.optics.deflectors.beam_shift.x), float(m.optics.deflectors.beam_shift.y)])
    rd("beam_tilt", lambda: [float(m.optics.deflectors.beam_tilt.x), float(m.optics.deflectors.beam_tilt.y)])
    rd("blanked", lambda: bool(m.optics.is_beam_blanked))

    def _stage():
        p = m.specimen.stage.position
        return [round(p.x * 1e6, 4), round(p.y * 1e6, 4), round(p.z * 1e6, 4), round(math.degrees(p.a or 0.0), 3)]
    rd("stage_um", _stage)
    try:
        from autoscript_tem_microscope_client.enumerations import CameraType
        r = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, exposure)
        img = np.asarray(r.data, dtype=np.float32)
        try:
            s["pixel_nm"] = float(r.metadata.binary_result.pixel_size.x) * 1e9
        except Exception:
            pass
        d = diagnose(img)
        s.update({k: d[k] for k in SURVEY_KEYS if k in d})
        s["flags"] = d["flags"]
        if d.get("beam_visible") and d.get("lit_frac", 0) > 0.05:
            s.update(particles(img, s.get("pixel_nm")))
    except Exception as ex:
        s["frame_error"] = repr(ex)[:160]
    return (s, img) if return_image else s


# ================================================================ instrument primitives (KIT_VERSION 2)
# Lessons turned into code (Voyager-style skill library). Each function is copied from a FROZEN skill that passed
# the bench, so a new draft can reuse it instead of re-deriving it: the lesson cannot be forgotten or reworded.
#   kit_eucentric       <- raster_count (frozen 16 Dec): two-lens calibrated beam-tilt height, errors up to ~150 um
#   kit_anchor          <- raster_count: pixel->stage rotation/mirror + landing error by consensus of 5 landings
#   kit_centre_beam     <- center_c2_aperture (frozen): beam-shift Jacobian, Broyden updates, safe on clipped spots
# They act on the microscope (AutoScript only, never twin.*). All names carry the kit_ prefix: a skill must not
# define a kit_* name of its own (the kit is inlined in the same file).

def _kit_as():
    from autoscript_tem_microscope_client.enumerations import CameraType
    from autoscript_tem_microscope_client.structures import Point, StagePosition
    return CameraType, Point, StagePosition


def kit_set_mag(m, nominal, sub_mode=None):
    """Nearest available magnification to `nominal` (200 kx does not exist: 190/215 kx). Returns the nominal set."""
    mags = list(m.optics.magnification.available_values)
    best = min(mags, key=lambda v: (abs(math.log(float(v.nominal) / float(nominal))),
                                    sub_mode is not None and getattr(v, "magnification_sub_mode", None) != sub_mode))
    m.optics.magnification.value = best
    return float(best.nominal)


def kit_grab(m, n=512, exposure=0.2):
    """One BM-Ceta frame -> (float image, pixel size in metres or None)."""
    CameraType, _, _ = _kit_as()
    r = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, exposure)
    px = None
    try:
        px = float(r.metadata.binary_result.pixel_size.x)
    except Exception:
        pass
    return np.asarray(r.data, dtype=float), px


def kit_lens(m, L, from_below_m=0.0):
    """Objective defocus to L (metres); from_below_m > 0 first goes to L - from_below_m (hysteresis). Returns the
    read-back value."""
    f = m.optics.focusing.tem
    if from_below_m:
        f.defocus = float(L) - float(from_below_m)
    f.defocus = float(L)
    try:
        return float(f.defocus)
    except Exception:
        return float(L)


def kit_goto(stage, x_nm, y_nm, approach_nm=200.0):
    """Stage xy move that always approaches from -x/-y (mechanical backlash: 7-17 nm on a reversing move)."""
    _, _, StagePosition = _kit_as()
    stage.absolute_move(StagePosition(x=(x_nm - approach_nm) * 1e-9, y=(y_nm - approach_nm) * 1e-9))
    stage.absolute_move(StagePosition(x=x_nm * 1e-9, y=y_nm * 1e-9))


def kit_pos(stage, fallback=(0.0, 0.0)):
    """Stage read-back (x, y) in nm."""
    try:
        p = stage.position
        return np.array([float(p.x) * 1e9, float(p.y) * 1e9])
    except Exception:
        return np.array(fallback, dtype=float)


def _kit_tukey(n, a=0.2):
    x = np.linspace(0.0, 1.0, n)
    w = np.ones(n)
    lo, hi = x < a / 2, x > 1 - a / 2
    w[lo] = 0.5 * (1 + np.cos(2 * np.pi / a * (x[lo] - a / 2)))
    w[hi] = 0.5 * (1 + np.cos(2 * np.pi / a * (x[hi] - 1 + a / 2)))
    return w


def _kit_prep(img):
    img = np.asarray(img, dtype=float)
    n = max(img.shape)
    sm = ndi.gaussian_filter(img, n / 16.0, mode="nearest")
    top = float(np.percentile(sm, 99.5))
    if top <= 0:
        return np.zeros_like(img), np.zeros_like(img)
    lit = sm > 0.3 * top
    detail = np.zeros_like(img)
    detail[lit] = img[lit] / np.maximum(sm[lit], 1e-9) - 1.0
    w = np.clip((sm / top - 0.45) / 0.3, 0, 1)
    w = np.clip(ndi.gaussian_filter(w, n / 32.0, mode="nearest"), 0, 1)
    return detail, w


def kit_shift(a, b, lp=0.15):
    """Robust phase correlation of specimen detail (illumination divided out, dark/unlit parts weighted to zero,
    fixed camera pattern removed). Returns {dx, dy (px, y up), q (peak z-score)} or None. Trust it when q >= 5-6."""
    da, wa = _kit_prep(a)
    db, wb = _kit_prep(b)
    if da.shape != db.shape:
        return None
    ny, nx = da.shape
    w = wa * wb * np.outer(_kit_tukey(ny), _kit_tukey(nx))
    if float(w.mean()) < 0.01:
        return None

    def clean(d):
        x = d.copy()
        x = x - ((x * w).sum(0) / np.maximum(w.sum(0), 1e-9))[None, :]
        x = x - ((x * w).sum(1) / np.maximum(w.sum(1), 1e-9))[:, None]
        return x * w

    R = np.fft.fft2(clean(db)) * np.conj(np.fft.fft2(clean(da)))
    R = R / (np.abs(R) + 1e-12)
    k2 = np.fft.fftfreq(ny)[:, None] ** 2 + np.fft.fftfreq(nx)[None, :] ** 2
    G = np.exp(-k2 / (2 * lp ** 2)) * (1 - np.exp(-k2 / (2 * 0.008 ** 2)))
    G[0, :] = 0.0
    G[:, 0] = 0.0
    r = np.fft.ifft2(R * G).real
    j, i = np.unravel_index(int(np.argmax(r)), r.shape)

    def parabola(v0, vm, vp):
        d = vm - 2 * v0 + vp
        return 0.0 if d == 0 else 0.5 * (vm - vp) / d
    dx = i + parabola(r[j, i], r[j, (i - 1) % nx], r[j, (i + 1) % nx])
    dy = j + parabola(r[j, i], r[(j - 1) % ny, i], r[(j + 1) % ny, i])
    dx = dx - nx if dx > nx / 2 else dx
    dy = dy - ny if dy > ny / 2 else dy
    return {"dx": float(dx), "dy": float(-dy), "q": float((r[j, i] - r.mean()) / (r.std() + 1e-12))}


KIT_EUCENTRIC = dict(tilt1_mrad=1.0, tilt2_mrad=3.0, coarse_lens_um=(-30.0, 30.0), extra_lens_um=(0.0, -15.0),
                     fine_lens_um=-15.0, fine_rounds=3, tol_um=0.3, q_min=6.0, max_move_um=200.0)


def _kit_tilt_pair(m, L, tilt, q_min, n=512, exposure=0.2):
    _, Point, _ = _kit_as()
    Lr = kit_lens(m, L)
    d = m.optics.deflectors
    b0 = d.beam_tilt
    bx, by = float(b0.x), float(b0.y)
    fr = {}
    try:
        for key, (tx, ty) in (("xp", (tilt, 0.0)), ("xm", (-tilt, 0.0)), ("yp", (0.0, tilt)), ("ym", (0.0, -tilt))):
            d.beam_tilt = Point(bx + tx, by + ty)
            fr[key], _ = kit_grab(m, n, exposure)
    finally:
        d.beam_tilt = Point(bx, by)
    sx, sy = kit_shift(fr["xm"], fr["xp"]), kit_shift(fr["ym"], fr["yp"])
    q = min(sx["q"] if sx else 0.0, sy["q"] if sy else 0.0)
    return {"L": Lr, "tilt": tilt, "q": q, "ok": bool(sx and sy and q >= q_min),
            "vx": np.array([sx["dx"], sx["dy"]]) if sx else None,
            "vy": np.array([sy["dx"], sy["dy"]]) if sy else None}


def kit_eucentric(m, **overrides):
    """Eucentric height with stage Z, by beam-tilt focusing calibrated on two objective lens values (proven in
    raster_count; handles height errors up to ~150 um, sign and gain measured, not assumed). Set the magnification
    first (20 kx works; 50 kx is too noisy).
    Lens afterwards: on success it is left at the last measuring value (set it yourself; with Z corrected, lens 0 is
    the eucentric focus); on FAILURE it is put back to the value it had on entry (log['lens_restored_um']), so a
    failed height check never leaves the skill focusing from a test value (run bdab: -15 um left, -1683 nm final).
    Returns a log dict: result ('ok' or why not), coarse_error_um, final_error_um, gain_ratio."""
    try:
        L0 = float(m.optics.focusing.tem.defocus)
    except Exception:
        L0 = None
    try:
        log = _kit_eucentric(m, **overrides)
    except Exception as ex:                                    # an instrument error midway is a failure too
        log = {"result": "error: %s" % repr(ex)[:120]}
    if log.get("result") != "ok" and L0 is not None:
        try:
            kit_lens(m, L0)
            log["lens_restored_um"] = round(L0 * 1e6, 3)
        except Exception:
            pass
    return log


def _kit_eucentric(m, **overrides):
    P = dict(KIT_EUCENTRIC, **overrides)
    _, _, StagePosition = _kit_as()
    stage = m.specimen.stage
    log = {"coarse": [], "fine": []}
    t1, t2 = P["tilt1_mrad"] * 1e-3, P["tilt2_mrad"] * 1e-3
    recs = []
    for k, L in enumerate(list(P["coarse_lens_um"]) + list(P["extra_lens_um"])):
        if k >= len(P["coarse_lens_um"]) and sum(r["ok"] for r in recs) >= 2:
            break
        r = _kit_tilt_pair(m, L * 1e-6, t1, P["q_min"])
        recs.append(r)
        log["coarse"].append({"lens_um": round(r["L"] * 1e6, 2), "q": round(r["q"], 1), "ok": r["ok"]})
    good = [r for r in recs if r["ok"]]
    if len(good) < 2:
        log["result"] = "fewer than 2 good lenses: height not corrected"
        return log
    best = None
    for i in range(len(good)):
        for j in range(i + 1, len(good)):
            sep = abs(good[i]["L"] - good[j]["L"])
            if best is None or sep > best[0]:
                best = (sep, good[i], good[j])
    sep, a, b = best
    if sep < 5e-6:
        log["result"] = "lens separation too small"
        return log
    gx = (b["vx"] - a["vx"]) / ((b["L"] - a["L"]) * t1)
    gy = (b["vy"] - a["vy"]) / ((b["L"] - a["L"]) * t1)
    nx, ny = float(np.hypot(*gx)), float(np.hypot(*gy))
    ratio = nx / max(ny, 1e-30)
    log["gain_ratio"] = round(ratio, 3)
    if nx <= 0 or ny <= 0 or not (0.6 < ratio < 1.67):
        log["result"] = "inconsistent x/y calibration: height not corrected"
        return log

    def D(r):
        return 0.5 * (float(r["vx"] @ gx) / (nx * nx * r["tilt"]) + float(r["vy"] @ gy) / (ny * ny * r["tilt"]))

    e = float(np.mean([D(r) - r["L"] for r in (a, b)]))
    log["coarse_error_um"] = round(e * 1e6, 3)
    sgn, maxmv = 1.0, P["max_move_um"] * 1e-6
    if abs(e) > maxmv:
        log["result"] = "coarse error beyond max move: not corrected"
        return log
    stage.absolute_move(StagePosition(z=float(stage.position.z) - sgn * e))
    prev = e
    for _ in range(int(P["fine_rounds"])):
        r = _kit_tilt_pair(m, P["fine_lens_um"] * 1e-6, t2, P["q_min"])
        if not r["ok"]:
            r = _kit_tilt_pair(m, -30e-6, t2, P["q_min"])
        if not r["ok"]:
            log["fine"].append({"q": round(r["q"], 1), "action": "weak correlation, stop"})
            break
        en = D(r) - r["L"]
        ent = {"err_um": round(en * 1e6, 3), "q": round(r["q"], 1)}
        if abs(prev) > 2e-6 and abs(en) > 1.2 * abs(prev):
            sgn = -sgn
            ent["sign"] = "flipped"
        if abs(en) > maxmv:
            ent["action"] = "implausible, stop"
            log["fine"].append(ent)
            break
        if abs(en) > 0.05e-6:
            stage.absolute_move(StagePosition(z=float(stage.position.z) - sgn * en))
            ent["action"] = "moved"
        log["fine"].append(ent)
        prev = en
        if abs(en) < P["tol_um"] * 1e-6:
            break
    log["final_error_um"] = round(prev * 1e6, 3)
    log["result"] = "ok"
    return log


def kit_anchor(m, cx_nm, cy_nm, step_nm=600.0, lens_um=-15.0, n=512, exposure=0.3, q_min=5.0, rms_max_nm=600.0,
               approach_nm=200.0, fallback_rot_deg=84.0):
    """Pixel->stage map measured in the run, by consensus of 5 landings (proven in raster_count). Lesson behind it:
    a single stage step is NOT a calibration on this twin, each landing has an unreported 100-200 nm xy error and
    the scale looks anisotropic; landings at centre +-step (centre last), phase correlation and a Procrustes fit
    give rotation/mirror and the centre landing's own error e0 (landing errors assumed zero-mean).
    Ends ON the centre landing, lens at lens_um: take the working frame there without moving xy.
    Returns {A (2x2), e0_nm, T_nm (frame-centre stage position = read-back + e0), info}; on failure A is the
    fallback rotation + mirror and e0 is zero (info['result'] says why). Map pixels with kit_pixels_to_stage."""
    stage = m.specimen.stage
    kit_lens(m, lens_um * 1e-6)
    recs = []
    for ox, oy in ((-step_nm, 0.0), (0.0, -step_nm), (step_nm, 0.0), (0.0, step_nm), (0.0, 0.0)):
        kit_goto(stage, cx_nm + ox, cy_nm + oy, approach_nm)
        r = kit_pos(stage, (cx_nm + ox, cy_nm + oy))
        im, px = kit_grab(m, n, exposure)
        recs.append({"r": r, "im": im, "px": px})
    ref = recs[-1]
    px_nm = ref["px"] * 1e9 if ref["px"] else 5.87 * 512.0 / float(n)
    X, Y, qs = [], [], []
    for rc in recs[:-1]:
        s = kit_shift(ref["im"], rc["im"])
        q = s["q"] if s else 0.0
        qs.append(round(q, 1))
        if s is None or q < q_min:
            continue
        Y.append(np.array([s["dx"], -s["dy"]]) * px_nm)
        X.append(rc["r"] - ref["r"])
    info = {"q": qs}
    a = math.radians(fallback_rot_deg)
    A_fb = -np.array([[math.cos(a), math.sin(a)], [math.sin(a), -math.cos(a)]])
    out = {"A": A_fb, "e0_nm": np.zeros(2), "T_nm": ref["r"].copy(), "info": info}
    if len(X) < 3:
        info["result"] = "too few correlated landings: fallback map"
        return out
    X, Y = np.array(X).T, np.array(Y).T
    U, S, Vt = np.linalg.svd(Y @ X.T)
    A = U @ Vt
    scale = float(S.sum() / max(float((X * X).sum()), 1e-9))
    Dd = A.T @ Y - X
    e0 = -Dd.sum(axis=1) / (X.shape[1] + 1)
    errs = np.column_stack([Dd + e0[:, None], e0[:, None]])
    rms = float(np.sqrt(np.mean(np.sum(errs ** 2, axis=0))))
    info.update({"scale": round(scale, 3), "rot_deg": round(math.degrees(math.atan2(A[1, 0], A[0, 0])), 1),
                 "mirror": bool(np.linalg.det(A) < 0), "e0_nm": [round(float(v), 1) for v in e0],
                 "rms_nm": round(rms, 1)})
    if not (0.6 < scale < 1.4):
        info["result"] = "scale out of range: fallback map"
        return out
    out["A"] = A
    if rms > rms_max_nm:
        info["result"] = "landing spread too large: rotation kept, no anchor"
        return out
    out["e0_nm"], out["T_nm"] = e0, ref["r"] + e0
    info["result"] = "ok"
    return out


def kit_pixels_to_stage(cols, rows, shape, px_nm, T_nm, A):
    """Pixel positions (column, row; any arrays) of a frame taken at the anchored landing -> stage (x, y) in nm.
    shape = frame shape (h, w); px_nm from the frame metadata; T_nm, A from kit_anchor."""
    h, w = shape
    u = np.asarray(cols, dtype=float) - w / 2.0
    v = np.asarray(rows, dtype=float) - h / 2.0
    return T_nm[0] - px_nm * (A[0, 0] * u + A[1, 0] * v), T_nm[1] - px_nm * (A[0, 1] * u + A[1, 1] * v)


def kit_spot_in(im, k_peak=8.0, k_mask=5.0, min_px=30, main_frac=0.7):
    """Beam spot in a frame -> (centre [x, y] px or None, clipped flag, lit fraction). A spot must be REAL: its peak
    at least `k_peak` noise sigmas above the background (Poisson floor sqrt(bg + 1), or the robust MAD if larger),
    and one compact blob holding >= `main_frac` of the lit pixels. Pure noise (no beam in the field: random
    pixels spread over the frame, centroid at the frame centre) returns None instead of a fake centre."""
    im = np.asarray(im, dtype=float)
    bg = float(np.median(im))
    sigma = max(1.4826 * float(np.median(np.abs(im - bg))), math.sqrt(max(bg, 0.0) + 1.0))
    w = np.clip(im - bg, 0, None)
    peak = float(w.max())
    if peak < k_peak * sigma:
        return None, True, 0.0
    mask = w > max(0.2 * peak, k_mask * sigma)
    lit = float(mask.mean())
    lab, n = ndi.label(mask)
    if n == 0 or lit > 0.9:
        return None, True, lit
    sizes = np.asarray(ndi.sum(mask, lab, np.arange(1, n + 1)), dtype=float)
    k = int(np.argmax(sizes))
    if sizes[k] < min_px or sizes[k] < main_frac * sizes.sum():
        return None, True, lit
    main = lab == k + 1
    w = np.where(main, w, 0.0)
    clipped = bool(main[0, :].any() or main[-1, :].any() or main[:, 0].any() or main[:, -1].any())
    yy, xx = np.indices(im.shape)
    total = w.sum()
    return np.array([(w * xx).sum() / total, (w * yy).sum() / total]), clipped, lit


def kit_spot(m, n=512, exposure=0.05):
    """Beam spot on the camera -> (centre [x, y] px or None, clipped flag, lit fraction); see kit_spot_in."""
    im, _ = kit_grab(m, n, exposure)
    return kit_spot_in(im)


def kit_centre_beam(m, J=None, n=512, step=3e-7, tol=8.0, max_iter=7):
    """Spot to the camera centre with beam shift (proven in center_c2_aperture). J: px per metre of beam shift
    (2x2), calibrated with a big step and refined by Broyden updates, so a spot clipped by the camera edge cannot
    cause overshoot. The beam must be a visible spot (converge it with intensity first). Returns (J, centre or None)."""
    _, Point, _ = _kit_as()
    d = m.optics.deflectors
    target = np.array([n / 2.0, n / 2.0])
    c, clipped, _ = kit_spot(m, n)
    if c is None:
        return J, None
    if J is None:
        b0 = d.beam_shift
        d.beam_shift = Point(b0.x + step, b0.y)
        cx, _, _ = kit_spot(m, n)
        d.beam_shift = Point(b0.x, b0.y + step)
        cy, _, _ = kit_spot(m, n)
        d.beam_shift = Point(b0.x, b0.y)
        if cx is None or cy is None:
            J = np.eye(2) * (70.0 / 1e-7)
        else:
            J = np.column_stack([(cx - c) / step, (cy - c) / step])
            if abs(np.linalg.det(J)) < 1e-6 * (np.linalg.norm(J) ** 2 + 1e-30):
                J = np.eye(2) * np.linalg.norm(J) / math.sqrt(2)
    for _ in range(max_iter):
        err = target - c
        if np.hypot(*err) < tol and not clipped:
            break
        try:
            move = np.linalg.solve(J, err)
        except np.linalg.LinAlgError:
            break
        nm = np.hypot(*move)
        if nm > 3e-6:
            move = move * 3e-6 / nm
        b = d.beam_shift
        d.beam_shift = Point(b.x + move[0], b.y + move[1])
        c_new, clipped_new, _ = kit_spot(m, n)
        if c_new is None:
            d.beam_shift = Point(b.x + 0.5 * move[0], b.y + 0.5 * move[1])
            c_new, clipped_new, _ = kit_spot(m, n)
            if c_new is None:
                d.beam_shift = b
                c_new, clipped_new, _ = kit_spot(m, n)
                if c_new is None:
                    return J, None
                J = J * 2.0
            else:
                move = 0.5 * move
                J = J + np.outer(c_new - c - J @ move, move) / (move @ move)
        else:
            J = J + np.outer(c_new - c - J @ move, move) / (move @ move)
        c, clipped = c_new, clipped_new
    return J, c


# ---- C2 aperture centring (proven: shipped center_c2_aperture, 10/10 chained bench seeds 2000-2009, ~17 s) ----
KIT_C2_TARGET_WALK = np.array([114.4, -85.9])   # px per unit intensity, SA ~8300x, 512 px: the column's own walk


def _kit_c2_walk(m, intensities, mid):
    """Spot walk vs C2 intensity: (slope px/unit, predicted centre at mid, any-clipped). Sweep from below."""
    m.optics.intensity = float(intensities[0]) - 0.05
    cs, Is, clipped = [], [], False
    for value in intensities:
        m.optics.intensity = float(value)
        c, cl, _ = kit_spot(m)
        if c is None:
            clipped = True
            continue
        clipped = clipped or cl
        cs.append(c); Is.append(value)
    if len(cs) < 3:
        return None, None, True
    cs, Is = np.array(cs), np.array(Is, dtype=float)
    coef, *_ = np.linalg.lstsq(np.vstack([Is, np.ones(len(Is))]).T, cs, rcond=None)
    return coef[0], coef[0] * mid + coef[1], clipped


def kit_centre_c2(m, skip_px=5.0, intensities=(0.42, 0.45, 0.48, 0.51, 0.54), probe_um=3.0, rounds=5,
                  tolerance_px=2.0, max_offcentre_px=60.0):
    """Prerequisite check + fix: centre the C2 aperture. Cheap check first (one walk measurement, ~5 s): if the walk
    is within `skip_px` of the column's own walk, nothing moves. Otherwise the proven correction (aperture Jacobian
    + Broyden, ~17 s). Restores magnification and intensity. Returns a dict: ok, skipped, error_px, seconds, log."""
    import time as _t
    t0 = _t.time()
    _, Point, _ = _kit_as()
    c2 = m.optics.aperture_mechanisms.C2
    start_mag, start_int = m.optics.magnification.value, m.optics.intensity
    out = {"ok": False, "skipped": False, "error_px": None, "log": []}

    def note(step, **kw):                                  # detailed journal: elapsed time + step + values
        rec = {"t": round(_t.time() - t0, 1), "step": step}
        rec.update(kw)
        out["log"].append(rec)

    try:
        kit_set_mag(m, 8300, "SA")
        Is = np.asarray(intensities, dtype=float)
        mid = float(np.median(Is))
        found = None
        for I in (mid, 0.42, 0.38):
            m.optics.intensity = I
            if kit_spot(m)[0] is not None:
                found = I
                break
        note("spot_search", intensity=found)
        if found is None:
            out["reason"] = "no beam spot at SA 8300x"
            return out
        m.optics.intensity = found
        Jb, _ = kit_centre_beam(m)
        if found != mid:
            m.optics.intensity = mid
            Jb, _ = kit_centre_beam(m, Jb)

        def walk():
            nonlocal Jb
            w, cmid, cl = _kit_c2_walk(m, Is, mid)
            off = None if cmid is None else float(np.hypot(*(cmid - 256)))
            retry = w is None or cl or off is None or off > max_offcentre_px
            if retry:
                note("walk_retry", why="no walk" if w is None else "clipped" if cl else "spot off centre %.0f px" % off)
                m.optics.intensity = mid
                Jb, _ = kit_centre_beam(m, Jb)
                w, cmid, cl = _kit_c2_walk(m, Is, mid)
            off = None if cmid is None else float(np.hypot(*(cmid - 256)))
            note("walk", walk_px=None if w is None else [round(float(v), 1) for v in w],
                 spot_off_px=None if off is None else round(off, 1), clipped=bool(cl), retried=bool(retry))
            return w

        def recentre():
            nonlocal Jb
            m.optics.intensity = mid
            Jb, c = kit_centre_beam(m, Jb)
            note("recentre", spot_px=None if c is None else [round(float(v), 1) for v in np.ravel(c)][:2])

        w0 = walk()
        if w0 is None:
            out["reason"] = "walk not measurable"
            return out
        err0 = float(np.hypot(*(KIT_C2_TARGET_WALK - w0)))
        note("check", error_px=round(err0, 2), skip_px=skip_px)
        if err0 < skip_px:
            out.update(ok=True, skipped=True, error_px=round(err0, 2))
            return out
        p0 = c2.position
        step = probe_um * 1e-6
        c2.position = Point(p0.x + step, p0.y); recentre(); wx = walk()
        c2.position = Point(p0.x, p0.y + step); recentre(); wy = walk()
        c2.position = Point(p0.x, p0.y); recentre()
        if wx is None or wy is None:
            out["reason"] = "aperture probe lost the spot"
            return out
        J = np.column_stack([(wx - w0) / step, (wy - w0) / step])
        note("jacobian", J_px_per_um=[[round(float(v) * 1e-6, 2) for v in row] for row in J])
        w, best = w0, (err0, np.array([p0.x, p0.y]))
        for k in range(rounds):
            e = KIT_C2_TARGET_WALK - w
            en = float(np.hypot(*e))
            if en < best[0]:
                p = c2.position; best = (en, np.array([p.x, p.y]))
            if en < tolerance_px:
                note("converged", round=k, error_px=round(en, 2))
                break
            try:
                mv = np.linalg.solve(J, e)
            except np.linalg.LinAlgError:
                note("stop", round=k, why="singular Jacobian")
                break
            clipped_mv = bool(np.hypot(*mv) > 30e-6)
            if clipped_mv:
                mv = mv * 30e-6 / np.hypot(*mv)
            note("move", round=k, error_px=round(en, 2), move_um=[round(float(v) * 1e6, 2) for v in mv],
                 limited=clipped_mv)
            p = c2.position
            c2.position = Point(p.x + mv[0], p.y + mv[1])
            recentre()
            nw = walk()
            if nw is None:
                note("stop", round=k, why="walk lost after the move")
                break
            J = J + np.outer(nw - w - J @ mv, mv) / (mv @ mv)
            w = nw
            note("after_move", round=k, error_px=round(float(np.hypot(*(KIT_C2_TARGET_WALK - w))), 2))
        fe = float(np.hypot(*(KIT_C2_TARGET_WALK - w)))
        if fe < best[0]:
            p = c2.position; best = (fe, np.array([p.x, p.y]))
            note("end", kept="last position", error_px=round(fe, 2))
        else:
            c2.position = Point(float(best[1][0]), float(best[1][1]))
            note("end", kept="best earlier position", error_px=round(best[0], 2), last_error_px=round(fe, 2))
        out.update(ok=best[0] < 5.0, error_px=round(best[0], 2))
        return out
    finally:
        m.optics.magnification.value = start_mag
        m.optics.intensity = start_int
        out["seconds"] = round(_t.time() - t0, 1)

# ---- end of skillkit ----



SKILL = {"name": "eucentric_height", "task": "eucentric_height", "instrument": "TEM",
         "description": "Set stage Z to the eucentric height: survey + verified beam recovery ladder (unblank, "
                        "low-mag look, beam-shift search) + calibrated beam centring; beam-tilt pairs (1 mrad) at two "
                        "lens defoci (adaptive lens choice avoids near-focus frames) measure the defocus with a scale "
                        "and direction check; stage Z removes the height part; coarse at 20 kx, fine at 50 kx.",
         "parameters": {"coarse_mag": 20000, "fine_mag": 50000, "tilt_mrad": 1.0,
                        "first_lens_um": [30.0, -30.0], "first_extra_um": [0.0, -15.0],
                        "coarse_lens_um": [-10.0, -30.0], "coarse_extra_um": [-20.0],
                        "fine_lens_um": [-6.0, -18.0], "fine_extra_um": [-12.0],
                        "coarse_rounds": 3, "fine_rounds": 3, "coarse_done_um": 20.0, "tolerance_um": 0.15,
                        "min_move_um": 0.05, "ratio_tol": 0.2, "agree_um": 0.5, "agree_frac": 0.08, "q_min": 6.0,
                        "max_move_um": 150.0, "relocate_um": 2.0, "max_relocations": 4, "exposure_s": 0.2,
                        "size_px": 512, "centre_beam": True, "lowpass_cyc_px": 0.15,
                        "search_mags": [20000, 5000]}}


# ---------------------------------------------------------------- image tools
def _tukey(n, a=0.2):
    x = np.linspace(0.0, 1.0, n)
    w = np.ones(n)
    lo = x < a / 2
    hi = x > 1 - a / 2
    w[lo] = 0.5 * (1 + np.cos(2 * np.pi / a * (x[lo] - a / 2)))
    w[hi] = 0.5 * (1 + np.cos(2 * np.pi / a * (x[hi] - 1 + a / 2)))
    return w


def _prep(img):
    img = np.asarray(img, dtype=float)
    n = max(img.shape)
    sm = ndi.gaussian_filter(img, n / 16.0, mode="nearest")
    top = float(np.percentile(sm, 99.5))
    if top <= 0:
        return np.zeros_like(img), np.zeros_like(img)
    lit = sm > 0.3 * top
    detail = np.zeros_like(img)
    detail[lit] = img[lit] / np.maximum(sm[lit], 1e-9) - 1.0
    w = np.clip((sm / top - 0.45) / 0.3, 0, 1)
    w = np.clip(ndi.gaussian_filter(w, n / 32.0, mode="nearest"), 0, 1)
    return detail, w


def _shift(a, b, lp=0.15):
    da, wa = _prep(a)
    db, wb = _prep(b)
    if da.shape != db.shape:
        return None
    ny, nx = da.shape
    w = wa * wb * np.outer(_tukey(ny), _tukey(nx))
    if float(w.mean()) < 0.01:
        return None

    def clean(d):
        x = d.copy()
        cw = w.sum(0)
        x = x - ((x * w).sum(0) / np.maximum(cw, 1e-9))[None, :]
        rw = w.sum(1)
        x = x - ((x * w).sum(1) / np.maximum(rw, 1e-9))[:, None]
        return x * w

    A = np.fft.fft2(clean(da))
    B = np.fft.fft2(clean(db))
    R = B * np.conj(A)
    R = R / (np.abs(R) + 1e-12)
    ky = np.fft.fftfreq(ny)[:, None]
    kx = np.fft.fftfreq(nx)[None, :]
    k2 = ky ** 2 + kx ** 2
    G = np.exp(-k2 / (2 * lp ** 2)) * (1 - np.exp(-k2 / (2 * 0.008 ** 2)))
    G[0, :] = 0.0
    G[:, 0] = 0.0
    r = np.fft.ifft2(R * G).real
    j, i = np.unravel_index(int(np.argmax(r)), r.shape)

    def parabola(v0, vm, vp):
        d = vm - 2 * v0 + vp
        return 0.0 if d == 0 else 0.5 * (vm - vp) / d
    dx = i + parabola(r[j, i], r[j, (i - 1) % nx], r[j, (i + 1) % nx])
    dy = j + parabola(r[j, i], r[(j - 1) % ny, i], r[(j + 1) % ny, i])
    dx = dx - nx if dx > nx / 2 else dx
    dy = dy - ny if dy > ny / 2 else dy
    q = float((r[j, i] - r.mean()) / (r.std() + 1e-12))
    return {"dx": float(dx), "dy": float(-dy), "q": q}


# ---------------------------------------------------------------- microscope helpers
def _set_mag(m, nominal):
    mags = list(m.optics.magnification.available_values)
    best = min(mags, key=lambda v: abs(math.log(float(v.nominal) / float(nominal))))
    m.optics.magnification.value = best
    return float(best.nominal)


def _grab(m, n, exposure):
    r = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, exposure)
    px = None
    try:
        px = float(r.metadata.binary_result.pixel_size.x)
    except Exception:
        pass
    return np.asarray(r.data, dtype=float), px


def _lit(img):
    try:
        fl = diagnose(img).get("flags", [])
    except Exception:
        return float(np.std(img)) > 0 and float(np.mean(img)) > 20
    return ("no_beam" not in fl) and ("uniform" not in fl or float(np.mean(img)) > 20)


def _spot(img):
    """A small bright beam spot on a dark field (low magnification search)."""
    s = ndi.gaussian_filter(np.asarray(img, float), 4)
    med = max(float(np.median(s)), 1.0)
    mx = float(s.max())
    return mx > 5 * med and float(np.mean(s > 0.5 * mx)) > 0.0005


def _beam_score(d):
    lit = float(d.get("lit_frac", 0.0))
    if lit >= 0.97:
        return 2.0
    return lit - 0.5 * float(d.get("centre_off", 1.5))


def _centre_beam(m, n, exposure):
    """Centre the illumination with a beam shift calibrated on the fly (2 trial moves). Keeps the best state."""
    dfl = m.optics.deflectors
    bs = dfl.beam_shift
    x0, y0 = float(bs.x), float(bs.y)
    img, px = _grab(m, n, exposure)
    d = diagnose(img)
    info = {"lit_before": round(float(d.get("lit_frac", 0)), 3), "off_before": d.get("centre_off")}
    if float(d.get("lit_frac", 0)) >= 0.97 or "centre_dx" not in d or not px:
        info["action"] = "none (field fully lit or no beam edge)"
        return info
    field = px * img.shape[1]
    best = (_beam_score(d), x0, y0)
    c0 = np.array([d["centre_dx"], d["centre_dy"]])
    delta = 0.15 * field
    J = np.zeros((2, 2))

    def meas(x, y):
        dfl.beam_shift = Point(x, y)
        im, _ = _grab(m, n, exposure)
        return diagnose(im)

    try:
        for k in range(2):
            got = None
            for sgn in (1.0, -1.0):
                dx, dy = (sgn * delta, 0.0) if k == 0 else (0.0, sgn * delta)
                dd = meas(x0 + dx, y0 + dy)
                if _beam_score(dd) > best[0]:
                    best = (_beam_score(dd), x0 + dx, y0 + dy)
                if "centre_dx" in dd:
                    got = (sgn * delta, np.array([dd["centre_dx"], dd["centre_dy"]]))
                    break
            if got is None:
                raise RuntimeError("beam lost during calibration")
            J[:, k] = (got[1] - c0) / got[0]
        if abs(np.linalg.det(J * delta)) < 0.003:
            raise RuntimeError("beam shift calibration degenerate")
        x, y, c = x0, y0, c0
        for _ in range(3):
            step = -np.linalg.solve(J, c)
            nrm = float(np.hypot(*step))
            if nrm > 1.5 * field:
                step = step * (1.5 * field / nrm)
            x, y = x + float(step[0]), y + float(step[1])
            dd = meas(x, y)
            sc = _beam_score(dd)
            if sc > best[0]:
                best = (sc, x, y)
            if dd.get("lit_frac", 0) >= 0.97 or "centre_dx" not in dd or dd.get("centre_off", 1) < 0.08:
                break
            c = np.array([dd["centre_dx"], dd["centre_dy"]])
        info["action"] = "calibrated centring"
    except Exception as e:
        info["action"] = "centring aborted: %s" % str(e)[:80]
    dfl.beam_shift = Point(best[1], best[2])
    info["beam_shift_moved_nm"] = [round((best[1] - x0) * 1e9, 1), round((best[2] - y0) * 1e9, 1)]
    info["score_best"] = round(best[0], 3)
    return info


def _find_beam(m, P, state, suspect):
    """Verified recovery ladder. Returns (ok, log)."""
    n, ex = 256, P["exposure_s"]
    log = []

    def check(tag, exposure=None):
        try:
            img, px = _grab(m, n, exposure or ex)
        except Exception as e:
            log.append({"step": tag, "error": str(e)[:60]})
            return False, None
        ok = _lit(img) or _spot(img)
        log.append({"step": tag, "lit": bool(ok), "mean": round(float(img.mean()), 2)})
        return ok, px

    if not suspect:
        ok, _ = check("verify")
        if ok:
            return True, log
    try:
        m.optics.unblank()
    except Exception as e:
        log.append({"step": "unblank failed", "error": str(e)[:60]})
    ok, _ = check("unblank")
    if ok:
        return True, log
    for tag, fn in (("screen retract", lambda: m.detectors.screen.retract()),
                    ("camera insert", lambda: m.detectors.get_camera_detector(CameraType.BM_CETA).insert())):
        try:
            fn()
            log.append({"step": tag})
        except Exception as e:
            log.append({"step": tag + " failed", "error": str(e)[:60]})
    ok, _ = check("retract/insert")
    if ok:
        return True, log

    dfl = m.optics.deflectors
    try:
        b0 = dfl.beam_shift
        bx, by = float(b0.x), float(b0.y)
    except Exception:
        bx, by = 0.0, 0.0
    mags = list(P["search_mags"])
    px = None
    mg = None
    for mag in mags:
        try:
            mg = _set_mag(m, mag)
        except Exception as e:
            log.append({"step": "set mag failed", "error": str(e)[:60]})
            continue
        ok, px = check("look at %g x" % mg)
        if ok:
            log.append({"centre": _centre_beam(m, n, ex)})
            return True, log
    # beam-shift search at the lowest magnification reached
    if not px:
        pn = state.get("pixel_nm") or 1.2
        smag = state.get("mag") or 98000.0
        px = pn * 1e-9 * (512.0 / n) * smag / float(mg or mags[-1])
    field = px * n
    cands = [("abs", 0.0, 0.0)]
    for (i, j) in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1),
                   (2, 0), (-2, 0), (0, 2), (0, -2), (2, 2), (-2, -2), (2, -2), (-2, 2)):
        cands.append(("rel", i * field, j * field))
    for kind, a, b in cands:
        x, y = (a, b) if kind == "abs" else (bx + a, by + b)
        try:
            dfl.beam_shift = Point(x, y)
        except Exception:
            continue
        ok, _ = check("beam shift %s (%.2f, %.2f) um" % (kind, x * 1e6, y * 1e6))
        if ok:
            log.append({"centre": _centre_beam(m, n, ex)})
            return True, log
    try:
        dfl.beam_shift = Point(bx, by)
    except Exception:
        pass
    # intensity steps
    try:
        I0 = float(m.optics.intensity)
        for dI in (0.1, -0.1, 0.2, -0.2):
            m.optics.intensity = float(min(1.0, max(0.0, I0 + dI)))
            ok, _ = check("intensity %.3f" % (I0 + dI))
            if ok:
                log.append({"centre": _centre_beam(m, n, ex)})
                return True, log
        m.optics.intensity = I0
    except Exception as e:
        log.append({"step": "intensity failed", "error": str(e)[:60]})
    ok, _ = check("long exposure", exposure=1.0)
    if ok:
        P["exposure_s"] = 1.0
        return True, log
    return False, log


def _pairs(m, tilt, n, exposure, lp):
    d = m.optics.deflectors
    b0 = d.beam_tilt
    bx, by = float(b0.x), float(b0.y)
    fr = {}
    px = None
    try:
        for key, (tx, ty) in (("xp", (tilt, 0.0)), ("xm", (-tilt, 0.0)), ("yp", (0.0, tilt)), ("ym", (0.0, -tilt))):
            d.beam_tilt = Point(bx + tx, by + ty)
            fr[key], p = _grab(m, n, exposure)
            px = px or p
    finally:
        d.beam_tilt = Point(bx, by)
    lit = all(_lit(fr[k]) for k in fr)
    return _shift(fr["xm"], fr["xp"], lp), _shift(fr["ym"], fr["yp"], lp), px, lit


def _measure(m, lenses_um, extra_um, tilt, P):
    """Two-lens beam-tilt measurement of the height error e (m). Weak (near-focus) lenses are replaced by extras."""
    focus = m.optics.focusing.tem
    recs, good, px = [], [], None
    queue = list(lenses_um) + list(extra_um)
    for k, L in enumerate(queue):
        if k >= len(lenses_um) and len(good) >= 2:
            break
        focus.defocus = L * 1e-6
        try:
            Lr = float(focus.defocus)
        except Exception:
            Lr = L * 1e-6
        if any(abs(Lr - r["L"]) < 1e-7 for r in recs):
            continue
        sx, sy, p, lit = _pairs(m, tilt, P["size_px"], P["exposure_s"], P["lowpass_cyc_px"])
        px = px or p
        q = min(sx["q"] if sx else 0.0, sy["q"] if sy else 0.0)
        r = {"L": Lr, "x": sx, "y": sy, "lit": lit, "q": q}
        recs.append(r)
        if lit and q >= P["q_min"]:
            good.append(r)
    info = {"lens_um": [round(r["L"] * 1e6, 2) for r in recs], "q": [round(r["q"], 1) for r in recs],
            "lit": [bool(r["lit"]) for r in recs]}
    if not px:
        info["reason"] = "no pixel size"
        return {"valid": False, "info": info}
    if len(good) < 2:
        info["reason"] = "fewer than 2 lens values with a strong correlation"
        return {"valid": False, "info": info}
    best = None
    for i in range(len(good)):
        for j in range(i + 1, len(good)):
            sep = abs(good[i]["L"] - good[j]["L"])
            if best is None or sep > best[0]:
                best = (sep, good[i], good[j])
    r1, r2 = best[1], best[2]
    if r1["L"] < r2["L"]:
        r1, r2 = r2, r1
    info["used_um"] = [round(r1["L"] * 1e6, 2), round(r2["L"] * 1e6, 2)]
    c0 = 2 * tilt / px
    dL = r1["L"] - r2["L"]
    est = {}
    for ax in ("x", "y"):
        v1, v2 = r1[ax], r2[ax]
        a_inf = {}
        a = np.array([v1["dx"], v1["dy"]])
        b = np.array([v2["dx"], v2["dy"]])
        a_inf["v_px"] = [[round(float(t), 2) for t in a], [round(float(t), 2) for t in b]]
        diff = a - b
        nd = float(np.hypot(*diff))
        if nd < 1e-6 or dL == 0:
            a_inf["fail"] = "no shift change between lens values"
            info[ax] = a_inf
            continue
        u = diff / nd
        ratio = nd / (abs(dL) * c0)
        s1, s2 = float(a @ u), float(b @ u)
        e = 0.5 * (s1 + s2) / c0 - 0.5 * (r1["L"] + r2["L"])
        a_inf.update({"ratio": round(ratio, 3), "e_um": round(e * 1e6, 3)})
        ok = abs(ratio - 1.0) <= P["ratio_tol"]
        a_inf["ok"] = bool(ok)
        info[ax] = a_inf
        if ok:
            est[ax] = e
    if len(est) == 2:
        ex, ey = est["x"], est["y"]
        e = 0.5 * (ex + ey)
        tol = max(P["agree_um"] * 1e-6, P["agree_frac"] * abs(e))
        info["agree"] = bool(abs(ex - ey) <= tol)
        if info["agree"]:
            info["e_um"] = round(e * 1e6, 3)
            return {"valid": True, "e": e, "info": info}
    info["reason"] = "valid axes=%s" % sorted(est)
    return {"valid": False, "info": info}


def _relocate(m, x0, y0, k, step_um):
    offs = [(1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, -1), (2, 0), (0, 2)]
    ox, oy = offs[k % len(offs)]
    m.specimen.stage.absolute_move(StagePosition(x=x0 + ox * step_um * 1e-6, y=y0 + oy * step_um * 1e-6))
    return [ox * step_um, oy * step_um]


def _loop(m, label, plan, tilt, rounds, stop_um, P, log, reloc, x0, y0, zs):
    """plan(i) -> (lenses, extras) for the i-th valid round."""
    stage = m.specimen.stage
    done, fails, last = 0, 0, None
    while done < rounds and fails <= P["max_relocations"] + 1:
        lenses, extras = plan(done)
        res = _measure(m, lenses, extras, tilt, P)
        entry = {"stage": label, "tilt_mrad": round(tilt * 1e3, 2), **res["info"]}
        if not res["valid"]:
            # single-axis rescue (bench 16 Dec, seeds 1001 / 1008, start -66 / -63 um): far from eucentric one tilt
            # axis can be garbage while the other is exact and repeatable. Accept ONE axis only if it is very
            # consistent (|ratio - 1| <= single_ratio_tol), the error is large (>= single_min_um, so the final
            # rounds near eucentric are always checked on both axes), and a second measurement agrees with it.
            info = res["info"]
            axes = [ax for ax in ("x", "y") if isinstance(info.get(ax), dict) and info[ax].get("ok")
                    and abs(info[ax].get("ratio", 9.0) - 1.0) <= P["single_ratio_tol"]
                    and info[ax].get("e_um") is not None]
            if len(axes) == 1 and abs(info[axes[0]]["e_um"]) >= P["single_min_um"]:
                e1 = info[axes[0]]["e_um"] * 1e-6
                prev = [c for c in zs["single"] if abs(c - e1) <= max(P["agree_um"] * 1e-6, P["agree_frac"] * abs(e1))]
                if prev:
                    res = {"valid": True, "e": 0.5 * (e1 + prev[-1]), "info": info}
                    entry["single_axis"] = {"axis": axes[0], "e_um": [round(prev[-1] * 1e6, 3), round(e1 * 1e6, 3)]}
                else:
                    zs["single"].append(e1)
                    entry["single_axis_candidate"] = {"axis": axes[0], "e_um": round(e1 * 1e6, 3)}
        if not res["valid"]:
            fails += 1
            if reloc["n"] < P["max_relocations"]:
                entry["action"] = "invalid -> relocate xy %s um" % _relocate(m, x0, y0, reloc["n"], P["relocate_um"])
                reloc["n"] += 1
                log.append(entry)
                continue
            entry["action"] = "invalid, no relocation left"
            log.append(entry)
            break
        e = res["e"]
        # sign safeguard: a large move that made the error grow -> the Z sign is reversed
        if zs["last_e"] is not None and abs(zs["last_move"]) > 2e-6 and abs(e) > 1.5 * abs(zs["last_e"]):
            zs["sign"] *= -1.0
            entry["z_sign_flipped"] = True
        done += 1
        last = e
        if abs(e) < P["min_move_um"] * 1e-6:
            entry["action"] = "within %.2f um: no move" % P["min_move_um"]
            log.append(entry)
            zs["last_e"], zs["last_move"] = e, 0.0
            break
        lim = P["max_move_um"] * 1e-6
        move = float(np.clip(-e * zs["sign"], -lim, lim))
        z = float(stage.position.z)
        stage.absolute_move(StagePosition(z=z + move))
        zs["single"] = []                                  # the height changed: old single-axis candidates are stale
        entry["dz_um"] = round(move * 1e6, 3)
        log.append(entry)
        zs["last_e"], zs["last_move"] = e, move
        if abs(e) < stop_um * 1e-6:
            break
    return done, last


# ---------------------------------------------------------------- the skill
def run(m, coarse_mag=20000, fine_mag=50000, tilt_mrad=1.0,
        first_lens_um=(30.0, -30.0), first_extra_um=(0.0, -15.0),
        coarse_lens_um=(-10.0, -30.0), coarse_extra_um=(-20.0,),
        fine_lens_um=(-6.0, -18.0), fine_extra_um=(-12.0,),
        coarse_rounds=3, fine_rounds=3, coarse_done_um=20.0, tolerance_um=0.15, min_move_um=0.05,
        ratio_tol=0.2, agree_um=0.5, agree_frac=0.08, q_min=6.0, max_move_um=150.0, relocate_um=2.0,
        single_ratio_tol=0.05, single_min_um=5.0, max_relocations=4, exposure_s=0.2, size_px=512, centre_beam=True, lowpass_cyc_px=0.15,
        search_mags=(20000, 5000), **_):
    try:                                                  # team protocol 0: prerequisite C2 centring first
        c2_prereq = kit_centre_c2(m)
    except Exception as e:
        c2_prereq = {"error": repr(e)[:160]}
    try:
        state = survey(m)
    except Exception as e:
        state = {"survey_error": repr(e)[:160]}
    flags = list(state.get("flags", [])) if isinstance(state, dict) else []
    decisions = {"start_flags": flags}
    decisions["c2_prereq"] = c2_prereq
    log = []
    P = {"size_px": int(size_px), "exposure_s": float(exposure_s), "lowpass_cyc_px": float(lowpass_cyc_px),
         "single_ratio_tol": float(single_ratio_tol), "single_min_um": float(single_min_um),
         "ratio_tol": float(ratio_tol), "q_min": float(q_min), "agree_um": float(agree_um),
         "agree_frac": float(agree_frac), "max_move_um": float(max_move_um), "relocate_um": float(relocate_um),
         "max_relocations": int(max_relocations), "min_move_um": float(min_move_um),
         "search_mags": list(search_mags)}
    stage = m.specimen.stage
    focus = m.optics.focusing.tem
    start_mag = state.get("mag")
    start_def = float(state.get("defocus_um", 0.0)) * 1e-6
    z_start = None
    tilt = float(tilt_mrad) * 1e-3
    try:
        p0 = stage.position
        x0, y0, z_start = float(p0.x), float(p0.y), float(p0.z)
        reloc = {"n": 0}
        zs = {"sign": 1.0, "last_e": None, "last_move": 0.0, "single": []}

        suspect = bool(state.get("blanked", False)) or ("no_beam" in flags) or ("frame_error" in state)
        decisions["beam"] = ("start blanked/no beam -> recovery ladder (unblank, retract/insert, low-mag look, "
                             "beam-shift search, intensity, long exposure)" if suspect
                             else "beam visible at start -> verify only")
        beam_ok, actions = _find_beam(m, P, state, suspect)
        decisions["beam_actions"] = actions
        if not beam_ok:
            decisions["abort"] = "no beam on the camera after the whole recovery ladder: Z left untouched"
            return {"state": state, "decisions": decisions, "z_m": z_start, "log": log}

        # coarse
        mg = _set_mag(m, coarse_mag)
        decisions["coarse"] = ("%g x, tilt %.1f mrad; first lenses %s (large |L+e| for any start error, extras %s "
                               "if a lens lands near focus), then %s" % (mg, tilt_mrad, list(first_lens_um),
                                                                         list(first_extra_um), list(coarse_lens_um)))
        if centre_beam:
            decisions["centring_coarse"] = _centre_beam(m, P["size_px"], P["exposure_s"])

        def plan_c(i):
            return (list(first_lens_um), list(first_extra_um)) if i == 0 else \
                (list(coarse_lens_um), list(coarse_extra_um))
        nc, ec = _loop(m, "coarse", plan_c, tilt, int(coarse_rounds), coarse_done_um, P, log, reloc, x0, y0, zs)
        decisions["coarse_result"] = {"valid_rounds": nc, "last_e_um": None if ec is None else round(ec * 1e6, 3)}

        # fine
        mg = _set_mag(m, fine_mag)
        decisions["fine"] = "%g x, tilt %.1f mrad, lens %s um" % (mg, tilt_mrad, list(fine_lens_um))
        if centre_beam:
            decisions["centring_fine"] = _centre_beam(m, P["size_px"], P["exposure_s"])

        def plan_f(i):
            return list(fine_lens_um), list(fine_extra_um)
        nf, ef = _loop(m, "fine", plan_f, tilt, int(fine_rounds), tolerance_um, P, log, reloc, x0, y0, zs)
        decisions["fine_result"] = {"valid_rounds": nf, "last_e_um": None if ef is None else round(ef * 1e6, 3)}
        if nf == 0:
            mg = _set_mag(m, coarse_mag)
            decisions["fallback"] = "no valid fine measurement -> extra rounds at %g x with coarse lenses" % mg
            reloc["n"] = max(0, reloc["n"] - 2)

            def plan_b(i):
                return list(coarse_lens_um), list(coarse_extra_um)
            nb, eb = _loop(m, "fallback", plan_b, tilt, 3, 0.2, P, log, reloc, x0, y0, zs)
            decisions["fallback_result"] = {"valid_rounds": nb,
                                            "last_e_um": None if eb is None else round(eb * 1e6, 3)}
    except Exception as e:
        decisions["error"] = repr(e)[:200]
    finally:
        try:
            focus.defocus = start_def
        except Exception:
            pass
        try:
            if start_mag:
                _set_mag(m, start_mag)
        except Exception:
            pass
    try:
        z_end = float(stage.position.z)
    except Exception:
        z_end = None
    return {"state": state, "decisions": decisions, "z_m": z_end, "z_start_m": z_start,
            "dz_total_um": None if (z_end is None or z_start is None) else round((z_end - z_start) * 1e6, 3),
            "log": log}
