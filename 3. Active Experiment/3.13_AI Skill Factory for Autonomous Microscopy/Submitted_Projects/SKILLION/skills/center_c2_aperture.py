"""Centre the C2 condenser aperture.

Physics: an off-centre C2 aperture makes the beam spot WALK sideways when the C2 intensity is swept through
crossover. The column also has a fixed walk of its own (C2 lens slightly off axis). So the goal is
"measured walk == TARGET_WALK", where TARGET_WALK was calibrated once by the factory. 17 Dec challenge update: the
C2 task now runs with the beam on the C2 lens axis, so the centred aperture is the one with no walk (TARGET_WALK = 0;
it was (114.4, -85.9) px per unit intensity before).

Steps:
0. survey() first. If the beam is missing, try unblank(). Find the spot at 8300x, spreading the beam if needed.
1. Centre the spot with beam shift. The Jacobian is calibrated with a big step and refined by Broyden updates,
   so a spot clipped at the camera edge cannot cause overshoot.
2. Measure the walk with a line fit of the spot centroid over 5 intensities. Redo it after recentring if the
   spot was clipped or off centre.
3. Aperture Jacobian from two probe moves (recentring before each walk). Then a Newton loop with Broyden
   updates; keep the best position.
"""
import math

import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point
# ---- skillkit (inlined) ----
"""Helpers a skill may import (`from skillkit import ...`); the bundler inlines this file into every delivered skill,
so it obeys the skill rules: numpy / scipy / scikit-image / math only, no I/O, no call to the twin console.

Image metrics (perception). The same functions run in two places:
  - in a skill, to decide what to do next (`diagnose`, cheap);
  - in the factory, on every frame the skill acquired (`frame_metrics(full=True)`), stored with the twin's ground
    truth in runs/<run>/metrics.jsonl, to check which metric really tracks focus, height, beam centring...

All functions take a 2-D array (any dtype). Work is done on a copy binned to <= 512 px for speed."""
import math

import numpy as np
from scipy import ndimage as ndi

KIT_VERSION = 1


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


def survey(m, n=512, exposure=0.1, return_image=False):
    """STEP 1 of every skill: extract the seed's starting state BEFORE choosing any image processing.
    Reads the column (changes nothing) and takes ONE frame at the current settings. Returns a flat dict:
      readings: mag, intensity, defocus_um, beam_shift, beam_tilt, stage_um [x, y, z, alpha_deg], blanked, pixel_nm
      frame:    diagnose() numbers (lit_frac, centre_dx/dy, centre_off, contrast, ...) and `flags`
                (no_beam, saturated, uniform, beam_off_centre, beam_clipped, empty_field)
      specimen: n_particles, diam_px_median, aspect_median... when the beam is on the field.
    Never raises: a failed reading is left out (frame_error says why the frame failed).
    return_image=True returns (state, image) so the frame can be reused."""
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

# ---- end of skillkit ----


SKILL = {"name": "center_c2_aperture", "task": "center_c2_aperture", "instrument": "TEM",
         "description": "Centre the C2 aperture: survey first, find and centre the spot (beam-shift Jacobian "
                        "with Broyden refinement, clip detection), measure the spot walk vs C2 intensity, and "
                        "move the aperture (Jacobian + Broyden) until the walk equals the column's own walk.",
         "parameters": {"intensities": "5 values 0.42..0.54", "probe_um": 3.0, "rounds": 5,
                        "tolerance_px": 2.0, "bs_step_m": 3e-7, "centre_tol_px": 8.0,
                        "max_offcentre_px": 60.0}}

TARGET_WALK = np.array([0.0, 0.0])      # 17 Dec challenge update: the beam runs on the C2 lens axis, so the centred aperture is the one with no walk
MAG_LABEL_NOMINAL = 8300
N = 512


def set_magnification(m, nominal):
    mags = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(
        mags, key=lambda v: (abs(math.log(v.nominal / nominal)), v.magnification_sub_mode != "SA"))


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


def beam_centre(m, n=N, exposure=0.05):
    """Return (centre xy or None, clipped flag, lit fraction). Noise-robust (kit_spot_in): no fake centre on noise."""
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, exposure).data.astype(float)
    return kit_spot_in(im)


def centre_beam(m, intensity, J=None, step=3e-7, tol=8.0, max_iter=7, log=None):
    """Spot to the camera centre with beam shift. J: px per metre (2x2), refined by Broyden updates."""
    d = m.optics.deflectors
    m.optics.intensity = intensity
    target = np.array([N / 2, N / 2])
    c, clipped, _ = beam_centre(m)
    if c is None:
        return J, None
    if J is None:
        b0 = d.beam_shift
        d.beam_shift = Point(b0.x + step, b0.y); cx, _, _ = beam_centre(m)
        d.beam_shift = Point(b0.x, b0.y + step); cy, _, _ = beam_centre(m)
        d.beam_shift = Point(b0.x, b0.y)
        if cx is None or cy is None:
            J = np.eye(2) * (70.0 / 1e-7)          # fallback scale (~70 px per 100 nm)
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
        lim = 3e-6                                    # cap one move at 3 um of beam shift
        nm = np.hypot(*move)
        if nm > lim:
            move = move * lim / nm
        b = d.beam_shift
        d.beam_shift = Point(b.x + move[0], b.y + move[1])
        c_new, clipped_new, _ = beam_centre(m)
        if c_new is None:                            # lost the spot: undo half
            d.beam_shift = Point(b.x + 0.5 * move[0], b.y + 0.5 * move[1])
            c_new, clipped_new, _ = beam_centre(m)
            if c_new is None:
                d.beam_shift = b
                c_new, clipped_new, _ = beam_centre(m)
                if c_new is None:
                    return J, None
                J = J * 2.0                          # we overshot: the beam moves more than J said
            else:
                move = 0.5 * move
                dc = c_new - c
                J = J + np.outer(dc - J @ move, move) / (move @ move)
        else:
            dc = c_new - c
            J = J + np.outer(dc - J @ move, move) / (move @ move)
        c, clipped = c_new, clipped_new
    if log is not None:
        log.append({"centred_px": [round(float(v), 1) for v in c], "clipped": clipped})
    return J, c


def measure_walk(m, intensities, mid):
    """Slope (px / unit intensity), predicted centre at mid, any-clipped flag. Sweep from below (hysteresis)."""
    m.optics.intensity = float(intensities[0]) - 0.05
    cs, Is, clipped = [], [], False
    for value in intensities:
        m.optics.intensity = float(value)
        c, cl, _ = beam_centre(m)
        if c is None:
            clipped = True
            continue
        clipped = clipped or cl
        cs.append(c); Is.append(value)
    if len(cs) < 3:
        return None, None, True
    cs, Is = np.array(cs), np.array(Is, dtype=float)
    A = np.vstack([Is, np.ones(len(Is))]).T
    coef, *_ = np.linalg.lstsq(A, cs, rcond=None)
    return coef[0], coef[0] * mid + coef[1], clipped


def run(m, intensities=(0.42, 0.45, 0.48, 0.51, 0.54), probe_um=3.0, rounds=5, tolerance_px=2.0,
        bs_step_m=3e-7, centre_tol_px=8.0, max_offcentre_px=60.0, **_):
    state = survey(m)
    flags = list(state.get("flags", [])) if isinstance(state, dict) else []
    decisions = {"start_flags": flags}
    log = []
    if "no_beam" in flags:
        try:
            m.optics.unblank()
            decisions["unblank"] = "no_beam flagged: called optics.unblank() (beam may also be off the field)"
        except Exception as e:  # noqa
            decisions["unblank"] = "unblank failed: %s" % e

    c2 = m.optics.aperture_mechanisms.C2
    start_mag, start_intensity = m.optics.magnification.value, m.optics.intensity
    set_magnification(m, MAG_LABEL_NOMINAL)
    decisions["mag"] = "SA ~8300x: the spot is a small disc in the field and TARGET_WALK is calibrated there"
    Is = np.asarray(intensities, dtype=float)
    mid = float(np.median(Is))

    # find the spot: start at crossover, spread the beam if it is not in the field
    found_at = None
    for I in (mid, 0.42, 0.38):
        m.optics.intensity = I
        c, _, _ = beam_centre(m)
        if c is not None:
            found_at = I
            break
    decisions["spot_found_at_intensity"] = found_at
    if found_at is None:
        m.optics.magnification.value = start_mag
        m.optics.intensity = start_intensity
        return {"state": state, "decisions": decisions, "success": False, "reason": "no beam spot found",
                "log": log}

    Jb, _ = centre_beam(m, found_at, None, bs_step_m, centre_tol_px, log=log)
    if found_at != mid:
        Jb, _ = centre_beam(m, mid, Jb, bs_step_m, centre_tol_px, log=log)

    def walk_centred():
        nonlocal Jb
        w, cmid, clipped = measure_walk(m, Is, mid)
        off = None if cmid is None else float(np.hypot(*(cmid - N / 2)))
        if w is None or clipped or off is None or off > max_offcentre_px:
            Jb, _ = centre_beam(m, mid, Jb, bs_step_m, centre_tol_px, log=log)
            w, cmid, clipped = measure_walk(m, Is, mid)
            log.append({"walk_remeasured": True, "clipped": clipped})
        return w

    p0 = c2.position
    w0 = walk_centred()
    step = probe_um * 1e-6
    c2.position = Point(p0.x + step, p0.y)
    Jb, _ = centre_beam(m, mid, Jb, bs_step_m, centre_tol_px)
    wx = walk_centred()
    c2.position = Point(p0.x, p0.y + step)
    Jb, _ = centre_beam(m, mid, Jb, bs_step_m, centre_tol_px)
    wy = walk_centred()
    c2.position = Point(p0.x, p0.y)
    Jb, _ = centre_beam(m, mid, Jb, bs_step_m, centre_tol_px)
    J = np.column_stack([(wx - w0) / step, (wy - w0) / step])
    decisions["aperture_jacobian"] = "probe +%.1f um x and y, Broyden-refined after each move" % probe_um

    walk = w0
    best = (float(np.hypot(*(TARGET_WALK - walk))), np.array([p0.x, p0.y]))
    for _ in range(rounds):
        error = TARGET_WALK - walk
        en = float(np.hypot(*error))
        log.append({"walk_px": [round(float(v), 1) for v in walk], "error_px": round(en, 2)})
        if en < best[0]:
            p = c2.position
            best = (en, np.array([p.x, p.y]))
        if en < tolerance_px:
            break
        try:
            move = np.linalg.solve(J, error)
        except np.linalg.LinAlgError:
            break
        nm = np.hypot(*move)
        if nm > 30e-6:
            move = move * 30e-6 / nm
        p = c2.position
        c2.position = Point(p.x + move[0], p.y + move[1])
        Jb, _ = centre_beam(m, mid, Jb, bs_step_m, centre_tol_px)
        new_walk = walk_centred()
        if new_walk is None:
            break
        dw = new_walk - walk
        J = J + np.outer(dw - J @ move, move) / (move @ move)
        walk = new_walk
    final_err = float(np.hypot(*(TARGET_WALK - walk)))
    if final_err < best[0]:
        p = c2.position
        best = (final_err, np.array([p.x, p.y]))
    else:
        p = c2.position
        if np.hypot(p.x - best[1][0], p.y - best[1][1]) > 1e-9:
            c2.position = Point(float(best[1][0]), float(best[1][1]))
            decisions["returned_to_best"] = round(best[0], 2)

    m.optics.magnification.value = start_mag
    m.optics.intensity = start_intensity
    return {"state": state, "decisions": decisions, "success": best[0] < 5.0,
            "final_walk_error_px": round(best[0], 2),
            "aperture_m": [c2.position.x, c2.position.y], "log": log}
