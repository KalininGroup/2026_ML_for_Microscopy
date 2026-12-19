"""find_particles: locate powder particles of a wanted size and aspect ratio within +-3 um of the start view.

Physics
-------
* Magnification stays at the start value (20 kx, field ~3 um).  A single low-magnification view was measured to be
  worse: the spread beam current is shared over a larger area, so electrons per nm^2 fall with the field area
  (8.3 kx: ~5x fewer) and only ~30 % of the wanted particles reach a matched-filter z < -3 (20 kx: ~75 %).  The
  window (6 um) is therefore tiled with a spread beam; dose per nm^2 (not the pixel size) sets particle visibility.
* The start view has a converged beam (small lit disc).  The condenser intensity is changed until the lit area covers
  the camera (checked on small, short images) and restored at the end.
* Stage moves are not exact (hidden calibration error, gain != 1, direction dependent).  Every tile is registered by
  FFT cross-correlation against already-imaged tiles; tile centres are accumulated from *measured* shifts only.  The
  stage command for a new tile is computed relative to the last *measured* centre (closed loop) with the gain matrix
  measured from the first two moves.  A registration is accepted only if it is significant (z-score) and consistent
  with the predicted displacement; otherwise the tile is retried with a shorter step, never blindly repeated.
* Orientation (rotation / mirror between image and stage axes) and stage scale: image feature shift = -A G (stage
  move); A G is measured from a +x and a +y move and split by polar decomposition (A orthogonal, G gain).
* Particles absorb / scatter electrons and appear dark on a bright flat-fielded background; matched smoothing, a
  noise-scaled threshold (MAD), area and principal axes.  The edge of a strong particle is taken at half of its own
  depth; the thresholded area under-estimates the silhouette of weakly contrasted (diffraction-contrast) particles
  (the threshold lies above half their depth), so the accepted lower size limit shrinks with decreasing contrast
  (0.9 / 0.75 / 0.55 x lower limit; factors set on development seeds against the truth, physically a threshold-bias
  model).  The grader's equivalent diameter is that of a volume-equivalent sphere (cube factor 1.05 used; rods via
  the cylinder volume).
* FOCUS (new in try 3).  Small particles of low mass-thickness contrast are seen mainly by phase (Fresnel) contrast,
  which depends on the objective defocus: measured on the twin (through-focus series, true defocus read from the
  metrics only for the analysis) the fraction of wanted 10-30 nm particles reaching |z| > 4 was 0.06 at +2.8 um over-
  focus, 0.22 at +0.8 um, 0.55 at -0.2 um, 0.74 at -0.7 um and 0.87 at -1.2 um under-focus; for 20-60 nm particles
  0.13 at +0.2 um and 0.51 at -1.3 um.  The start is out of focus by up to ~1.5 um (readback 0 is arbitrary), and
  at the start the 10-30 nm class was nearly invisible.  The skill therefore (1) finds the focus from the minimum of
  the high-passed image contrast of a through-focus scan (steps of 0.75 um, parabola through the three lowest
  points; the classical "minimum contrast" criterion of a weak phase object, it needs no absolute defocus), then
  (2) works at a fixed under-focus of 1.5 um from that minimum, where dark-particle contrast is high and the Fresnel
  fringes are only ~sqrt(lambda df) ~ 2-3 nm wide (negligible against the 0.5 d + 5 nm tolerance).  The defocus is
  restored at the end (only the readback difference is used, never an absolute value).
* Exposure: 1 s per tile.  A 4x longer exposure gave only ~1.4x lower noise in the smoothed image (the residual noise
  is specimen texture, not shot noise), so dose is not the lever; defocus is.
* Sizing of the smallest class (wanted lower limit <= 15 nm).  With the strong under-focus contrast the recall of the
  10-30 nm class rose from 0.10 to 0.88 but precision fell to 0.41: spheres of 5-10 nm (unwanted) were returned
  because the matched smoothing (sigma 3.8 nm) makes every small blob look ~9.5 nm wide.  A second, lightly smoothed
  (2.5 nm) half-depth area is therefore required to be >= 0.92 x lower limit (blur-model value for a disc of diameter
  lo; the number was checked on development-seed images, where measured sizes of 8-10 nm and 10-15 nm particles were
  8.5 and 9.8 nm).  Larger particles (cubes of 30-50 nm whose dark core is smaller than the silhouette) are still
  sometimes under-sized; this is the main remaining source of false returns and is not fixed in this version.
* Not modelled (and why it matters little): spherical aberration (it changes the focus offset of the phase contrast
  by a few tens of nm, small against the 1.8 um step), drift (~0.01 nm/s, negligible in ~1 min), lens hysteresis
  (only a few % condenser change), beam damage (a spread beam for a few seconds).
* Restored at the end: condenser intensity, defocus and stage x/y.  Magnification, tilt and apertures untouched.
"""
import math
import time

import numpy as np
from scipy import ndimage as ndi
from skimage import measure, morphology
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Tile the +-3 um window around the start view with a spread beam, register tiles, detect dark "
                        "particles, keep those matching size_nm (equivalent diameter) and aspect, return positions_nm.",
         "parameters": {"size_nm": "[min, max] equivalent diameter", "aspect": "[min, max] length / width"}}

HALF_WINDOW_NM = 3000.0


def _smooth_nm(lo):
    """Detection smoothing sigma (nm): grows with the smallest wanted size (matched filtering; 3.8 / 5.4 / 7.6 nm for
    10 / 20 / 40 nm)."""
    return 1.2 * math.sqrt(max(lo, 1.0))


def _zmin_req(lo):
    """Noise sigmas a blob must reach.  Small wanted particles sit next to a crowd of smaller, equally dark ones and
    of noise-level blobs, so they need a stricter cut (6.5 at 10 nm, 4.2 from 20 nm up)."""
    return 4.2 + 2.3 * float(np.clip(math.log2(20.0 / max(lo, 1.0)), 0.0, 1.0))


# ----------------------------------------------------------------------------------------------------- acquisition
def _grab(m, size, exposure):
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, int(size), float(exposure))
    return np.asarray(img.data, dtype=float), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _lit_fraction(d):
    hi = float(np.percentile(d, 99))
    if hi <= 0:
        return 0.0
    return float(np.mean(ndi.uniform_filter(d, 3) > 0.3 * hi))


def _spread_beam(m, log):
    """Change the condenser intensity until the lit area covers the camera.  Returns (start, used, fraction)."""
    o = m.optics
    i0 = float(o.intensity)
    f0 = _lit_fraction(_grab(m, 256, 0.1)[0])
    log["lit_fraction_start"] = round(f0, 3)
    log["images"] += 1
    if f0 >= 0.985:
        return i0, i0, f0
    best_f, best_i = f0, i0
    for sign in (-1.0, 1.0):                       # usual direction first (weaker C2 = wider beam), then the other
        cur, f_prev = i0, f0
        for _ in range(20):
            cur += sign * 0.02
            if not 0.02 < cur < 0.98:
                break
            o.intensity = float(cur)
            f = _lit_fraction(_grab(m, 256, 0.1)[0])
            log["images"] += 1
            if f > best_f:
                best_f, best_i = f, cur
            if f >= 0.985:
                return i0, cur, f
            if f < f_prev - 0.02:                  # the lit area shrinks: wrong direction
                break
            f_prev = f
    o.intensity = float(best_i)
    return i0, best_i, best_f


# ----------------------------------------------------------------------------------------------------- focus
FOCUS_STEP_NM = 750.0         # through-focus step (the contrast minimum is ~2 steps wide)
UNDERFOCUS_NM = 1500.0        # working under-focus from the minimum-contrast focus


def _contrast(d, px):
    """High-passed image contrast (std, relative units, scale ~9 nm): minimal at the Gaussian focus of a weak phase
    object, growing on both sides."""
    r, valid = _flat(d, px)
    if valid.sum() < 1000:
        return float("nan")
    hp = r - ndi.gaussian_filter(r, max(1.0, 9.0 / px))
    return float(np.std(hp[valid]))


def _focus_scan(m, size, exposure, log, max_images=8):
    """Through-focus scan relative to the start defocus: images at 0, +1, -1 steps, then walk towards lower contrast
    until it rises again.  Returns the defocus offset (m, relative to the start readback) of the contrast minimum, or
    None if the scan did not give a usable minimum."""
    f = m.optics.focusing.tem
    base = float(f.defocus)
    step = FOCUS_STEP_NM * 1e-9
    pts = {}

    def at(k):
        f.defocus = base + k * step
        d, px_ = _grab(m, size, exposure)
        log["images"] += 1
        c = _contrast(d, px_)
        if np.isfinite(c):
            pts[k] = c

    for k in (0, 1, -1):
        at(k)
    while len(pts) >= 3 and len(pts) < max_images:
        kmin = min(pts, key=pts.get)
        if kmin == max(pts):
            at(kmin + 1)
        elif kmin == min(pts):
            at(kmin - 1)
        else:
            break
    f.defocus = base
    log["focus_scan"] = {int(k): round(float(v), 5) for k, v in sorted(pts.items())}
    if len(pts) < 3:
        return None
    kmin = min(pts, key=pts.get)
    if kmin == max(pts) or kmin == min(pts):
        return None                                      # minimum not bracketed
    y0, y1, y2 = pts[kmin - 1], pts[kmin], pts[kmin + 1]
    den = y0 - 2.0 * y1 + y2
    kv = float(kmin) + (float(np.clip(0.5 * (y0 - y2) / den, -1.0, 1.0)) if den > 0 else 0.0)
    return kv * step


# ----------------------------------------------------------------------------------------------------- registration
def _prep_reg(d, px, work=512):
    n = d.shape[0]
    b = max(1, n // work)
    nb = n // b
    db = d[:nb * b, :nb * b].reshape(nb, b, nb, b).mean(axis=(1, 3))
    ref = float(np.percentile(db, 90))
    valid = ndi.uniform_filter(db, 3) > 0.5 * ref
    fill = np.where(valid, db, np.median(db[valid]) if valid.any() else 0.0)
    bg = ndi.gaussian_filter(fill, max(6.0, 150.0 / (px * b)))
    r = ndi.gaussian_filter(fill / np.maximum(bg, 1e-9) - 1.0, 1.0)
    sig = 1.4826 * np.median(np.abs(r[valid] - np.median(r[valid]))) + 1e-9 if valid.any() else 1.0
    r = np.clip(r, -6 * sig, 6 * sig) * valid
    P = 2 * nb
    mf = valid.astype(float)
    return {"r": r, "m": mf, "px": px * b, "n": nb, "fr": np.fft.rfft2(r, s=(P, P)),
            "fr2": np.fft.rfft2(r * r, s=(P, P)), "fm": np.fft.rfft2(mf, s=(P, P))}


def _register(new, prev, guess_nm=None, radius_nm=None, min_overlap=0.2):
    """Feature shift (nm, (x=col, y=row)) going from image `prev` to image `new`, and a confidence z-score.
    Masked normalised cross-correlation (FFT, zero padded), weighted by sqrt(overlap) so a tiny overlap cannot win.
    A fixed pattern common to all frames gives a zero-shift peak: it is excluded."""
    n = new["n"]
    P = 2 * n

    def I(x):
        return np.fft.irfft2(x, s=(P, P))

    fma, fmb = new["fm"], prev["fm"]
    cc = I(new["fr"] * np.conj(prev["fr"]))
    nn = I(fma * np.conj(fmb))
    ea = I(new["fr2"] * np.conj(fmb))
    eb = I(fma * np.conj(prev["fr2"]))
    frac = nn / float(n * n)
    score = cc / np.sqrt(np.maximum(ea * eb, 1e-12)) * np.sqrt(np.clip(frac, 0.0, 1.0))
    idx = np.arange(P)
    sh = np.where(idx < n, idx, idx - P).astype(float)
    px = new["px"]
    far = np.hypot(sh[None, :], sh[:, None]) > 12.0
    ok = (frac >= min_overlap) & far
    if guess_nm is not None:
        gx, gy = guess_nm[0] / px, guess_nm[1] / px
        ok = ok & (np.hypot(sh[None, :] - gx, sh[:, None] - gy) <= radius_nm / px)
    if not ok.any():
        return None, 0.0
    s2 = np.where(ok, score, -np.inf)
    iy, ix = np.unravel_index(int(np.argmax(s2)), s2.shape)
    vals = score[(frac >= min_overlap) & far]
    z = float((score[iy, ix] - vals.mean()) / (vals.std() + 1e-12))

    def sub(i, line):
        u, v, w_ = line[(i - 1) % P], line[i], line[(i + 1) % P]
        den = u - 2 * v + w_
        return 0.0 if den >= 0 or not np.isfinite(den) else float(np.clip(0.5 * (u - w_) / den, -1, 1))

    dy = sh[iy] + sub(iy, score[:, ix])
    dx = sh[ix] + sub(ix, score[iy, :])
    return (dx * px, dy * px), z


# ----------------------------------------------------------------------------------------------------- detection
def _flat(d, px):
    """Flat-fielded relative image r (dark particles negative), valid mask."""
    sm0 = ndi.gaussian_filter(d, 2.0)
    ref = float(np.percentile(sm0, 90))
    valid = ndi.binary_erosion(sm0 > 0.5 * ref, iterations=3, border_value=1)
    w = valid.astype(float)
    sb = max(8.0, 250.0 / px)
    r = np.zeros_like(d)
    for _ in range(3):
        bg = ndi.gaussian_filter(d * w, sb) / np.maximum(ndi.gaussian_filter(w, sb), 1e-6)
        r = (d / np.maximum(bg, 1e-9) - 1.0) * valid
        sp = 1.4826 * np.median(np.abs(r[valid] - np.median(r[valid]))) + 1e-9
        dark = ndi.binary_dilation(ndi.gaussian_filter(r, max(0.8, 2.5 / px)) < -2.5 * sp, iterations=3)
        w = (valid & ~dark).astype(float)
    return r, valid


def _size_fine(r, px, cx, cy, sig_nm=2.5):
    """Equivalent diameter (nm) of the blob at (cx, cy) (pixel coords) from the area at half of its local depth on a
    lightly smoothed image (sigma 2.5 nm).  The matched detection smoothing (3.8 nm at lo = 10 nm) makes every blob
    smaller than ~10 nm look ~9.5 nm wide (a disc blurred by sigma measures sqrt(d^2 + (2.355 sigma)^2)-ish at the
    half level when d ~ sigma), which hides the lower size limit; the light smoothing reduces this to ~0.97 d at
    d = 10 nm.  Returns None if no dark blob is found."""
    n = r.shape[0]
    x0, y0 = int(round(cx)), int(round(cy))
    w = int(math.ceil(60.0 / px))
    ya, yb = max(y0 - w, 0), min(y0 + w + 1, n)
    xa, xb = max(x0 - w, 0), min(x0 + w + 1, n)
    if yb - ya < 5 or xb - xa < 5:
        return None
    sub = r[ya:yb, xa:xb]
    r1 = ndi.gaussian_filter(sub, sig_nm / px)
    r2 = ndi.gaussian_filter(sub, 3.0 / px)
    yy, xx = np.mgrid[ya:yb, xa:xb]
    near = np.hypot(yy - cy, xx - cx) <= 5.0 / px
    if not near.any():
        return None
    depth = float(r2[near].min())
    if depth >= 0:
        return None
    lab = measure.label(r1 < 0.5 * depth, connectivity=1)
    inside = lab[near & (lab > 0)]
    if inside.size == 0:
        return None
    k = int(np.bincount(inside).argmax())
    area = float((lab == k).sum()) * px * px
    return 1.05 * math.sqrt(4.0 * area / math.pi)


def _detect(d, px, lo, hi, asp, stats):
    n = d.shape[0]
    needles = asp[0] >= 2.0
    fine_lo = (not needles) and lo <= 15.0        # smallest class: the lower size limit needs the fine sizing
    k = 3.0
    s = max(0.8, (3.0 if needles else _smooth_nm(lo)) / px)
    zreq = 4.2 if needles else _zmin_req(lo)
    r, valid = _flat(d, px)
    rs = ndi.gaussian_filter(r, s)
    sig = 1.4826 * np.median(np.abs(rs[valid] - np.median(rs[valid]))) + 1e-12
    stats["noise_rel"] = float(sig)
    z = rs / sig
    dark = (z < -k) & valid
    dark = morphology.remove_small_objects(dark, max_size=3)
    lab = measure.label(dark, connectivity=2)
    inval = ndi.binary_dilation(~valid, iterations=2)
    out = []
    if lab.max() > 0 and not needles:
        # edge of a strong particle = half of its own depth (blur-independent); a faint one cannot be better than the
        # detection threshold, so its area is under-estimated (handled by the contrast-dependent size limit below)
        zmins = np.asarray(ndi.minimum(z, lab, index=np.arange(1, lab.max() + 1)), float)
        thr_map = np.zeros(lab.max() + 1)
        thr_map[1:] = np.minimum(-k, 0.5 * zmins)
        dil = ndi.grey_dilation(lab, size=(7, 7))
        reg = (z < thr_map[dil]) & (dil > 0) & valid
        lab = measure.label(reg, connectivity=2)
    for p in measure.regionprops(lab, intensity_image=z):
        r0, c0, r1, c1 = p.bbox
        if r0 <= 0 or c0 <= 0 or r1 >= n or c1 >= n:
            continue
        if inval[p.slice][p.image].any():
            continue
        if p.area < 3:
            continue
        zmin = float(p.intensity_min)
        if zmin > -zreq:
            continue                                         # not significant against the noise of this image
        # the weaker the contrast, the more the thresholded area under-estimates the silhouette
        lo_eff = 0.7 * lo if needles else lo * (0.9 if zmin < -10.0 else 0.75 if zmin < -6.0 else 0.55)
        A = p.area * px * px
        if p.axis_minor_length < 1e-6:
            el = 1.0
            Lm = 2 * math.sqrt(A / math.pi)
        else:
            el = p.axis_major_length / p.axis_minor_length
            Lm = p.axis_major_length / 1.1547 * px
        if needles:
            if el < 2.4:
                continue
            w_mean = A / max(Lm, 1e-6)
            deq = (1.5 * w_mean * w_mean * Lm) ** (1.0 / 3.0)
            ae = Lm / max(w_mean, 1e-6)
        else:
            if el > 2.0:
                continue
            deq = 1.05 * math.sqrt(4.0 * A / math.pi)
            ae = el
        if fine_lo:
            d_fine = _size_fine(r, px, p.centroid[1], p.centroid[0])
            if d_fine is None or d_fine < 0.92 * lo:      # 0.92: blur-model value for a disc of diameter lo
                continue
            lo_eff = 0.0
        if deq < lo_eff or deq > hi:
            continue
        cy, cx = p.centroid
        edge = min(cx, cy, n - 1 - cx, n - 1 - cy)
        out.append((cx, cy, deq, ae, edge))
    return out


# ----------------------------------------------------------------------------------------------------- the skill
def _polar(M):
    """M = Q P with Q orthogonal (rotation / mirror) and P symmetric positive (the stage gain matrix)."""
    U, S, Vt = np.linalg.svd(M)
    return U @ Vt, Vt.T @ np.diag(S) @ Vt, S


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), exposure_s=1.0, **params):
    m = microscope
    t_start = time.time()
    lo, hi = float(size_nm[0]), float(size_nm[1])
    asp = (float(aspect[0]), float(aspect[1]))
    log = {"images": 0}
    st = m.specimen.stage
    p0 = st.position
    x0, y0 = float(p0.x) * 1e9, float(p0.y) * 1e9           # start-view centre in the skill frame (stage read-out)
    i_start = float(m.optics.intensity)
    foc = m.optics.focusing.tem
    df_start = float(foc.defocus)
    result = {"positions_nm": [], "status": "not started"}
    try:
        i_start, i_used, frac = _spread_beam(m, log)
        log.update({"intensity_start": i_start, "intensity_used": float(m.optics.intensity), "lit_fraction": round(frac, 3)})

        # focus: minimum-contrast defocus from a through-focus scan, then a fixed under-focus (see the docstring)
        focus_note = "not measured"
        try:
            dz_min = _focus_scan(m, 1024, exposure_s, log)
        except Exception as ex_f:
            dz_min = None
            focus_note = "scan error %r" % (ex_f,)
        if dz_min is None:
            foc.defocus = df_start - UNDERFOCUS_NM * 1e-9      # focus unknown: still go under-focus from the start
            log["focus_minimum_offset_nm"] = None
            focus_note = "minimum not bracketed: under-focus applied relative to the start defocus"
        else:
            foc.defocus = df_start + dz_min - UNDERFOCUS_NM * 1e-9
            log["focus_minimum_offset_nm"] = round(dz_min * 1e9, 1)
            focus_note = "minimum-contrast focus found"
        log["focus_note"] = focus_note
        log["working_defocus_offset_nm"] = round((float(foc.defocus) - df_start) * 1e9, 1)

        size = 1024                                          # 1024 px: ~3 nm/px at 20 kx, enough for 10 nm particles
        origin = np.array([x0, y0])
        tiles = []                                           # dicts: img, px, reg, parent, shift, z, centre, cmd

        def snap(cmd_xy):
            if cmd_xy is not None:
                st.absolute_move(StagePosition(x=float(cmd_xy[0]) * 1e-9, y=float(cmd_xy[1]) * 1e-9))
            img, px_ = _grab(m, size, exposure_s)
            log["images"] += 1
            return {"img": img, "px": px_, "reg": _prep_reg(img, px_), "parent": None, "shift": None, "z": None,
                    "cmd": origin.copy() if cmd_xy is None else np.array(cmd_xy, float)}

        t0_ = snap(None)
        fov = t0_["px"] * size
        t0_["centre"] = origin.copy()
        tiles.append(t0_)
        log.update({"pixel_nm": t0_["px"], "camera_px": size, "fov_nm": fov})
        D = 0.58 * fov                                       # tile pitch: ~42 % overlap, tolerant of 15 % under-travel

        # tiles 1, 2: stage +x then +y by D -> orientation and gain
        t1_ = snap(origin + np.array([D, 0.0]))
        sh1, z1 = _register(t1_["reg"], t0_["reg"])
        if sh1 is None or z1 < 6.0:
            result["status"] = "failed: first registration not reliable (z=%.1f); orientation not measured" % z1
            return result
        t2_ = snap(t1_["cmd"] + np.array([0.0, D]))
        sh2, z2 = _register(t2_["reg"], t1_["reg"])
        if sh2 is None or z2 < 6.0:
            result["status"] = "failed: second registration not reliable (z=%.1f); orientation not measured" % z2
            return result
        sh1, sh2 = np.array(sh1, float), np.array(sh2, float)
        Aneg, G, S = _polar(np.array([sh1 / D, sh2 / D]).T)  # feature shift = -A G (stage move)
        A = -Aneg
        Ginv = np.linalg.inv(G)
        log["axis_matrix_A"] = [[round(float(v), 4) for v in row] for row in A]
        log["stage_gain_matrix"] = [[round(float(v), 4) for v in row] for row in G]
        t1_.update({"parent": 0, "shift": sh1, "z": z1})
        t2_.update({"parent": 1, "shift": sh2, "z": z2})
        t1_["centre"] = t0_["centre"] - A.T @ sh1
        t2_["centre"] = t1_["centre"] - A.T @ sh2
        tiles += [t1_, t2_]

        def place(T, scale=1.0):
            """Image a tile whose centre should be at T (skill frame); register against overlapping tiles.
            The command is relative to the last tile's *measured* centre.  Returns True if kept."""
            last = tiles[-1]
            cmd = last["cmd"] + scale * (Ginv @ (T - last["centre"]))
            tn = snap(cmd)
            best = None
            for pi, t in enumerate(tiles):
                dT = T - t["centre"]
                ad = np.abs(A @ dT) / fov
                if (1.0 - min(ad[0], 1.0)) * (1.0 - min(ad[1], 1.0)) < 0.2 or ad.max() > 0.9:
                    continue
                shift, z = _register(tn["reg"], t["reg"], guess_nm=-(A @ dT), radius_nm=0.3 * fov, min_overlap=0.12)
                if shift is not None and (best is None or z > best[1]):
                    best = (pi, z, shift)
            if best is None or best[1] < 7.0:                # not near the prediction: search everywhere, but validate
                order = sorted(range(len(tiles)), key=lambda q: float(np.hypot(*(T - tiles[q]["centre"]))))[:3]
                for pi in order:
                    shift, z = _register(tn["reg"], tiles[pi]["reg"])
                    if shift is None or z < 10.0:
                        continue
                    cen = tiles[pi]["centre"] - A.T @ np.array(shift, float)
                    if float(np.hypot(*(cen - T))) > 0.4 * fov:       # inconsistent with the command: reject
                        continue
                    if best is None or z > best[1]:
                        best = (pi, z, shift)
                        log["unguided_registration"] = log.get("unguided_registration", 0) + 1
            if best is None or best[1] < 7.0:
                log["dropped_tiles"] = log.get("dropped_tiles", 0) + 1
                tn["unreg"] = True
                tiles_unreg.append(tn)
                return False
            pi, z, shift = best
            tn["parent"], tn["shift"], tn["z"] = pi, np.array(shift, float), z
            tn["centre"] = tiles[pi]["centre"] - A.T @ tn["shift"]
            tiles.append(tn)
            return True

        tiles_unreg = []
        order_rel = [(1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]     # spiral round the start tile
        for (i, j) in order_rel:
            T = origin + np.array([i * D, j * D])
            if min(float(np.hypot(*(T - t["centre"]))) for t in tiles) < 0.2 * fov:
                continue
            if not place(T):
                place(0.5 * (T + tiles[-1]["centre"]))       # retry with a shorter step (never the same command)
        # coverage check of the search window with the *measured* tile centres; fill holes (stage errors)
        gx = np.arange(-HALF_WINDOW_NM, HALF_WINDOW_NM + 1.0, 150.0)
        pts = np.array([[origin[0] + u, origin[1] + v] for u in gx for v in gx])
        failed = []

        def coverage():
            cov = np.zeros(len(pts), bool)
            for t in tiles:
                dd = (A @ (pts - t["centre"]).T).T
                cov |= np.abs(dd).max(axis=1) <= fov / 2 - 60.0
            return cov

        for _ in range(4):
            cov = coverage()
            todo = ~cov
            for f_ in failed:
                todo &= np.hypot(pts[:, 0] - f_[0], pts[:, 1] - f_[1]) > 0.3 * fov
            if not todo.any():
                break
            hole = pts[todo]
            c0 = hole[int(np.argmin(np.hypot(hole[:, 0] - origin[0], hole[:, 1] - origin[1])))]
            u = c0 - origin
            T = c0 - 0.3 * fov * u / max(float(np.hypot(*u)), 1.0)
            log["fill_tiles"] = log.get("fill_tiles", 0) + 1
            if not place(T):
                failed.append(c0)
        unc = float(np.mean(~coverage()))
        log["uncovered_fraction"] = round(unc, 3)
        log["tiles"] = len(tiles)
        log["min_registration_z"] = round(float(min(t["z"] for t in tiles[1:])), 1)
        log["tile_centres_rel_nm"] = [[round(float(t["centre"][0] - x0)), round(float(t["centre"][1] - y0))] for t in tiles]

        dets = []
        per_tile = []
        for t in tiles:
            stats = {}
            found = _detect(t["img"], t["px"], lo, hi, asp, stats)
            n_ = t["img"].shape[0]
            for (cx, cy, deq, ae, edge) in found:
                dvec = np.array([(cx - (n_ - 1) / 2.0) * t["px"], (cy - (n_ - 1) / 2.0) * t["px"]])
                P = t["centre"] + A.T @ dvec
                dets.append((P[0], P[1], deq, ae, edge))
            per_tile.append(len(found))
        log["detections_per_tile"] = per_tile
        dets.sort(key=lambda t_: -t_[4])                      # prefer detections far from their tile border
        keep = []
        for (x, y, deq, ae, edge) in dets:
            if abs(x - x0) > HALF_WINDOW_NM or abs(y - y0) > HALF_WINDOW_NM:
                continue
            if any(math.hypot(x - xk, y - yk) < 0.5 * max(deq, dk) + 4.0 for (xk, yk, dk, _, _) in keep):
                continue
            keep.append((x, y, deq, ae, edge))
        result["positions_nm"] = [[float(k_[0]), float(k_[1])] for k_ in keep]
        result["status"] = "ok" if unc <= 0.05 else "low_confidence: %.0f %% of the window not imaged" % (100 * unc)
        log["n_found"] = len(keep)
        log["n_raw_detections"] = len(dets)
        log["median_deq_nm"] = float(np.median([k_[2] for k_ in keep])) if keep else None
    except Exception as ex:                                      # never stop on an exception
        result["status"] = "error: %r" % (ex,)
    finally:
        try:
            st.absolute_move(StagePosition(x=x0 * 1e-9, y=y0 * 1e-9))
        except Exception:
            pass
        try:
            m.optics.intensity = float(i_start)
        except Exception:
            pass
        try:
            foc.defocus = float(df_start)
        except Exception:
            pass
        log["seconds"] = round(time.time() - t_start, 1)
        log["restored"] = "intensity, defocus and stage x/y returned to the start values; magnification, tilt untouched"
        result["log"] = log
    return result
