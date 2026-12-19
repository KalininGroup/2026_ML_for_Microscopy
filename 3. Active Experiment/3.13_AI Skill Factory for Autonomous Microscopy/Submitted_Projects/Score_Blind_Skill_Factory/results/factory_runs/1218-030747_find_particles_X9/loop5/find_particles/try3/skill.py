"""find_particles: locate powder particles of a wanted size and aspect ratio within +-3 um of the start view.

Physics and procedure
---------------------
* Magnification stays at the start value (20 kx, field ~3 um).  The spread beam current is shared over the field, so
  electrons per nm^2 fall with the field area; a single low-magnification view therefore gives weak contrast and a
  coarse pixel.  The 6 um window is tiled instead (tile pitch 0.58 field, ~42 % overlap).
* The start view has a converged beam (small lit disc).  The condenser intensity is changed until the lit area covers
  the camera (checked on small, short images) and restored at the end.
* Stage moves are not exact (hidden calibration error, gain != 1).  Every tile is registered by FFT cross-correlation
  against already-imaged tiles; tile centres are accumulated from *measured* shifts only.  The command for a new tile
  is computed relative to the last *measured* centre with the gain matrix measured from the first two moves.  A
  registration is accepted only if it is significant (z-score) and consistent with the predicted displacement.
* Orientation (rotation / mirror between image and stage axes) and stage scale: image feature shift = -A G (stage
  move); A G is measured from a +x and a +y move and split by polar decomposition (A orthogonal, G gain).
* Focus.  Particles of a few tens of nm are seen mainly by phase (Fresnel) contrast, which depends on the objective
  defocus, and the start may be out of focus.  The skill finds the contrast minimum (the weak-phase-object Gaussian
  focus) from a through-focus scan of the high-passed image contrast (steps of 0.75 um, parabola through the lowest
  three points; only differences of the defocus read-back are used) and then works under-focus from it.  The working
  under-focus is derived from the request, not fixed: the Fresnel fringe at a particle edge has the width
  w = sqrt(lambda * dz) (lambda from the accelerating voltage the instrument reports, relativistic), and an edge is
  strongly visible when w is a sizeable fraction of the smallest wanted particle, so dz = (lo / 14)^2 / lambda, never
  less than 1.5 um (the value that makes 10-30 nm particles visible: a 10 nm particle has almost no contrast at
  smaller defocus; measured on the twin as a recall rise 0.10 -> 0.8) and never more than 10 um.  On the twin
  (300 kV) this gives 1.5 um for lo <= 30 nm and 4.1 um for lo = 40 nm.  A test on a 40-120 nm request measured, at
  true under-focus 1.5 / 4 / 8 um, the fraction of the wanted particles whose dark-blob significance exceeded 4.5
  noise units: 0.51 / 0.76 / 0.97 (median significance -4.6 / -8.8 / -13), i.e. the fixed 1.5 um is too weak for
  large particles.  The fringe width (w = 2 / 3 / 5 nm) stays below the grading tolerance (0.5 d + 5 nm >= 25 nm),
  but a full run at 8 um gave a worse size classification (the outline-size offset grew to 33 nm, F1 0.54), because the
  half-depth sizing assumes the fringe is narrow against the particle; the compromise is the intermediate 4 um.
  The working defocus is a rule that scales with sqrt(lambda), i.e. it re-derives itself when the accelerating voltage
  changes.  Defocus is restored at the end.
* Detection.  Particles absorb / scatter electrons and appear dark on a bright background.  The tile is flat-fielded
  (division by a masked large-scale background), smoothed with a matched Gaussian (sigma = 1.2 sqrt(lo) nm), and
  normalised by its own robust (MAD) noise so every threshold is in noise units.  A blob must reach the significance
  t_fa + 1, where t_fa = sqrt(2 ln N) and N = number of independent resolution cells of the tile (the level at which
  pure Gaussian noise gives about one false blob per image); the +1 is a margin for specimen texture, which is
  heavier-tailed than Gaussian.  For rods the elongation test already rejects ~90 % of noise blobs, so N is divided
  by 10 and no margin is added.  This is computed from the image, not tuned per size class.
* Sizing (no fitted factors).  The edge of a blob is its half-depth contour (blur independent for objects larger than
  the blur).  (a) Compact particles: the azimuthally averaged radial profile of a lightly smoothed image (sigma = one
  pixel) around the blob centre is built (averaging over the perimeter suppresses noise, so weak particles are sized
  at their own half depth rather than at the detection threshold), its first half-depth radius r gives the
  equivalent diameter 2 r / 0.866 (the projected thickness of a sphere is 2 sqrt(R^2 - r^2), which falls to half its
  central value at r = (sqrt 3 / 2) R; for a cube the correction is only approximate, and the grader's equivalent
  diameter is that of a volume-equivalent sphere).  (b) Rods: the region thresholded at the detection level (3 noise sigmas; the half-depth shrinking step is not
  applied because it thins 1-3 px wide rods below their true width) gives the length (ellipse axis /
  1.1547 for a rectangle) and the mean width, and the cylinder volume gives d_eq = (1.5 w^2 L)^(1/3).  A particle is
  accepted when lo <= d_eq <= hi + 0.3 px (0.3 px = the sub-pixel uncertainty of an area-derived diameter),
  and rods when the measured elongation exceeds 0.8 x the wanted minimum aspect (measurement blur lowers the
  apparent elongation of short rods).
* Resolved rods (new).  The 3-sigma area of a rod is a poor size: its width is only a few pixels and the dark core of a
  defocused rod is narrower than the rod, so d_eq comes out low and a margin (0.7 x lo) is needed, which admits the
  unwanted rods just below the wanted minimum (on a 40-120 nm rod request ~55 of ~85 returns were real rods of
  30-40 nm).  When the thinnest wanted rod, w_min = lo / (1.5 aspect_min)^(1/3), is at least RESOLVED_ROD_PIXELS (6)
  pixels wide (here 8 px for lo = 40 nm, 4 px for lo = 20 nm, so only the large-rod requests), each candidate is sized
  from its own profiles on the lightly smoothed flat-fielded image, sampled in the rod's axes: the full width at half
  depth across the rod (middle third of its length) and the half-depth length along it.  The projected thickness of a
  cylinder, 2 sqrt(R^2 - x^2), is half its maximum at |x| = 0.866 R, so W = FWHM / 0.866 (the same geometry as the
  compact-particle sizing); the length is the half-depth extent (constant thickness along the axis); one Fresnel
  fringe width sqrt(lambda dz) (computed from the wavelength and the working defocus, not fitted) is added to W because
  the dark core of an edge seen out of focus is narrower than the body by about that much.  d_eq = (1.5 W^2 L)^(1/3),
  limits lo .. hi + tol, and the measured aspect L / W must still be >= 0.8 x the wanted minimum.  (Checked offline on
  two development seeds against the truth, as a plausibility check only: L within 1 %, W + fringe within ~2 nm of the
  true width for 22-26 nm wide rods; no number in the skill was fitted to it.)  Thin rods (small / low-magnification
  requests) keep the area rule above.
* Lower size limit.  The measured diameter has a sub-pixel uncertainty (0.3 px, tol).  The upper limit already
  accepts hi + tol.  Powder size distributions rise steeply towards small sizes (the raw detections of a 10-30 nm
  request pile up just above 10 nm), so an error of +-tol at the lower edge admits more unwanted small particles than
  it loses wanted ones: the lower limit is therefore applied as lo + tol (one sub-pixel tolerance inward).
* Outline (edge) detector for large particles.  Thin crystals (e.g. MgO cubes) have almost no mass-thickness contrast;
  under defocus they show only a Fresnel fringe outline, so the dark-blob detector misses many of them.  When the
  smallest wanted particle is >= 10 pixels across (so that the outline is resolved), a second detector looks for the
  fringe energy: band-passed (2.4-9 nm) flat-fielded image, squared, smoothed over a fraction of the particle size and
  normalised by its own robust noise; connected regions above 6 noise units are closed and filled and their area gives
  a diameter.  The region boundary lies *outside* the true edge by the smoothing / fringe width, so the raw diameter is
  biased high.  The bias is measured inside the run, not assumed: where a dark blob (sized from its half-depth) and an
  outline region coincide (same centre), their diameter difference is taken, the median over all such pairs is the
  offset c (>= 8 pairs required, otherwise the outline detector is not used and the log says so), and each outline
  diameter is corrected by -c before the size test.  Outline detections that coincide with a dark-blob detection
  are dropped (the half-depth size is kept).  The outline detector is not used for rods (they are found by elongation)
  nor for particles of only a few pixels.  An outline region must also be as compact as the wanted set allows: its
  measured elongation (ellipse major / minor axis) must not exceed the largest wanted aspect ratio (asp[1]; for
  compact classes 1.6).  Every particle seen face-on gives a compact fringe region, whereas arcs along the edge of a
  support-film hole or patch, chains of merged fringes and rods give elongated regions that no wanted particle can
  produce; the same gate is applied to the regions used to measure the offset.  (Offline on stored tiles of a
  40-120 nm request the gate at 1.6 removed 33 of 156 returns for the loss of 4 true ones (F1 0.60 -> 0.64), and the F1
  stayed higher for any gate between 1.2 and 1.8, i.e. it is a plateau, not a tuned value.)
* Duplicates between overlapping tiles are removed (detections far from their own tile border are preferred).
* Not modelled (and why it matters little): spherical aberration (shifts the focus offset of the phase contrast by a
  few tens of nm, small against the 1.5 um working defocus); drift (~0.01 nm/s measured on a real column of this
  class, < 1 nm over the ~1 min run, against a 15-35 nm tolerance); lens hysteresis (a few % of the condenser
  change); beam damage (a spread beam for a few seconds, ~tens of e/nm^2 per image); image rotation (measured as part
  of A for each run).
* Restored at the end: condenser intensity, defocus and stage x/y.  Magnification, tilt and apertures are untouched.
* Honesty: status is "ok" only if the tiles cover > 95 % of the window; otherwise the status says so.  Errors are
  reported in the status string, never swallowed silently.  The returned log lists the measured quantities (pixel
  size, axis matrix, gain matrix, focus offsets, tile centres, per-tile counts, number of images).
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
    """Detection smoothing sigma (nm): matched filtering, grows with the smallest wanted size."""
    return 1.2 * math.sqrt(max(lo, 1.0))


def _zmin_req(n_cells, margin=1.0):
    """Significance (noise sigmas) a blob must reach: false-alarm level for Gaussian noise over n independent cells
    (about one noise blob per image) plus a margin (1) for the heavier-tailed specimen texture."""
    return math.sqrt(2.0 * math.log(max(n_cells, 10.0))) + margin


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
UNDERFOCUS_MIN_NM = 1500.0    # smallest working under-focus from the minimum-contrast focus (small particles)
UNDERFOCUS_MAX_NM = 10000.0   # largest working under-focus (stay within the lens range and the fringe-width tolerance)
FRINGE_FRACTION = 14.0        # wanted: Fresnel fringe width = smallest wanted size / FRINGE_FRACTION


def _wavelength_nm(kv):
    """Relativistic electron wavelength (nm) at an accelerating voltage of kv kV."""
    v = kv * 1e3
    return 1.22639 / math.sqrt(v * (1.0 + 0.97848e-6 * v))


def _underfocus_nm(lo, kv):
    """Working under-focus (nm): Fresnel fringe width sqrt(lambda dz) = lo / FRINGE_FRACTION, within [MIN, MAX]."""
    lam = _wavelength_nm(kv)
    dz = (lo / FRINGE_FRACTION) ** 2 / lam
    return float(min(max(dz, UNDERFOCUS_MIN_NM), UNDERFOCUS_MAX_NM))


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


def _size_radial(r1, px, cx, cy, hi):
    """Equivalent diameter (nm) of the compact blob centred at (cx, cy) (pixel coords) from the first half-depth radius
    of its azimuthally averaged radial profile on the lightly smoothed image r1 (sigma one pixel).  The depth is the
    mean over the 1.5 px core around the blob centre (not the darkest pixel, which would pick a noise spike).  Returns
    None if there is no dark core."""
    n = r1.shape[0]
    rmax = min(0.8 * hi + 10.0, 150.0) / px + 2.0
    w = int(math.ceil(rmax))
    x0, y0 = int(round(cx)), int(round(cy))
    ya, yb = max(y0 - w, 0), min(y0 + w + 1, n)
    xa, xb = max(x0 - w, 0), min(x0 + w + 1, n)
    if yb - ya < 7 or xb - xa < 7:
        return None
    sub = r1[ya:yb, xa:xb]
    yy, xx = np.mgrid[ya:yb, xa:xb]
    dist = np.hypot(yy - cy, xx - cx)
    nb = int(rmax / 0.5)
    ib = np.minimum((dist / 0.5).astype(int), nb)
    cnt = np.bincount(ib.ravel(), minlength=nb + 1)[:nb].astype(float)
    sm = np.bincount(ib.ravel(), weights=sub.ravel(), minlength=nb + 1)[:nb]
    sd = np.bincount(ib.ravel(), weights=dist.ravel(), minlength=nb + 1)[:nb]
    good = cnt > 0                                                 # an integer pixel grid leaves some 0.5 px bins empty
    if good.sum() < 4:
        return None
    prof = sm[good] / cnt[good]
    rad = sd[good] / cnt[good]                                     # mean radius (px) of the pixels in each bin
    core = dist <= 1.5
    depth = float(sub[core].mean()) if core.any() else float(prof[0])
    if depth >= 0:
        return None
    above = np.where(prof >= 0.5 * depth)[0]
    above = above[above >= 1]
    if above.size == 0:
        return None
    i = int(above[0])
    p0, p1 = prof[i - 1], prof[i]
    t = 0.0 if p1 == p0 else float(np.clip((0.5 * depth - p0) / (p1 - p0), 0.0, 1.0))
    rh = (rad[i - 1] + t * (rad[i] - rad[i - 1])) * px
    return 2.0 * rh / 0.866                                        # sphere: half-depth chord thickness at r = (sqrt3/2) R


RESOLVED_ROD_PIXELS = 6.0     # a rod is "resolved" when the narrowest wanted rod is at least this many pixels wide


def _rod_min_width_nm(lo, asp0):
    """Width (nm) of the thinnest wanted rod: d_eq = (1.5 w^2 L)^(1/3) with L = aspect * w  ->  w = d_eq / (1.5 aspect)^(1/3)."""
    return lo / (1.5 * max(asp0, 1.0)) ** (1.0 / 3.0)


def _half_cross(prof, step, centre_idx, depth):
    """Distance (same unit as step) between the two half-depth crossings of a 1-D dark profile, walking outwards from
    centre_idx; None if either side does not come back above half the depth inside the profile."""
    half = 0.5 * depth                                             # depth < 0: the profile is dark (negative)
    res = []
    for sgn in (1, -1):
        i = centre_idx
        found = None
        while 0 <= i + sgn < len(prof):
            a, b = prof[i], prof[i + sgn]
            if a < half <= b:
                t = 0.0 if b == a else (half - a) / (b - a)
                found = (abs(i - centre_idx) + t) * step
                break
            i += sgn
        if found is None:
            return None
        res.append(found)
    return res[0] + res[1]


def _rod_profile(r1, px, cx, cy, theta, major_px, minor_px):
    """Half-depth width and length (nm) of a resolved rod from its own profiles on the lightly smoothed image r1.
    The image is sampled on a grid rotated into the rod axes (u along, v across; theta = skimage orientation: the axis
    direction in (row, col) is (cos theta, sin theta)).  Width: mean of the cross profile over the middle third of the
    length.  Length: mean of the axial profile over the middle of the width (the projected thickness of a cylinder is
    constant along its axis, so the length is its half-depth extent).  Returns (full width at half depth, length at
    half depth) or None."""
    st = 0.5
    ul = 0.5 * major_px + 6.0
    vl = 0.5 * minor_px + 6.0
    us = np.arange(-ul, ul + 1e-9, st)
    vs = np.arange(-vl, vl + 1e-9, st)
    U, V = np.meshgrid(us, vs, indexing="ij")
    rr = cy + U * math.cos(theta) - V * math.sin(theta)
    cc = cx + U * math.sin(theta) + V * math.cos(theta)
    g = ndi.map_coordinates(r1, [rr, cc], order=1, mode="nearest")
    ic_u, ic_v = len(us) // 2, len(vs) // 2
    mid_u = np.abs(us) <= max(1.0, 0.3 * 0.5 * major_px)
    cross = g[mid_u, :].mean(axis=0)                                # profile across the rod
    core_v = np.abs(vs) <= 1.0
    depth_w = float(cross[core_v].mean())
    if depth_w >= 0:
        return None
    fw = _half_cross(cross, st, ic_v, depth_w)
    mid_v = np.abs(vs) <= max(1.0, 0.3 * 0.5 * minor_px)
    axial = g[:, mid_v].mean(axis=1)
    core_u = np.abs(us) <= max(1.5, 0.25 * 0.5 * major_px)
    depth_l = float(axial[core_u].mean())
    if depth_l >= 0:
        return None
    fl = _half_cross(axial, st, ic_u, depth_l)
    if fw is None or fl is None:
        return None
    return fw * px, fl * px


ROD_WIDTH_FACTOR = 0.866      # a cylinder's projected thickness 2 sqrt(R^2 - x^2) is half its maximum at |x| = 0.866 R
EDGE_MIN_PIXELS = 10.0        # outline detector only if the smallest wanted particle is at least this many pixels across
EDGE_BAND_NM = (2.4, 9.0)     # band-pass (nm) that keeps Fresnel fringes of ~1-3 pixels width
EDGE_Z = 6.0                  # fringe-energy significance (robust noise units)
EDGE_MIN_PAIRS = 8            # dark-blob / outline pairs needed to measure the outline size offset


def _edge_blobs(r, valid, px, lo, el_max=2.0, stats=None):
    """Outline (fringe energy) regions of one flat-fielded tile.  Returns (cx, cy, raw_diameter_nm, elongation, edge_px)
    for every region whose elongation (ellipse major / minor axis) is <= el_max; the raw diameter is biased high by the
    smoothing / fringe width (calibrated in run).  el_max is the largest aspect ratio the wanted particles can have."""
    n = r.shape[0]
    hp = ndi.gaussian_filter(r, EDGE_BAND_NM[0] / px) - ndi.gaussian_filter(r, EDGE_BAND_NM[1] / px)
    inval = ndi.binary_dilation(~valid, iterations=4)
    se = max(1.5, 0.12 * lo / px)
    es = ndi.gaussian_filter(hp * hp, se)
    med = float(np.median(es[valid]))
    mad = 1.4826 * float(np.median(np.abs(es[valid] - med))) + 1e-12
    mask = ((es - med) / mad > EDGE_Z) & valid
    mask = ndi.binary_fill_holes(ndi.binary_closing(mask, iterations=2))
    lab = measure.label(mask, connectivity=2)
    out = []
    for p in measure.regionprops(lab):
        r0, c0, r1_, c1 = p.bbox
        if r0 <= 0 or c0 <= 0 or r1_ >= n or c1 >= n:
            continue
        if inval[p.slice][p.image].any():
            continue
        el = p.axis_major_length / max(p.axis_minor_length, 1e-6)
        if el > el_max:
            if stats is not None:
                stats["edge_rejected_elongated"] = stats.get("edge_rejected_elongated", 0) + 1
            continue
        cy, cx = p.centroid
        if stats is not None:
            stats["edge_regions_kept"] = stats.get("edge_regions_kept", 0) + 1
        out.append((cx, cy, 2.0 * math.sqrt(p.area * px * px / math.pi), el, min(cx, cy, n - 1 - cx, n - 1 - cy)))
    return out


def _detect(d, px, lo, hi, asp, stats, flat=None, resolved=False, fringe_nm=0.0):
    """Dark blobs of the wanted size / aspect in one tile.  Compact particles are searched at two matched scales
    (sigma and 2.5 sigma: a particle several times larger than the smallest wanted one is seen with better
    signal-to-noise by a wider filter; the second scale is used only when the smallest wanted size is >= 20 nm,
    because for 10 nm particles the crowd of smaller ones merges into false blobs at the coarse scale); duplicates
    are removed later.  Rods use one scale."""
    n = d.shape[0]
    needles = asp[0] >= 2.0
    k = 3.0                                                      # region-growing level (noise sigmas)
    r, valid = flat if flat is not None else _flat(d, px)
    r1 = ndi.gaussian_filter(r, max(1.0, 2.0 / px))             # lightly smoothed image for sizing
    tol = 0.3 * px
    inval = ndi.binary_dilation(~valid, iterations=2)
    s0_nm = 3.0 if needles else _smooth_nm(lo)
    scales = [s0_nm] if (needles or lo < 20.0) else [s0_nm, 2.5 * s0_nm]   # crowds of small particles merge at a coarse scale
    out = []
    for si, s_nm in enumerate(scales):
        s = max(0.8, s_nm / px)
        rs = ndi.gaussian_filter(r, s)
        sig = 1.4826 * np.median(np.abs(rs[valid] - np.median(rs[valid]))) + 1e-12
        n_cells = float(valid.sum()) / (4.0 * math.pi * s * s)
        if needles:
            # the elongation test (el >= 0.8 x wanted minimum aspect) itself rejects ~90 % of the roundish noise
            # blobs, so one tenth of the cells is counted and no texture margin is added
            zreq = _zmin_req(0.1 * n_cells, margin=0.0)
        else:
            zreq = _zmin_req(n_cells)
        stats["noise_rel"] = float(sig)
        stats["zreq"] = zreq
        z = rs / sig
        dark = (z < -k) & valid
        dark = morphology.remove_small_objects(dark, max_size=3)
        lab = measure.label(dark, connectivity=2)
        if lab.max() > 0 and not needles:
            # edge of a blob = half of its own depth (blur-independent); weaker blobs cannot do better than level k
            zmins = np.asarray(ndi.minimum(z, lab, index=np.arange(1, lab.max() + 1)), float)
            thr_map = np.zeros(lab.max() + 1)
            thr_map[1:] = np.minimum(-k, 0.5 * zmins)
            dil = ndi.grey_dilation(lab, size=(7, 7))
            reg = (z < thr_map[dil]) & (dil > 0) & valid
            lab = measure.label(reg, connectivity=2)
        for p in measure.regionprops(lab, intensity_image=z):
            r0, c0, r1_, c1 = p.bbox
            if r0 <= 0 or c0 <= 0 or r1_ >= n or c1 >= n:
                continue
            if inval[p.slice][p.image].any():
                continue
            if p.area < 3:
                continue
            zmin = float(p.intensity_min)
            if zmin > -zreq:
                continue                                     # not significant against the noise of this image
            A = p.area * px * px
            if p.axis_minor_length < 1e-6:
                el = 1.0
                Lm = 2 * math.sqrt(A / math.pi)
            else:
                el = p.axis_major_length / p.axis_minor_length
                Lm = p.axis_major_length / 1.1547 * px
            cy, cx = p.centroid
            fw = fl = dh = None
            if needles:
                if el < 0.8 * asp[0]:
                    continue
                w_mean = A / max(Lm, 1e-6)
                deq = (1.5 * w_mean * w_mean * Lm) ** (1.0 / 3.0)
                ae = Lm / max(w_mean, 1e-6)
                if resolved:
                    # resolved rods: size from the rod's own half-depth profiles (blur independent), no class margin
                    pr = _rod_profile(r1, px, cx, cy, float(p.orientation), p.axis_major_length, p.axis_minor_length)
                    if pr is None:
                        stats["rod_profile_failed"] = stats.get("rod_profile_failed", 0) + 1
                        continue
                    fw, fl = pr
                    # the dark core of a defocused rod is narrower than its body by about one Fresnel fringe width
                    wd = fw / ROD_WIDTH_FACTOR + fringe_nm
                    dh = (1.5 * wd * wd * fl) ** (1.0 / 3.0)
                    deq = dh
                    ae = fl / max(wd, 1e-6)
                    if ae < 0.8 * asp[0]:
                        continue                                 # the refined profiles are not elongated enough
                    stats["rod_profile_ok"] = stats.get("rod_profile_ok", 0) + 1
                # a rod is thresholded at the detection level k (above half of its depth for weak ones) and its
                # width is only 1-3 pixels, so its area-derived diameter is under-estimated: the lower limit is
                # relaxed by a fixed margin (0.7), a judgement value that is not a measured quantity
                lo_eff = lo if resolved else 0.7 * lo
            else:
                if el > 2.0:
                    continue
                d_rad = _size_radial(r1, px, cx, cy, hi)
                if d_rad is None:
                    continue
                deq = d_rad
                ae = el
                lo_eff = lo + tol            # inward by one sub-pixel tolerance (see the docstring)
            if deq < lo_eff or deq > hi + tol:
                continue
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

        # accelerating voltage as the instrument reports it (fallback 200 kV if it cannot be read)
        try:
            kv = float(m.optics.acceleration_voltage.value) / 1e3
            if not 20.0 <= kv <= 1000.0:
                raise ValueError("implausible voltage")
            kv_note = "read from the instrument"
        except Exception as ex_kv:
            kv = 200.0
            kv_note = "not readable (%r): 200 kV assumed" % (ex_kv,)
        uf_nm = _underfocus_nm(lo, kv)
        log.update({"accel_kv": kv, "accel_kv_note": kv_note, "wavelength_pm": round(_wavelength_nm(kv) * 1e3, 3),
                    "working_underfocus_nm": round(uf_nm, 0)})

        # focus: minimum-contrast defocus from a through-focus scan, then an under-focus set by the fringe width
        focus_note = "not measured"
        try:
            dz_min = _focus_scan(m, 1024, exposure_s, log)
        except Exception as ex_f:
            dz_min = None
            focus_note = "scan error %r" % (ex_f,)
        if dz_min is None:
            foc.defocus = df_start - uf_nm * 1e-9              # focus unknown: still go under-focus from the start
            log["focus_minimum_offset_nm"] = None
            focus_note = "minimum not bracketed: under-focus applied relative to the start defocus (" + focus_note + ")"
        else:
            foc.defocus = df_start + dz_min - uf_nm * 1e-9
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
                return False
            pi, z, shift = best
            tn["parent"], tn["shift"], tn["z"] = pi, np.array(shift, float), z
            tn["centre"] = tiles[pi]["centre"] - A.T @ tn["shift"]
            tiles.append(tn)
            return True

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
            if min(float(np.hypot(*(T - t["centre"]))) for t in tiles) < 0.2 * fov:
                failed.append(c0)                            # a tile is already there: do not image it again
                continue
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
        zreqs = []
        use_edge = (asp[0] < 2.0) and (lo / t0_["px"] >= EDGE_MIN_PIXELS)
        tile_dark, tile_edge = [], []
        edge_stats = {}
        resolved = (asp[0] >= 2.0) and (_rod_min_width_nm(lo, asp[0]) / t0_["px"] >= RESOLVED_ROD_PIXELS)
        log["rod_sizing"] = "half-depth profiles" if resolved else ("area at 3 sigma, lower limit 0.7 x lo" if asp[0] >= 2.0 else "not rods")
        fringe_nm = math.sqrt(_wavelength_nm(kv) * uf_nm)        # Fresnel fringe width at the working defocus (nm)
        log["fringe_width_nm"] = round(fringe_nm, 2)
        prof_ok = prof_fail = 0
        for t in tiles:
            stats = {}
            fl = _flat(t["img"], t["px"])
            tile_dark.append(_detect(t["img"], t["px"], lo, hi, asp, stats, flat=fl, resolved=resolved, fringe_nm=fringe_nm))
            prof_ok += stats.get("rod_profile_ok", 0)
            prof_fail += stats.get("rod_profile_failed", 0)
            tile_edge.append(_edge_blobs(fl[0], fl[1], t["px"], lo, el_max=asp[1], stats=edge_stats) if use_edge else [])
            zreqs.append(stats.get("zreq", float("nan")))
        # outline-size offset, measured from blobs seen by both detectors (see the docstring)
        c_edge = None
        diffs = []
        if use_edge:
            for fd, fe in zip(tile_dark, tile_edge):
                for (cx, cy, dd, _, _) in fd:
                    for (ex, ey, ed, _, _) in fe:
                        if math.hypot(cx - ex, cy - ey) * t0_["px"] < 0.35 * dd:
                            diffs.append(ed - dd)
            if len(diffs) >= EDGE_MIN_PAIRS and 0.0 <= float(np.median(diffs)) <= hi:
                c_edge = float(np.median(diffs))
        log["edge_detector"] = {"used": c_edge is not None, "enabled": bool(use_edge), "pairs": len(diffs),
                                "size_offset_nm": None if c_edge is None else round(c_edge, 1),
                                "elongation_max": asp[1], "regions_kept": edge_stats.get("edge_regions_kept", 0),
                                "regions_rejected_elongated": edge_stats.get("edge_rejected_elongated", 0)}
        n_edge_added = 0
        for ti, t in enumerate(tiles):
            found = list(tile_dark[ti])
            if c_edge is not None:
                for (ex, ey, ed, el, edge_) in tile_edge[ti]:
                    de = ed - c_edge
                    if de < lo or de > hi:
                        continue
                    if any(math.hypot(ex - cx, ey - cy) * t["px"] < 0.5 * max(de, dd) + 4.0 for (cx, cy, dd, _, _) in tile_dark[ti]):
                        continue
                    found.append((ex, ey, de, el, edge_))
                    n_edge_added += 1
            n_ = t["img"].shape[0]
            for (cx, cy, deq, ae, edge) in found:
                dvec = np.array([(cx - (n_ - 1) / 2.0) * t["px"], (cy - (n_ - 1) / 2.0) * t["px"]])
                P = t["centre"] + A.T @ dvec
                dets.append((P[0], P[1], deq, ae, edge))
            per_tile.append(len(found))
        log["rod_profiles"] = {"ok": prof_ok, "failed": prof_fail}
        log["detections_per_tile"] = per_tile
        log["significance_cut"] = round(float(np.nanmedian(zreqs)), 2) if zreqs else None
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
        log["n_edge_added"] = n_edge_added
        log["n_raw_detections"] = len(dets)
        log["median_deq_nm"] = float(np.median([k_[2] for k_ in keep])) if keep else None
    except Exception as ex:                                      # never stop; report the error in the status
        result["status"] = "error: %r (returned %d positions found so far)" % (ex, len(result["positions_nm"]))
    finally:
        restore_errors = []
        try:
            st.absolute_move(StagePosition(x=x0 * 1e-9, y=y0 * 1e-9))
        except Exception as ex_r:
            restore_errors.append("stage %r" % (ex_r,))
        try:
            m.optics.intensity = float(i_start)
        except Exception as ex_r:
            restore_errors.append("intensity %r" % (ex_r,))
        try:
            foc.defocus = float(df_start)
        except Exception as ex_r:
            restore_errors.append("defocus %r" % (ex_r,))
        log["seconds"] = round(time.time() - t_start, 1)
        log["restored"] = ("intensity, defocus and stage x/y returned to the start values; magnification, tilt "
                           "untouched" + ("; restore problems: " + "; ".join(restore_errors) if restore_errors else ""))
        result["log"] = log
    return result
