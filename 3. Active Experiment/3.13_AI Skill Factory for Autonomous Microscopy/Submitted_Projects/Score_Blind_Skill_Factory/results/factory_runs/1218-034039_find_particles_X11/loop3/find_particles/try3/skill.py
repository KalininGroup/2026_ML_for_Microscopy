"""find_particles: list the particles of a wanted size and aspect ratio within +-3 um of the start position.

Physics
- MgO cubes, Au spheres and ZnO rods of a powder are weak objects in bright-field TEM.  At focus a small MgO cube changes
  the image by well below 1 % (it absorbs little and its phase shift gives no intensity change at focus), so with the
  shot noise of the camera most of them are invisible.  Their contrast is mainly PHASE contrast: out of focus the edge
  phase gradient turns into intensity (Fresnel contrast), which grows linearly with the defocus away from the
  lowest-contrast (Gaussian-focus) setting.  Going about 3-4 um to the underfocus side makes every particle a dark,
  sharp-edged object.  Delocalisation at this defocus is sqrt(lambda * df) = a few nm, below one pixel (about 3 nm).
  The beam is spread (condenser intensity up) until the whole field is lit; the original intensity is restored.
- Defocus is found from the images themselves: the contrast energy of a particle field is a parabola in defocus with its
  vertex at the lowest-contrast setting f0.  Five short images around the start give the vertex; the final setting is f0
  minus U.  The defocus readback is only used for RELATIVE changes and the original value is restored at the end.
  U must grow when the wanted objects are small: the detection SNR of an object of size d scales like d * U (edge signal
  ~ lambda U / d over an area ~ d^2), so U = max(100 lo clipped to 3-4 um, 50000 nm^2 / lo capped at 6 um): 5 um for
  10 nm objects.  Measured on a 10-30 nm cube specimen: at U = 3 um the 11 kx tile (lower dose per pixel) showed only
  ~100 dark blobs and nothing to register on, at 4.5 um ~740 blobs.  Because the effective contrast at the tile
  magnification / condenser setting is not the one measured at the start magnification, the first tile is checked for
  structure (dark blobs >= 6 px below 4 sigma); if there are fewer than 150 the underfocus is increased by 1 um (at most
  twice, at most 7 um in total) and the tile is taken again.
  SMALL OBJECTS (smallest wanted size <= 15 nm).  Measured on a 10-30 nm cube specimen with the truth used only to find
  the cause (one specimen, 11 kx tile, 8 s, 2048 px, one tile scored in isolation): the contrast of the small objects is
  NOT linear in the underfocus measured from the lowest-contrast setting f0 of the scan: the median darkness z of the
  wanted cubes was 2.4 / 10 / 32 / 52 / 81 / 120 noise sigmas at U = 4 / 5 / 6.5 / 8 / 10 / 13 um (the scan f0 is
  dominated by the large particles; the small ones only turn dark several um beyond it, and the extra condenser
  spreading needed at the tile magnification shifts the focus too).  Up to U = 4 um almost nothing of a 10-30 nm cube is
  seen (z = noise).  The share of wanted cubes above 4 sigma was 0.31 / 0.69 / 0.90 / 0.93 / 0.98 / 0.99.  The in-tile F1
  with the old detection was 0.18 / 0.30 / 0.39 / 0.41 / 0.39 / 0.38: beyond about 8 um the SNR is no longer the limit,
  and the delocalisation sqrt(lambda U) = 4.5 nm at 8 um (about 1 px) is still inside the position tolerance
  (0.5 d + 5 nm).  Compact (round) objects with lo <= 15 nm are therefore imaged at U = 13 um, other small classes at
  8 um (the blob-count check of the first tile stays).  Dose: 8 s per tile at 11 kx, a few 10 e/A^2 per tile, one
  exposure per position.  Cs is ignored (at U = 13 um and a 5 nm period its term is ~0.03 rad against ~3 rad for the
  defocus term; it changes contrast, not position); the spatial-coherence envelope of a real column at such a defocus
  is not modelled (spread illumination has a convergence of well below 0.1 mrad, which keeps the envelope mild at the
  15-30 nm periods that matter here: an estimate, not a measurement).
  SIZE OF SMALL COMPACT OBJECTS: the blob measured at 3 sigma is not the object but the object plus its dark Fresnel
  halo.  On a 10-30 nm cube / sphere specimen (truth used only to find this, one specimen, isolated particles) the
  equal-area diameter of the blob was d + 2 sqrt(lambda U) within about 2 nm for d = 7 ... 38 nm and U = 8 and 13 um
  (the width of the first Fresnel zone on each side of the edge), so that at 8 um a 5-10 nm sphere and a 10-12 nm cube
  differ by only ~1.5 nm in blob size while the scatter was 1.5-3 nm, and at 13 um the scatter fell to ~1.5 nm and
  the blob size became a monotone function of the size.  The skill therefore reads the accelerating voltage from the
  instrument (lambda), and for lo <= 15 nm round objects it estimates d = 2 sqrt(A / pi) - 2 sqrt(lambda U) from the
  blob area A and accepts 0.9 lo <= d <= 1.1 hi (the window of the other classes, 0.85 ... 1.15, is kept).
  FRAGMENTS: the edge ring of a particle larger than the window breaks into dark pieces of the size of the wanted
  objects.  A candidate that has another dark component within 1.5 hi is therefore dropped (a ring of diameter D >
  hi has its pieces within D of each other); an isolated dark dot is a particle.  Offline on the tiles of the same
  specimen this gave an in-tile F1 of ~0.7 (with the earlier rule, U = 8 um, window 0.7 lo ... 1.3 hi and isolation
  2 hi: ~0.5), and the whole run (5 tiles, positions graded in the box) 0.70 against 0.46.  The sensitivity to the
  window (0.8-1.0 / 1.0-1.1) and isolation (1.0-2.0 hi) choices was 0.67-0.71.
  KNOWN LIMIT, thin small rods (lo <= 15 nm and aspect >= 3): the wanted rods are 7-15 nm wide, so at 8 um underfocus
  they are fragmented into two to four faint dots and their length is not measurable; this path is unchanged and its
  list is unreliable (detection_reliable False with a warning).
- FEW TILES INSTEAD OF MANY: the 6 x 6 um search box needs about 16 tiles at the start magnification (3 um field), and
  the stage does not land where it is told (0.2-1.5 um on a 2 um move), so a big mosaic is slow and its registrations
  can lock to a wrong anchor.  The magnification is therefore lowered until the field is about 0.9 of the box (the
  largest available magnification whose field, scaled from the reported pixel size, is >= 5.4 um; 11 kx for 20 kx
  start), with a 2048 px camera frame so that the pixel stays about 2.7 nm.  Four such tiles (2 x 2, each shifted by
  about +-1.5 um, 50-75 % overlap with the first one) cover the box, so registration has a lot of common content even
  if the stage lands 1 um off.  The beam must be spread further for the larger field: the intensity is stepped up until
  the field is flat again.
- Frame.  The result is graded in the frame "stage readout + position in the image at the START magnification".  The
  start tile (start magnification, taken before any stage move) is the anchor.  A magnification change shifts and may
  rotate the image, so the low-magnification view is tied to the anchor by registration: stage moves of about 0.3 field
  (registered by FFT cross-correlation) give the 2x2 matrix G between stage displacement and image shift at each
  magnification (rotation, mirroring, per-axis gain, skew).  The orthogonal part (rotation from the direction of the
  stage x axis, mirroring from det G) of the two matrices gives the image-to-image map, the anchor tile is resampled
  into the low-magnification geometry with the reported pixel sizes, and template matching gives where the anchor
  centre lies in the low-magnification image.  This fixes the pose of the first low-magnification tile; the other tiles
  are registered against it (and each other) over the full shift range: phase-correlation candidates, scored by the
  normalised cross-correlation of the overlapping parts, consensus of the references, refinement.  If the link or a
  registration cannot be established the result says so (frame_link_ok, registration_failures, covered_fraction).
- Detection per tile: flat-field normalisation, 1 px Gaussian smoothing, threshold at k sigma of the measured noise
  (median absolute deviation of the image itself), morphological closing and hole filling, connected components.
  Area -> equal-area diameter, second moments -> aspect ratio.  Size = equivalent diameter: for round objects the circle
  of equal projected area (a 4 % correction between cubes and spheres and a 15 % wider window); for elongated objects
  (aspect >= 2.2) the diameter of the volume of a cylinder (width w, length L: (1.5 w^2 L)^(1/3)).  Objects cut by the
  dark edge of the illuminated field or the tile border are dropped; hollow rim arcs are rejected by solidity.  An
  object seen in several tiles is kept only in the tile where it is farthest from the border.
- What is ignored and why: specimen drift (a few 0.01 nm/s on the twin and a real column after settling, negligible
  against 3 nm pixels over ~60 s); beam-induced damage (dose of a few 10 e/A^2 per tile, one exposure per position);
  the spherical aberration (at a 3 um defocus Cs changes the contrast transfer of 10-60 nm objects by a few %, which
  changes contrast, not position); lens hysteresis of the defocus step and the focus walk of the condenser change (a few
  nm to a few 100 nm against an underfocus of 3-4 um: it changes contrast, not position); the image rotation change with
  magnification is measured, not ignored.
- The state that was changed (magnification, intensity, defocus, stage x/y) is restored; beam tilt/shift and apertures
  are never touched.
"""
import math
import time

import numpy as np
from scipy import ndimage as ndi
from skimage import feature, measure, morphology
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Find particles of a given size range and aspect ratio within 3 um of the start position: flood "
                        "the field, set an underfocus for phase contrast, lower the magnification so that 2 x 2 tiles "
                        "cover the box, tie the frame to the start-magnification tile by measured stage matrices and "
                        "template matching, register the tiles, and detect by threshold-and-fill blob detection.",
         "parameters": {"size_nm": "[min, max] equivalent diameter in nm", "aspect": "[min, max] length / width"}}


# ----------------------------------------------------------------------------------------------------------------------
# image helpers
# ----------------------------------------------------------------------------------------------------------------------
_COUNT = [0]
_Q_MIN = 8.0          # calibration-move registration peak height in robust noise sigmas (noise peaks: ~5)


def _grab(m, n, t):
    _COUNT[0] += 1
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, int(n), float(t))
    return np.asarray(img.data, dtype=float), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _uniformity(a):
    """Dimmest 3 % of the field relative to the brightest 3 %: ~1 for a flooded field, ~0 for a converged disc."""
    g = ndi.gaussian_filter(a, max(1.0, a.shape[0] / 64.0))
    hi = float(np.percentile(g, 97))
    if hi <= 0:
        return 0.0, hi
    return float(np.percentile(g, 3) / hi), float(np.median(g))


def _flood(m, I0, log):
    """Step the condenser intensity (spread the beam) until the whole field is lit uniformly."""
    o = m.optics
    u0, _ = _uniformity(_grab(m, 128, 0.05)[0])
    log.append("uniformity at start intensity %.3f: %.2f" % (I0, u0))
    if u0 >= 0.85:
        return I0, u0
    for sign in (1.0, -1.0):
        for k in range(1, 11):
            I = I0 + sign * 0.05 * k
            if I < 0.02 or I > 0.98:
                break
            o.intensity = float(I)
            u, med = _uniformity(_grab(m, 128, 0.05)[0])
            log.append("I=%.3f uniformity %.2f median %.0f" % (I, u, med))
            if u >= 0.85:
                return float(I), u
    o.intensity = float(I0)
    return float(I0), u0


def _prep(a):
    """Flat-field normalised image r = a / background - 1 (dark particles negative).  The background is estimated on a
    binned copy (about 256 px) so that it is fast for 2048 px frames."""
    n = a.shape[0]
    k = 1
    while n // (k * 2) >= 256 and n % (k * 2) == 0:
        k *= 2
    s = max(8.0, n / 12.0) / k
    ab = a.reshape(n // k, k, n // k, k).mean(axis=(1, 3)) if k > 1 else a
    w = (ab > 0.5 * np.percentile(ab, 90)).astype(float)
    bg = ab
    for _ in range(2):
        num = ndi.gaussian_filter(ab * w, s)
        den = ndi.gaussian_filter(w, s) + 1e-9
        bg = num / den
        rb = ab / np.maximum(bg, 1e-9) - 1.0
        sel = w > 0
        if sel.sum() < 10:
            break
        sig = 1.4826 * np.median(np.abs(rb[sel] - np.median(rb[sel])))
        w = ((np.abs(rb) < 3.0 * sig) & sel).astype(float)
        w = ndi.binary_erosion(w > 0, iterations=1).astype(float)
    if k > 1:
        bg = ndi.zoom(bg, k, order=1)
    return a / np.maximum(bg, 1e-9) - 1.0


def _lit_mask(a):
    """Lit part of the field (the converged-beam edge / tile corners are dark), eroded by 6 px."""
    bright = np.percentile(a, 90)
    lit0 = ndi.gaussian_filter(a, 2.0) > 0.8 * bright
    return ndi.binary_erosion(np.pad(lit0, 1), iterations=6)[1:-1, 1:-1]


def _contrast_level(a, sm=1.0):
    """Particle contrast of a field image: the 99th percentile of |smoothed flat-field-normalised image - median| in the
    lit part (variance and skewness are dominated by a few very dark particles and do not follow the defocus)."""
    lit = _lit_mask(a)
    if lit.sum() < 100:
        return 0.0
    g = ndi.gaussian_filter(_prep(a), sm)[lit]
    return float(np.percentile(np.abs(g - np.median(g)), 99.0))


def _xcorr_shift(A, B, max_shift=None):
    """Shift d (rows, cols) with B[x] ~ A[x - d]; returns (d, quality)."""
    def band(x):
        x = x - ndi.gaussian_filter(x, 12)
        x = ndi.gaussian_filter(x, 1.2)
        h = np.hanning(x.shape[0])[:, None] * np.hanning(x.shape[1])[None, :]
        return (x - x.mean()) * h
    a, b = band(A), band(B)
    Fa, Fb = np.fft.fft2(a), np.fft.fft2(b)
    cps = Fb * np.conj(Fa)
    cps /= np.abs(cps) ** 0.7 + 1e-12
    c = np.real(np.fft.ifft2(cps))
    c = ndi.gaussian_filter(c, 0.7, mode="wrap")
    H, W = c.shape
    cw = c
    if max_shift is not None:
        rr = np.fft.fftfreq(H, 1.0 / H)[:, None]
        cc = np.fft.fftfreq(W, 1.0 / W)[None, :]
        cw = np.where((np.abs(rr) <= max_shift) & (np.abs(cc) <= max_shift), c, -np.inf)
    i = int(np.argmax(cw))
    pr, pc = divmod(i, W)
    peak = c[pr, pc]
    mask = np.ones_like(c, dtype=bool)
    mask[max(0, pr - 3):pr + 4, max(0, pc - 3):pc + 4] = False
    other = c[mask]
    med = float(np.median(other))
    q = float((peak - med) / (1.4826 * np.median(np.abs(other - med)) + 1e-12))

    def sub(vm, v0, vp):
        den = vm - 2 * v0 + vp
        return 0.0 if abs(den) < 1e-15 else 0.5 * (vm - vp) / den
    dr = sub(c[(pr - 1) % H, pc], peak, c[(pr + 1) % H, pc])
    dc = sub(c[pr, (pc - 1) % W], peak, c[pr, (pc + 1) % W])
    r = pr + dr
    cx = pc + dc
    if r > H / 2:
        r -= H
    if cx > W / 2:
        cx -= W
    return np.array([r, cx]), q


def _register_once(A, B, d_exp, max_shift):
    """Refinement of the shift of B relative to A near d_exp (rows, cols), from the overlapping parts only."""
    H, W = A.shape
    dr, dc = int(round(d_exp[0])), int(round(d_exp[1]))
    if abs(dr) >= H - 60 or abs(dc) >= W - 60:
        return None, 0.0
    a0, a1 = max(0, dr), H + min(0, dr)
    b0, b1 = max(0, -dr), H + min(0, -dr)
    c0, c1 = max(0, dc), W + min(0, dc)
    e0, e1 = max(0, -dc), W + min(0, -dc)
    Ao = A[b0:b1, e0:e1]
    Bo = B[a0:a1, c0:c1]
    h = min(Ao.shape[0], Bo.shape[0])
    w = min(Ao.shape[1], Bo.shape[1])
    if h < 80 or w < 80:
        return None, 0.0
    win = max(8, min(int(max_shift), int(0.45 * min(h, w))))
    d_res, q = _xcorr_shift(Ao[:h, :w], Bo[:h, :w], max_shift=win)
    return np.array([dr, dc], float) + d_res, q


# --- full-range registration on 2x binned, band-passed copies ---------------------------------------------------------
def _small(prep, raw):
    """2x binned, band-passed copy of a prepared tile: (band-passed image, FFT of the windowed copy).  The unlit corners
    (edge of the illuminated disc) are zeroed: they are identical in every tile and would give a false zero-shift lock."""
    n = prep.shape[0] // 2
    prep = np.where(_lit_mask(raw), prep, 0.0)
    s = prep[:2 * n, :2 * n].reshape(n, 2, n, 2).mean(axis=(1, 3))
    s = ndi.gaussian_filter(s - ndi.gaussian_filter(s, 6.0), 0.6)
    s = s - s.mean()
    h = np.hanning(n)
    return s, np.fft.fft2(s * (h[:, None] * h[None, :]))


def _overlap_ncc(a, b, dr, dc, min_frac=0.12):
    """Normalised cross-correlation of the overlap of a and b for the shift (dr, dc) with b[x] ~ a[x - d]."""
    H, W = a.shape
    b0, b1 = max(0, dr), H + min(0, dr)
    e0, e1 = max(0, dc), W + min(0, dc)
    if b1 - b0 < 50 or e1 - e0 < 50 or (b1 - b0) * (e1 - e0) < min_frac * H * W:
        return None
    B = b[b0:b1, e0:e1]
    A = a[b0 - dr:b1 - dr, e0 - dc:e1 - dc]
    A = A - A.mean()
    B = B - B.mean()
    return float((A * B).sum() / (math.sqrt(float((A * A).sum() * (B * B).sum())) + 1e-12))


def _shift_candidates(sa, sb, k=6):
    """Up to 3 distinct candidate shifts (rows, cols at the 2x binned scale) of tile b relative to tile a, each with the
    overlap NCC.  Phase-correlation peaks give the candidates; their cyclic aliases are tried; the NCC decides."""
    (a, Fa), (b, Fb) = sa, sb
    H, W = a.shape
    cps = Fb * np.conj(Fa)
    cps /= np.abs(cps) ** 0.7 + 1e-12
    c = ndi.gaussian_filter(np.real(np.fft.ifft2(cps)), 0.5, mode="wrap")
    rr = (np.arange(H)[:, None] + H // 2) % H - H // 2
    qq = (np.arange(W)[None, :] + W // 2) % W - W // 2
    # a fixed detector / illumination pattern gives a peak at zero shift in every pair; tiles are never taken at the
    # same place (a stage that did not move is treated as a failed move), so the zero peak is ignored
    cc = np.where((np.abs(rr) <= 6) & (np.abs(qq) <= 6), -np.inf, c)
    out = []
    for _ in range(k):
        i = int(np.argmax(cc))
        pr, pc = divmod(i, W)
        for r in (pr, pr - H):
            for q in (pc, pc - W):
                n = _overlap_ncc(a, b, int(r), int(q))
                if n is not None:
                    out.append((n, np.array([float(r), float(q)])))
        dr_ = (np.arange(H)[:, None] - pr + H // 2) % H - H // 2
        dq_ = (np.arange(W)[None, :] - pc + W // 2) % W - W // 2
        cc = np.where((np.abs(dr_) <= 4) & (np.abs(dq_) <= 4), -np.inf, cc)
    out.sort(key=lambda t: -t[0])
    keep = []
    for n, d in out:
        if all(float(np.hypot(*(d - d2))) > 6.0 for _, d2 in keep):
            keep.append((n, d))
        if len(keep) >= 3:
            break
    return keep


def _frame_matrix(G):
    """Orthogonal image <- specimen-frame matrix from the stage calibration matrix G (image offset = G stage offset).

    The direction of the stage x axis in the image gives the rotation; the mirroring comes from the sign of det G.  The
    stage y axis may be skewed (non-orthogonal axes are a stage defect, not an image rotation), so its direction is not
    used for the rotation; the skew is reported.  Returns (Gn, mean gain, sign of det, angles in degrees)."""
    th = math.atan2(G[1, 0], G[0, 0])
    mir = np.linalg.det(G) < 0
    c, s_ = math.cos(th), math.sin(th)
    Gn = np.array([[c, -s_], [s_, c]]) @ np.diag([1.0, -1.0 if mir else 1.0])
    U, sv, Vt = np.linalg.svd(G)
    P = U @ Vt
    e2 = Gn[:, 1]
    g2 = G[:, 1] / max(float(np.linalg.norm(G[:, 1])), 1e-12)
    skew = math.degrees(math.atan2(e2[0] * g2[1] - e2[1] * g2[0], float(e2 @ g2)))
    ang = dict(x_axis=float(math.degrees(th)), polar=float(math.degrees(math.atan2(P[1, 0], P[0, 0]))),
               skew=float(skew))
    return Gn, float(np.mean(sv)), (-1.0 if mir else 1.0), ang


# ----------------------------------------------------------------------------------------------------------------------
# defocus: find the lowest-contrast setting, then go to the underfocus side
# ----------------------------------------------------------------------------------------------------------------------
def _set_defocus(f, d0_m, delta_nm):
    f.defocus = float(d0_m + delta_nm * 1e-9)


def _defocus_search(m, f, d0, lo_nm, log, res, small_round=False):
    """Returns the defocus offset (nm, relative to the start) at which the particles are dark and sharp."""
    scan = [-2000.0, -1000.0, 0.0, 1000.0, 2000.0]
    lev = []
    for dz in scan:
        _set_defocus(f, d0, dz)
        a, _ = _grab(m, 512, 0.5)
        lev.append(_contrast_level(a))
    x = np.array(scan)
    y = np.array(lev) ** 2                      # contrast^2 = noise^2 + k^2 (defocus - f0)^2: a parabola
    res["defocus_scan_nm"] = scan
    res["defocus_scan_contrast"] = [round(float(v), 5) for v in lev]
    f0, ok = 0.0, False
    try:
        c2, c1, c0 = np.polyfit(x, y, 2)
        if c2 > 0 and y.max() > 1.5 * y.min():
            f0 = float(-c1 / (2.0 * c2))
            ok = abs(f0) <= 3500.0
    except Exception:
        ok = False
    res["defocus_lowest_contrast_nm"] = float(f0)
    res["defocus_scan_ok"] = bool(ok)
    if not ok:
        f0 = 0.0
        log.append("defocus scan not trustworthy: lowest-contrast setting assumed at the start value")
    # underfocus (negative defocus): the phase-contrast rims of the weak objects are dark and the particles are dark
    # The Fresnel edge contrast of an object grows linearly with the defocus, and the detection SNR of an object of size d
    # (signal ~ lambda*U/d spread over an area ~ d^2, noise averaged over that area) scales like d * U: the smallest wanted
    # size needs more underfocus (U ~ 50000 nm^2 / lo, i.e. 5 um for 10 nm; capped at 6 um, where the delocalisation
    # sqrt(lambda * U / 2) is still only about 4 nm and well inside the position tolerance 0.5 * d + 5 nm).
    U = float(max(np.clip(100.0 * lo_nm, 3000.0, 4000.0), min(6000.0, 50000.0 / max(lo_nm, 1.0))))
    if lo_nm <= 15.0:
        U = max(U, 8000.0)          # small objects only turn dark several um beyond the lowest-contrast setting (docstring)
        if small_round:
            U = max(U, 13000.0)     # compact small objects: sharper, higher-SNR and size-calibrated blobs (docstring)
    res["defocus_underfocus_nm"] = U
    return float(f0 - U)


def _blob_count(a):
    """Number of dark blobs (>= 6 px, below 4 noise sigmas of the 1.5 px smoothed flat-field image) in the lit field: a
    measure of how much structure the image carries (registration and detection need it).  Returns (count, sigma)."""
    lit = _lit_mask(a)
    g = ndi.gaussian_filter(_prep(a), 1.5)
    gl = g[lit]
    if gl.size < 100:
        return 0, 0.0
    sg = 1.4826 * float(np.median(np.abs(gl - np.median(gl))))
    lab, n = ndi.label((g < -4.0 * sg) & lit)
    if n == 0:
        return 0, sg
    ar = np.bincount(lab.ravel())[1:]
    return int((ar >= 6).sum()), sg


# ----------------------------------------------------------------------------------------------------------------------
# detection
# ----------------------------------------------------------------------------------------------------------------------
def _detect(a, px, lo_nm, k_thr=3.0, sm=1.0, closing=2):
    """Dark particles of one tile.  Returns (list of dicts, info).  Pixel coordinates are (row, col)."""
    lit = _lit_mask(a)
    dist = ndi.distance_transform_edt(np.pad(lit, 1))[1:-1, 1:-1]
    r = _prep(a)
    r = np.where(lit, r, 0.0)
    g = ndi.gaussian_filter(r, sm)
    gl = g[lit]
    sg = 1.4826 * np.median(np.abs(gl - np.median(gl)))
    mask = (g < -k_thr * sg) & lit
    mask = ndi.binary_closing(mask, structure=morphology.disk(int(closing)))
    mask = ndi.binary_fill_holes(mask)
    r_min = 0.5 * 0.85 * lo_nm / px
    min_area = max(10.0, 0.3 * math.pi * r_min * r_min)
    lab = measure.label(mask)
    areas = np.bincount(lab.ravel())
    small = areas < min_area
    small[0] = True
    lab = np.where(small[lab], 0, lab)
    out = []
    for pr in measure.regionprops(lab):
        A = float(pr.area)
        cy, cx = pr.centroid
        M = max(float(pr.axis_major_length), 1e-3)
        mn = max(float(pr.axis_minor_length), 1e-3)
        cc = pr.coords
        cut = bool(dist[cc[:, 0], cc[:, 1]].min() < 3.0)
        sol = float(pr.solidity)
        zz = float(-np.mean(g[cc[:, 0], cc[:, 1]]) / max(sg, 1e-9))
        out.append(dict(row=float(cy), col=float(cx), area=A, major=M, minor=mn, solidity=sol, z=zz, cut=cut))
    pts = np.array([[oo["row"], oo["col"]] for oo in out], float).reshape(-1, 2)
    info = dict(noise=float(sg), n_components=len(out), pts=pts)
    return out, info


def _measure(o, px):
    """Equivalent diameter (nm), aspect and kind of a detection."""
    A, M, mn = o["area"], o["major"], o["minor"]
    ar = M / mn
    if ar >= 2.2:
        L = 0.866 * M                       # rectangle-equivalent length (variance L^2 / 12)
        w = max(A / max(L, 1e-3), 0.7)
        d_eq = (1.5 * (w * px) ** 2 * (L * px)) ** (1.0 / 3.0)
        return d_eq, L / w, "rod"
    return 1.04 * 2.0 * math.sqrt(A / math.pi) * px, ar, "round"



# ----------------------------------------------------------------------------------------------------------------------
# new helpers: binning, flooding at a new magnification, frame link, calibration, tile records
# ----------------------------------------------------------------------------------------------------------------------
def _bin2(x):
    n = x.shape[0] // 2 * 2
    return x[:n, :n].reshape(n // 2, 2, n // 2, 2).mean(axis=(1, 3))


def _flood_up(m, I_start, log):
    """After a magnification change: step the condenser intensity up (finer steps) until the larger field is flat."""
    o = m.optics
    I = float(I_start)
    o.intensity = I
    u, med = _uniformity(_grab(m, 128, 0.05)[0])
    log.append("new magnification, I=%.3f uniformity %.2f median %.0f" % (I, u, med))
    k = 0
    while u < 0.85 and k < 14 and I + 0.025 <= 0.98:
        I += 0.025
        k += 1
        o.intensity = float(I)
        u, med = _uniformity(_grab(m, 128, 0.05)[0])
        log.append("I=%.3f uniformity %.2f median %.0f" % (I, u, med))
    return float(I), float(u), float(med)


def _calibrate(m, move, xr, yr, ref_small, px_small, field, steps, texp, log):
    """Two stage moves (x, then y) registered against the reference view.  Returns (G, ok, qualities) with the feature
    shift S = -G * (stage displacement), both in nm.  The moved views have the size of the reference image."""
    cal_ref = _prep(ref_small)
    n_cal = int(ref_small.shape[0])
    cols = []
    cal_ok = True
    for ax in (0, 1):
        best = None
        for step_f in steps:
            step = step_f * field
            tx, ty = (step, 0.0) if ax == 0 else (0.0, step)
            rx, ry = move(xr + tx, yr + ty)
            im, _ = _grab(m, n_cal, texp)
            t_read = np.array([rx - xr, ry - yr])
            d, q = _xcorr_shift(cal_ref, _prep(im), max_shift=int(0.45 * n_cal))
            s_nm = np.array([d[1], d[0]]) * px_small
            gain = float(np.linalg.norm(s_nm) / max(float(np.linalg.norm(t_read)), 1e-9))
            good = bool(q >= _Q_MIN and 0.5 < gain < 1.6)
            if best is None or (good, q) > (best[3], best[2]):
                best = (s_nm, t_read, float(q), good)
            if good:
                break
        cols.append(best[:3])
        cal_ok = cal_ok and best[3]
    move(xr, yr)
    T = np.array([cols[0][1], cols[1][1]]).T
    S = np.array([cols[0][0], cols[1][0]]).T
    try:
        G = -S @ np.linalg.inv(T)
    except Exception:
        G = np.eye(2)
        cal_ok = False
    return G, bool(cal_ok), [float(cols[0][2]), float(cols[1][2])]


def _link(img20, px20, Gn20, img11, px11, Gn11):
    """Where is the centre of the start-magnification tile inside the low-magnification image?
    Returns (u_nm (x, y) relative to the image centre, NCC peak, NCC second peak)."""
    L = Gn11 @ np.linalg.inv(Gn20)              # nm in the anchor image -> nm in the low-magnification image
    Linv = np.linalg.inv(L)
    n20 = img20.shape[0]
    n11 = img11.shape[0]
    M = int(0.8 * n20 * px20 / px11)
    M -= M % 2
    c20 = (n20 - 1) / 2.0
    rr, cc = np.mgrid[0:M, 0:M]
    q = np.stack([((cc - (M - 1) / 2.0) * px11).ravel(), ((rr - (M - 1) / 2.0) * px11).ravel()])
    q20 = Linv @ q
    g20 = np.where(_lit_mask(img20), _prep(img20), 0.0)
    T = ndi.map_coordinates(g20, [q20[1] / px20 + c20, q20[0] / px20 + c20], order=1, mode="constant",
                            cval=0.0).reshape(M, M)
    A = np.where(_lit_mask(img11), _prep(img11), 0.0)

    def bp(x):
        return ndi.gaussian_filter(x - ndi.gaussian_filter(x, 8.0), 0.8)
    A2 = bp(_bin2(A))
    T2 = bp(_bin2(T))
    ncc = feature.match_template(A2, T2)
    i = int(np.argmax(ncc))
    pr, pc = divmod(i, ncc.shape[1])
    peak = float(ncc[pr, pc])
    mk = np.ones_like(ncc, dtype=bool)
    mk[max(0, pr - 15):pr + 16, max(0, pc - 15):pc + 16] = False
    second = float(ncc[mk].max()) if mk.any() else 0.0

    def sub(vm, v0, vp):
        den = vm - 2 * v0 + vp
        return 0.0 if abs(den) < 1e-12 else 0.5 * (vm - vp) / den
    dr = sub(ncc[max(pr - 1, 0), pc], peak, ncc[min(pr + 1, ncc.shape[0] - 1), pc]) if 0 < pr < ncc.shape[0] - 1 else 0.0
    dc = sub(ncc[pr, max(pc - 1, 0)], peak, ncc[pr, min(pc + 1, ncc.shape[1] - 1)]) if 0 < pc < ncc.shape[1] - 1 else 0.0
    row_c = 2.0 * (pr + dr) + (M - 1) / 2.0 + 0.5
    col_c = 2.0 * (pc + dc) + (M - 1) / 2.0 + 0.5
    u = np.array([(col_c - (n11 - 1) / 2.0) * px11, (row_c - (n11 - 1) / 2.0) * px11])
    return u, peak, second


def _make_tile(img, px, read, Gn):
    p = _prep(img)
    return dict(img=img, prep=p, prep2=_bin2(p), small=_small(p, img), px=px, read=np.array(read, float),
                pose=None, q=0.0, ok=True, nref=0, Gn=Gn)


def _pick_mag(mags, cur, field_cur, target_field):
    """Largest available magnification (same objective-lens mode) whose field is still >= target_field."""
    lim = float(cur.nominal) * field_cur / target_field
    best = None
    for v in mags:
        try:
            if v.objective_lens_mode != cur.objective_lens_mode:
                continue
            nom = float(v.nominal)
        except Exception:
            continue
        if nom <= lim and nom < float(cur.nominal) and nom >= float(cur.nominal) / 6.0:
            if best is None or nom > float(best.nominal):
                best = v
    return best


# ----------------------------------------------------------------------------------------------------------------------
def run(microscope, size_nm=(10.0, 30.0), aspect=(1.0, 1.6), half_range_nm=3000.0, **params):
    m = microscope
    log = []
    res = {"positions_nm": [], "ok": False}
    o = m.optics
    st = m.specimen.stage
    p0 = st.position
    x0, y0 = float(p0.x) * 1e9, float(p0.y) * 1e9
    I0 = float(o.intensity)
    f = o.focusing.tem
    d0 = float(f.defocus)
    mag0 = o.magnification.value
    _COUNT[0] = 0
    t_start = time.time()
    lo, hi = float(size_nm[0]), float(size_nm[1])
    a_lo, a_hi = float(aspect[0]), float(aspect[1])
    N0, texp0 = 1024, 1.5
    N1 = 2048
    texp1 = 8.0 if lo <= 15.0 else 5.0
    small_round = bool(lo <= 15.0 and a_hi < 2.2)       # small compact objects: blob size is dominated by Fresnel blur
    close_r = 2
    win_lo, win_hi = (0.9, 1.1) if small_round else (0.85, 1.15)
    iso_nm = 1.5 * hi if small_round else 0.0           # a ring fragment of a larger particle has a neighbour within ~hi
    n_iso_drop = 0
    # electron wavelength from the accelerating voltage the instrument reports (200 kV if it cannot be read)
    hv = 200.0e3
    try:
        hv = float(m.source.acceleration_voltage.value)
        res["acceleration_voltage_V"] = hv
        if not (1.0e4 < hv < 1.0e6):
            hv = 200.0e3
            res["acceleration_voltage_V"] = None
    except Exception:
        res["acceleration_voltage_V"] = None
    lam_nm = 1.2264259 / math.sqrt(hv * (1.0 + 0.97848e-6 * hv))
    res["electron_wavelength_pm"] = float(lam_nm * 1e3)
    blur_nm = 0.0                                       # set after the underfocus of the tiles is known

    def move(xn, yn):
        st.absolute_move(StagePosition(x=xn * 1e-9, y=yn * 1e-9))
        p = st.position
        return float(p.x) * 1e9, float(p.y) * 1e9

    tiles = []
    try:
        # --- 1. flood the field at the start magnification ------------------------------------------------------------
        I1, u = _flood(m, I0, log)
        res["intensity_start_mag"] = I1
        res["uniformity"] = u

        # --- 2. defocus for phase contrast ---------------------------------------------------------------------------
        try:
            dz = _defocus_search(m, f, d0, lo, log, res, small_round)
        except Exception as ex:
            dz = -3000.0
            log.append("defocus search failed: %r; using a fixed underfocus step" % (ex,))
        _set_defocus(f, d0, dz)
        res["defocus_offset_nm"] = float(dz)

        # --- 3. anchor tile at the start position, before any stage move ---------------------------------------------
        img0, px0 = _grab(m, N0, texp0)
        field0 = px0 * N0
        res["pixel_nm_start_mag"] = float(px0)
        res["field_nm_start_mag"] = float(field0)
        ref512 = img0.reshape(512, N0 // 512, 512, N0 // 512).mean(axis=(1, 3))

        # --- 4. orientation at the start magnification: two small stage moves -----------------------------------------
        G0, cal0_ok, q0 = _calibrate(m, move, x0, y0, ref512, field0 / 512.0, field0, (0.3, 0.4, 0.22), 0.3, log)
        res["calibration_ok"] = bool(cal0_ok)
        res["cal_quality_start_mag"] = q0
        if not cal0_ok:
            log.append("orientation calibration failed")
            raise RuntimeError("orientation calibration (stage axes vs image axes) could not be measured; no positions")
        Gn0, scale0, det0, ang0 = _frame_matrix(G0)
        res["G_matrix_start_mag"] = [[float(v) for v in row] for row in G0]
        res["axes_mirrored"] = bool(det0 < 0)
        res["rotation_deg"] = ang0["x_axis"]
        res["stage_axes_skew_deg"] = ang0["skew"]
        res["stage_gain_xy"] = [float(np.linalg.norm(G0[:, 0])), float(np.linalg.norm(G0[:, 1]))]
        anchor = dict(img=img0, px=px0, pose=np.array([x0, y0]), Gn=Gn0)
        tiles = [dict(img=img0, px=px0, pose=np.array([x0, y0]), Gn=Gn0, q=0.0, ok=True)]   # fallback: the anchor alone

        # --- 5. lower magnification: the box fits in 2 x 2 tiles ------------------------------------------------------
        mags = list(o.magnification.available_values)
        newmag = _pick_mag(mags, mag0, field0, 0.9 * 2.0 * half_range_nm)
        if newmag is None:
            raise RuntimeError("no lower magnification available: only the start tile could be used")
        o.magnification.value = newmag
        I2, u2, med2 = _flood_up(m, I1, log)
        res["magnification_nominal_start"] = float(mag0.nominal)
        res["magnification_nominal_tiles"] = float(newmag.nominal)
        res["intensity_tiles"] = I2
        res["uniformity_tiles"] = u2
        img1, px1 = _grab(m, N1, texp1)
        # The effective contrast at the new magnification / condenser setting is not the one found at the start
        # magnification (focus walk with the condenser change, lower dose per pixel): check that the tile carries enough
        # structure for registration and detection, and go further underfocus (up to 7 um in total) if it does not.
        n_blob, sg_blob = _blob_count(img1)
        res["tile_blob_counts"] = [int(n_blob)]
        U_now = -float(dz) + float(res.get("defocus_lowest_contrast_nm", 0.0)) if res.get("defocus_scan_ok") else -float(dz)
        for _retry in range(2):
            if n_blob >= 150 or U_now + 1000.0 > 7000.0:
                break
            dz = float(dz) - 1000.0
            U_now += 1000.0
            _set_defocus(f, d0, dz)
            img1, px1 = _grab(m, N1, texp1)
            n_blob, sg_blob = _blob_count(img1)
            res["tile_blob_counts"].append(int(n_blob))
            log.append("tile image had too little structure: underfocus increased by 1000 nm (blobs %d)" % n_blob)
        res["defocus_offset_nm"] = float(dz)
        res["defocus_underfocus_tiles_nm"] = float(U_now)
        field1 = px1 * N1
        res["pixel_nm_tiles"] = float(px1)
        res["field_nm_tiles"] = float(field1)
        xr, yr = float(st.position.x) * 1e9, float(st.position.y) * 1e9
        ref1024b = _bin2(img1)
        G1, cal1_ok, q1 = _calibrate(m, move, xr, yr, ref1024b, field1 / 1024.0, field1, (0.2, 0.28, 0.14), 3.0, log)
        res["cal_quality_tile_mag"] = q1
        res["calibration_tile_mag_ok"] = bool(cal1_ok)
        if not cal1_ok:
            raise RuntimeError("orientation calibration at the lower magnification failed: only the start tile used")
        Gn1, scale1, det1, ang1 = _frame_matrix(G1)
        res["G_matrix_tile_mag"] = [[float(v) for v in row] for row in G1]
        res["rotation_deg_tile_mag"] = ang1["x_axis"]
        res["axes_mirrored_tile_mag"] = bool(det1 < 0)
        Ginv = np.linalg.inv(Gn1)
        Gstage_inv = np.linalg.inv(G1)

        # --- 6. link: where is the anchor centre in the first low-magnification image --------------------------------
        link_ok = False
        pose1 = np.array([x0, y0])
        try:
            u_nm, pk, sec = _link(img0, px0, Gn0, img1, px1, Gn1)
            link_ok = bool(pk >= 0.12 and pk >= 1.3 * sec)
            res["link_ncc_peak"] = pk
            res["link_ncc_second"] = sec
            res["link_offset_nm"] = [float(u_nm[0]), float(u_nm[1])]
            if link_ok:
                pose1 = np.array([x0, y0]) - Ginv @ u_nm
        except Exception as ex:
            log.append("link failed: %r" % (ex,))
        res["frame_link_ok"] = bool(link_ok)
        if not link_ok:
            log.append("frame link not established: the first tile is assumed to be at the anchor position")

        # --- 7. closed-loop mosaic of low-magnification tiles ----------------------------------------------------------
        t0_tile = _make_tile(img1, px1, (xr, yr), Gn1)
        t0_tile["pose"] = pose1
        tiles = [t0_tile]
        pxs = 2.0 * px1                                          # pixel of the 2x binned registration images
        FOV = px1 * N1
        half = FOV / 2.0 - 30.0
        step_c = 100.0
        gx = np.arange(-half_range_nm, half_range_nm + 1e-6, step_c)
        CX, CY = np.meshgrid(gx + x0, gx + y0)
        cells = np.stack([CX.ravel(), CY.ravel()], axis=1)
        covered = np.zeros(len(cells), bool)

        def footprint(pose, cells_):
            q = (cells_ - pose) @ Gn1.T
            return (np.abs(q[:, 0]) <= half) & (np.abs(q[:, 1]) <= half)

        covered |= footprint(tiles[0]["pose"], cells)

        def locate(new):
            """Pose of a new tile from the consensus of its registrations against registered tiles."""
            order = sorted(range(len(tiles)), key=lambda ti: float(np.hypot(*(tiles[ti]["read"] - new["read"]))))
            cand = []
            for ti in order[:4]:
                t = tiles[ti]
                for n, d in _shift_candidates(t["small"], new["small"], k=5):
                    if n < 0.045:
                        continue
                    s_nm = np.array([d[1], d[0]]) * pxs
                    cand.append((ti, n, t["pose"] - Ginv @ s_nm, d))
            if not cand:
                return None
            sup = []
            for c in cand:
                best_per_ref = {}
                for c2 in cand:
                    if float(np.hypot(*(c2[2] - c[2]))) < 40.0:
                        best_per_ref[c2[0]] = max(best_per_ref.get(c2[0], 0.0), c2[1])
                sup.append((sum(best_per_ref.values()), len(best_per_ref)))
            k = int(np.argmax([s_[0] for s_ in sup]))
            win = cand[k]
            rival = max([sup[j][0] for j, c in enumerate(cand) if float(np.hypot(*(c[2] - win[2]))) > 80.0] + [0.0])
            s_win, n_win = sup[k]
            if s_win < 0.2 or s_win < 1.5 * rival:
                return None
            poses_, wts_ = [], []
            for c in cand:
                if float(np.hypot(*(c[2] - win[2]))) >= 40.0:
                    continue
                t = tiles[c[0]]
                d2, _q2 = _register_once(t["prep2"], new["prep2"], c[3], 10)
                if d2 is None or float(np.hypot(*(d2 - c[3]))) > 4.0:
                    d2 = c[3]
                s_nm = np.array([d2[1], d2[0]]) * pxs
                poses_.append(t["pose"] - Ginv @ s_nm)
                wts_.append(c[1])
            pose = np.sum([p_ * w_ for p_, w_ in zip(poses_, wts_)], axis=0) / float(np.sum(wts_))
            return pose, n_win, float(s_win), float(rival)

        d_pl = 0.27 * FOV
        planned = [(d_pl, d_pl), (-d_pl, -d_pl), (d_pl, -d_pl), (-d_pl, d_pl)]
        MAX_MOVES = 8
        n_moves = 0
        reg_fail = 0
        failed_targets = []
        order_log = []
        landing = []
        used_planned = []
        while n_moves < MAX_MOVES:
            unc = ~covered
            if unc.sum() <= 0.015 * len(cells):
                break
            reg_idx = [ti for ti in range(len(tiles))]
            best = None
            cand_t = [np.array([x0 + a, y0 + b]) for a, b in planned
                      if not any(float(np.hypot(a - a2, b - b2)) < 1.0 for a2, b2 in used_planned)]
            for Tt in cand_t:
                if any(float(np.hypot(*(Tt - ft))) < 500.0 for ft in failed_targets):
                    continue
                gain = int(np.sum(footprint(Tt, cells[unc])))
                if gain < 0.012 * len(cells):
                    continue
                ds = [float(np.max(np.abs(Gn1 @ (Tt - tiles[ti]["pose"])))) for ti in reg_idx]
                j = int(np.argmin(ds))
                best = (gain, Tt, reg_idx[j], gain)
                used_planned.append((float(Tt[0] - x0), float(Tt[1] - y0)))
                break
            if best is None:
                cg = np.arange(-half_range_nm, half_range_nm + 1e-6, 250.0)
                for cy_ in cg:
                    for cx_ in cg:
                        Tt = np.array([x0 + cx_, y0 + cy_])
                        if any(float(np.hypot(*(Tt - ft))) < 500.0 for ft in failed_targets):
                            continue
                        ds = [float(np.max(np.abs(Gn1 @ (Tt - tiles[ti]["pose"])))) for ti in reg_idx]
                        j = int(np.argmin(ds))
                        if ds[j] > 0.55 * FOV:
                            continue
                        gain = int(np.sum(footprint(Tt, cells[unc])))
                        sc = gain - 0.05 * ds[j] / step_c
                        if best is None or sc > best[0]:
                            best = (sc, Tt, reg_idx[j], gain)
            if best is None or best[3] < 0.012 * len(cells):
                break
            _, Tt, ri, gain_cells = best
            ref = tiles[ri]
            cmd = ref["read"] + Gstage_inv @ (Gn1 @ (Tt - ref["pose"]))
            try:
                rx, ry = move(float(cmd[0]), float(cmd[1]))
                img, pxt = _grab(m, N1, texp1)
            except Exception as ex:
                log.append("tile move/grab failed: %r" % (ex,))
                failed_targets.append(Tt)
                n_moves += 1
                continue
            n_moves += 1
            new = _make_tile(img, pxt, (rx, ry), Gn1)
            loc = None
            try:
                loc = locate(new)
            except Exception as ex:
                log.append("locate failed: %r" % (ex,))
            dup = False
            if loc is not None and min(float(np.hypot(*(loc[0] - t["pose"]))) for t in tiles) < 250.0:
                loc = None
                dup = True
            if loc is None:
                reg_fail += 1
                failed_targets.append(Tt)
                order_log.append([round(float(Tt[0] - x0), 0), round(float(Tt[1] - y0), 0), "duplicate" if dup else None])
                continue
            new["pose"], new["nref"], new["q"] = loc[0], loc[1], loc[2]
            tiles.append(new)
            covered |= footprint(new["pose"], cells)
            landing.append(float(np.hypot(*(new["pose"] - Tt))))
            order_log.append([round(float(Tt[0] - x0), 0), round(float(Tt[1] - y0), 0),
                              [round(float(loc[0][0] - x0), 0), round(float(loc[0][1] - y0), 0), loc[1],
                               round(loc[2], 2), round(loc[3], 2)]])
        res["tile_moves"] = order_log
        res["landing_error_nm"] = [round(v, 0) for v in landing]
        res["covered_fraction"] = float(covered.mean())
        res["registration_failures"] = reg_fail
        res["tile_poses_nm"] = [[round(float(t["pose"][0]), 1), round(float(t["pose"][1]), 1)] for t in tiles]
        res["tile_support"] = [round(float(t["q"]), 3) for t in tiles]
        res["n_tiles"] = len(tiles)
    except Exception as ex:   # never stop on an exception: restore and report; detect on what was obtained
        res["error"] = repr(ex)
    # --- 8. detection and size / aspect selection --------------------------------------------------------------------
    try:
        found = []
        det_info = []
        n_all = 0
        U_used = float(res.get("defocus_underfocus_tiles_nm", res.get("defocus_underfocus_nm", 0.0)))
        if small_round:
            # width of the first Fresnel zone, sqrt(lambda U), on each side of the edge: the dark halo of an object of
            # size d has the apparent diameter d + 2 sqrt(lambda U) (see docstring)
            blur_nm = 2.0 * math.sqrt(lam_nm * max(U_used, 0.0))
            res["blur_allowance_nm"] = float(blur_nm)
        for ti, t in enumerate(tiles):
            dets, info = _detect(t["img"], t["px"], lo, closing=close_r)
            pts_t = info["pts"]
            H = t["img"].shape[0]
            c0 = (H - 1) / 2.0
            Ginv_t = np.linalg.inv(t["Gn"])
            n_cut = 0
            for dd in dets:
                if dd["cut"]:
                    n_cut += 1
                    continue
                n_all += 1
                d_eq, asp, kind = _measure(dd, t["px"])
                if small_round:
                    # compact small objects: equal-area diameter of the dark halo minus the Fresnel blur
                    d_eq = 2.0 * math.sqrt(dd["area"] / math.pi) * t["px"] - blur_nm
                    kind = "round" if asp < 2.2 else "rod"
                if not (lo * win_lo <= d_eq <= hi * win_hi):
                    continue
                if dd["area"] >= 30 and dd["solidity"] < 0.7:
                    continue
                if not (a_lo * 0.75 <= asp <= a_hi * 1.15):
                    continue
                if iso_nm > 0 and kind == "round" and len(pts_t) > 1:
                    dpt = np.hypot(pts_t[:, 0] - dd["row"], pts_t[:, 1] - dd["col"]) * t["px"]
                    if int((dpt < iso_nm).sum()) > 1:        # itself plus at least one other dark component
                        n_iso_drop += 1
                        continue
                q = np.array([(dd["col"] - c0) * t["px"], (dd["row"] - c0) * t["px"]])
                X = t["pose"] + Ginv_t @ q
                if abs(X[0] - x0) > half_range_nm + 60 or abs(X[1] - y0) > half_range_nm + 60:
                    continue
                cheb = [float(np.max(np.abs(tt["Gn"] @ (X - tt["pose"])))) for tt in tiles]
                if int(np.argmin(cheb)) != ti:
                    continue                                 # seen better (farther from the border) in another tile
                cen = math.hypot(dd["col"] - c0, dd["row"] - c0)
                found.append(dict(x=float(X[0]), y=float(X[1]), d=d_eq, asp=asp, cen=cen, z=dd["z"], kind=kind))
            det_info.append([round(info["noise"], 5), info["n_components"], n_cut])
        res["tile_detection_noise_components_cut"] = det_info
        res["n_tiles_used"] = len(tiles)
        found.sort(key=lambda ff: ff["cen"])
        sel = []
        for ff in found:
            dup = False
            for k in sel:
                if math.hypot(ff["x"] - k["x"], ff["y"] - k["y"]) < 0.5 * min(ff["d"], k["d"]) + 5.0:
                    dup = True
                    break
            if not dup:
                sel.append(ff)
        res["n_components_measured"] = n_all
        res["detection_settings"] = dict(closing_px=close_r, size_window=[win_lo, win_hi], isolation_nm=iso_nm,
                                          isolation_dropped=n_iso_drop)
        res["positions_nm"] = [[round(ff["x"], 1), round(ff["y"], 1)] for ff in sel]
        res["n_found"] = len(sel)
        res["selected_d_asp_z"] = [[round(ff["d"], 1), round(ff["asp"], 2), round(ff["z"], 1)] for ff in sel[:30]]
        cov = res.get("covered_fraction", 0.0)
        res["ok"] = bool(len(tiles) >= 1 and cov > 0.9 and res.get("frame_link_ok", False) and "error" not in res)
        res["detection_reliable"] = bool(lo > 15.0)
        if lo <= 15.0 and small_round:
            res["detection_warning"] = ("wanted objects of %.0f nm are close to the blur of the underfocus image (%.0f nm "
                                        "added to every blob): the size is inferred as blob size minus blur (about +-3 "
                                        "nm), so objects near the size limits may be wrongly kept or dropped; expect a "
                                        "quarter or more of the wanted objects to be missed and a third of the list to "
                                        "be wrong" % (lo, blur_nm))
        elif lo <= 15.0:
            res["detection_warning"] = ("wanted elongated objects of %.0f nm equivalent diameter are only a few nm "
                                        "wide: they are imaged as faint fragments and their length is not measurable; "
                                        "the list is expected to be mostly wrong" % lo)
        if not res["ok"] and "error" not in res:
            res["error"] = "box coverage %.2f or frame link not reliable: the returned list may be incomplete or shifted" % cov
    except Exception as ex:
        res["error"] = repr(ex)
    # --- restore -----------------------------------------------------------------------------------------------------
    try:
        o.magnification.value = mag0
    except Exception:
        pass
    try:
        o.intensity = float(I0)
    except Exception:
        pass
    try:
        f.defocus = float(d0)
    except Exception:
        pass
    try:
        st.absolute_move(StagePosition(x=x0 * 1e-9, y=y0 * 1e-9))
    except Exception:
        pass
    res["n_images"] = _COUNT[0]
    res["seconds_in_skill"] = round(time.time() - t_start, 1)
    res["log"] = log[-12:]
    res["note"] = ("magnification, intensity, defocus and stage x/y restored; beam tilt/shift and apertures untouched; "
                   "positions in the frame stage readout + image position at the start view (tied by the measured link); "
                   "%.1f s per tile at %d px, underfocus phase contrast; unregistered tiles are dropped" % (texp1, N1))
    return res
