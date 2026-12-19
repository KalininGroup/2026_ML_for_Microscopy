"""find_particles: find powder particles of a wanted size / aspect ratio within +-3 um of the start view.

Physics
- Bright-field TEM of a powder on a thin film: particles are thicker than the film and appear DARK (mass-thickness and
  diffraction contrast). At the start the beam is a focused disc (crossover) that does not light the camera: the
  condenser intensity is stepped away from it until the whole frame is evenly lit (8x8-block statistics, not the global
  minimum, so that a dark particle is not mistaken for a beam edge). The intensity is restored at the end.
- The contrast of a particle is small (a few 0.1 % of the background for a thin crystal) and the beam is spread over
  the whole window, so the electron dose per nm2 is low. The camera output clips at about 3 x 10^4 counts: a frame
  that reaches the clip level has no contrast at all, so the exposure is set from the measured median of a first
  frame (counts grow linearly with time) to reach about 80 % of the range, and two such frames are registered to each
  other (phase correlation; drift is a few nm over the exposure) and summed: shot noise falls as 1/sqrt(2). The
  total dose stays at about 3 x 10^3 e/nm2 (the 20 kx reference frames below carry a larger one). What limits the
  detection after that is the granular texture of the support film (it does not average out) and the weak
  contrast of thin crystals, so a particle is looked for at three smoothing scales matched to its size.
- The window (+-3 um, rotated by the image rotation: bounding box about +-3.3 um) needs a field of view of about 6.6 um.
  Tiling at the start magnification (20 kx, 3 um) needs a 3 x 3 mosaic whose stage landing errors (stage moves are
  off by tens of percent) were the dominant position error of earlier versions. Instead the magnification is lowered
  (same lens mode only, so the objective focus is not touched) to the highest value whose 4096 x 4096 frame covers
  the window; ONE image then has one consistent pixel scale (reported by the camera) and the positions are pure
  geometry, no stage landing error enters.
- Frame of the positions = stage read-out + position in the image. A change of magnification moves and may rotate the
  image (magnification dependent image offset and rotation), so the low-mag frame is registered to a reference image of the
  start view taken at the start magnification BEFORE any stage move: normalised cross-correlation of band-passed,
  flat-fielded images after rescaling to the same pixel size, repeated for a few trial rotations of the reference
  (rotation change = the angle with the highest correlation, parabolic refinement; only accepted if it beats zero
  clearly, otherwise zero is used and the quality is reported). The measured displacement of the start-view centre
  inside the big frame is the origin of all positions.
- Image axes versus stage axes (rotation, mirror) are measured from the image shifts of a small x move and a small y move
  of the stage at the start magnification (cross-correlation). Only the direction of the x move is used as the rotation
  (the stage gain and the y direction carry calibration errors: scale error, shear); the y move only gives the sign
  (mirror). Length scale = reported pixel size, not the commanded stage distance.
- Drift (real: ~0.1-1 nm/s, a few seconds between co-added frames: a few nm, removed by the frame registration) and beam
  damage / charging (dose above) are small. Spherical aberration and defocus: the pixel (about 2 nm) is much larger than
  the Fresnel fringe width sqrt(lambda dz) ~ 1.6 nm at dz = 1 um (200 kV), and the phase shift of the contrast transfer
  at 10 nm detail is below 0.1 rad at 1 um, so neither changes a blob area by more than about a pixel; the focus is
  therefore not changed. Lens hysteresis of the magnification change is covered by the registration to the reference.
- Size: the blob is cut at a fraction of its own depth after Gaussian smoothing (sigma_s pixels). A particle of a few
  pixels comes out as large as the smoothing kernel, so the measured area-equivalent diameter is inverted with a
  forward model computed inside the skill (synthetic flat discs of known diameter, same pixel size, same smoothing, same
  cut). The smoothing also makes the edge uncertain by about 0.75 sigma_s pixels; this uncertainty is added to the
  requested size range (computed from the smoothing, not tuned). Equivalent diameter: elongated blob (aspect >= 2):
  cylinder lying on the film (d_eq of the volume-equivalent sphere); compact blob: corrected projected-area diameter
  times 1.05 (1.00 for a sphere and 1.10 for a cube lying on a face; the rest is inside the uncertainty). The noise in
  the blob edge, which makes small faint blobs larger, is not modelled. Known limit: crystals whose contrast is below
  the texture of the film are not seen, so recall for thin round crystals stays well below 1.

Matched scales (large requests): when the requested lower size limit is >= 14 px, one or two extra Gaussian smoothing
scales with sigma = 0.3 x the requested diameter in pixels are used first, so that faint large discs are not broken up by
the film texture (a kernel of about the particle radius averages the texture down by the kernel area); the selection
margin of these blobs is that of the 3 px scale because the forward model already removes the blur bias.
The return value carries a `funnel` (blobs, window, removed by size / aspect, returned per scale).
Focus: a focus sweep of +-1.6 um during development did not change the film-texture noise (std of the band-passed
flat-fielded frame within 5 %) and did not raise the dark-tail statistic at the true focus, so the focus is not touched.

Procedure
1. Remember intensity, magnification and stage. Light the frame at the start magnification (intensity scan).
2. Reference image of the start view (1024 px). Test moves in x and y (1024 px) -> image axes. Back to the start.
3. Lower the magnification to the value whose 4096 frame covers the window, step the intensity up until lit,
   take two frames with the exposure set from the first one (median about 80 % of the range), register and sum them.
4. Register the big frame to the reference (shift + rotation) -> origin and rotation. Detect dark blobs at two smoothing
   scales (fine for small spheres, coarse for large faint crystals and rods; each blob cut at a fraction of its own depth;
   only concave blobs are split by watershed), size / aspect from the projected blob.
5. Convert to nm in the start frame, keep what matches size_nm / aspect inside the window. Restore magnification,
   intensity and stage position. Return positions and the measured quantities.
"""
import math

import numpy as np
from scipy import ndimage as ndi
from skimage import feature, filters, measure, morphology, registration, segmentation
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Light the frame, image the whole +-3 um window in one low-magnification 4096 px frame "
                        "(two co-added frames, exposure set below the clip level), register it to the start view, "
                        "segment dark particles and "
                        "return the positions of those matching size_nm and aspect.",
         "parameters": {"size_nm": [20.0, 60.0], "aspect": [1.0, 1.6]}}

HALF_WINDOW_NM = 3000.0
REG_MIN_Q = 0.12   # NCC gate of the low-mag registration (a weak-contrast start view gives a low but real peak)
REF_S = 3.0        # s for the 20 kx reference / test-move images: weak-contrast specimens need the dose to register
BIG_PX = 4096
BIG_S0 = 5.0       # s: first trial exposure of a big frame (the camera allows 0.001-10 s)
TARGET_COUNTS = 26000.0   # counts per pixel wanted per big frame: about 80 % of the 15-bit range (the BM_CETA output clips
                          # at about 32.8e3 counts; the frame must stay below it with margin for a +-4 % illumination ripple)
N_BIG = 2          # frames co-added (shot noise ~ 1/sqrt(N); each 4096 px frame costs about 13 s of readout)
ROT_TRIALS = (-8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0)   # deg: trial rotation change between the magnifications


# ----------------------------------------------------------------------------------------------------- acquisition
def _grab(m, n, t):
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    return np.asarray(img.data, dtype=float), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _lit(a):
    """Is the whole frame lit? 8x8-binned blocks: corner blocks and fraction of lit blocks."""
    n = a.shape[0] // 8 * 8
    b = a[:n, :n].reshape(n // 8, 8, n // 8, 8).mean((1, 3))
    med = float(np.median(b))
    if med < 20.0:
        return False, 0.0, med
    k = max(2, b.shape[0] // 8)
    corners = [b[:k, :k], b[:k, -k:], b[-k:, :k], b[-k:, -k:]]
    cmin = min(float(np.median(c)) for c in corners) / med
    lit_frac = float((b > 0.6 * med).mean())
    hi = float(np.percentile(b, 98)) / med
    return bool(cmin > 0.85 and lit_frac > 0.985 and hi < 1.2), lit_frac, med


def _spread_beam(m, i_from, up_first=True):
    """Step the intensity away from i_from (up first, then down if allowed) until the frame is lit."""
    o = m.optics
    log = []
    best = (i_from, -1.0)
    signs = (1.0, -1.0) if up_first else (1.0,)
    for sign in signs:
        for k in range(0 if sign > 0 else 1, 13):
            v = i_from + sign * 0.05 * k
            if v <= 0.02 or v >= 0.98:
                break
            o.intensity = v
            a, _ = _grab(m, 256, 0.05)
            ok, frac, med = _lit(a)
            log.append((round(v, 3), round(frac, 3), round(med, 1)))
            if frac > best[1] and med >= 20.0:
                best = (v, frac)
            if ok:
                return v, True, log
    o.intensity = best[0]
    return best[0], False, log


# ---------------------------------------------------------------------------------------------------- preprocessing
def _bg(a, b=8, size=15):
    """Smooth illumination estimate: median of the b x b-binned image, interpolated back to full size."""
    n0, n1 = a.shape
    n0b, n1b = n0 // b * b, n1 // b * b
    s = a[:n0b, :n1b].reshape(n0b // b, b, n1b // b, b).mean((1, 3))
    med = ndi.median_filter(s, size=size, mode="nearest")
    z = ndi.zoom(med, b, order=1)
    zz = np.pad(z, ((0, n0 - z.shape[0]), (0, n1 - z.shape[1])), mode="edge")
    return np.maximum(zz, 1e-9)


def _band(a, s1=3.0, s2=12.0):
    f = a / _bg(a, 4, 21)
    return ndi.gaussian_filter(f, s1) - ndi.gaussian_filter(f, s2)


def _subpix(cc, pk):
    out = [0.0, 0.0]
    for ax in (0, 1):
        i = pk[ax]
        if 0 < i < cc.shape[ax] - 1:
            lo = cc[pk[0] - 1, pk[1]] if ax == 0 else cc[pk[0], pk[1] - 1]
            hi = cc[pk[0] + 1, pk[1]] if ax == 0 else cc[pk[0], pk[1] + 1]
            den = lo - 2 * cc[pk] + hi
            if den < 0:
                out[ax] = float(np.clip(0.5 * (lo - hi) / den, -0.5, 0.5))
    return out


def _patch_shift(ref, img, half):
    """Displacement (drow, dcol) of the central patch of ref (side 2*half) inside img: img[r + d] ~ ref[r]."""
    c0, c1 = ref.shape[0] // 2, ref.shape[1] // 2
    tpl = ref[c0 - half:c0 + half, c1 - half:c1 + half]
    cc = feature.match_template(img, tpl)
    pk = np.unravel_index(int(np.argmax(cc)), cc.shape)
    sp = _subpix(cc, pk)
    d = np.array([pk[0] - (c0 - half) + sp[0], pk[1] - (c1 - half) + sp[1]], dtype=float)
    return d, float(cc[pk])


def _rot(phi_deg):
    c, s = math.cos(math.radians(phi_deg)), math.sin(math.radians(phi_deg))
    return np.array([[c, -s], [s, c]])


def _rotated_patch(ref, half, phi_deg):
    """Central patch (side 2*half) of ref as it looks after the image is rotated by phi (feature at q from the centre
    moves to R(phi) q): out(o) = ref(c + R(phi)^-1 (o - oc))."""
    A = np.linalg.inv(_rot(phi_deg))
    c = np.array([(ref.shape[0] - 1) / 2.0, (ref.shape[1] - 1) / 2.0])
    oc = np.array([half - 0.5, half - 0.5])
    return ndi.affine_transform(ref, A, offset=c - A @ oc, output_shape=(2 * half, 2 * half), order=1, mode="nearest")


def _coarse_locate(ref_b, img_b, half):
    """Position of the reference centre inside img with the best trial rotation, searched on 2x-binned images over the
    whole frame (a rotation of a few degrees moves the corners of a 600 px patch by tens of pixels: a plain search
    without rotation can lock onto a false peak)."""
    def b2(a):
        n0, n1 = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
        return a[:n0, :n1].reshape(n0 // 2, 2, n1 // 2, 2).mean((1, 3))
    rb, ib = b2(ref_b), b2(img_b)
    h2 = half // 2
    best = (-2.0, 0.0, None)
    for phi in ROT_TRIALS:
        tpl = _rotated_patch(rb, h2, phi)
        cc = feature.match_template(ib, tpl)
        pk = np.unravel_index(int(np.argmax(cc)), cc.shape)
        if float(cc[pk]) > best[0]:
            best = (float(cc[pk]), phi, np.array([pk[0] + h2 - 0.5, pk[1] + h2 - 0.5]) * 2.0 + 0.5)
    return best[2], best[1], best[0]


def _register_rot(ref_b, img_b, half):
    """Shift and rotation of the reference inside img (both band-passed, same pixel size). Returns
    (d, quality, phi_deg, quality at zero rotation) with img(c + d + R(phi) q) ~ ref(c + q)."""
    ctr, _, _ = _coarse_locate(ref_b, img_b, half)                        # approximate centre of the reference inside img
    c_ref = (ref_b.shape[0] - 1) / 2.0
    m = int(half * 0.35) + 40
    r0 = int(max(0, round(ctr[0]) - half - m))
    c0 = int(max(0, round(ctr[1]) - half - m))
    sub = img_b[r0:int(round(ctr[0])) + half + m, c0:int(round(ctr[1])) + half + m]
    res = []
    for phi in ROT_TRIALS:
        tpl = _rotated_patch(ref_b, half, phi)
        cc = feature.match_template(sub, tpl)
        pk = np.unravel_index(int(np.argmax(cc)), cc.shape)
        sp = _subpix(cc, pk)
        cen = np.array([r0 + pk[0] + sp[0] + half - 0.5, c0 + pk[1] + sp[1] + half - 0.5])
        res.append((float(cc[pk]), cen))
    qs = np.array([r[0] for r in res])
    k = int(np.argmax(qs))
    phi = ROT_TRIALS[k]
    if 0 < k < len(qs) - 1:                                              # parabolic refinement over the trial grid
        den = qs[k - 1] - 2 * qs[k] + qs[k + 1]
        if den < 0:
            phi += float(np.clip(0.5 * (qs[k - 1] - qs[k + 1]) / den, -0.5, 0.5)) * (ROT_TRIALS[1] - ROT_TRIALS[0])
    k0 = ROT_TRIALS.index(0.0)
    q_zero = float(qs[k0])
    if qs[k] < q_zero + 0.03 or abs(phi) < 0.3:                         # no clear gain from a rotation: keep zero
        phi, k = 0.0, k0
    tpl = _rotated_patch(ref_b, half, phi)
    cc = feature.match_template(sub, tpl)
    pk = np.unravel_index(int(np.argmax(cc)), cc.shape)
    sp = _subpix(cc, pk)
    cen = np.array([r0 + pk[0] + sp[0] + half - 0.5, c0 + pk[1] + sp[1] + half - 0.5])
    return cen - np.array([c_ref, c_ref]), float(cc[pk]), float(phi), q_zero


def _coadd(frames):
    """Register frames to the first one (phase correlation of 4x-binned band-passed images) and sum them."""
    base = frames[0]
    n = base.shape[0] // 4 * 4

    def small(a):
        b = a[:n, :n].reshape(n // 4, 4, n // 4, 4).mean((1, 3))
        return ndi.gaussian_filter(b, 1.5) - ndi.gaussian_filter(b, 8.0)

    s0 = small(base)
    acc = base.copy()
    shifts = []
    for a in frames[1:]:
        try:
            sh, err, _ = registration.phase_cross_correlation(s0, small(a), upsample_factor=10)
            sh = np.asarray(sh, dtype=float) * 4.0
        except Exception:
            sh = np.zeros(2)
        if float(np.hypot(*sh)) > 80.0:                                 # implausible: do not trust
            sh = np.zeros(2)
        acc += ndi.shift(a, sh, order=1, mode="nearest")
        shifts.append([round(float(sh[0]), 2), round(float(sh[1]), 2)])
    return acc / len(frames), shifts


# ------------------------------------------------------------------------------------------------- segmentation
def _detect(a, k_lo=3.0, k_hi=5.0, smooth=2.0, frac=0.25):
    """Dark blobs in a flat-fielded frame -> (list of dicts, noise sigma)."""
    n0, n1 = a.shape
    sm = ndi.gaussian_filter(a[::4, ::4], 1.0)
    lit_s = sm > 0.8 * float(np.median(sm))
    lit_core = ndi.distance_transform_edt(lit_s) > 12                       # 12 x 4 = 48 px inside the lit part
    lit_core = np.kron(lit_core, np.ones((4, 4), dtype=bool))[:n0, :n1]
    lit_core = np.pad(lit_core, ((0, n0 - lit_core.shape[0]), (0, n1 - lit_core.shape[1])), mode="edge")
    f = a / _bg(a)
    dev = 1.0 - ndi.gaussian_filter(f, smooth)
    sig = max(1.4826 * float(np.median(np.abs(dev[::3, ::3] - np.median(dev[::3, ::3])))), 1e-4)
    lo, hi = k_lo * sig, k_hi * sig
    mask = filters.apply_hysteresis_threshold(dev, lo, hi)
    mask = morphology.remove_small_objects(mask, max_size=5)
    lab0 = measure.label(mask)
    core = np.zeros(mask.shape, dtype=bool)
    for r in measure.regionprops(lab0):
        r0, c0, r1, c1 = r.bbox
        sub = lab0[r0:r1, c0:c1] == r.label
        d = dev[r0:r1, c0:c1]
        depth = float(d[sub].max())
        core[r0:r1, c0:c1] |= sub & (d > max(frac * depth, lo))
    core = ndi.binary_fill_holes(core)
    # Split touching particles only where the component is clearly concave (solidity < 0.85). A convex rod or cube must stay
    # whole: the distance transform of a long, noisy-edged rod has several ridge maxima and was cut into fragments before.
    lab_c = measure.label(core)
    lab = np.zeros(lab_c.shape, dtype=np.int32)
    nxt = 1
    for r in measure.regionprops(lab_c):
        r0, c0, r1, c1 = r.bbox
        sub = lab_c[r0:r1, c0:c1] == r.label
        view = lab[r0:r1, c0:c1]
        if r.area >= 60 and r.solidity < 0.85:
            dist = ndi.gaussian_filter(ndi.distance_transform_edt(np.pad(sub, 1)), 0.7)[1:-1, 1:-1]
            mk = measure.label(morphology.h_maxima(dist, 1.5))
            ws = segmentation.watershed(-dist, mk, mask=sub)
            for k in range(1, int(ws.max()) + 1):
                view[ws == k] = nxt
                nxt += 1
        else:
            view[sub] = nxt
            nxt += 1
    out = []
    for r in measure.regionprops(lab):
        if r.area < 6:
            continue
        r0, c0, r1, c1 = r.bbox
        border = (r0 <= 2 or c0 <= 2 or r1 >= n0 - 2 or c1 >= n1 - 2
                  or not bool(lit_core[int(round(r.centroid[0])), int(round(r.centroid[1]))]))
        out.append(dict(row=float(r.centroid[0]), col=float(r.centroid[1]), area=float(r.area),
                        major=float(r.axis_major_length), minor=float(max(r.axis_minor_length, 1e-3)),
                        border=border))
    return out, float(sig)


_TABLES = {}


def _disc_table(px, sm, frac):
    """Forward model of the blob measurement for a compact particle: a flat disc of true diameter d (nm), blurred by the
    Gaussian smoothing sm (pixels) and cut at frac of its own peak depth, gives a measured area-equivalent diameter.
    A small disc (a few pixels) comes out several pixels too large (its blob is the smoothing kernel); a large one only
    1 sigma too large. Returns (d_measured, d_true) sorted, to invert the measurement."""
    key = (round(px, 4), sm, frac)
    if key in _TABLES:
        return _TABLES[key]
    d_true = np.geomspace(1.0 * px, 160.0, 40)
    d_meas = []
    for d in d_true:
        r = 0.5 * d / px
        half = int(math.ceil(r + 5.0 * sm)) + 2
        yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
        disc = np.clip(r - np.hypot(yy, xx) + 0.5, 0.0, 1.0)              # anti-aliased flat disc
        bl = ndi.gaussian_filter(disc, sm)
        area = float((bl > frac * float(bl.max())).sum())
        d_meas.append(px * math.sqrt(4.0 * area / math.pi))
    d_meas = np.maximum.accumulate(np.array(d_meas))
    _TABLES[key] = (d_meas, d_true)
    return _TABLES[key]


def _size_aspect(det, px, sm=3.0, frac=0.30):
    """Volume-equivalent diameter (nm) and aspect from the projected blob.
    Elongated blob (a rod lying on the film): a cylinder, length L from the major axis of a rectangle
    (major = L / sqrt(3) * 2), width w = area / L, d_eq = (1.5 w^2 L)^(1/3).
    Compact blob: projected-area diameter, corrected for the blur of the smoothing with the forward model above, times
    1.05 (sphere: 1.00, cube lying on a face: 1.10; the +-5 % left is part of the selection uncertainty)."""
    asp_blob = det["major"] / det["minor"]
    if asp_blob >= 2.0:
        L = det["major"] / 1.155 * px
        w = det["area"] * px * px / max(L, 1e-9)
        return (1.5 * w * w * L) ** (1.0 / 3.0), L / max(w, 1e-9)
    d_meas = px * math.sqrt(4.0 * det["area"] / math.pi)
    tm, tt = _disc_table(px, sm, frac)
    d_proj = float(np.interp(d_meas, tm, tt))
    return 1.05 * d_proj, asp_blob


def _detect_multi(a, px, size_nm=(20.0, 60.0)):
    """Several smoothing scales. Small blobs (spheres, a few pixels) need light smoothing; large faint objects (crystals
    with a weak interior, rods) need heavy smoothing to stay in one piece against the noise of the spread beam and the film
    texture. When the requested size is large (lower limit >= 14 px) one or two MATCHED scales are added first: a Gaussian
    kernel of sigma = 0.3 x the requested diameter in pixels (derived from size_nm and the camera pixel size; a disc of
    radius r is found with the best signal-to-noise by a kernel of the order of r / sqrt(2), and the film texture, which is
    correlated over a few pixels, is averaged down by the area of the kernel). Their blobs are measured with the same
    forward model as the others and take precedence over smaller-scale blobs inside them.
    Large-scale detections with d_eq >= 20 nm are kept; fine-scale detections below 20 nm are added if they are not
    inside a large one. Returns (list of dict(row, col, deq, asp, border, sm, scale), noise sigma)."""
    out = []
    big_pos = []

    def inside(d):
        bp = np.array(big_pos) if big_pos else np.zeros((0, 3))
        return bool(len(bp)) and bool(np.any(np.hypot(bp[:, 0] - d["row"], bp[:, 1] - d["col"]) < bp[:, 2]))

    d_lo = float(size_nm[0]) / px
    d_hi = float(size_nm[1]) / px
    matched = []
    if d_lo >= 14.0:
        s_a = float(np.clip(0.3 * math.sqrt(d_lo * d_hi), 6.0, 16.0))
        s_b = float(np.clip(0.3 * d_lo, 5.0, 16.0))
        matched = [s_a] if abs(s_a - s_b) < 1.0 else [s_a, s_b]
    sig = 1e-4
    for sm_m in matched:
        dm, sg = _detect(a, k_lo=2.5, k_hi=4.0, smooth=sm_m, frac=0.35)
        sig = max(sig, sg)
        for d in dm:
            deq, asp = _size_aspect(d, px, sm_m, 0.35)
            # the edge uncertainty after the forward-model correction is set by noise, not by the kernel width: use the
            # margin of the 3 px scale (sm = 3.0) for the selection
            if asp < 2.0 and deq >= 0.6 * float(size_nm[0]) and not inside(d):
                out.append(dict(row=d["row"], col=d["col"], deq=deq, asp=asp, border=d["border"], sm=3.0,
                                scale="matched%.1f" % sm_m))
                big_pos.append((d["row"], d["col"], math.sqrt(d["area"] / math.pi) + 3.0))
    ds, sg = _detect(a, k_lo=3.0, k_hi=5.0, smooth=2.0, frac=0.25)
    sig = max(sig, sg) if matched else sg
    dl, _ = _detect(a, k_lo=2.5, k_hi=4.5, smooth=3.0, frac=0.30)
    dxl, _ = _detect(a, k_lo=2.5, k_hi=4.0, smooth=5.0, frac=0.35)       # coarsest fixed scale: large faint crystals
    for d in dxl:                                                        # the specimen texture, not the shot noise, is the
        deq, asp = _size_aspect(d, px, 5.0, 0.35)                        # noise floor: a blob of 15 px is found best with
        if deq >= 30.0 and asp < 2.0 and not inside(d):                  # a kernel of the size of the blob
            out.append(dict(row=d["row"], col=d["col"], deq=deq, asp=asp, border=d["border"], sm=5.0, scale="coarsest5"))
            big_pos.append((d["row"], d["col"], math.sqrt(d["area"] / math.pi) + 3.0))
    n_big0 = len(big_pos)
    for d in dl:
        deq, asp = _size_aspect(d, px, 3.0, 0.30)
        if deq >= 20.0:
            if asp < 2.0 and inside(d):
                continue
            out.append(dict(row=d["row"], col=d["col"], deq=deq, asp=asp, border=d["border"], sm=3.0, scale="coarse3"))
            big_pos.append((d["row"], d["col"], math.sqrt(d["area"] / math.pi) + 3.0))
    for d in ds:
        deq, asp = _size_aspect(d, px, 2.0, 0.25)
        if deq >= 20.0 or asp >= 2.0:
            continue
        if inside(d):
            continue
        out.append(dict(row=d["row"], col=d["col"], deq=deq, asp=asp, border=d["border"], sm=2.0, scale="fine2"))
    return out, sig


# -------------------------------------------------------------------------------------------------------- the skill
def _axes(m, move, a_ref, px):
    """Image axes from a small x move and a small y move. Returns (M, info): image (row, col) displacement of features
    = -M-rotated stage displacement, i.e. pixel coordinates (row, col) of a feature = M @ world(nm) / px + const."""
    n = a_ref.shape[0]
    ref = _band(a_ref)
    cal = 0.15 * n * px
    info = {}
    shifts, quals = [], []
    for dx, dy in ((cal, 0.0), (0.0, cal)):
        move(dx, dy)
        a, _ = _grab(m, n, REF_S)
        d, q = _patch_shift(ref, _band(a), n // 4)
        shifts.append(d)
        quals.append(q)
    move(0.0, 0.0)
    info["axes_quality"] = [round(q, 2) for q in quals]
    info["axes_shift_px"] = [[round(float(v), 1) for v in d] for d in shifts]
    info["stage_gain_x"] = float(np.linalg.norm(shifts[0]) * px / cal)
    info["stage_gain_y"] = float(np.linalg.norm(shifts[1]) * px / cal)
    e1 = -shifts[0] / max(float(np.linalg.norm(shifts[0])), 1e-9)     # image direction of world +x (features move opposite)
    p = np.array([-e1[1], e1[0]])
    sgn = 1.0 if float(np.dot(-shifts[1], p)) >= 0 else -1.0
    M = np.stack([e1, sgn * p], axis=1)
    info["axes_angle_deg"] = float(math.degrees(math.atan2(M[1, 0], M[0, 0])))
    info["axes_mirror"] = bool(np.linalg.det(M) < 0)
    info["axes_ok"] = bool(min(quals) >= 0.3)
    return M, info


def _pick_magnification(m, fov_need_nm, px_ref, n_ref):
    """Highest magnification of the same lens mode whose 4096 px frame (estimated) covers fov_need_nm."""
    mag = m.optics.magnification
    cur = mag.value
    fov_cur = n_ref * px_ref
    best = None
    for v in mag.available_values:
        try:
            if v.magnification_sub_mode != cur.magnification_sub_mode or v.objective_lens_mode != cur.objective_lens_mode:
                continue
            fov = fov_cur * float(cur.calibrated) / float(v.calibrated)
        except Exception:
            continue
        if fov >= fov_need_nm and (best is None or fov < best[0]):
            best = (fov, v)
    return (best[1], best[0]) if best else (cur, fov_cur)


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), **kw):
    m = microscope
    o = m.optics
    st = m.specimen.stage
    p0 = st.position
    x0, y0 = float(p0.x), float(p0.y)
    i_start = float(o.intensity)
    mag_start = o.magnification.value
    info = {"ok": False}
    positions = []
    n_images = 0

    def move(dx_nm, dy_nm):
        st.absolute_move(StagePosition(x=x0 + dx_nm * 1e-9, y=y0 + dy_nm * 1e-9))

    try:
        i1, lit1, ilog = _spread_beam(m, i_start)                       # 1. lit field at the start magnification
        n_images += len(ilog)
        info.update(intensity_start=i_start, intensity_scan=ilog)
        if not lit1:
            info["error"] = "no intensity step gave a lit frame; nothing measured"
        else:
            ref, px_ref = _grab(m, 1024, REF_S)                         # 2. reference of the start view
            n_images += 1
            M, ainfo = _axes(m, move, ref, px_ref)
            n_images += 2
            info.update(ainfo)
            info["pixel_ref_nm"] = px_ref
            v_new, fov_est = _pick_magnification(m, 1.1 * 2.0 * HALF_WINDOW_NM, px_ref, 1024)
            info["fov_est_nm"] = fov_est
            o.magnification.value = v_new                               # 3. whole window in one frame
            i2, lit2, ilog2 = _spread_beam(m, i1, up_first=True)
            n_images += len(ilog2)
            info.update(intensity_used=i2, field_lit=lit2, intensity_scan_low_mag=ilog2)
            # Exposure: the camera clips at a few 10^4 counts per pixel; a frame that reaches the clip level (e.g. 10 s here)
            # shows no particle contrast at all. Counts grow linearly with time, so the exposure is set from the median of
            # the first frame to reach about TARGET_COUNTS; the frames are summed for the dose.
            t_exp, frames, px, exp_log = BIG_S0, [], None, []
            for _ in range(4):
                fr, px = _grab(m, BIG_PX, t_exp)
                n_images += 1
                med = float(np.median(fr))
                exp_log.append((round(t_exp, 3), round(med, 0)))
                t_next = float(np.clip(t_exp * TARGET_COUNTS / max(med, 1.0), 0.002, 10.0))   # counts scale with time
                if 0.5 * TARGET_COUNTS <= med <= 1.1 * TARGET_COUNTS:
                    frames.append(fr)
                    t_exp = t_next
                    break
                t_exp = t_next * (0.8 if med > 1.1 * TARGET_COUNTS else 1.0)
            while len(frames) < N_BIG:
                fr, px = _grab(m, BIG_PX, t_exp)
                n_images += 1
                exp_log.append((round(t_exp, 3), round(float(np.median(fr)), 0)))
                frames.append(fr)
            big, fshift = _coadd(frames)
            del frames
            n = big.shape[0]
            info.update(pixel_nm=px, fov_nm=px * n, n_frames_summed=N_BIG, frame_shifts_px=fshift,
                        exposure_s=round(t_exp, 3), exposure_trials=exp_log)
            # 4. registration of the big frame against the reference (same pixel size via zoom)
            scale = px / px_ref
            bz = ndi.zoom(ndi.gaussian_filter(big, 0.5 / scale), scale, order=1)      # big frame at the pixel size of ref
            d, q, phi, q0 = _register_rot(_band(ref), _band(bz), 300)
            c_ref = (ref.shape[0] - 1) / 2.0
            # start-view centre: ref pixel c_ref sits at c_ref + d in the rescaled frame, i.e. (c_ref + d) / scale in the big one
            cb = (np.array([c_ref, c_ref]) + d) / scale
            info["register_quality"] = round(q, 3)
            info["register_quality_no_rotation"] = round(q0, 3)
            info["rotation_change_deg"] = round(phi, 2)
            info["register_shift_ref_px"] = [round(float(v), 1) for v in d]
            off_nm = float(np.hypot(*(cb - (n - 1) / 2.0))) * px
            info["register_offset_from_frame_centre_nm"] = round(off_nm, 1)
            if q < REG_MIN_Q or off_nm > 600.0:                         # not found / implausible: assume the frame centre
                cb = np.array([(n - 1) / 2.0, (n - 1) / 2.0])
                phi = 0.0
                info["warning"] = "registration of the low-mag frame failed; frame centre assumed for the origin"
            Minv = np.linalg.inv(_rot(phi) @ M)                         # pixel = cb + R(phi) M w / px
            dets, sig = _detect_multi(big, px, size_nm)
            found = []
            for det in dets:
                if det["border"]:
                    continue
                w = px * (Minv @ (np.array([det["row"], det["col"]]) - cb))
                found.append(dict(x=float(w[0]), y=float(w[1]), deq=det["deq"], asp=det["asp"], sm=det["sm"], scale=det["scale"]))
            # Selection: the requested range widened by the edge uncertainty of the blob (0.75 smoothing sigma in pixels,
            # on both sides). Round and elongated are separated at a measured blob aspect of 2.0: a requested rod (aspect
            # >= 3) of length/width 3 blurred by the smoothing (adds about 2.35 sigma_s pixels to both) measures about 2.
            elongated = float(aspect[0]) >= 2.0
            lo_a = 2.0 if elongated else 0.0
            hi_a = 1e9 if elongated else min(2.0, 1.3 * float(aspect[1]))
            n_in = 0
            n_cut_size = 0
            n_cut_asp = 0
            per_scale = {}
            n_border = int(sum(1 for det in dets if det["border"]))
            for f in found:
                if abs(f["x"]) > HALF_WINDOW_NM or abs(f["y"]) > HALF_WINDOW_NM:
                    continue
                n_in += 1
                u = 0.75 * f["sm"] * px
                ok_size = f["deq"] + u >= float(size_nm[0]) and f["deq"] - u <= float(size_nm[1])
                ok_asp = lo_a <= f["asp"] <= hi_a
                if ok_size and ok_asp:
                    positions.append([x0 * 1e9 + f["x"], y0 * 1e9 + f["y"]])
                    per_scale[f["scale"]] = per_scale.get(f["scale"], 0) + 1
                elif not ok_size:
                    n_cut_size += 1
                else:
                    n_cut_asp += 1
            info["funnel"] = {"blobs_total": len(dets), "on_border_or_unlit": n_border, "in_window": n_in,
                              "removed_by_size": n_cut_size, "removed_by_aspect": n_cut_asp,
                              "returned_per_scale": per_scale}
            info.update(ok=bool(lit2 and q >= REG_MIN_Q and off_nm <= 600.0 and info.get("axes_ok", False)),
                        n_detected=len(found),
                        n_in_window=n_in, n_returned=len(positions), noise_sigma=round(sig, 4))
    except Exception as ex:                                             # never stop: report what failed
        info["error"] = repr(ex)
    finally:
        try:
            o.magnification.value = mag_start
        except Exception:
            pass
        try:
            move(0.0, 0.0)
        except Exception:
            pass
        try:
            o.intensity = i_start
        except Exception:
            pass
    info["n_images"] = n_images
    info["ok_means"] = ("lighting, axes and registration worked; it does NOT say that the detection found all wanted "
                        "particles: crystals below the film-texture noise are not seen (recall not measured here)")
    info["restored"] = ["magnification", "intensity", "stage x,y"]
    info["unchanged"] = ["beam tilt", "beam shift", "image shift", "stage tilt", "focus"]
    out = {"positions_nm": positions}
    out.update(info)
    return out
