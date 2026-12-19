"""find_particles: find powder particles of a wanted size / aspect ratio within +-3 um of the start view.

Physics
- Bright-field TEM of a powder on a thin film: particles are thicker than the film (and some are at a Bragg condition)
  and appear DARK. At the start the beam is a focused disc (crossover) that does not light the camera: the condenser
  intensity is stepped away from it until the whole frame is evenly lit (8x8-block statistics, not the global minimum,
  so that a dark particle is not mistaken for a beam edge). The intensity is restored at the end.
- What limits the detection of a weak crystal is the shot noise per nm2, i.e. the number of counts per nm2. The camera
  clips every NATIVE pixel (measured in the run: a binned frame is the sum of clipped native pixels, so binning does not
  lift the clip). A frame can therefore hold at most (clip level) / (native pixel area) counts per nm2: about 8 x 10^3 per
  nm2 in a wide-field frame whose native pixel is 2 nm and about 6 x 10^4 per nm2 at the start magnification (20 kx,
  native pixel 0.73 nm), 7 times more. A frame that reaches the clip level has no contrast, so the exposure is set from
  the measured count rate to reach about 75-80 % of the clip. Consequently the ONE wide-field frame (the whole window,
  low magnification of the same lens mode) is used only as a MAP; the particles are detected on tiles taken at the start
  magnification, with a Gaussian smoothing matched to the smallest wanted size (sigma = 0.2 x lower size limit, 1.5-5 px)
  that averages the shot noise over the particle area.
- Placement without trusting the stage: the stage lands tens of percent away from the commanded move and its gain differs
  between moves. So every tile is registered (normalised cross-correlation of band-passed images, shrunk to the pixel size
  of the map, search +-1.5 um around the stage-predicted place) to the map, and the positions are computed from the
  registered tile centre, the camera pixel size and the measured axes. A tile that does not register (quality < 0.2) is
  dropped and reported (ok False), never placed from the stage read-out.
- Frame of the positions = stage read-out + position in the image. A change of magnification moves and may rotate the
  image (magnification dependent image offset and rotation), so the map is registered to a reference image of the
  start view taken at the start magnification BEFORE any stage move (shift and a few trial rotations; zero rotation is
  kept unless a rotation clearly wins). The displacement of the start-view centre inside the map is the origin of all
  positions.
- Image axes versus stage axes (rotation, mirror) are measured from the image shifts of a small x move and a small y move
  of the stage at the start magnification (cross-correlation). The direction of the x move gives the rotation, the y
  move the mirror sign; the y move also enters the tile prediction (stage gain and shear are measured, not assumed).
  Length scale = pixel size reported by the camera.
- Ignored on purpose (with the size of the effect on a real instrument): drift (0.1-1 nm/s over a 4 s tile exposure is a
  few nm, below the smoothing of 3-7 nm and well below the tolerance); spherical aberration and defocus (the Fresnel
  fringe width sqrt(lambda dz) is about 1.6 nm at dz = 1 um and 200 kV, smaller than the smoothing, so the blob area
  changes by less than a pixel; the focus is therefore not touched); lens hysteresis of the magnification change and the
  magnification dependent image offset (covered by registering the tiles to the map); stage backlash (covered by the
  registration); beam damage (the dose per tile is set by the clip level; it is that of an ordinary image at this
  magnification).
- Compact particles (requested aspect < 2): the size comes from the SCALE of the scale-normalised Laplacian-of-Gaussian
  response (`_log_blobs`, diameter = 2 sqrt 2 sigma at the strongest response), not from a thresholded outline. A thresholded
  outline of a faint particle is set by the smoothing and the noise, not by the particle (on the twin a development check of
  the outline gave about the same 28 nm for 20-60 nm cubes, correlation 0.0, while the scale estimate followed the size with
  correlation 0.8-0.9; this was a diagnostic of the method, no number from it is used in the code). Candidates need a response
  of at least 5 x the MAD noise of their scale; per place the most significant scale wins. Rods (aspect >= 2 requested) keep the
  outline measurement below (their length/width cannot come from an isotropic scale).
- Outline size (rods and the old path): the blob is cut at 30 % of its own depth after the smoothing. A particle of a few pixels comes out as large as
  the smoothing kernel, so the measured area-equivalent diameter is inverted with a forward model computed inside the
  skill (synthetic flat discs of known diameter, same pixel size, same smoothing, same cut). The smoothing makes the
  edge uncertain by about 0.75 sigma_s pixels; this is added to the requested size range. Elongated blob (aspect >= 2):
  a cylinder lying on the film (diameter of the volume-equivalent sphere); compact blob: projected-area diameter
  times 1.05 (1.00 for a sphere and 1.10 for a cube lying on a face; the rest is inside the uncertainty).
  Known limit: crystals whose contrast is below the noise are not seen (recall below 1), and the bin of the
  illumination estimate (16 x 16 px, median) is smaller than the largest wanted particles only for sizes above 350 nm.

Procedure
1. Remember intensity, magnification and stage. Light the frame at the start magnification (intensity scan).
2. Reference image of the start view (1024 px). Test moves in x and y -> image axes and stage matrix. Back to the start.
3. Lower the magnification to the value whose frame covers the window (same lens mode), step the intensity up until
   lit, take ONE 2048 px map frame (exposure from the measured count rate), register it to the reference -> origin
   and rotation change.
4. Back to the start magnification and lit intensity. For a grid of tiles (pitch 0.63 field of view, 3 x 3 for a +-3 um
   window): command the move computed from the measured stage matrix, take a 2048 px tile (exposure from the count
   rate of the reference), register it to the map, detect dark blobs, convert to nm in the start frame.
5. Merge the duplicates in the tile overlaps (keep the blob farthest from its tile edge), keep what matches size_nm /
   aspect inside the window. Restore magnification, intensity and stage position. Return positions and the measured
   quantities (axes, gains, registration qualities, tile deviations from the prediction, exposures, counts).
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
BIG_PX = 2048      # the big frame is only a map for placing the tiles (3.96 nm/px is enough for that)
BIG_S0 = 5.0       # s: first trial exposure of a big frame (the camera allows 0.001-10 s)
TARGET_COUNTS = 26000.0   # counts per NATIVE camera pixel wanted per frame (measured: the camera clips each native pixel at
                          # about 3.2e4 counts, binned frames are sums of clipped native pixels; margin for a +-4 % ripple)
N_BIG = 1          # one big frame: it is only used for registration, the detection is done on the tiles
TILE_PX = 2048     # detection tiles at the start magnification: 2 x 2 binned, 1.47 nm/px
TILE_TARGET = 24000.0     # counts per native pixel wanted in a tile (75 % of the clip level)
PITCH_FRAC = 0.63  # tile pitch / field of view; the tiles are placed by registration, not by the stage read-out
REG_MIN_Q_TILE = 0.20     # NCC gate of the tile -> big-frame registration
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
def _detect(a, k_lo=3.0, k_hi=5.0, smooth=2.0, frac=0.25, bgb=8):
    """Dark blobs in a flat-fielded frame -> (list of dicts, noise sigma). bgb: bin size of the illumination estimate."""
    n0, n1 = a.shape
    sm = ndi.gaussian_filter(a[::4, ::4], 1.0)
    lit_s = sm > 0.8 * float(np.median(sm))
    lit_core = ndi.distance_transform_edt(lit_s) > 12                       # 12 x 4 = 48 px inside the lit part
    lit_core = np.kron(lit_core, np.ones((4, 4), dtype=bool))[:n0, :n1]
    lit_core = np.pad(lit_core, ((0, n0 - lit_core.shape[0]), (0, n1 - lit_core.shape[1])), mode="edge")
    f = a / _bg(a, bgb)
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
                        border=border, peak=float(dev[r0:r1, c0:c1][lab[r0:r1, c0:c1] == r.label].max() / sig),
                        solidity=float(r.solidity)))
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


def _detect_multi(a, px):
    """Two smoothing scales. Small blobs (spheres, a few pixels) need light smoothing; large faint objects (crystals
    with a weak interior, rods) need heavy smoothing to stay in one piece against the shot noise of the spread beam.
    Large-scale detections with d_eq >= 20 nm are kept; fine-scale detections below 20 nm are added if they are not
    inside a large one. Returns (list of dict(row, col, deq, asp, border), noise sigma)."""
    ds, sig = _detect(a, k_lo=3.0, k_hi=5.0, smooth=2.0, frac=0.25)
    dl, _ = _detect(a, k_lo=2.5, k_hi=4.5, smooth=3.0, frac=0.30)
    dxl, _ = _detect(a, k_lo=2.5, k_hi=4.0, smooth=5.0, frac=0.35)       # coarsest scale: large faint crystals
    out = []
    big_pos = []
    for d in dxl:                                                        # the specimen texture, not the shot noise, is the
        deq, asp = _size_aspect(d, px, 5.0, 0.35)                        # noise floor: a blob of 15 px is found best with
        if deq >= 30.0 and asp < 2.0:                                    # a kernel of the size of the blob
            out.append(dict(row=d["row"], col=d["col"], deq=deq, asp=asp, border=d["border"], sm=5.0))
            big_pos.append((d["row"], d["col"], math.sqrt(d["area"] / math.pi) + 3.0))
    bp0 = np.array(big_pos) if big_pos else np.zeros((0, 3))
    for d in dl:
        deq, asp = _size_aspect(d, px, 3.0, 0.30)
        if deq >= 20.0:
            if len(bp0) and asp < 2.0 and bool(np.any(np.hypot(bp0[:, 0] - d["row"], bp0[:, 1] - d["col"]) < bp0[:, 2])):
                continue
            out.append(dict(row=d["row"], col=d["col"], deq=deq, asp=asp, border=d["border"], sm=3.0))
            big_pos.append((d["row"], d["col"], math.sqrt(d["area"] / math.pi) + 3.0))
    bp = np.array(big_pos) if big_pos else np.zeros((0, 3))
    for d in ds:
        deq, asp = _size_aspect(d, px, 2.0, 0.25)
        if deq >= 20.0 or asp >= 2.0:
            continue
        if len(bp) and bool(np.any(np.hypot(bp[:, 0] - d["row"], bp[:, 1] - d["col"]) < bp[:, 2])):
            continue
        out.append(dict(row=d["row"], col=d["col"], deq=deq, asp=asp, border=d["border"], sm=2.0))
    return out, sig


# -------------------------------------------------------------------------------------------------------- the skill
def _locate_tile(tile, big_b, px_t, px, pred, phi, search_nm=1500.0):
    """Where is the centre of a start-magnification tile inside the big frame (pixels of the big frame)?
    The tile is shrunk to the big-frame pixel size, band-passed and its central part is matched (NCC) against the big frame
    inside +-search_nm of the prediction. Returns (centre (row, col), quality, effective scale tile px -> big px)."""
    n_in = tile.shape[0]
    n_out = int(round(n_in * px_t / px))
    s_eff = (n_out - 1.0) / (n_in - 1.0)
    tz = ndi.zoom(ndi.gaussian_filter(tile, 0.5 / s_eff), s_eff, order=1)
    tb = _band(tz, 2.0, 12.0)
    half = int(min(tb.shape[0] // 2 - 16, 0.45 * big_b.shape[0]))
    tpl = _rotated_patch(tb, half, phi)
    R = int(search_nm / px)
    N0, N1 = big_b.shape
    r0 = int(max(0, round(pred[0]) - R - half))
    c0 = int(max(0, round(pred[1]) - R - half))
    r1 = int(min(N0, round(pred[0]) + R + half))
    c1 = int(min(N1, round(pred[1]) + R + half))
    sub = big_b[r0:r1, c0:c1]
    if sub.shape[0] <= 2 * half + 2 or sub.shape[1] <= 2 * half + 2:
        return None, -1.0, s_eff, 1.0
    cc = feature.match_template(sub, tpl)
    pk = np.unravel_index(int(np.argmax(cc)), cc.shape)
    sp = _subpix(cc, pk)
    cen = np.array([r0 + pk[0] + sp[0] + half - 0.5, c0 + pk[1] + sp[1] + half - 0.5])
    cc2 = cc.copy()                                                     # second peak outside the main one (about 100 nm)
    cc2[max(0, pk[0] - 25):pk[0] + 26, max(0, pk[1] - 25):pk[1] + 26] = -1.0
    ratio = float(cc[pk]) / max(float(cc2.max()), 1e-3)
    return cen, float(cc[pk]), s_eff, ratio


def _tile_detect(tile, px_t, size_nm, aspect):
    """Dark blobs of one tile with a smoothing matched to the smallest wanted size (sigma = 0.2 x lower size, 1.5-5 px):
    returns (list of dict(row, col, deq, asp, border), sigma_smooth_px, noise sigma)."""
    sm = float(np.clip(0.2 * float(size_nm[0]) / px_t, 1.5, 5.0))
    dets, sig = _detect(tile, k_lo=2.5, k_hi=4.5, smooth=sm, frac=0.30, bgb=16)
    out = []
    for d in dets:
        deq, asp = _size_aspect(d, px_t, sm, 0.30)
        out.append(dict(row=d["row"], col=d["col"], deq=deq, asp=asp, border=d["border"], peak=d["peak"], sol=d["solidity"]))
    return out, sm, sig


def _log_blobs(a, px, d_lo, d_hi, zmin=5.0, n_scales=12):
    """Scale-space blob detection for compact dark particles (size from the SCALE of the response, not from a threshold).
    The scale-normalised Laplacian of Gaussian s^2 * (-LoG_s(dark signal)) of a disc of diameter d peaks at s = d / (2 sqrt 2)
    (pixels). So the scale with the largest response at a particle gives its diameter whatever the contrast, the noise or the
    blur of the instrument (a threshold cut of a faint particle does not: it gave ~28 nm for 20-60 nm cubes). Scales cover
    0.6 * d_lo .. 1.4 * d_hi. Per scale the noise is the MAD of the response; a candidate needs response > zmin * noise and
    must be the largest response among the scales at its place. Returns (list of dict(row, col, deq, asp, z)), tile noise."""
    n0, n1 = a.shape
    dev = 1.0 - a / _bg(a, 16)
    dd = np.geomspace(max(0.6 * d_lo, 3.0 * px), 1.4 * d_hi, n_scales)         # candidate diameters (nm)
    cand = []
    noise_ref = None
    for d_nm in dd:
        s = d_nm / (2.0 * math.sqrt(2.0) * px)                                 # sigma (px)
        b = max(1, int(s / 1.6))                                                # work on a binned image: cost and noise
        m0, m1 = n0 // b * b, n1 // b * b
        small = dev[:m0, :m1].reshape(m0 // b, b, m1 // b, b).mean((1, 3)) if b > 1 else dev
        sb = s / b
        r = -(sb * sb) * ndi.gaussian_laplace(small, sb)
        nz = max(1.4826 * float(np.median(np.abs(r[::2, ::2] - np.median(r[::2, ::2])))), 1e-6)
        if noise_ref is None:
            noise_ref = nz
        rad_b = 0.5 * d_nm / px / b
        pk = feature.peak_local_max(r, min_distance=max(2, int(0.8 * rad_b)), threshold_abs=zmin * nz, exclude_border=False)
        for (i, j) in pk:
            cand.append((float(r[i, j]), (i + 0.5) * b - 0.5, (j + 0.5) * b - 0.5, d_nm, float(r[i, j]) / nz, s))
    cand.sort(key=lambda c: -c[4])                                              # most significant (response / noise of its scale) first
    kept = []
    for c in cand:
        rc = 0.5 * c[3] / px
        if any(math.hypot(c[1] - k[1], c[2] - k[2]) < 0.8 * max(rc, 0.5 * k[3] / px) for k in kept):
            continue
        kept.append(c)
    out = []
    for resp, row, col, d_nm, z, s in kept:
        h = int(max(4, math.ceil(2.0 * s)))
        r0, r1 = int(max(0, round(row) - h)), int(min(n0, round(row) + h + 1))
        c0, c1 = int(max(0, round(col) - h)), int(min(n1, round(col) + h + 1))
        g = ndi.gaussian_filter(dev[r0:r1, c0:c1], max(0.7 * s / 1.5, 0.8))
        w = np.clip(g - 0.4 * float(g.max()), 0.0, None)
        tot = float(w.sum())
        asp = 1.0
        if tot > 0 and w.shape[0] > 3:
            yy, xx = np.mgrid[0:w.shape[0], 0:w.shape[1]].astype(float)
            my, mx = float((w * yy).sum() / tot), float((w * xx).sum() / tot)
            cyy = float((w * (yy - my) ** 2).sum() / tot)
            cxx = float((w * (xx - mx) ** 2).sum() / tot)
            cxy = float((w * (yy - my) * (xx - mx)).sum() / tot)
            tr, det = cyy + cxx, cyy * cxx - cxy * cxy
            disc = math.sqrt(max(tr * tr / 4.0 - det, 0.0))
            l1, l2 = tr / 2.0 + disc, max(tr / 2.0 - disc, 1e-6)
            asp = math.sqrt(l1 / l2)
        out.append(dict(row=row, col=col, deq=d_nm, asp=asp, z=z, border=False, peak=z, sol=1.0))
    return out, float(noise_ref if noise_ref is not None else 0.0)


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
                med = float(np.median(fr)) / float((4096 // BIG_PX) ** 2)     # counts per NATIVE pixel (binned frames are sums)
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
                exp_log.append((round(t_exp, 3), round(float(np.median(fr)) / float((4096 // BIG_PX) ** 2), 0)))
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
            big_b = _band(big, 2.0, 12.0)
            reg_ok = bool(q >= REG_MIN_Q and off_nm <= 600.0)
            if not reg_ok:
                # The free search failed or found a place far from the frame centre (a false peak on a weak start view: the
                # magnification dependent image offset is a small fraction of the field). Search again, but only within
                # +-800 nm of the frame centre; accept only a clear NCC peak there, else assume the frame centre and say so.
                cen0 = np.array([(n - 1) / 2.0, (n - 1) / 2.0])
                cen2, q2, _, ratio2 = _locate_tile(ref, big_b, px_ref, px, cen0, 0.0, 800.0)
                info["register_constrained_quality"] = round(q2, 3)
                info["register_constrained_peak_ratio"] = round(ratio2, 2)
                phi = 0.0
                if cen2 is not None and (q2 >= REG_MIN_Q_TILE or (q2 >= REG_MIN_Q and ratio2 >= 1.5)):
                    cb = cen2
                    q = q2
                    off_nm = float(np.hypot(*(cb - cen0))) * px
                    info["register_offset_from_frame_centre_nm"] = round(off_nm, 1)
                    info["warning"] = "free registration refused; origin from a search restricted to +-800 nm of the frame centre"
                    reg_ok = True
                else:
                    cb = cen0
                    info["warning"] = "registration of the low-mag frame failed; frame centre assumed for the origin"
            Minv = np.linalg.inv(_rot(phi) @ M)                         # pixel = cb + R(phi) M w / px
            # 5. Detection on tiles at the start magnification (high dose per nm2, see the docstring). Back to the start
            # magnification and lit intensity; every tile is placed by registering it to the big frame, so the stage landing
            # error (tens of percent) does not enter the positions.
            o.magnification.value = mag_start
            o.intensity = i1
            n_ref = ref.shape[0]
            cal = 0.15 * n_ref * px_ref
            P = np.array(info["axes_shift_px"], dtype=float).T / cal   # feature shift (px) per commanded nm: columns x, y
            if not np.all(np.isfinite(P)) or abs(float(np.linalg.det(P))) < 1e-12 or float(np.linalg.cond(P)) > 4.0:
                P = -M * max(float(info.get("stage_gain_x", 1.0)), 0.3) / px_ref                    # fall back on the x gain
            flux = float(np.median(ref)) / ((4096 // n_ref) ** 2) / REF_S                          # counts / native px / s
            # a reference that is near the clip level (native counts >= 28000) cannot give the flux: use a short exposure and
            # let the first tiles correct it
            t_tile = float(np.clip(TILE_TARGET / max(flux, 1.0), 0.3, 8.0)) if flux * REF_S < 28000.0 else 0.4 * REF_S
            tile_med = []
            fov_t = px_ref * n_ref
            pitch = PITCH_FRAC * fov_t
            n_t = int(max(2, math.ceil((2.0 * HALF_WINDOW_NM + 200.0 - 0.9 * fov_t) / pitch) + 1))
            cents = [(i - (n_t - 1) / 2.0) * pitch for i in range(n_t)]
            found, tile_q, tile_dev, n_skipped, sigs, tile_ratio = [], [], [], 0, [], []
            for jy, cy_ in enumerate(cents):
                for ix in (range(n_t) if jy % 2 == 0 else reversed(range(n_t))):
                    w_des = np.array([cents[ix], cy_])
                    try:
                        u = M @ w_des / px_ref                                  # tile centre in ref px (row, col)
                        c_cmd = -np.linalg.solve(P, u)
                        if float(np.hypot(*c_cmd)) > 6000.0:
                            n_skipped += 1
                            continue
                        move(float(c_cmd[0]), float(c_cmd[1]))
                        tile, px_t = _grab(m, TILE_PX, t_tile)
                        n_images += 1
                        med_t = float(np.median(tile)) / float((4096 // TILE_PX) ** 2)      # counts per native pixel
                        tile_med.append(round(med_t, 0))
                        if med_t >= 30000.0:                                                # at the clip: shorter next time
                            t_tile = float(np.clip(0.5 * t_tile, 0.2, 8.0))
                        elif med_t < 0.6 * TILE_TARGET or med_t > 1.1 * TILE_TARGET:
                            t_tile = float(np.clip(t_tile * TILE_TARGET / max(med_t, 1.0), 0.2, 8.0))
                        pred = cb + _rot(phi) @ (u * px_ref / px)
                        cen, qt, s_eff, ratio_t = _locate_tile(tile, big_b, px_t, px, pred, phi)
                        tile_q.append(round(qt, 2))
                        tile_ratio.append(round(ratio_t, 2))
                        if cen is None or not (qt >= REG_MIN_Q_TILE or (qt >= REG_MIN_Q and ratio_t >= 1.5)):
                            n_skipped += 1
                            continue
                        tile_dev.append(round(float(np.hypot(*(cen - pred))) * px, 0))
                        if float(aspect[0]) < 2.0:                              # compact particles: size from the scale of the response
                            tdets, sig_t = _log_blobs(tile, px_t, float(size_nm[0]), float(size_nm[1]))
                            sm_t = 0.0
                        else:                                                   # rods: threshold blobs (aspect from the outline)
                            tdets, sm_t, sig_t = _tile_detect(tile, px_t, size_nm, aspect)
                        sigs.append(sig_t)
                        c_t = (tile.shape[0] - 1) / 2.0
                        edge_nm = float(np.clip(0.5 * float(size_nm[1]) + 20.0, 40.0, 150.0))
                        for det in tdets:
                            r_, c_ = det["row"], det["col"]
                            if det["border"] or min(r_, c_, tile.shape[0] - 1 - r_, tile.shape[0] - 1 - c_) * px_t < edge_nm:
                                continue
                            pb = cen + _rot(phi) @ (np.array([r_ - c_t, c_ - c_t]) * s_eff)
                            w = px * (Minv @ (pb - cb))
                            found.append(dict(x=float(w[0]), y=float(w[1]), deq=det["deq"], asp=det["asp"], sm=sm_t,
                                              edge=min(r_, c_, tile.shape[0] - 1 - r_, tile.shape[0] - 1 - c_) * px_t,
                                              u=(0.75 * sm_t * px_t) if sm_t > 0.0 else 0.08 * det["deq"],
                                              peak=det["peak"], sol=det["sol"]))
                    except Exception as ex_t:                                   # one bad tile must not stop the others
                        n_skipped += 1
                        info["tile_error"] = repr(ex_t)
            found.sort(key=lambda f: -f["edge"])                                # duplicates from the overlap: keep the one
            kept = []                                                           # farthest from its tile edge
            for f in found:
                rm = max(12.0, 0.5 * f["deq"])
                if any(math.hypot(f["x"] - g["x"], f["y"] - g["y"]) < rm for g in kept):
                    continue
                kept.append(f)
            info.update(n_tiles=n_t * n_t, n_tiles_skipped=n_skipped, tile_quality=tile_q, tile_dev_from_prediction_nm=tile_dev,
                        tile_exposure_s=round(t_tile, 2), tile_flux_counts_per_native_px_s=round(flux, 0),
                        tile_median_counts_per_native_px=tile_med, tile_peak_ratio=tile_ratio,
                        n_blobs_before_merge=len(found))
            found = kept
            sig = float(np.median(sigs)) if sigs else float("nan")
            # Selection: the requested range widened by the edge uncertainty of the blob (0.75 smoothing sigma in pixels,
            # on both sides). Round and elongated are separated at a measured blob aspect of 2.0: a requested rod (aspect
            # >= 3) of length/width 3 blurred by the smoothing (adds about 2.35 sigma_s pixels to both) measures about 2.
            elongated = float(aspect[0]) >= 2.0
            lo_a = 2.0 if elongated else 0.0
            hi_a = 1e9 if elongated else max(2.0, 1.3 * float(aspect[1]))      # moment aspect of a faint compact blob is noisy
            n_in = 0
            for f in found:
                if abs(f["x"]) > HALF_WINDOW_NM or abs(f["y"]) > HALF_WINDOW_NM:
                    continue
                n_in += 1
                u = f["u"]
                if f["deq"] + u >= float(size_nm[0]) and f["deq"] - u <= float(size_nm[1]) and lo_a <= f["asp"] <= hi_a:
                    positions.append([x0 * 1e9 + f["x"], y0 * 1e9 + f["y"]])
            info.update(ok=bool(lit2 and reg_ok and info.get("axes_ok", False) and n_skipped == 0 and len(tile_q) > 0),
                        ok_means="lit field, axes measured, big-frame registration accepted, every tile registered; "
                                 "it says nothing about recall or precision",
                        n_detected=len(found),
                        n_in_window=n_in, n_returned=len(positions),
                        noise_sigma=round(sig, 4) if sigs else None)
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
    info["restored"] = ["magnification", "intensity", "stage x,y"]
    info["unchanged"] = ["beam tilt", "beam shift", "image shift", "stage tilt", "focus"]
    out = {"positions_nm": positions}
    out.update(info)
    return out
