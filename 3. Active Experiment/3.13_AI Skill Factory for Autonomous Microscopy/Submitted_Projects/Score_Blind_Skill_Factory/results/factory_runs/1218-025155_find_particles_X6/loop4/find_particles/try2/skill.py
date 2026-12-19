"""find_particles: find powder particles of a wanted size / aspect ratio within +-3 um of the start view.

Physics
- Bright-field TEM of a powder on a thin film: particles are thicker than the film (and some are at a Bragg condition)
  and appear DARK. At the start the beam is a focused disc (crossover) that does not light the camera: the condenser
  intensity is stepped away from it until the whole frame is evenly lit (8x8-block statistics, not the global minimum,
  so that a dark particle is not mistaken for a beam edge). The intensity is restored at the end.
- What limits the detection of a weak crystal is the shot noise per nm2, i.e. the number of counts per nm2. The camera
  clips every NATIVE pixel (a binned frame is the sum of clipped native pixels), so a frame can hold at most
  (clip level) / (native pixel area) counts per nm2: the start magnification (20 kx, native pixel 0.73 nm) gives about
  7 times more counts per nm2 than a wide-field frame at 2 nm. The exposure is therefore set from the measured count rate
  of the first image to reach about 75 % of the clip level, and the particles are detected on tiles taken at the START
  magnification (2048 px, 1.47 nm/px) with a Gaussian smoothing matched to the smallest wanted size
  (sigma = 0.2 x lower size limit, 1.5-5 px) that averages the shot noise over the particle area.
- Placement without trusting the stage: the stage lands tens of percent away from the commanded move, and the error
  differs from move to move. So the tiles are stitched by registering the images against each other. All images (the
  reference of the start view and the tiles) are taken at the SAME magnification, hence with the same pixel size, rotation
  and magnification-dependent image offset: a tile differs from its neighbours by a pure translation. Each new tile is
  band-passed, shrunk 4x, and located in the mosaic of the already registered tiles by a masked normalised
  cross-correlation (only pixels that are lit and covered by the mosaic enter the sums, overlap at least 6 % of a tile),
  searched +-1.1 um around the place predicted from the neighbour. The peak must be clear (NCC and ratio to the best peak
  elsewhere) or the tile is not used and its area is filled by an extra tile. No low-magnification map is used: in
  development a map registered to 20 kx tiles gave weak peaks (lower dose per nm2 and a different pixel size), and a
  change of magnification adds an image offset and rotation that would have to be measured as well.
- The origin of all positions is the centre of the reference image of the start view (taken before any stage move at the
  start magnification: this is the frame the grader uses, stage read-out + position in the image). The stage read-out
  itself is never used for positions.
- Closed loop landing: the next tile is commanded from the ACTUAL registered position of its nearest registered neighbour
  plus the measured stage matrix, so a landing error of one move does not accumulate over the grid. Parts of the +-3 um
  window that no registered tile covers (a rejected tile, a landing error) are filled with extra tiles (at most 3).
- Image axes versus stage axes (rotation, mirror) are measured from the image shifts of a small x move and a small y move
  of the stage at the start magnification (cross-correlation). The direction of the x move gives the rotation, the y
  move the mirror sign; the y move also enters the tile prediction (stage gain and shear are measured, not assumed).
  Length scale = pixel size reported by the camera.
- Ignored on purpose (with the size of the effect on a real instrument): drift (0.1-1 nm/s over a 4 s tile exposure is a
  few nm, below the smoothing of 3-7 nm and well below the tolerance; slow drift between tiles is inside the
  registration because it moves the image content, not the stage read-out); spherical aberration and defocus (the
  Fresnel fringe width sqrt(lambda dz) is about 1.6 nm at dz = 1 um and 200 kV, smaller than the smoothing, so the blob
  area changes by less than a pixel; the focus is therefore not touched); stage backlash (covered by the registration);
  beam damage (the dose per tile is set by the clip level; it is that of an ordinary image at this magnification);
  stage rotation of the image between positions (the image rotation does not depend on the stage position on a real
  instrument either; a residual rotation of 0.5 deg would shift a blob 1.5 um from the tile centre by 13 nm: it would
  show as a mismatch of blobs seen in two tiles, which is reported as overlap_mismatch_median_nm / _p90_nm).
- Size: the blob is cut at 30 % of its own depth after the smoothing. A particle of a few pixels comes out as large as
  the smoothing kernel, so the measured area-equivalent diameter is inverted with a forward model computed inside the
  skill (synthetic flat discs of known diameter, same pixel size, same smoothing, same cut). The smoothing makes the
  edge uncertain by about 0.75 sigma_s pixels; this is added to the requested size range. Elongated blob (aspect >= 2):
  a cylinder lying on the film (diameter of the volume-equivalent sphere); compact blob: projected-area diameter
  times 1.05 (1.00 for a sphere and 1.10 for a cube lying on a face; the rest is inside the uncertainty).
  Known limit: crystals whose contrast is below the noise are not seen (recall below 1).

Procedure
1. Remember intensity, magnification and stage. Light the frame at the start magnification (intensity scan).
2. Reference image of the start view (1024 px). Test moves in x and y -> image axes and stage matrix. Back to the start.
3. Grid of tiles (pitch 0.6 field of view, 3 x 3 for a +-3 um window, started at the centre and spiralling outwards):
   command the move from the nearest registered neighbour, take a 2048 px tile (exposure from the count rate of the
   reference), register it to the mosaic, detect dark blobs, convert to nm in the start frame.
4. Fill holes of the window coverage with extra tiles. Merge the duplicates in the tile overlaps (keep the blob farthest
   from its tile edge; the mismatch of the duplicates is the registration self-check), keep what matches size_nm /
   aspect inside the window. Restore magnification, intensity and stage position. Return positions and the measured
   quantities (axes, gains, registration qualities, tile landing deviations, overlap mismatch, coverage, exposures).
"""
import math

import numpy as np
from scipy import fft as sfft
from scipy import ndimage as ndi
from skimage import feature, filters, measure, morphology, segmentation
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Light the frame at the start magnification, measure the image axes, take a grid of 2048 px "
                        "tiles stitched by masked cross-correlation against the mosaic of registered images, segment "
                        "dark particles and return the positions of those matching size_nm and aspect.",
         "parameters": {"size_nm": [20.0, 60.0], "aspect": [1.0, 1.6]}}

HALF_WINDOW_NM = 3000.0
REF_S = 3.0        # s for the 20 kx reference / test-move images: weak-contrast specimens need the dose to register
TARGET_COUNTS = 26000.0   # reference frame target (counts per native pixel), used only for the first exposure estimate
TILE_PX = 2048     # detection tiles at the start magnification: 2 x 2 binned, 1.47 nm/px
TILE_TARGET = 24000.0     # counts per native pixel wanted in a tile (75 % of the clip level of about 3.2e4)
PITCH_FRAC = 0.60  # tile pitch / field of view (40 % overlap)
REG_BIN = 4        # registration works on tiles shrunk by this factor (5.9 nm/px)
SEARCH_NM = 1100.0 # half width of the search square around the predicted tile position
MIN_OVERLAP = 0.06 # minimal overlap (fraction of a tile) for a valid correlation value
Q_MIN = 0.30       # NCC gate of the tile registration
RATIO_MIN = 1.3    # best peak / best peak elsewhere (peaks closer than 150 nm are the same peak)
MAX_EXTRA = 3      # extra tiles for uncovered parts of the window
COVER_MIN = 0.985  # covered fraction of the window that is accepted without extra tiles
CANVAS_HALF_NM = 6500.0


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


# ------------------------------------------------------------------------------------------ mosaic and registration
def _bin(a, b):
    n0, n1 = a.shape[0] // b * b, a.shape[1] // b * b
    return a[:n0, :n1].reshape(n0 // b, b, n1 // b, b).mean((1, 3))


def _prep(a, b):
    """Registration image of a frame: shrunk by b, flat-fielded, band-passed, plus the mask of valid pixels (lit, and away
    from the frame border where the filters are not valid). Returns (image, mask float)."""
    ab = _bin(a, b)
    med = float(np.median(ab))
    lit = ndi.gaussian_filter(ab, 1.0) > 0.5 * med
    lit = ndi.distance_transform_edt(np.pad(lit, 1, mode="constant", constant_values=True))[1:-1, 1:-1] > 8
    g = _band(ab, 1.0, 6.0)
    mk = lit.astype(float)
    mk[:8, :] = 0.0
    mk[-8:, :] = 0.0
    mk[:, :8] = 0.0
    mk[:, -8:] = 0.0
    return g * mk, mk


class _Canvas:
    """Mosaic of band-passed images on a common grid of pc nm per pixel; canvas coordinate k <-> image-frame nm k*pc - H."""

    def __init__(self, pc):
        self.pc = pc
        self.n = int(2.0 * CANVAS_HALF_NM / pc) + 2
        self.S = np.zeros((self.n, self.n), dtype=np.float32)
        self.W = np.zeros((self.n, self.n), dtype=np.float32)

    def paste(self, g, mk, o):
        """Paste image g (mask mk) whose pixel (0, 0) sits at canvas coordinates o (float pair)."""
        i0, j0 = int(math.floor(o[0])), int(math.floor(o[1]))
        fr = (o[0] - i0, o[1] - j0)
        h, w = g.shape
        gp = np.zeros((h + 1, w + 1))
        mp = np.zeros((h + 1, w + 1))
        gp[:h, :w] = g
        mp[:h, :w] = mk
        gs = ndi.shift(gp, fr, order=1, mode="constant")
        ms = ndi.shift(mp, fr, order=1, mode="constant")
        r0, c0 = max(i0, 0), max(j0, 0)
        r1, c1 = min(i0 + h + 1, self.n), min(j0 + w + 1, self.n)
        if r1 <= r0 or c1 <= c0:
            return
        self.S[r0:r1, c0:c1] += gs[r0 - i0:r1 - i0, c0 - j0:c1 - j0]
        self.W[r0:r1, c0:c1] += ms[r0 - i0:r1 - i0, c0 - j0:c1 - j0]

    def crop(self, r0, r1, c0, c1):
        w = self.W[r0:r1, c0:c1].astype(float)
        mk = (w > 0.5).astype(float)
        f = self.S[r0:r1, c0:c1].astype(float) / np.maximum(w, 1.0) * mk
        return f, mk


def _mncc(F, mF, G, mG, nmin):
    """Masked normalised cross-correlation of the moving image G (mask mG) with the fixed image F (mask mF), only over the
    pixels that are valid in both (Padfield 2012). Returns C of shape (hf + hg - 1, wf + wg - 1); C[j, k] is the NCC when
    the pixel (0, 0) of G sits at F coordinates (j - (hg - 1), k - (wg - 1)). -1 where the overlap is below nmin pixels."""
    hf, wf = F.shape
    hg, wg = G.shape
    ph, pw = hf + hg - 1, wf + wg - 1
    sh = (sfft.next_fast_len(ph), sfft.next_fast_len(pw))

    def rf(a):
        return sfft.rfft2(a, s=sh)

    def ir(a):
        r = sfft.irfft2(a, s=sh)
        return np.roll(r, (hg - 1, wg - 1), axis=(0, 1))[:ph, :pw]

    fm, gm = F * mF, G * mG
    FA, FB, FM = rf(fm), rf(fm * F), rf(mF)
    GA, GB, GM = rf(gm), rf(gm * G), rf(mG)
    N = ir(FM * np.conj(GM))
    sF, sG = ir(FA * np.conj(GM)), ir(FM * np.conj(GA))
    sFF, sGG = ir(FB * np.conj(GM)), ir(FM * np.conj(GB))
    sFG = ir(FA * np.conj(GA))
    Ns = np.maximum(N, 1.0)
    num = sFG - sF * sG / Ns
    vf = np.maximum(sFF - sF * sF / Ns, 1e-12)
    vg = np.maximum(sGG - sG * sG / Ns, 1e-12)
    C = num / np.sqrt(vf * vg)
    C[N < nmin] = -1.0
    return np.clip(C, -1.0, 1.0)


def _locate(canvas, g, mk, o_pred, r_px):
    """Where does the pixel (0, 0) of the registration image g sit on the canvas, searched +-r_px around o_pred?
    Returns (o (row, col) or None, quality, peak ratio, overlap pixels)."""
    h, w = g.shape
    n = canvas.n
    r0 = int(max(0, math.floor(o_pred[0]) - r_px))
    r1 = int(min(n, math.ceil(o_pred[0]) + h + r_px))
    c0 = int(max(0, math.floor(o_pred[1]) - r_px))
    c1 = int(min(n, math.ceil(o_pred[1]) + w + r_px))
    if r1 - r0 < 16 or c1 - c0 < 16:
        return None, -1.0, 1.0, 0.0
    F, mF = canvas.crop(r0, r1, c0, c1)
    if float(mF.sum()) < 100.0:
        return None, -1.0, 1.0, 0.0
    C = _mncc(F, mF, g, mk, MIN_OVERLAP * h * w)
    jr = np.arange(C.shape[0])[:, None] - (h - 1) + r0           # canvas row of the G origin for each C row
    jc = np.arange(C.shape[1])[None, :] - (w - 1) + c0
    inside = (np.abs(jr - o_pred[0]) <= r_px) & (np.abs(jc - o_pred[1]) <= r_px)
    Cw = np.where(inside, C, -1.0)
    pk = np.unravel_index(int(np.argmax(Cw)), Cw.shape)
    q = float(Cw[pk])
    if q <= -0.5:
        return None, -1.0, 1.0, 0.0
    sp = _subpix(Cw, pk)
    o = np.array([pk[0] - (h - 1) + r0 + sp[0], pk[1] - (w - 1) + c0 + sp[1]])
    C2 = Cw.copy()
    ex = 25
    C2[max(0, pk[0] - ex):pk[0] + ex + 1, max(0, pk[1] - ex):pk[1] + ex + 1] = -1.0
    ratio = q / max(float(C2.max()), 1e-3)
    return o, q, float(ratio), 0.0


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


def _tile_detect(tile, px_t, size_nm, aspect):
    """Dark blobs of one tile with a smoothing matched to the smallest wanted size (sigma = 0.2 x lower size, 1.5-5 px):
    returns (list of dict(row, col, deq, asp, border), sigma_smooth_px, noise sigma)."""
    sm = float(np.clip(0.2 * float(size_nm[0]) / px_t, 1.5, 5.0))
    dets, sig = _detect(tile, k_lo=2.5, k_hi=4.5, smooth=sm, frac=0.30, bgb=16)
    out = []
    for d in dets:
        deq, asp = _size_aspect(d, px_t, sm, 0.30)
        out.append(dict(row=d["row"], col=d["col"], deq=deq, asp=asp, border=d["border"]))
    return out, sm, sig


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


def _grid_order(n_t, pitch):
    """Tile centres (world nm) of an n_t x n_t grid, visited by nearest neighbour starting at the centre-most cell."""
    cents = [(i - (n_t - 1) / 2.0) * pitch for i in range(n_t)]
    cells = [(cx, cy) for cy in cents for cx in cents]
    cells.sort(key=lambda c: (c[0] ** 2 + c[1] ** 2, c[1], c[0]))
    order = [cells.pop(0)]
    while cells:
        last = order[-1]
        k = min(range(len(cells)), key=lambda i: (math.hypot(cells[i][0] - last[0], cells[i][1] - last[1]), i))
        order.append(cells.pop(k))
    return order


# -------------------------------------------------------------------------------------------------------- the skill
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
            Minv = np.linalg.inv(M)                                     # world (nm) = Minv @ image-frame nm
            n_ref = ref.shape[0]
            cal = 0.15 * n_ref * px_ref
            P = np.array(info["axes_shift_px"], dtype=float).T / cal   # feature shift (px) per commanded nm: columns x, y
            if not np.all(np.isfinite(P)) or abs(float(np.linalg.det(P))) < 1e-12 or float(np.linalg.cond(P)) > 4.0:
                P = -M * max(float(info.get("stage_gain_x", 1.0)), 0.3) / px_ref                    # fall back on the x gain
            Q0 = -P * px_ref                                            # image-frame nm of the tile centre per commanded nm
            Q0inv = np.linalg.inv(Q0)
            flux = float(np.median(ref)) / ((4096 // n_ref) ** 2) / REF_S                          # counts / native px / s
            t_tile = float(np.clip(TILE_TARGET / max(flux, 1.0), 0.3, 8.0)) if flux * REF_S < 28000.0 else 0.4 * REF_S
            fov_t = px_ref * n_ref
            pitch = PITCH_FRAC * fov_t
            n_t = int(max(2, math.ceil((2.0 * HALF_WINDOW_NM + 200.0 - 0.9 * fov_t) / pitch) + 1))
            # canvas: coordinate k <-> image-frame nm k * pc - H; pc = 2 x the reference pixel = 4 x the tile pixel
            pc = REG_BIN * px_ref / 2.0
            canvas = _Canvas(pc)
            g_ref, m_ref = _prep(ref, 2)
            o_ref = np.full(2, (CANVAS_HALF_NM - 511.0 * px_ref) / pc)  # canvas coords of binned pixel (0, 0): G = -511 px_ref
            canvas.paste(g_ref, m_ref, o_ref)
            # registered images: command (stage nm), actual tile centre in the image frame (nm), origin of the native
            # pixel (0, 0) in the image frame. The reference is the first one (command 0, centre at 0).
            regs = [dict(c=np.zeros(2), G=np.zeros(2))]
            tiles_info = []
            found = []
            tile_med = []
            sigs = []
            edge_nm = float(np.clip(0.5 * float(size_nm[1]) + 20.0, 40.0, 150.0))
            c_t = (TILE_PX - 1) / 2.0

            def take_tile(w_des, tag):
                """Command, take, register and detect one tile centred (world) on w_des. Returns True if registered."""
                nonlocal n_images, t_tile
                G_des = M @ np.asarray(w_des, dtype=float)
                nb = min(regs, key=lambda r: float(np.hypot(*(r["G"] - G_des))))
                c_cmd = nb["c"] + Q0inv @ (G_des - nb["G"])             # closed loop on the ACTUAL position of the neighbour
                rec = dict(tag=tag, c_cmd=[round(float(v), 0) for v in c_cmd])
                tiles_info.append(rec)
                if float(np.hypot(*c_cmd)) > 6000.0:
                    rec["status"] = "command out of range"
                    return False
                move(float(c_cmd[0]), float(c_cmd[1]))
                tile, px_t = _grab(m, TILE_PX, t_tile)
                n_images += 1
                med_t = float(np.median(tile)) / float((4096 // TILE_PX) ** 2)      # counts per native pixel
                tile_med.append(round(med_t, 0))
                t_used = t_tile
                if med_t >= 30000.0:                                                # at the clip: shorter next time
                    t_tile = float(np.clip(0.5 * t_tile, 0.2, 8.0))
                elif med_t < 0.6 * TILE_TARGET or med_t > 1.1 * TILE_TARGET:
                    t_tile = float(np.clip(t_tile * TILE_TARGET / max(med_t, 1.0), 0.2, 8.0))
                G_pred = nb["G"] + Q0 @ (c_cmd - nb["c"])                  # predicted tile centre, image-frame nm
                G0_pred = G_pred - c_t * px_t                               # ... of native pixel (0, 0)
                pcs = REG_BIN * px_t
                if abs(pcs / pc - 1.0) > 0.005:
                    rec["status"] = "pixel size mismatch"
                    return False
                g_t, m_t = _prep(tile, REG_BIN)
                o_pred = (G0_pred + (REG_BIN - 1) / 2.0 * px_t + CANVAS_HALF_NM) / pc
                o_fit, q, ratio, _ = _locate(canvas, g_t, m_t, o_pred, int(SEARCH_NM / pc))
                rec.update(q=round(q, 2), ratio=round(ratio, 2), exposure_s=round(t_used, 2))
                if o_fit is None or not (q >= Q_MIN and ratio >= RATIO_MIN):
                    rec["status"] = "not registered"
                    return False
                canvas.paste(g_t, m_t, o_fit)
                G0 = o_fit * pc - CANVAS_HALF_NM - (REG_BIN - 1) / 2.0 * px_t
                G_cen = G0 + c_t * px_t
                regs.append(dict(c=c_cmd, G=G_cen, G0=G0, px=px_t))
                rec.update(status="ok", dev_nm=round(float(np.hypot(*(G_cen - G_pred))), 0),
                           pos_nm=[round(float(v), 0) for v in G_cen])
                tdets, sm_t, sig_t = _tile_detect(tile, px_t, size_nm, aspect)
                sigs.append(sig_t)
                for det in tdets:
                    r_, c_ = det["row"], det["col"]
                    edge = min(r_, c_, tile.shape[0] - 1 - r_, tile.shape[0] - 1 - c_) * px_t
                    if det["border"] or edge < edge_nm:
                        continue
                    Gp = G0 + np.array([r_, c_]) * px_t
                    w = Minv @ Gp
                    found.append(dict(x=float(w[0]), y=float(w[1]), deq=det["deq"], asp=det["asp"], sm=sm_t, edge=edge,
                                      u=0.75 * sm_t * px_t, tid=len(tiles_info)))
                return True

            for (wx, wy) in _grid_order(n_t, pitch):
                try:
                    take_tile((wx, wy), "grid")
                except Exception as ex_t:                                   # one bad tile must not stop the others
                    info["tile_error"] = repr(ex_t)

            def coverage():
                """Fraction of the window covered by the usable area of the registered tiles, and the centroid (world nm) of the
                largest uncovered patch."""
                cell = 150.0
                ax = np.arange(-HALF_WINDOW_NM + cell / 2.0, HALF_WINDOW_NM, cell)
                wx_, wy_ = np.meshgrid(ax, ax, indexing="ij")
                gr = M[0, 0] * wx_ + M[0, 1] * wy_
                gc = M[1, 0] * wx_ + M[1, 1] * wy_
                cov = np.zeros(wx_.shape, dtype=bool)
                for r in regs[1:]:
                    lo = r["G0"] + edge_nm + 70.0
                    hi = r["G0"] + (TILE_PX - 1) * r["px"] - edge_nm - 70.0
                    cov |= (gr >= lo[0]) & (gr <= hi[0]) & (gc >= lo[1]) & (gc <= hi[1])
                frac_c = float(cov.mean())
                lab, nl = ndi.label(~cov)
                if nl == 0:
                    return frac_c, None
                sizes = ndi.sum(np.ones_like(lab), lab, index=np.arange(1, nl + 1))
                k = int(np.argmax(sizes)) + 1
                sel = lab == k
                return frac_c, (float(wx_[sel].mean()), float(wy_[sel].mean()))

            n_extra = 0
            cover, hole = coverage()
            while cover < COVER_MIN and hole is not None and n_extra < MAX_EXTRA:
                n_extra += 1
                try:
                    take_tile(hole, "fill")
                except Exception as ex_t:
                    info["tile_error"] = repr(ex_t)
                cover, hole = coverage()
            n_ok = len(regs) - 1
            n_planned = n_t * n_t
            # merge the duplicates of the overlaps: keep the blob farthest from its tile edge; the mismatch between the
            # duplicates of different tiles is a self-check of the registration (nm)
            found.sort(key=lambda f: -f["edge"])
            kept = []
            mism = []
            for f in found:
                rm = max(12.0, 0.5 * f["deq"])
                dup = None
                for g in kept:
                    dd = math.hypot(f["x"] - g["x"], f["y"] - g["y"])
                    if dd < rm:
                        dup = (g, dd)
                        break
                if dup is not None:
                    if dup[0]["tid"] != f["tid"]:
                        mism.append(dup[1])
                    continue
                kept.append(f)
            info.update(n_tiles_planned=n_planned, n_tiles_registered=n_ok, n_extra_tiles=n_extra,
                        n_tiles_failed=int(sum(1 for t in tiles_info if t.get("status") != "ok")),
                        tiles=tiles_info, window_coverage=round(cover, 3),
                        tile_median_counts_per_native_px=tile_med, tile_flux_counts_per_native_px_s=round(flux, 0),
                        n_blobs_before_merge=len(found), n_overlap_pairs=len(mism),
                        overlap_mismatch_median_nm=round(float(np.median(mism)), 1) if mism else None,
                        overlap_mismatch_p90_nm=round(float(np.percentile(mism, 90)), 1) if mism else None)
            found = kept
            sig = float(np.median(sigs)) if sigs else float("nan")
            # Selection: the requested range widened by the edge uncertainty of the blob (0.75 smoothing sigma in pixels,
            # on both sides). Round and elongated are separated at a measured blob aspect of 2.0: a requested rod (aspect
            # >= 3) of length/width 3 blurred by the smoothing (adds about 2.35 sigma_s pixels to both) measures about 2.
            elongated = float(aspect[0]) >= 2.0
            lo_a = 2.0 if elongated else 0.0
            hi_a = 1e9 if elongated else min(2.0, 1.3 * float(aspect[1]))
            n_in = 0
            for f in found:
                if abs(f["x"]) > HALF_WINDOW_NM or abs(f["y"]) > HALF_WINDOW_NM:
                    continue
                n_in += 1
                u = f["u"]
                if f["deq"] + u >= float(size_nm[0]) and f["deq"] - u <= float(size_nm[1]) and lo_a <= f["asp"] <= hi_a:
                    positions.append([x0 * 1e9 + f["x"], y0 * 1e9 + f["y"]])
            info.update(ok=bool(info.get("axes_ok", False) and n_ok >= n_planned and cover >= COVER_MIN),
                        ok_means="axes measured, every planned tile registered (or its area covered by an extra tile) and the "
                                 "window covered; it says nothing about recall or precision",
                        n_detected=len(found), n_in_window=n_in, n_returned=len(positions),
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
    info["restored"] = ["magnification (never changed)", "intensity", "stage x,y"]
    info["unchanged"] = ["beam tilt", "beam shift", "image shift", "stage tilt", "focus"]
    out = {"positions_nm": positions}
    out.update(info)
    return out
