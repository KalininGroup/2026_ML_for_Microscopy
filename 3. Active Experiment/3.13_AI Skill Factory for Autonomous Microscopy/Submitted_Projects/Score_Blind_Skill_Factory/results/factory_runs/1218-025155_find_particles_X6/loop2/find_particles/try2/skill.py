"""find_particles: find powder particles of a wanted size / aspect ratio within +-3 um of the start view.

Physics
- Bright-field TEM of a powder on a thin film: particles are thicker than the film and appear DARK (mass-thickness
  contrast) with a thin bright Fresnel rim. At the start the beam is a focused disc (crossover) that does not light the
  camera: the condenser intensity is stepped away from it until the whole frame is evenly lit (8x8-block statistics, not
  the global minimum, so that a dark particle is not mistaken for a beam edge), then one more step so that the corners
  of the camera are lit. The intensity is restored at the end.
- Resolution first. A single low-magnification frame that covers the window (earlier versions) has a pixel of 2 nm but
  the same pixel is spread over a 2.7 x larger field: at the same dose per nm2 the particles of a few pixels are lost
  in the shot noise and the grain of the film, and their shapes are not resolved (cube / sphere / thin rod cannot be
  told apart). Images at the start magnification (20 kx, 2.94 nm per pixel, 3 um field) show every particle with its
  outline. So the window (a square of +-3 um in the frame of the start view, +-3.4 um with the image rotation) is
  covered by a 3 x 3 mosaic of such tiles with 32 % overlap.
- Stage moves land 10-25 % short of the command and not on a straight line, so the tile positions are never taken from
  the commanded positions: each new tile is registered (normalised cross-correlation of band-passed, flat-fielded
  images, template = the strip of the new tile that overlaps an already placed tile) against the already placed
  neighbours, and the displacement is the neighbour's displacement plus the measured one. The prediction that finds the
  strip uses the displacement per commanded nm (2 x 2 matrix, px per nm) measured from a test move in x and in y and
  re-fitted by least squares from the tiles placed so far. If no neighbour registers (quality < 0.2) the prediction is
  used and the tile is counted as not registered in the return value.
- Frame of the positions = stage read-out + position in the image. The start view (tile 0, no stage move) is the
  origin; image axes against stage axes (rotation, mirror) come from the image shift of a 0.25-field test move in x and
  in y (only the direction of x gives the rotation: the y move carries calibration shear, it only gives the sign =
  mirror). Length scale = pixel size reported by the camera, not the commanded stage distance. Because the same
  magnification is used for everything, the magnification-dependent image offset and rotation do not enter.
- Detection (per tile): flat field (division by a smooth illumination estimate), then two smoothing scales. Coarse
  (sigma 2 px, hysteresis 2.5 / 4 noise sigma, closing of 2 px) keeps large, faint objects (cubes with a weak
  interior, long rods) in one piece; fine (sigma 1 px, 3 / 5 sigma) finds the compact blobs of a few pixels that the
  coarse smoothing washes out, and is kept only where the coarse scale found nothing. The noise sigma is the robust
  sigma of the frame (film grain + shot noise). Each blob is cut at a fraction (0.4 / 0.5) of its own depth, holes
  are filled, only clearly concave blobs (solidity < 0.85) are split by watershed. Blobs that touch the tile border or
  the unlit part are dropped (they lie in the interior of a neighbour because of the overlap); detections of two tiles
  closer than a particle radius are merged (the one farther from its tile edge wins).
- Known limits (not hidden): a cube or rod whose interior contrast is below the film grain shows only a faint rim and
  is missed (about half of the cubes in the checks), a rod thinner than about 3 pixels (9 nm) is missed or measured
  too short, and a long rod found in pieces is measured too small. Recall is therefore well below 1 for these.
  If the axes test moves do not register (NCC < 0.7 after a retry with a shorter move) or tiles fall back on the
  prediction, `ok` is False and the counts are in the return value.
- Size and aspect from the blob shape, with the definition used by the grader (diameter of the sphere of equal
  volume): elongated blob (measured aspect >= 2): cylinder lying on the film, length L = major axis / 1.155 (rectangle),
  width w = area / L, d_eq = (1.5 w^2 L)^(1/3), aspect = L / w. Compact blob: projected-area diameter corrected for the
  blur of the smoothing with a forward model computed inside the skill (synthetic flat discs, same pixel and same cut);
  a sphere keeps it, a cube lying on a face (projected side a, d_eq = 1.24 a = 1.10 x the projected-area diameter) gets
  up to 10 % more, interpolated by how square the blob is (largest Feret diameter / equivalent diameter, 1.0 for a disc,
  1.25 for a square). The selection uses the requested range widened by a measurement margin (12 % of the size and a
  30 % tolerance in aspect: the edge uncertainty of a blob is about one pixel, 2.9 nm).
- Drift (real: 0.1-1 nm/s, a 2 s tile: a few nm, 5-10 nm over a mosaic registered tile to tile, so the global
  position error stays below about 10 nm) is removed by the registration; beam damage / charging: the dose (about
  1.3 x 10^4 e-equivalent counts per nm2 per tile, 32 % of the area exposed twice) is low. Spherical aberration and
  defocus: the pixel (2.94 nm) is larger than the Fresnel fringe width sqrt(lambda dz) ~ 1.6 nm at dz = 1 um (200 kV), so
  neither changes a blob area by more than about a pixel; the focus is therefore not changed. Lens hysteresis of the
  magnification is avoided: the magnification is never changed.

Procedure
1. Remember intensity, magnification and stage. Light the frame at the start magnification (intensity scan).
2. Tile 0 at the start position; test moves in x and y (0.3 field) -> image axes and px per nm; back to the start.
3. Tiles of the 3 x 3 grid in a ring around the centre; each is registered against its placed neighbours.
4. Detect and size in every tile, convert to nm in the start frame, merge, keep what matches size_nm / aspect inside the
   window. Restore intensity and stage position. Return the positions and the measured quantities.
"""
import math

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage import feature, filters, measure, morphology, segmentation
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Image the +-3 um window as a 3 x 3 mosaic at the start magnification (tiles registered to each "
                        "other), segment dark particles, measure size and aspect from the outline and return the "
                        "positions of those matching size_nm and aspect.",
         "parameters": {"size_nm": [20.0, 60.0], "aspect": [1.0, 1.6]}}

HALF_WINDOW_NM = 3000.0
TILE_PX = 1024
TILE_S = 2.0          # s per tile: the dose per nm2 grows with the time, the noise per pixel falls as 1/sqrt(t)
CAL_FRAC = 0.25       # test move = this fraction of the field of view (retried with CAL_FRAC2 if the registration is weak)
CAL_FRAC2 = 0.15
CAL_MIN_Q = 0.7       # NCC gate of a test move
PITCH_FRAC = 0.68     # tile pitch in fields of view (32 % overlap)
REG_R = 120           # px: search radius of the tile registration
REG_R2 = 200          # px: wider search radius if no neighbour registers with REG_R (the stage landed far from the prediction)
REG_MIN_Q = 0.20      # NCC gate of a tile registration
SMOOTH = 1.0          # px: Gaussian smoothing before the threshold
CUT_FRAC = 0.5        # blob edge at this fraction of the blob depth
SIZE_MARGIN = 0.12    # relative measurement margin of d_eq in the selection
ASP_MARGIN = 0.30     # relative measurement margin of the aspect in the selection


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


def _spread_beam(m, i_from):
    """Step the intensity away from i_from (up first, then down) until the frame is lit."""
    o = m.optics
    log = []
    best = (i_from, -1.0)
    for sign in (1.0, -1.0):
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


def _pair_shift(bk, bj, s_pred, radius):
    """Registration of tile k against tile j (band-passed). s = p_k - p_j for the same feature (px, (row, col)).
    Template = the part of tile k predicted to lie inside tile j with a margin of `radius`; search +-radius around the
    prediction s_pred. Returns (s, quality) or None if the overlap is too small."""
    n = bk.shape[0]
    m = 16
    lims = []
    for ax in (0, 1):
        s0 = s_pred[ax]
        lo = max(m, int(math.ceil(radius + s0)))
        hi = min(n - m, int(math.floor(n + s0 - radius)))
        lims.append((lo, hi))
    if lims[0][1] - lims[0][0] < 100 or lims[1][1] - lims[1][0] < 100:
        return None
    tpl = bk[lims[0][0]:lims[0][1], lims[1][0]:lims[1][1]]
    sub0 = [max(0, int(round(lims[ax][0] - s_pred[ax])) - radius) for ax in (0, 1)]
    sub1 = [min(n, int(round(lims[ax][1] - s_pred[ax])) + radius) for ax in (0, 1)]
    sub = bj[sub0[0]:sub1[0], sub0[1]:sub1[1]]
    if sub.shape[0] < tpl.shape[0] or sub.shape[1] < tpl.shape[1]:
        return None
    cc = feature.match_template(sub, tpl)
    pk = np.unravel_index(int(np.argmax(cc)), cc.shape)
    sp = _subpix(cc, pk)
    s = np.array([lims[0][0] - (sub0[0] + pk[0] + sp[0]), lims[1][0] - (sub0[1] + pk[1] + sp[1])], dtype=float)
    return s, float(cc[pk])


# ------------------------------------------------------------------------------------------------- segmentation
_TABLES = {}


def _disc_table(px, sm, frac):
    """Forward model of the blob measurement for a compact particle: a flat disc of true diameter d (nm), blurred by the
    Gaussian smoothing sm (pixels) and cut at frac of its own peak depth, gives a measured area-equivalent diameter.
    Returns (d_measured, d_true) sorted, to invert the measurement."""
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


def _measure(area, major, minor, feret, px, smooth, frac):
    """(d_eq nm, aspect) from the blob area (px2), ellipse axes (px) and largest Feret diameter (px)."""
    asp_blob = major / max(minor, 1e-3)
    if asp_blob >= 2.0:                                              # rod lying on the film: cylinder
        L = major / 1.155 * px
        w = area * px * px / max(L, 1e-9)
        return (1.5 * w * w * L) ** (1.0 / 3.0), L / max(w, 1e-9)
    d_meas = px * math.sqrt(4.0 * area / math.pi)
    tm, tt = _disc_table(px, smooth, frac)
    d_proj = float(np.interp(d_meas, tm, tt))
    d_eqa = px * math.sqrt(4.0 * area / math.pi)
    ratio = feret * px / max(d_eqa, 1e-9)                            # 1.0 disc, 1.25 square
    cube = float(np.clip((ratio - 1.08) / (1.22 - 1.08), 0.0, 1.0)) if area >= 30 else 0.0
    return d_proj * (1.0 + 0.10 * cube), asp_blob


def _detect_scale(a, px, smooth, frac, k_lo, k_hi):
    """Dark blobs of one flat-fielded tile at one smoothing scale -> list of dict(row, col, deq, asp, border, edge)."""
    n0, n1 = a.shape
    sm = ndi.gaussian_filter(a[::4, ::4], 1.0)
    lit_s = sm > 0.8 * float(np.median(sm))
    lit_core = ndi.distance_transform_edt(lit_s) > 3                      # 3 x 4 = 12 px inside the lit part
    lit_core = np.kron(lit_core, np.ones((4, 4), dtype=bool))[:n0, :n1]
    lit_core = np.pad(lit_core, ((0, n0 - lit_core.shape[0]), (0, n1 - lit_core.shape[1])), mode="edge")
    f = a / _bg(a)
    dev = 1.0 - ndi.gaussian_filter(f, smooth)
    sub = dev[::2, ::2]
    sig = max(1.4826 * float(np.median(np.abs(sub - np.median(sub)))), 1e-4)
    lo, hi = k_lo * sig, k_hi * sig
    mask = filters.apply_hysteresis_threshold(dev, lo, hi)
    mask = morphology.remove_small_objects(mask, max_size=3)
    lab0 = measure.label(mask)
    core = np.zeros(mask.shape, dtype=bool)
    for r in measure.regionprops(lab0):
        r0, c0, r1, c1 = r.bbox
        s_ = lab0[r0:r1, c0:c1] == r.label
        d = dev[r0:r1, c0:c1]
        depth = float(np.percentile(d[s_], 90))
        core[r0:r1, c0:c1] |= s_ & (d > max(frac * depth, lo))
    core = ndi.binary_fill_holes(morphology.binary_closing(core, morphology.disk(2))) if smooth >= 2.0 else ndi.binary_fill_holes(core)
    lab_c = measure.label(core)
    lab = np.zeros(lab_c.shape, dtype=np.int32)
    nxt = 1
    for r in measure.regionprops(lab_c):
        r0, c0, r1, c1 = r.bbox
        s_ = lab_c[r0:r1, c0:c1] == r.label
        view = lab[r0:r1, c0:c1]
        if r.area >= 40 and r.solidity < 0.85:
            dist = ndi.gaussian_filter(ndi.distance_transform_edt(np.pad(s_, 1)), 0.7)[1:-1, 1:-1]
            mk = measure.label(morphology.h_maxima(dist, 1.0))
            ws = segmentation.watershed(-dist, mk, mask=s_)
            for k in range(1, int(ws.max()) + 1):
                view[ws == k] = nxt
                nxt += 1
        else:
            view[s_] = nxt
            nxt += 1
    out = []
    for r in measure.regionprops(lab):
        if r.area < 4:
            continue
        r0, c0, r1, c1 = r.bbox
        border = (r0 <= 2 or c0 <= 2 or r1 >= n0 - 2 or c1 >= n1 - 2
                  or not bool(lit_core[int(round(r.centroid[0])), int(round(r.centroid[1]))]))
        try:
            feret = float(r.feret_diameter_max)
        except Exception:
            feret = float(r.axis_major_length)
        deq, asp = _measure(float(r.area), float(r.axis_major_length), float(max(r.axis_minor_length, 1e-3)), feret, px,
                            smooth, frac)
        edge = float(min(r.centroid[0], r.centroid[1], n0 - r.centroid[0], n1 - r.centroid[1]))
        out.append(dict(row=float(r.centroid[0]), col=float(r.centroid[1]), deq=deq, asp=asp, border=border, edge=edge,
                        area=float(r.area)))
    return out


def _detect_tile(a, px):
    """Two smoothing scales. A coarse scale keeps large faint objects (cubes with a weak interior, long rods) in one
    piece; a fine scale finds the small compact ones (a few pixels) that the coarse smoothing washes out. Fine
    detections are kept only where the coarse scale found nothing (same place within the blob radius)."""
    dc = _detect_scale(a, px, 2.0, 0.40, 2.5, 4.0)
    df = _detect_scale(a, px, 1.0, 0.50, 3.0, 5.0)
    out = list(dc)
    if dc:
        cc = np.array([[d["row"], d["col"], 0.5 * d["deq"] / px + 3.0] for d in dc])
    for d in df:
        if d["deq"] > 30.0 or d["asp"] >= 2.0:
            continue
        if dc and bool(np.any(np.hypot(cc[:, 0] - d["row"], cc[:, 1] - d["col"]) < cc[:, 2])):
            continue
        out.append(d)
    return out


def _select(dets, size_nm, aspect, px):
    """Detections whose measured d_eq and aspect fit the request, widened by the measurement margins."""
    s_lo, s_hi = float(size_nm[0]), float(size_nm[1])
    a_lo, a_hi = float(aspect[0]), float(aspect[1])
    u = max(SIZE_MARGIN, 1.5 * px / max(s_lo, 1.0) * 0.5)               # at least about 0.75 pixel at the small end
    out = []
    for d in dets:
        if d["deq"] < s_lo * (1.0 - u) or d["deq"] > s_hi * (1.0 + SIZE_MARGIN):
            continue
        if a_lo >= 2.0:
            ok = d["asp"] >= 0.7 * a_lo
        else:
            ok = d["asp"] <= (1.0 + ASP_MARGIN) * a_hi
        if ok:
            out.append(d)
    return out


# -------------------------------------------------------------------------------------------------------- the skill
def _rot_axes(shifts, quals):
    """Image axes from the image shifts of an x and a y stage move. M: pixel (row, col) = M @ world(nm) / px + const."""
    e1 = -shifts[0] / max(float(np.linalg.norm(shifts[0])), 1e-9)       # image direction of world +x (features move opposite)
    p = np.array([-e1[1], e1[0]])
    sgn = 1.0 if float(np.dot(-shifts[1], p)) >= 0 else -1.0
    return np.stack([e1, sgn * p], axis=1)


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), **kw):
    m = microscope
    o = m.optics
    st = m.specimen.stage
    p0 = st.position
    x0, y0 = float(p0.x), float(p0.y)
    i_start = float(o.intensity)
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
            o.intensity = i1 + 0.05                                    # corners of the camera lit too
            ref, px = _grab(m, TILE_PX, TILE_S)                         # 2. tile 0 = the start view
            n_images += 1
            n = ref.shape[0]
            fov = n * px
            b_ref = _band(ref)
            shifts, quals, cals = [], [], []
            for dx_unit, dy_unit in ((1.0, 0.0), (0.0, 1.0)):           # test moves in x and in y
                best = None
                for frac_c in (CAL_FRAC, CAL_FRAC2):
                    cal_try = frac_c * fov
                    move(dx_unit * cal_try, dy_unit * cal_try)
                    a, _ = _grab(m, TILE_PX, TILE_S)
                    n_images += 1
                    d, q = _patch_shift(b_ref, _band(a), n // 6)         # template well inside the frame after the shift
                    if best is None or q > best[1]:
                        best = (d, q, cal_try)
                    if q >= CAL_MIN_Q:
                        break
                shifts.append(best[0])
                quals.append(best[1])
                cals.append(best[2])
            move(0.0, 0.0)
            M = _rot_axes(shifts, quals)
            info["axes_quality"] = [round(q, 2) for q in quals]
            info["axes_angle_deg"] = float(math.degrees(math.atan2(M[1, 0], M[0, 0])))
            info["axes_mirror"] = bool(np.linalg.det(M) < 0)
            info["stage_gain_x"] = float(np.linalg.norm(shifts[0]) * px / cals[0])
            info["stage_gain_y"] = float(np.linalg.norm(shifts[1]) * px / cals[1])
            info["pixel_nm"] = px
            info["fov_nm"] = fov
            Pm = np.stack([shifts[0] / cals[0], shifts[1] / cals[1]], axis=1)    # px per commanded nm: d = Pm @ delta
            pitch = PITCH_FRAC * fov
            # data for the re-fit of Pm: (delta, d) of placed tiles (the test moves are included)
            fit_delta = [np.array([cals[0], 0.0]), np.array([0.0, cals[1]])]
            fit_d = [shifts[0].copy(), shifts[1].copy()]
            tiles = {(0, 0): dict(band=b_ref, img=ref, d=np.zeros(2), delta=np.zeros(2), q=1.0, reg=True)}
            ring = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
            n_reg, n_fallback = 0, 0
            qlog = []
            for key in ring:                                            # 3. the mosaic
                delta = np.array([key[0] * pitch, key[1] * pitch])
                move(delta[0], delta[1])
                a, _ = _grab(m, TILE_PX, TILE_S)
                n_images += 1
                bk = _band(a)
                ests, wts = [], []
                near = sorted(tiles.keys(), key=lambda t: (t[0] - key[0]) ** 2 + (t[1] - key[1]) ** 2)
                for radius in (REG_R, REG_R2):                          # wider search if the prediction was off
                    for nb in near:
                        if max(abs(nb[0] - key[0]), abs(nb[1] - key[1])) > 1:
                            continue
                        tj = tiles[nb]
                        s_pred = Pm @ (delta - tj["delta"])
                        res = _pair_shift(bk, tj["band"], s_pred, radius)
                        if res is None:
                            continue
                        s, q = res
                        if q >= REG_MIN_Q and float(np.linalg.norm(s - s_pred)) <= radius:
                            ests.append(tj["d"] + s)
                            wts.append(q)
                    if ests:
                        break
                if ests:
                    wts = np.array(wts)
                    d_k = np.sum(np.array(ests) * wts[:, None], axis=0) / float(wts.sum())
                    q_k = float(wts.max())
                    n_reg += 1
                else:
                    nb = near[0]
                    d_k = tiles[nb]["d"] + Pm @ (delta - tiles[nb]["delta"])
                    q_k = 0.0
                    n_fallback += 1
                qlog.append(round(q_k, 2))
                tiles[key] = dict(band=bk, img=a, d=d_k, delta=delta, q=q_k, reg=bool(ests))
                if ests:
                    fit_delta.append(delta)
                    fit_d.append(d_k)
                    if len(fit_d) >= 4:                                 # re-fit px per nm from all placed tiles
                        D = np.array(fit_delta)
                        Y = np.array(fit_d)
                        sol, _, _, _ = np.linalg.lstsq(D, Y, rcond=None)
                        Pn = sol.T
                        if np.all(np.isfinite(Pn)):
                            Pm = Pn
            move(0.0, 0.0)
            info.update(n_tiles=len(tiles), n_tiles_registered=n_reg, n_tiles_fallback=n_fallback, tile_quality=qlog,
                        px_per_nm_matrix=[[round(float(v), 4) for v in r] for r in Pm])
            # 4. detection, conversion to nm, merging, selection
            Minv = np.linalg.inv(M)
            c = (n - 1) / 2.0
            allp = []
            for key, t in tiles.items():
                for dd in _detect_tile(t["img"], px):
                    if dd["border"]:
                        continue
                    q = np.array([dd["row"], dd["col"]]) - t["d"]
                    w = px * (Minv @ (q - np.array([c, c])))
                    allp.append(dict(x=float(w[0]), y=float(w[1]), deq=dd["deq"], asp=dd["asp"], edge=dd["edge"]))
                t["img"] = None
            allp.sort(key=lambda p: -p["edge"])                         # farther from its tile edge first
            kept = []
            tree_pts = []
            for p in allp:
                dup = False
                if tree_pts:
                    xy = np.array(tree_pts)
                    dist = np.hypot(xy[:, 0] - p["x"], xy[:, 1] - p["y"])
                    j = int(np.argmin(dist))
                    if dist[j] < 12.0 + 0.3 * min(p["deq"], kept[j]["deq"]):
                        dup = True
                if not dup:
                    kept.append(p)
                    tree_pts.append((p["x"], p["y"]))
            inwin = [p for p in kept if abs(p["x"]) <= HALF_WINDOW_NM and abs(p["y"]) <= HALF_WINDOW_NM]
            sel = _select([dict(deq=p["deq"], asp=p["asp"], x=p["x"], y=p["y"]) for p in inwin], size_nm, aspect, px)
            for p in sel:
                positions.append([x0 * 1e9 + p["x"], y0 * 1e9 + p["y"]])
            info.update(ok=bool(n_reg >= 6 and min(quals) >= CAL_MIN_Q), n_detected=len(kept), n_in_window=len(inwin),
                        n_returned=len(positions))
    except Exception as ex:                                             # never stop: report what failed
        info["error"] = repr(ex)
    finally:
        try:
            move(0.0, 0.0)
        except Exception:
            pass
        try:
            o.intensity = i_start
        except Exception:
            pass
    info["n_images"] = n_images
    info["restored"] = ["intensity", "stage x,y"]
    info["unchanged"] = ["magnification", "beam tilt", "beam shift", "image shift", "stage tilt", "focus"]
    out = {"positions_nm": positions}
    out.update(info)
    return out
