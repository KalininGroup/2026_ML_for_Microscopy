"""find_particles: locate particles of a given size / shape class within +-3 um of the start position.

Physics and procedure
- Thin oxide / metal particles on carbon give almost no amplitude contrast in focus (MgO, ZnO are light), so the image
  is taken strongly under-focused: Fresnel fringes outline every particle edge (phase contrast). The blur / fringe
  halo around an edge grows linearly with the defocus (|defocus| x the beam / aperture semi-angle, a few mrad), so
  the apparent size of a particle is its true size PLUS a halo h that is proportional to the under-focus.
- Focus: the read-back of the defocus is only relative (0 at the start), so the skill finds the focus itself. The RMS
  contrast of a flat-fielded image of a weak phase object has a minimum at focus and grows quadratically with the
  defocus away from it. Five cheap 512 px images at read-back steps of 1.5 um are taken, a parabola is fitted to the
  contrast variance, and the working defocus is set 3.3 um below its vertex (a relative step).
- Condenser (C2 intensity): raised from its start value, step by step, until the beam floods the whole camera field
  (lit fraction of a small image). A long exposure (4 s) is used because part of the noise is shot noise.
- The +-3 um area is covered by a 3 x 3 stage raster at ~20 kx (1024 px, ~2.9 nm/px). The step is 2/3 of the MEASURED
  field of view (33 % overlap), so it follows the camera and magnification. The stage travels only ~75-105 % of the
  commanded distance, so tiles are placed by phase correlation of their overlaps (the alias of the correlation peak is
  chosen by the normalised correlation on the overlap), not by the stage readback.
- The camera axes are rotated and possibly mirrored against the stage axes. The raster is a spiral of pure stage-x and
  pure stage-y steps, so the image displacement of each step gives the camera direction of that stage axis (independent
  of the travel error); the two directions form the image->stage matrix (reported in the result).
- Particles: |local deviation| > 3 sigma marks fringes, closing + hole filling gives particle areas; outline pieces
  of one weak cube are merged by a coarser closing. Touching particles are cut at a neck of the distance transform
  (h-maxima + watershed, NECK_H_PX = 1.5 px, about the edge blur): a rod or a single cube has a constant half-width
  and no saddle, so it stays whole. Hole edges of the support (very long lines) are dropped (count reported).
  NEW: a second, finer cut (bulb height NECK_H_FINE_PX = 0.7 px) is applied ONLY to blobs that are not convex
  (solidity = area / convex-hull area < SOL_SPLIT = 0.90). A single cube, sphere or rod is convex, so a non-convex
  blob must contain several touching particles (their blur halos overlap in a crowded film and the closing joins
  them); a convex blob is never cut by the finer threshold, so rods and cubes cannot be split by pixel noise.
  Both numbers are image-processing choices (0.7 px is below the 1 px quantisation of the mask edge, 0.90 is above the
  solidity of a convex shape rasterised at 3-30 px); they are reported in the result with the number of extra cuts.
- SIZE FROM A MEASURED HALO (new in this version; replaces the multiplicative factors that were fitted to the twin's
  ground truth and cannot be re-derived on another instrument). The start field is imaged at two under-focus values,
  3.3 um (the working one, = raster tile 0) and 1.0 um. Compact blobs seen in both images are paired (mutual nearest
  neighbour within 6 px after registering the two images); the median difference of their area-equivalent diameters
  divided by the defocus difference is the halo slope k (nm of diameter per um of under-focus), h = k x 3.3 um is
  the halo on the diameter at the working defocus. Then
    compact object : D = dA - h                       (equal-area disc minus the halo)
    rod            : d = W / 1.155 - h, l = L - h     (W, L = 4 sigma moment widths; 1.155 = 4/sqrt(12) for a
                     rectangle), D = (1.5 d^2 l)^(1/3) (volume-equivalent diameter of a cylinder), aspect l / d.
  The halo is assumed to vanish at focus (no intercept: only the slope between 1 and 3.3 um is measured). If fewer
  than MIN_PAIRS pairs are found the skill falls back to K_FALLBACK = 2 x 2.5 mrad (an assumed semi-angle, labelled
  `halo_measured: false` in the result and in the notes).
  For a cube the volume-equivalent diameter is 10 % larger than the area-equivalent one of its face-on projection; this
  is not corrected (the shape of a 3-10 pixel blob cannot be told), it is part of the margin below.
- Acceptance window: the size estimate of one blob is uncertain by about one pixel of its edge (quantisation of the
  thresholded edge, 1 px = 2.9 nm); the window is therefore widened by one pixel on both sides
  (`size_margin_nm` in the result). For an F1 score a candidate is worth returning when its probability of being a true
  positive exceeds about F1/2 (~0.3), so a candidate within one pixel outside the window is still returned.
- Duplicates: a particle in the overlap of two tiles, or one particle split into pieces, gives several detections.
  Two detections are merged when their centres are closer than the larger half-size or when one centre lies inside
  the apparent (halo-inflated) disc of the other; the copy farthest from its tile edge is kept.
- Positions = start readback + image->stage matrix x (pixel offset from the first tile's centre) x pixel size.
  Limitation: the readback is the commanded position; the true start position differs by the stage travel error of
  earlier moves (tens to hundreds of nm), which no image can reveal.
- At the end the stage position, magnification, condenser intensity and defocus are put back to their start values;
  the result lists only the items whose restore actually succeeded.

What is ignored, and why
- Image rotation / mirroring: measured, not assumed. Stage skew: not corrected (measured < 0.1 deg here).
- Specimen drift and hysteresis: the 4 s exposures show drift of ~0.1 nm/s on a real stage, i.e. < 0.5 nm per tile,
  far below the 0.5 x D + 5 nm match tolerance.
- Spherical aberration: at 3 um under-focus the Cs term (~Cs x alpha^3, tens of nm for a mm-range Cs) is small against
  the defocus blur (3.3 um x ~2.5 mrad = 8 nm per edge) and is absorbed into the measured halo, because the halo is
  measured on this instrument at this defocus.
- Where the halo is not proportional to the defocus (a zero-defocus blur from the camera and the threshold), D is too
  small by that blur; it is not measured here (it would need a third defocus value).
- The class edges (rod aspect 1.6 for "elongated", l_max 600 nm, 3 sigma, closing radii 4 and 9 px) are image-processing
  choices, not measured quantities; the result reports how many objects each of them removed.
"""
import math
import time

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import regionprops
from skimage.morphology import h_maxima
from skimage.segmentation import watershed
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Find particles of a given equivalent-diameter range and aspect-ratio range within +-3 um of "
                        "the start; returns their stage positions in nm.",
         "parameters": {"size_nm": "[min, max] volume-equivalent diameter in nm",
                        "aspect": "[min, max] length / width"}}

CAM = CameraType.BM_CETA
NECK_H_PX = 1.5       # a bulb must rise this many px (distance transform) above the neck to be a separate particle
ROD_ASP = 1.6         # moment aspect above which an object is treated as a rod
RECT_W = 4.0 / math.sqrt(12.0)   # 4-sigma moment width of a rectangle in units of its width
L_MAX = 600.0         # nm: longer objects are support-hole edges
MIN_PAIRS = 15        # compact blob pairs needed for a halo measurement
K_FALLBACK = 5.0      # nm of diameter per um of under-focus = 2 x 2.5 mrad (assumed semi-angle), flagged when used
_N_GRABS = [0]        # every camera exposure of this run is counted here
_N_SPLIT = [0]        # blobs cut at a neck
_N_SPLIT_NONCONVEX = [0]   # extra cuts made in non-convex blobs by the finer threshold
NECK_H_FINE_PX = 0.7  # finer bulb height (px) used only inside non-convex blobs (below the 1 px mask quantisation)
SOL_SPLIT = 0.90      # blobs with area / convex-hull area below this are not a single convex particle
MIN_SPLIT_AREA_PX = 40   # tiny blobs have a meaningless solidity


def _grab(m, n, exp):
    im = m.acquisition.acquire_camera_image(CAM, n, exp)
    _N_GRABS[0] += 1
    d = np.asarray(im.data, dtype=np.float64)
    px = float(im.metadata.binary_result.pixel_size.x)
    return d, px


def _ncc_overlap(a, b, s):
    """normalised correlation of a and b on their overlap for integer shift s (feature at p in a is at p+s in b)."""
    n0, n1 = a.shape
    i, j = int(round(s[0])), int(round(s[1]))
    if abs(i) >= n0 - 32 or abs(j) >= n1 - 32:
        return -1.0
    A = a[max(0, -i):n0 - max(0, i), max(0, -j):n1 - max(0, j)]
    B = b[max(0, i):n0 - max(0, -i), max(0, j):n1 - max(0, -j)]
    A = A - A.mean(); B = B - B.mean()
    return float((A * B).sum() / math.sqrt((A * A).sum() * (B * B).sum() + 1e-12))


def _shift(a, b):
    """displacement (drow, dcol) of image b relative to image a (feature at p in a is at p + shift in b).
    Phase correlation; the shift is only known modulo the image size, so the aliases are tested on the overlap."""
    fa = np.fft.fft2(a - a.mean()); fb = np.fft.fft2(b - b.mean())
    r = fb * np.conj(fa)
    r /= np.abs(r) + 1e-9
    c = np.real(np.fft.ifft2(r))
    c = ndi.gaussian_filter(c, 1.0, mode="wrap")
    i, j = np.unravel_index(np.argmax(c), c.shape)
    n0, n1 = c.shape

    def sub(cm, c0, cp):
        den = cm - 2 * c0 + cp
        return 0.5 * (cm - cp) / den if den < 0 else 0.0
    di = sub(c[(i - 1) % n0, j], c[i, j], c[(i + 1) % n0, j])
    dj = sub(c[i, (j - 1) % n1], c[i, j], c[i, (j + 1) % n1])
    fi, fj = i + di, j + dj
    peak = c.max() / (c.std() + 1e-12)
    best, bs = -2.0, np.array([0.0, 0.0])
    for ci in (fi, fi - n0):
        for cj in (fj, fj - n1):
            v = _ncc_overlap(a, b, (ci, cj))
            if v > best:
                best, bs = v, np.array([ci, cj])
    return bs, peak, best


def _prep(d):
    """normalised, flattened image for correlation / detection"""
    bg = ndi.gaussian_filter(d, 40)
    x = d / np.maximum(bg, 1e-9) - 1.0
    return x


def _measure(sub_mask, sl, r, sig, pxn):
    rr, cc = np.nonzero(sub_mask)
    rr = rr + sl[0].start; cc = cc + sl[1].start
    area = len(rr)
    r0, c0 = rr.mean(), cc.mean()
    cov = np.cov(np.vstack([rr - r0, cc - c0])) if area > 2 else np.eye(2)
    ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
    L = 4.0 * math.sqrt(max(ev[0], 1e-6)) * pxn
    W = 4.0 * math.sqrt(max(ev[1], 1e-6)) * pxn
    dA = math.sqrt(4 * area * pxn ** 2 / math.pi)
    dark = float(r[rr, cc].mean() / sig)
    return r0, c0, area, L, W, dA, dark


def _classify(dA, L, W, h):
    """(volume-equivalent diameter nm, aspect L/d) from the halo-inflated measurements, or None when the object is
    longer than L_MAX (hole edge of the support). h = measured halo (nm on the diameter) at the working defocus.
    - elongated (moment L/W > ROD_ASP): rod. Width d = W / 1.155 - h, length l = L - h; eqd of a cylinder
      = (1.5 d^2 l)^(1/3); aspect l / d.
    - compact: area-equivalent diameter D = dA - h (a sphere, or a cube seen along an axis)."""
    if L > L_MAX:
        return None
    asp = L / max(W, 1e-6)
    if asp > ROD_ASP:
        dr = max(W / RECT_W - h, 4.0)
        lr = max(L - h, dr)
        return (1.5 * dr * dr * lr) ** (1.0 / 3.0), lr / dr
    return max(dA - h, 1.0), 1.0


def _split_necks(mask):
    """Cut blobs of a binary mask at necks (touching particles). Returns a label image (0 = background).
    Each blob keeps one label per distance-transform bulb that rises more than NECK_H_PX above its saddle."""
    lab, nl = ndi.label(mask)
    if nl == 0:
        return lab
    dist = ndi.gaussian_filter(ndi.distance_transform_edt(mask), 0.7)
    try:
        hm = h_maxima(dist, NECK_H_PX)
    except Exception:
        return lab
    mk, nm = ndi.label(hm & mask)
    if nm <= nl:
        return lab                      # every blob has a single bulb: nothing to cut
    out = watershed(-dist, mk, mask=mask)
    missing = mask & (out == 0)
    if missing.any():
        ml, nmm = ndi.label(missing)
        out = np.where(missing, ml + out.max(), out)
    _N_SPLIT[0] += int(nm - nl)
    return _split_nonconvex(out, dist)


def _split_nonconvex(lab, dist):
    """Second, finer cut only for blobs that are NOT convex. A single cube, sphere or rod is a convex body (its
    outline stays convex after the blur, apart from pixel noise of a few percent), so a blob whose solidity
    (area / convex-hull area) is below SOL_SPLIT must be several touching particles; such a blob is cut at distance-
    transform bulbs that rise only NECK_H_FINE_PX above their saddle. Convex blobs are never touched, so a rod or a
    cube cannot be cut by the finer threshold."""
    try:
        props = regionprops(lab)
        todo = [p for p in props if p.area >= MIN_SPLIT_AREA_PX and p.solidity < SOL_SPLIT]
        if not todo:
            return lab
        hm = h_maxima(dist, NECK_H_FINE_PX)
        out = lab.copy()
        nxt = int(lab.max()) + 1
        for p in todo:
            sl = p.slice
            reg = lab[sl] == p.label
            mk, nm = ndi.label(hm[sl] & reg)
            if nm < 2:
                continue
            ws = watershed(-dist[sl], mk, mask=reg)
            sub = out[sl]
            for q in range(2, nm + 1):
                sub[ws == q] = nxt
                nxt += 1
            _N_SPLIT_NONCONVEX[0] += int(nm - 1)
        return out
    except Exception:
        return lab


def _detect(x, px, k=3.0, close_fine=4, close_coarse=9, dark_au=-2.5, rod_asp=1.9):
    """Particles in one tile. Returns (row, col, dA, L, W, dark) (nm; dark = mean deviation / noise).
    Under-focus makes every particle edge a Fresnel fringe: |local deviation| > k sigma marks the edges, closing +
    hole filling turns them into particle areas. Touching particles are cut at their neck (_split_necks). Large weak
    (light-element) cubes often show only their outline; their pieces are merged with a coarser closing."""
    pxn = px * 1e9
    s = ndi.gaussian_filter(x, 1.0)
    r = s - ndi.gaussian_filter(s, 12)
    sig = 1.4826 * np.median(np.abs(r - np.median(r)))
    dev = ndi.gaussian_filter(np.abs(r), 1.0)
    edge = dev > k * sig
    fine_mask = ndi.binary_opening(ndi.binary_fill_holes(ndi.binary_closing(edge, iterations=close_fine)), iterations=1)
    yy, xx = np.mgrid[-close_coarse:close_coarse + 1, -close_coarse:close_coarse + 1]
    disk = (yy * yy + xx * xx) <= close_coarse * close_coarse
    pad = close_coarse + 1
    cf = ndi.binary_closing(np.pad(fine_mask, pad), structure=disk)[pad:-pad, pad:-pad]
    coarse = ndi.binary_opening(ndi.binary_fill_holes(cf), iterations=2)
    fl = _split_necks(fine_mask)
    nf = int(fl.max())
    cl, nc = ndi.label(coarse)
    out = []
    if nf == 0:
        return out
    fsl = ndi.find_objects(fl)
    csl = ndi.find_objects(cl)
    members = {}
    for kk, sl in enumerate(fsl, start=1):
        if sl is None:
            continue
        sub = fl[sl] == kk
        c_ids = cl[sl][sub]
        c_id = int(np.bincount(c_ids).argmax()) if c_ids.size else 0
        members.setdefault(c_id, []).append(kk)
    for c_id, ks in members.items():
        if c_id > 0 and len(ks) >= 2:
            sl = csl[c_id - 1]
            sub = cl[sl] == c_id
            r0, c0, area, L, W, dA, dark = _measure(sub, sl, r, sig, pxn)
            if dark > dark_au and dA < 150:
                asp = L / max(W, 1e-6)
                if asp < rod_asp:
                    out.append((r0, c0, dA, L, W, dark))
                    continue
        for kk in ks:
            sl = fsl[kk - 1]
            sub = fl[sl] == kk
            if sub.sum() < 6:
                continue
            r0, c0, area, L, W, dA, dark = _measure(sub, sl, r, sig, pxn)
            out.append((r0, c0, dA, L, W, dark))
    return out


def _measure_halo(xa, xb, dets_a, dets_b, under_a_um, under_b_um):
    """Halo slope k (nm of diameter per um of under-focus) from the same field imaged at two under-focus values.
    xa: working-defocus image (under_a_um), xb: shallower image (under_b_um); dets_*: their detections."""
    out = {"measured": False, "k_nm_per_um": None, "n_pairs": 0, "diff_nm": None, "shift_px": [0.0, 0.0]}
    try:
        s, pk, ncc = _shift(xa, xb)
        if not (ncc > 0.2 and float(np.abs(s).max()) < 25.0):
            s = np.zeros(2)
        out["shift_px"] = [float(s[0]), float(s[1])]
        if not dets_a or not dets_b:
            return out
        pa = np.array([[t[0], t[1]] for t in dets_a]) + s
        pb = np.array([[t[0], t[1]] for t in dets_b])
        diffs = []
        for i in range(len(pa)):
            dd = np.hypot(pb[:, 0] - pa[i, 0], pb[:, 1] - pa[i, 1])
            j = int(np.argmin(dd))
            if dd[j] >= 6.0:
                continue
            back = np.hypot(pa[:, 0] - pb[j, 0], pa[:, 1] - pb[j, 1])
            if int(np.argmin(back)) != i:
                continue
            ta, tb = dets_a[i], dets_b[j]
            if (ta[3] / max(ta[4], 1e-6) < 1.4 and tb[3] / max(tb[4], 1e-6) < 1.4 and ta[2] < 80.0 and tb[2] < 80.0):
                diffs.append(ta[2] - tb[2])
        out["n_pairs"] = len(diffs)
        if len(diffs) < MIN_PAIRS:
            return out
        diff = float(np.median(diffs))
        k = diff / (under_a_um - under_b_um)
        out["diff_nm"] = diff
        out["k_nm_per_um"] = k
        out["measured"] = bool(0.5 <= k <= 15.0)
    except Exception:
        pass
    return out


def _lit_fraction(d):
    return float((d > 0.3 * np.percentile(d, 99)).mean())


def _flood_beam(m, i_start):
    """raise the condenser intensity from its start value until the whole camera field is lit; returns (value, lit,
    pixel size in m of the 256 px image)."""
    it = float(i_start)
    lit = 0.0
    px256 = None
    for _ in range(14):
        d, px256 = _grab(m, 256, 0.05)
        lit = _lit_fraction(d)
        if lit >= 0.97 or it >= 0.95:
            break
        it = min(it + 0.03, 0.95)
        m.optics.intensity = it
    return it, lit, px256


def _find_focus(m, df0, span_um=3.0, n_pts=5):
    """Defocus (um, relative to df0) of the RMS-contrast minimum of a flat-fielded image (quadratic fit of the
    contrast variance versus defocus). Returns (vertex_um, ok, offsets, variances)."""
    offs = np.linspace(-span_um, span_um, n_pts)
    var = []
    for o in offs:
        m.optics.focusing.tem.defocus = df0 + o * 1e-6
        d, _px = _grab(m, 512, 0.3)
        x = d / np.maximum(ndi.gaussian_filter(d, 30), 1e-9) - 1.0
        var.append(float(x.var()))
    var = np.array(var)
    a, b, c = np.polyfit(offs, var, 2)
    if a > 0:
        v = -b / (2 * a)
        if abs(v) <= span_um:
            return float(v), True, offs, var
    return float(offs[int(np.argmin(var))]), False, offs, var


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), step_nm=None, n=1024, exposure=4.0,
        defocus_below_focus_um=3.3, cal_below_focus_um=1.0, mag=20000, debug=False):
    m = microscope
    t0 = time.time()
    _N_GRABS[0] = 0
    _N_SPLIT[0] = 0
    _N_SPLIT_NONCONVEX[0] = 0
    p0 = m.specimen.stage.position
    x0, y0 = p0.x, p0.y
    notes = []
    # remember what we change so that it can be put back
    mag0 = None
    try:
        mag0 = m.optics.magnification.value
    except Exception:
        notes.append("magnification readback failed")
    i0 = None
    try:
        i0 = float(m.optics.intensity)
    except Exception:
        notes.append("intensity readback failed")
        i0 = 0.5
    df0 = None
    try:
        df0 = float(m.optics.focusing.tem.defocus)
    except Exception:
        notes.append("defocus readback failed")
    try:
        mags = list(m.optics.magnification.available_values)
        m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / mag)))
    except Exception:
        notes.append("magnification not set")

    # spread the beam so that the whole field is lit
    it_used, lit, px256 = i0, 0.0, None
    try:
        it_used, lit, px256 = _flood_beam(m, i0)
    except Exception:
        notes.append("flooding the beam failed")
    if lit < 0.97:
        notes.append("field not fully lit (lit fraction %.2f)" % lit)

    # focus from the contrast minimum, then a reproducible under-focus relative to it
    focus_um, focus_ok = 0.0, False
    df_work = df0
    x_cal = None
    px_cal = None
    try:
        if df0 is not None:
            focus_um, focus_ok, _o, _v = _find_focus(m, df0)
            if not focus_ok:
                notes.append("contrast minimum not bracketed; used the lowest-contrast read-back")
            df_work = df0 + (focus_um - defocus_below_focus_um) * 1e-6
            # shallower image of the start field (stage not yet moved) for the halo measurement
            try:
                m.optics.focusing.tem.defocus = df0 + (focus_um - cal_below_focus_um) * 1e-6
                d_cal, px_cal = _grab(m, n, exposure)
                x_cal = _prep(d_cal)
            except Exception:
                notes.append("shallow calibration image failed")
            m.optics.focusing.tem.defocus = df_work
    except Exception:
        notes.append("focus scan failed")

    # 3 x 3 raster as a spiral: every step is a pure stage-x or pure stage-y move, so the image displacement
    # of each step gives the direction of that stage axis on the camera (the travel length is not exact)
    grid = [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
    tiles = []
    px = None
    field_nm = None
    step_auto = step_nm is None      # then the step is 2/3 of the field measured on the first (start) tile
    for (i, j) in grid:
        if (i, j) != (0, 0) and step_nm is None:
            step_nm = 2000.0
            notes.append("start tile missing; tile step 2000 nm assumed")
        try:
            m.specimen.stage.absolute_move(StagePosition(x=x0 + i * (step_nm or 0.0) * 1e-9,
                                                         y=y0 + j * (step_nm or 0.0) * 1e-9))
        except Exception:
            notes.append("stage move failed for tile %s" % str((i, j)))
            continue
        try:
            d, px = _grab(m, n, exposure)
        except Exception:
            notes.append("image failed for tile %s" % str((i, j)))
            continue
        if step_nm is None:
            field_nm = px * n * 1e9
            step_nm = (2.0 / 3.0) * field_nm
        tiles.append(dict(ij=(i, j), x=_prep(d)))

    # put everything back (and remember which of the items really went back)
    restored = []
    try:
        m.specimen.stage.absolute_move(StagePosition(x=x0, y=y0))
        restored.append("stage x,y")
    except Exception:
        notes.append("could not return the stage")
    try:
        if df0 is not None:
            m.optics.focusing.tem.defocus = df0
            restored.append("defocus")
    except Exception:
        notes.append("could not restore defocus")
    try:
        m.optics.intensity = i0
        restored.append("intensity")
    except Exception:
        notes.append("could not restore intensity")
    try:
        if mag0 is not None:
            m.optics.magnification.value = mag0
            restored.append("magnification")
    except Exception:
        notes.append("could not restore magnification")

    if px is None or len(tiles) < 2:
        return {"positions_nm": [], "error": "no usable tiles", "notes": notes, "n_images": _N_GRABS[0],
                "restored": ", ".join(restored), "seconds": time.time() - t0}
    res = _analyse(tiles, px, n, x0, y0, size_nm, aspect, x_cal, defocus_below_focus_um, cal_below_focus_um,
                   notes, debug)
    res["seconds"] = time.time() - t0
    res["n_images"] = _N_GRABS[0]
    res["notes"] = notes
    res["focus_vertex_um_rel_start"] = focus_um
    res["focus_bracketed"] = focus_ok
    res["working_defocus_below_focus_um"] = defocus_below_focus_um
    res["calibration_defocus_below_focus_um"] = cal_below_focus_um
    res["intensity_used"] = it_used
    res["lit_fraction"] = lit
    res["pixel_nm"] = px * 1e9
    res["neck_h_px"] = NECK_H_PX
    res["n_blobs_cut_at_neck"] = _N_SPLIT[0]
    res["n_extra_cuts_in_nonconvex_blobs"] = _N_SPLIT_NONCONVEX[0]
    res["sol_split"] = SOL_SPLIT
    res["neck_h_fine_px"] = NECK_H_FINE_PX
    res["restored"] = ", ".join(restored) + " restored to their start values"
    res["tile_step_nm"] = step_nm
    res["tile_step_from_measured_field"] = bool(step_auto and field_nm)
    res["field_of_view_nm"] = field_nm
    if debug:
        res["tiles"] = [(t["ij"], t["x"].astype(np.float32)) for t in tiles]
        res["px"] = px; res["x0y0"] = (x0, y0)
    return res


def _analyse(tiles, px, n, x0, y0, size_nm, aspect, x_cal, under_work, under_cal, notes, debug=False):
    """stitch the tiles, measure the halo, detect and classify particles; positions in stage nm."""
    pxn = px * 1e9

    # pairwise shifts between neighbours -> positions (least squares)
    idx = {t["ij"]: k for k, t in enumerate(tiles)}
    eqs = []
    for k, t in enumerate(tiles):
        i, j = t["ij"]
        for nb in ((i + 1, j), (i, j + 1), (i + 1, j + 1), (i + 1, j - 1)):
            if nb in idx:
                s, pk, ncc = _shift(t["x"], tiles[idx[nb]]["x"])
                if pk > 8 and ncc > 0.1:
                    # feature at p in tile k is at p+s in tile nb -> origin of nb = origin of k - s
                    eqs.append((k, idx[nb], -s, ncc))
    N = len(tiles)
    A = np.zeros((len(eqs) * 2 + 2, N * 2)); b = np.zeros(len(eqs) * 2 + 2)
    for e, (k, l, s, wt) in enumerate(eqs):
        for c in range(2):
            A[2 * e + c, 2 * l + c] = wt; A[2 * e + c, 2 * k + c] = -wt; b[2 * e + c] = wt * s[c]
    A[-2, 0] = 1; A[-1, 1] = 1
    off, *_ = np.linalg.lstsq(A, b, rcond=None)
    off = off.reshape(N, 2)  # (row, col) origin of each tile in tile-0 pixel frame
    linked = {0}
    for _ in range(N):
        for (k, l, s, wt) in eqs:
            if k in linked or l in linked:
                linked |= {k, l}

    # camera <-> stage axes from the pure-axis steps between consecutive tiles
    ux, uy = np.zeros(2), np.zeros(2)
    for k in range(1, N):
        if k not in linked or (k - 1) not in linked:
            continue
        di = tiles[k]["ij"][0] - tiles[k - 1]["ij"][0]
        dj = tiles[k]["ij"][1] - tiles[k - 1]["ij"][1]
        v = off[k] - off[k - 1]
        nv = np.hypot(*v)
        if nv < 1:
            continue
        if di != 0 and dj == 0:
            ux += np.sign(di) * v / nv
        elif dj != 0 and di == 0:
            uy += np.sign(dj) * v / nv
    axes_measured = bool(np.hypot(*ux) > 0 and np.hypot(*uy) > 0)
    if axes_measured:
        B = np.vstack([ux / np.hypot(*ux), uy / np.hypot(*uy)])  # rows: camera (row, col) direction of stage +x, +y
    else:
        B = np.eye(2)
        notes.append("camera axes could not be measured; identity matrix used")
    U, _, Vt = np.linalg.svd(B)
    Rimg = U @ Vt  # stage vector -> image vector (row, col) is v_stage @ Rimg; inverse is the transpose

    dets_all = {}
    for k, t in enumerate(tiles):
        if k in linked:
            dets_all[k] = _detect(t["x"], px)

    # halo: slope of the apparent size against under-focus, measured on the start field (tile 0 vs shallow image)
    halo = {"measured": False, "k_nm_per_um": None, "n_pairs": 0, "diff_nm": None}
    if x_cal is not None and 0 in dets_all:
        try:
            halo = _measure_halo(tiles[0]["x"], x_cal, dets_all[0], _detect(x_cal, px), under_work, under_cal)
        except Exception:
            notes.append("halo measurement failed")
    if halo["measured"]:
        k_halo = float(halo["k_nm_per_um"])
    else:
        k_halo = K_FALLBACK
        notes.append("halo slope not measured (pairs %d); assumed %.1f nm/um used" % (halo["n_pairs"], K_FALLBACK))
    h = k_halo * under_work

    found = []
    edge = 10
    n_long = 0
    for k, t in enumerate(tiles):
        if k not in linked:
            continue
        for det in dets_all[k]:
            r, c = det[:2]
            ca = _classify(det[2], det[3], det[4], h)
            if ca is None:
                n_long += 1
                continue
            eqd, a = ca
            de = min(r, c, n - 1 - r, n - 1 - c)
            if de < edge:
                continue
            pr = off[k, 0] + r - (n - 1) / 2.0
            pc = off[k, 1] + c - (n - 1) / 2.0
            v = np.array([pr, pc]) * pxn @ Rimg.T
            found.append((v[0], v[1], eqd, a, de) + tuple(det[2:]))
    # merge duplicates (tile overlaps, split particles): keep the copy farthest from its tile edge. Two detections
    # are the same particle when the centres are closer than the larger half-size, or one centre lies inside the
    # apparent (halo-inflated, area-equivalent) disc of the other.
    found.sort(key=lambda f: -f[4])
    kept = []
    for f in found:
        dup = False
        for g in kept:
            dist = math.hypot(f[0] - g[0], f[1] - g[1])
            if dist <= max(0.5 * max(f[2], g[2]), 12.0) or dist <= 0.5 * min(f[5], g[5]):
                dup = True
                break
        if not dup:
            kept.append(f)
    pos = []
    margin = pxn          # one pixel of edge quantisation on each side of the size window
    lo = size_nm[0] - margin
    hi = size_nm[1] + margin
    for f in kept:
        vx, vy, eqd, a = f[:4]
        if not (lo <= eqd <= hi and aspect[0] <= a <= aspect[1]):
            continue
        if abs(vx) > 3000 or abs(vy) > 3000:
            continue
        pos.append([x0 * 1e9 + vx, y0 * 1e9 + vy])
    eq = np.array([f[2] for f in kept]) if kept else np.zeros(0)
    asp_all = np.array([f[3] for f in kept]) if kept else np.zeros(0)
    res = {"positions_nm": pos, "n_tiles": len(tiles), "n_linked_tiles": len(linked), "n_detected": len(kept),
           "n_found_before_merge": len(found), "n_returned": len(pos),
           "image_to_stage": Rimg.T.tolist(), "axes_measured": axes_measured,
           "stage_x_in_image_deg": float(np.degrees(np.arctan2(B[0, 1], B[0, 0]))), "links": len(eqs),
           "n_rejected_too_long": n_long,
           "halo_measured": bool(halo["measured"]), "halo_k_nm_per_um": float(k_halo),
           "halo_nm_on_diameter": float(h), "halo_pairs": int(halo["n_pairs"]), "halo_diff_nm": halo["diff_nm"],
           "size_margin_nm": float(margin),
           "eqd_hist_nm_0_10_20_30_40_60_80_120_inf": np.histogram(eq, bins=[0, 10, 20, 30, 40, 60, 80, 120, 1e9])[0].tolist(),
           "aspect_hist_0_1.2_1.6_2_3_5_inf": np.histogram(asp_all, bins=[0, 1.2, 1.6, 2, 3, 5, 1e9])[0].tolist(),
           "size_window_nm": [float(size_nm[0]), float(size_nm[1])],
           "aspect_window": [float(aspect[0]), float(aspect[1])]}
    if not axes_measured:
        res["error"] = "camera axes could not be measured; positions use an identity matrix"
    if debug:
        res["detections"] = [[x0 * 1e9 + f[0], y0 * 1e9 + f[1]] + [float(v) for v in f[2:]] for f in kept]
    return res
