"""find_particles: locate particles of a given size / shape class within +-3 um of the start position.

Physics and procedure
- Thin oxide / metal particles on carbon give almost no amplitude contrast in focus (MgO, ZnO are light), so the
  image is taken strongly under-focused: Fresnel fringes outline every particle edge (phase contrast). Part of the
  image noise is shot noise, so a long exposure (4 s) is used.
- Under-focus also widens every edge: geometric blur (defocus x illumination semi-angle) plus the fringe make every
  particle look larger by a halo h on its diameter, dA = D + h with h = k x (true under-focus). The slope k (nm per
  um) depends on the instrument (voltage, aperture, coherence), so the skill MEASURES it in every run instead of
  assuming a factor: the start field is imaged at two known under-focus values (3.3 um and 1.0 um below the found
  focus), the two images are registered, blobs are paired by position (mutual nearest neighbours) and
  k = median(dA_3.3 - dA_1.0) / (3.3 um - 1.0 um) over the compact pairs. The halo at the working defocus is
  h = k x 3.3 um. Sizes are then corrected additively (a uniform dilation of the outline is what a halo is):
  compact object D = dA - h; rod width d = W / 1.155 - h and length l = L - h (the second-moment width of a
  rectangle is 4 / sqrt(12) = 1.155 times its width; a dilation by h/2 per side adds h to width and length), and
  the equivalent diameter of a cylinder is (1.5 d^2 l)^(1/3). No separate constants for gold, cubes or spheres
  are used. If the halo cannot be measured the result says so ("halo_measured": False, a note, and a labelled
  fallback slope) and "low_confidence" is set.
- Rods: from the same two images the elongated blobs are paired too, and the slopes of their second-moment width
  and length against under-focus are measured and REPORTED ("rod_k_width_nm_per_um", "rod_k_length_nm_per_um").
  They are not used for sizing: rods are sized with the compact-blob halo h as an additive correction. The
  zero-defocus intercept of a thresholded thin rod (its apparent width is set by where the fringe contrast crosses
  the noise threshold, so it does not shrink one-to-one with the true width) is not measured, so the width of thin
  rods is biased high and their aspect low; the class window below is therefore applied to an interval, not to a
  point value.
- The defocus read-back of a real instrument has an arbitrary zero, so the focus is MEASURED first: the RMS contrast
  of a flat-fielded 512 px image is smallest at focus for weak-phase specimens, and a 5-point scan over +-3 um with
  a parabola fit gives its position (0.3 s per image). The working defocus is 3.3 um below that minimum, the same
  in every run. A focus error of 0.1-0.3 um moves h by k x error, 0.5-1.5 nm.
- The condenser (C2 intensity) is raised from its start value until the whole camera field is lit (measured on a
  small 256 px image), so that the illumination is flat over a tile.
- The +-3 um area is covered by a 3 x 3 stage raster at ~20 kx (1024 px, ~2.9 nm/px). The tile step is 2/3 of the
  field of view measured from the pixel size (33 % overlap). The stage travels only a fraction of the commanded
  distance (hidden calibration error), so tiles are placed by phase correlation of their overlaps (the alias of the
  correlation peak is chosen by the normalised correlation on the overlap), not by the stage readback.
- The camera axes are rotated and mirrored against the stage axes. The raster is a spiral of pure stage-x and
  pure stage-y steps, so the image displacement of each step gives the camera direction of that stage axis
  (independent of the travel error); the two directions form the image->stage matrix. If it cannot be measured the
  result says so ("axes_measured": False, "error") instead of silently assuming an orientation.
- Particles: |local deviation| > 3 sigma marks fringes (3 sigma: a noise-rejection choice, not a measured value),
  closing + hole filling gives particle areas. Particles that touch (or lie within a few pixels of each other)
  share one mask blob, so every blob that is clearly NOT convex (solidity = area / convex-hull area below
  SOL_SPLIT = 0.90) is cut at its necks: a watershed on the distance transform, seeded by the maxima that rise more
  than NECK_H_PX = 1 px above the saddle between them (a dent of less than one pixel is mask-edge quantisation, not a
  neck). A convex blob (a lone particle, and above all a rod, which has no neck by construction and a rough edge
  of about a pixel) is never cut. Pieces of one weak outline are NOT merged by a coarse closing, because that also
  merges neighbours. Hole edges of the support film (objects longer than L_MAX) are dropped and counted.
  A blob is called elongated when its second-moment aspect exceeds ROD_ASP = 1.6 (a choice: a halo-dilated square
  or disc has aspect ~1.0-1.2, so 1.6 is clearly elongated); everything else is compact.
- Class window: the mask edge is quantised to whole pixels, so every measured width (dA, W, L) carries about
  +-0.5 px of uncertainty. The size and aspect of each candidate are propagated through the same correction to an
  interval, and a candidate is returned when that interval overlaps the requested window. The F1 criterion favours
  including a candidate whose probability of being in the class is above about F1/2 (~0.3), which a half-pixel
  margin approximates; objects returned only because of the margin are counted in the result.
- Positions = start readback + image->stage matrix x (pixel offset from the first tile's centre) x pixel size.
  Limitation: the readback is the commanded position; the true start position differs by the stage travel error
  of earlier moves (tens to hundreds of nm), which no image can reveal.
- At the end the stage position, defocus, condenser intensity and magnification are put back to their start
  values; "restored" lists only the items that really went back. Beam tilt / shift, apertures and stage tilt are
  never touched.
- The result carries per-phase timings, the number of blobs cut at a neck and size histograms (compact objects and
  rods separately) so that a later review can see where time and candidates go.

Known limitations (reported in the result, not hidden)
- The halo is assumed to vanish at focus (no intercept): only the slope between 1.0 and 3.3 um is measured. A
  constant offset b0 of the apparent size at zero defocus (pixel size, threshold, erosion) is not measured; if b0 > 0
  sizes come out too large by b0, if b0 < 0 (an eroded outline) too small. One pixel is 2.9 nm.
- Rod sizes use the additive compact halo; the measured rod slopes are only reported. The aspect of thin rods
  (width below about 15 nm) is biased low and their size high, and a rod that breaks into pieces in the mask is
  seen as a short object. This costs recall in rod classes.
- Compact blobs are sized by their area-equivalent diameter. The volume-equivalent diameter of a cube is 1.2407 a
  while the equal-area circle of a face-on cube is 1.128 a (10 % smaller) and a randomly oriented cube projects to
  1.38 a on average; the skill cannot tell the orientation of a cube from a sphere at 3-30 px size, so no cube
  factor is applied. It matters mostly at the edges of a class.
- Compact blobs (moment aspect <= ROD_ASP) are reported with aspect 1.0, but a blob whose halo-corrected aspect
  (L - h) / (W - h), taken at the favourable end of the +-0.5 px interval, is still above the requested maximum is
  not returned for a round query. They are never promoted to rods.
- Narrow classes on a steep size distribution (for example 40-120 nm among about 1000 objects) are weak: weak
  contrast of light-element cubes means some of them leave no closed outline at all, and others are split into
  pieces or merged with neighbours. Many returned objects can be of a neighbouring class. "low_confidence" is
  computed from the run (returned share of all detected objects, halo measured or not) and explained in the result.
- The neck cut only separates particles whose merged outline has a concave neck; two particles that overlap in
  projection into a convex blob (a rod lying against a particle, two touching rods) are not separated.
- For classes of very thin rods (a few pixels wide) the solidity of a single rod is lowered by one pixel of edge
  roughness alone, so a rod can be cut into pieces that still pass the class window. This costs precision there
  (more positions returned, a smaller share of them right); the number of cut blobs ("neck_cut_blobs") and of
  blobs tested ("non_convex_blobs_tested") are reported so the effect can be judged from the result.
- The focus is a 5-point contrast-minimum scan on 512 px images; its position is uncertain by a few tens of nm (flat
  curve, image noise). If the minimum is not bracketed inside +-3 um the lowest-contrast point is used and
  "focus_measured": False is returned with a note.
- Slow beam walk with the condenser (intensity walk) is ignored: the measured frame is the image itself, so a shift
  of the whole image cancels in the start-readback + image-position frame.
- On a real instrument nine 4 s exposures plus the scan take longer than on a simulator that does not play the
  exposure in real time; the exposure is the dose needed for the flat-field noise floor, not a tuned value.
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
_N_GRABS = [0]
_CUTS = [0]
_GATED = [0]

ROD_ASP = 1.6          # moment aspect above which a blob is elongated (choice, see docstring)
RECT_W = 4.0 / math.sqrt(12.0)   # second-moment width of a rectangle / its width
L_MAX = 600.0          # nm; longer objects are support-film hole edges (counted and reported)
MIN_PAIRS = 15         # compact pairs needed for a halo measurement
MIN_ROD_PAIRS = 12     # elongated pairs needed for a separate rod halo (width and length slopes)
PAIR_RADIUS_PX = 6.0
EDGE_PX = 0.5          # +- mask-edge quantisation (pixels) on each measured width when testing the class window
K_FALLBACK = 4.6       # nm of diameter per um under-focus, used (and flagged) only if the halo is not measured
SOL_SPLIT = 0.90       # blobs with solidity below this are candidates for a neck cut (choice: geometry)
NECK_H_PX = 1.0        # a neck must be deeper than one pixel of mask-edge quantisation (choice: geometry)
MIN_SPLIT_AREA_PX = 40  # smaller blobs are too coarse for a solidity / neck test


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


def _classify(dA, L, W, h, hw=None, hl=None):
    """(volume-equivalent diameter nm, aspect l/d) from the halo-inflated measurements, or None (hole edge).
    h is the halo (nm on the diameter) at the working defocus, measured in the run.
    - elongated (moment L/W > ROD_ASP): rod. d = W / 1.155 - h, l = L - h, eqd of a cylinder = (1.5 d^2 l)^(1/3).
    - compact: area-equivalent diameter D = dA - h (sphere, or the equal-area circle of a cube seen along an axis).
    - objects longer than L_MAX are hole edges of the support film, not particles."""
    if L > L_MAX:
        return None
    asp = L / max(W, 1e-6)
    if asp > ROD_ASP:
        if hw is not None and hl is not None:
            # own halo of rods (measured): zero-defocus second-moment width / length, rectangle factor on both
            dr = max((W - hw) / RECT_W, 3.0)
            lr = max((L - hl) / RECT_W, dr)
        else:
            dr = max(W / RECT_W - h, 4.0)
            lr = max(L - h, dr)
        return (1.5 * dr * dr * lr) ** (1.0 / 3.0), lr / dr
    return max(dA - h, 1.0), 1.0


def _interval(dA, L, W, h, m, hw=None, hl=None):
    """(eqd_min, eqd_max, aspect_min, aspect_max) when the measured widths dA, L, W are uncertain by +-m nm
    (half a pixel of mask-edge quantisation per edge). Same branch rule and corrections as _classify; eqd and the
    aspect are monotonic in the widths, so the corners of the interval are the extremes."""
    asp = L / max(W, 1e-6)
    if asp > ROD_ASP:
        if hw is not None and hl is not None:
            d_lo = max((W - m - hw) / RECT_W, 3.0)
            d_hi = max((W + m - hw) / RECT_W, 3.0)
            l_lo = max((L - m - hl) / RECT_W, d_lo)
            l_hi = max((L + m - hl) / RECT_W, d_hi)
        else:
            d_lo = max((W - m) / RECT_W - h, 4.0)
            d_hi = max((W + m) / RECT_W - h, 4.0)
            l_lo = max(L - m - h, d_lo)
            l_hi = max(L + m - h, d_hi)
        return ((1.5 * d_lo * d_lo * l_lo) ** (1.0 / 3.0), (1.5 * d_hi * d_hi * l_hi) ** (1.0 / 3.0),
                l_lo / d_hi, l_hi / d_lo)
    # compact blob: reported aspect 1.0, but the halo-corrected aspect (L - h) / (W - h) at the favourable end of
    # the interval tells whether it can still be as round as the query asks (a short rod is not round)
    a_lo = max(1.0, (L - m - h) / max(W + m - h, 3.0))
    return max(dA - m - h, 1.0), max(dA + m - h, 1.0), a_lo, 1.0


def _split_necks(fl, nf):
    """Cut every clearly non-convex blob (solidity < SOL_SPLIT, area >= MIN_SPLIT_AREA_PX) at its necks: watershed
    on the distance transform inside the blob, seeded by the distance maxima that stand more than NECK_H_PX above
    the saddle. Convex blobs (single particles, rods) are left whole. Returns (new label image, number of cut
    blobs). Outside a blob everything is background, so the distance transform of the cropped blob equals the
    one of the whole mask."""
    new = fl.copy()
    nxt = nf + 1
    ncut = 0
    for rp in regionprops(fl):
        if rp.area < MIN_SPLIT_AREA_PX:
            continue
        if rp.solidity >= SOL_SPLIT:
            continue
        _GATED[0] += 1
        sl = rp.slice
        blob = np.pad(fl[sl] == rp.label, 1)
        edt = ndi.distance_transform_edt(blob)
        mk, nm = ndi.label(h_maxima(edt, NECK_H_PX).astype(bool) & blob)
        if nm < 2:
            continue
        ws = watershed(-edt, mk, mask=blob)[1:-1, 1:-1]
        inner = blob[1:-1, 1:-1]
        view = new[sl]
        for pid in range(1, nm + 1):
            view[inner & (ws == pid)] = nxt
            nxt += 1
        ncut += 1
    return new, ncut


def _detect(x, px, k=3.0, close_fine=4):
    """Particles in one tile. Returns (row, col, dA, L, W, dark) (nm; dark = mean deviation / noise).
    Under-focus makes every particle edge a Fresnel fringe: |local deviation| > k sigma marks the edges, closing +
    hole filling turns them into particle areas; non-convex blobs (touching particles) are cut at their necks."""
    pxn = px * 1e9
    s = ndi.gaussian_filter(x, 1.0)
    r = s - ndi.gaussian_filter(s, 12)
    sig = 1.4826 * np.median(np.abs(r - np.median(r)))
    dev = ndi.gaussian_filter(np.abs(r), 1.0)
    edge = dev > k * sig
    fine = ndi.binary_opening(ndi.binary_fill_holes(ndi.binary_closing(edge, iterations=close_fine)), iterations=1)
    fl, nf = ndi.label(fine)
    out = []
    if nf == 0:
        return out
    fl, ncut = _split_necks(fl, nf)
    _CUTS[0] += ncut
    fsl = ndi.find_objects(fl)
    for kk, sl in enumerate(fsl, start=1):
        if sl is None:
            continue
        sub = fl[sl] == kk
        if sub.sum() < 6:
            continue
        r0, c0, area, L, W, dA, dark = _measure(sub, sl, r, sig, pxn)
        out.append((r0, c0, dA, L, W, dark))
    return out


def _measure_halo(xa, xb, dets_a, px, under_a_um, under_b_um):
    """Halo slope k (nm of diameter per um of under-focus) from the same field imaged at two under-focus values.
    xa: working-defocus image (under_a_um), xb: shallower image (under_b_um). Returns a dict."""
    out = {"measured": False, "k_nm_per_um": None, "n_pairs": 0, "diff_nm": None, "shift_px": [0.0, 0.0],
           "rod_measured": False, "kW": None, "kL": None, "n_rod_pairs": 0}
    try:
        dets_b = _detect(xb, px)
        s, pk, ncc = _shift(xa, xb)
        if not (ncc > 0.2 and float(np.abs(s).max()) < 25.0):
            s = np.zeros(2)
        out["shift_px"] = [float(s[0]), float(s[1])]
        if not dets_a or not dets_b:
            return out
        pa = np.array([[t[0], t[1]] for t in dets_a]) + s
        pb = np.array([[t[0], t[1]] for t in dets_b])
        diffs = []
        dW, dL = [], []
        du = under_a_um - under_b_um
        for i in range(len(pa)):
            dd = np.hypot(pb[:, 0] - pa[i, 0], pb[:, 1] - pa[i, 1])
            j = int(np.argmin(dd))
            if dd[j] >= PAIR_RADIUS_PX:
                continue
            back = np.hypot(pa[:, 0] - pb[j, 0], pa[:, 1] - pb[j, 1])
            if int(np.argmin(back)) != i:
                continue
            ta, tb = dets_a[i], dets_b[j]
            if (ta[3] / max(ta[4], 1e-6) < 1.4 and tb[3] / max(tb[4], 1e-6) < 1.4 and ta[2] < 80.0 and tb[2] < 80.0):
                diffs.append(ta[2] - tb[2])
            elif (ta[3] / max(ta[4], 1e-6) > ROD_ASP and tb[3] / max(tb[4], 1e-6) > ROD_ASP
                  and ta[3] < 400.0 and tb[3] < 400.0):
                dW.append(ta[4] - tb[4])
                dL.append(ta[3] - tb[3])
        out["n_rod_pairs"] = len(dW)
        if len(dW) >= MIN_ROD_PAIRS:
            kW = float(np.median(dW)) / du
            kL = float(np.median(dL)) / du
            out["kW"], out["kL"] = kW, kL
            out["rod_measured"] = bool(0.0 <= kW <= 15.0 and 0.0 <= kL <= 15.0)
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


def _find_focus(m, df0, span_um=3.0, n_pts=5):
    """Defocus (um, relative to df0) of the RMS-contrast minimum of a flat-fielded 512 px image (parabola fit of the
    contrast variance versus defocus). Returns (vertex_um, bracketed, offsets, variances)."""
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


def _lit_fraction(d):
    return float((d > 0.3 * np.percentile(d, 99)).mean())


def _flood_beam(m, i_start):
    """raise the condenser intensity from its start value in steps of 0.03 until the whole camera field is lit
    (256 px images, 0.05 s). Returns (intensity, lit fraction)."""
    it = float(i_start)
    lit = 0.0
    for _ in range(14):
        d, _px = _grab(m, 256, 0.05)
        lit = _lit_fraction(d)
        if lit >= 0.97 or it >= 0.95:
            break
        it = min(it + 0.03, 0.95)
        m.optics.intensity = it
    return it, lit


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), step_nm=None, n=1024, exposure=4.0,
        defocus_below_focus_um=3.3, cal_below_focus_um=1.0, mag=20000, debug=False):
    m = microscope
    t0 = time.time()
    _N_GRABS[0] = 0
    _CUTS[0] = 0
    _GATED[0] = 0
    timings = {}
    notes = []
    p0 = m.specimen.stage.position
    x0, y0 = p0.x, p0.y
    # remember what is changed, so that it can be put back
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

    it_used, lit = i0, 0.0
    t1 = time.time()
    try:
        it_used, lit = _flood_beam(m, i0 if i0 is not None else 0.5)
    except Exception:
        notes.append("flooding the beam failed")
    if lit < 0.97:
        notes.append("field not fully lit (lit fraction %.2f)" % lit)
    timings["flood_s"] = round(time.time() - t1, 2)

    # focus from the contrast minimum of the lit field, then a shallow image of the start field (for the halo)
    # and the working under-focus relative to the found focus
    focus_um, focus_ok = 0.0, False
    x_cal = None
    px = None
    t1 = time.time()
    try:
        if df0 is not None:
            focus_um, focus_ok, _o, _v = _find_focus(m, df0)
            if not focus_ok:
                notes.append("contrast minimum not bracketed; used the lowest-contrast read-back as focus")
            timings["focus_scan_s"] = round(time.time() - t1, 2)
            t1 = time.time()
            try:
                m.optics.focusing.tem.defocus = df0 + (focus_um - cal_below_focus_um) * 1e-6
                d_cal, px = _grab(m, n, exposure)
                x_cal = _prep(d_cal)
            except Exception:
                notes.append("shallow halo image failed")
            timings["halo_image_s"] = round(time.time() - t1, 2)
            m.optics.focusing.tem.defocus = df0 + (focus_um - defocus_below_focus_um) * 1e-6
        else:
            m.optics.focusing.tem.defocus = -defocus_below_focus_um * 1e-6
            notes.append("defocus read-back missing; focus and halo not measured")
    except Exception:
        notes.append("focus scan or defocus setting failed")

    # 3 x 3 raster as a spiral: every step is a pure stage-x or pure stage-y move, so the image displacement
    # of each step gives the direction of that stage axis on the camera (the travel length is not exact)
    grid = [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
    tiles = []
    field_nm = None
    step_auto = step_nm is None
    if px is not None:
        field_nm = px * n * 1e9
        if step_nm is None:
            step_nm = (2.0 / 3.0) * field_nm
    t1 = time.time()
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
    timings["raster_s"] = round(time.time() - t1, 2)
    if field_nm is None and px is not None:
        field_nm = px * n * 1e9
    if field_nm is not None and step_nm is not None and (step_nm + 0.5 * field_nm) < 3000.0:
        notes.append("field of view too small to cover +-3 um with 3 x 3 tiles")

    # put everything back and remember which items really went back
    restored = []
    not_restored = []
    try:
        m.specimen.stage.absolute_move(StagePosition(x=x0, y=y0))
        restored.append("stage x,y")
    except Exception:
        notes.append("could not return the stage")
        not_restored.append("stage x,y")
    if df0 is not None:
        try:
            m.optics.focusing.tem.defocus = df0
            restored.append("defocus")
        except Exception:
            notes.append("could not restore defocus")
            not_restored.append("defocus")
    if i0 is not None:
        try:
            m.optics.intensity = i0
            restored.append("intensity")
        except Exception:
            notes.append("could not restore intensity")
            not_restored.append("intensity")
    if mag0 is not None:
        try:
            m.optics.magnification.value = mag0
            restored.append("magnification")
        except Exception:
            notes.append("could not restore magnification")
            not_restored.append("magnification")

    if px is None or len(tiles) < 2:
        return {"positions_nm": [], "error": "no usable tiles", "notes": notes, "n_images": _N_GRABS[0],
                "restored": ", ".join(restored), "not_restored": ", ".join(not_restored),
                "seconds": time.time() - t0}
    t1 = time.time()
    res = _analyse(tiles, px, n, x0, y0, size_nm, aspect, x_cal, defocus_below_focus_um, cal_below_focus_um,
                   notes, debug)
    timings["analysis_s"] = round(time.time() - t1, 2)
    res["seconds"] = time.time() - t0
    res["timings"] = timings
    res["n_images"] = _N_GRABS[0]
    res["notes"] = notes
    res["restored"] = ", ".join(restored)
    res["not_restored"] = (", ".join(not_restored) if not_restored
                           else "none (beam tilt/shift, apertures, stage tilt never touched)")
    res["intensity_used"] = it_used
    res["lit_fraction"] = lit
    res["pixel_nm"] = px * 1e9
    res["field_of_view_nm"] = field_nm
    res["tile_step_nm"] = step_nm
    res["tile_step_from_measured_field"] = bool(step_auto and field_nm)
    res["focus_vertex_um_rel_start"] = focus_um
    res["working_defocus_um_rel_start"] = focus_um - defocus_below_focus_um
    res["under_focus_um"] = defocus_below_focus_um
    res["focus_measured"] = bool(focus_ok)
    res["l_max_nm"] = L_MAX
    res["neck_cut_blobs"] = int(_CUTS[0])
    res["non_convex_blobs_tested"] = int(_GATED[0])
    res["neck_rule"] = "blobs with solidity < %.2f cut at distance-transform necks deeper than %.1f px" % (SOL_SPLIT, NECK_H_PX)
    if debug:
        res["tiles"] = [(t["ij"], t["x"].astype(np.float32)) for t in tiles]
        res["px"] = px; res["x0y0"] = (x0, y0)
        res["x_cal"] = None if x_cal is None else x_cal.astype(np.float32)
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
    axes_ok = bool(np.hypot(*ux) > 0 and np.hypot(*uy) > 0)
    if axes_ok:
        B = np.vstack([ux / np.hypot(*ux), uy / np.hypot(*uy)])  # rows: camera (row, col) direction of stage +x, +y
    else:
        B = np.eye(2)
    U, _, Vt = np.linalg.svd(B)
    Rimg = U @ Vt  # stage vector -> image vector (row, col) is v_stage @ Rimg; inverse is the transpose

    dets_all = {}
    for k, t in enumerate(tiles):
        if k in linked:
            dets_all[k] = _detect(t["x"], px)

    # halo: slope of the apparent size against under-focus, measured on the start field (tile 0)
    halo = {"measured": False, "k_nm_per_um": None, "n_pairs": 0, "diff_nm": None,
            "rod_measured": False, "kW": None, "kL": None, "n_rod_pairs": 0}
    if x_cal is not None and 0 in dets_all:
        halo = _measure_halo(tiles[0]["x"], x_cal, dets_all[0], px, under_work, under_cal)
    if halo["measured"]:
        k_halo = float(halo["k_nm_per_um"])
    else:
        k_halo = K_FALLBACK
        notes.append("halo slope not measured (pairs %d); fallback %.1f nm/um used" % (halo["n_pairs"], K_FALLBACK))
    h = k_halo * under_work
    hw = hl = None   # rod slopes are reported only (see docstring); rods use the compact-blob halo h

    found = []
    edge = 10
    n_long = 0
    for k, t in enumerate(tiles):
        if k not in linked:
            continue
        for det in dets_all[k]:
            r, c = det[:2]
            ca = _classify(det[2], det[3], det[4], h, hw, hl)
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
    # merge duplicates from overlaps: keep the copy farthest from its tile edge
    found.sort(key=lambda f: -f[4])
    kept = []
    for f in found:
        if all(math.hypot(f[0] - g[0], f[1] - g[1]) > max(0.5 * max(f[2], g[2]), 12.0) for g in kept):
            kept.append(f)
    # window test: a candidate is returned when the interval of its size / aspect, given +-EDGE_PX pixels of mask
    # edge uncertainty on every measured width, overlaps the requested window (the measured value alone would
    # drop every object whose estimate falls a fraction of a pixel outside, although it is as likely to be inside)
    pos = []
    n_margin = 0
    m_nm = EDGE_PX * pxn
    for f in kept:
        vx, vy, eqd, a = f[:4]
        if abs(vx) > 3000 or abs(vy) > 3000:
            continue
        e_lo, e_hi, a_lo, a_hi = _interval(f[5], f[6], f[7], h, m_nm, hw, hl)
        if not (e_hi >= size_nm[0] and e_lo <= size_nm[1] and a_hi >= aspect[0] and a_lo <= aspect[1]):
            continue
        if not (size_nm[0] <= eqd <= size_nm[1] and aspect[0] <= a <= aspect[1]):
            n_margin += 1
        pos.append([x0 * 1e9 + vx, y0 * 1e9 + vy])
    inside = [f for f in kept if abs(f[0]) <= 3000 and abs(f[1]) <= 3000]
    share = len(pos) / max(len(inside), 1)
    eq = np.array([f[2] for f in inside]) if inside else np.zeros(0)
    asp_all = np.array([f[3] for f in inside]) if inside else np.zeros(0)
    compact_eq = eq[asp_all < 1.2] if eq.size else eq
    rod_eq = eq[asp_all >= 1.6] if eq.size else eq
    res = {"positions_nm": pos, "n_tiles": len(tiles), "n_tiles_linked": len(linked), "n_detected": len(kept),
           "n_returned": len(pos), "n_returned_only_by_edge_margin": n_margin, "edge_margin_px": EDGE_PX,
           "returned_share_of_detected": float(share),
           "image_to_stage": Rimg.T.tolist(), "links": len(eqs), "axes_measured": axes_ok,
           "stage_x_axis_deg_in_image": float(math.degrees(math.atan2(B[0, 1], B[0, 0]))) if axes_ok else None,
           "n_rejected_too_long": n_long,
           "rod_slopes_measured": bool(halo["rod_measured"]), "rod_pairs": int(halo["n_rod_pairs"]),
           "rod_k_width_nm_per_um": halo["kW"], "rod_k_length_nm_per_um": halo["kL"],
           "rod_slopes_used_for_sizing": False,
           "halo_measured": bool(halo["measured"]), "halo_k_nm_per_um": float(k_halo),
           "halo_nm_on_diameter": float(h), "halo_pairs": int(halo["n_pairs"]), "halo_diff_nm": halo["diff_nm"],
           "size_rule": "additive halo correction with the halo measured in the run (k from two under-focus values)",
           "eqd_hist_nm_0_10_20_30_40_60_80_120_inf": np.histogram(eq, bins=[0, 10, 20, 30, 40, 60, 80, 120, 1e9])[0].tolist(),
           "compact_eqd_hist_nm_0_10_20_30_40_50_60_80_120_inf":
               np.histogram(compact_eq, bins=[0, 10, 20, 30, 40, 50, 60, 80, 120, 1e9])[0].tolist(),
           "rod_eqd_hist_nm_0_10_20_30_40_50_60_80_120_inf":
               np.histogram(rod_eq, bins=[0, 10, 20, 30, 40, 50, 60, 80, 120, 1e9])[0].tolist(),
           "aspect_hist_0_1.2_1.6_2_3_5_inf": np.histogram(asp_all, bins=[0, 1.2, 1.6, 2, 3, 5, 1e9])[0].tolist()}
    flags = []
    if not halo["measured"]:
        flags.append("halo not measured: sizes use a fallback slope")
    if share < 0.08:
        flags.append("the requested class is only %.1f %% of the %d detected objects; neighbouring-class objects "
                     "(sized across the window edge) are likely to be among the returned positions"
                     % (100.0 * share, len(inside)))
    res["low_confidence"] = "; ".join(flags)
    if not axes_ok:
        res["error"] = "image axes could not be measured; positions use the identity matrix and are unreliable"
    if len(linked) < len(tiles):
        res["error_tiles"] = "%d of %d tiles could not be linked and were skipped" % (len(tiles) - len(linked), len(tiles))
    if debug:
        res["detections"] = [[x0 * 1e9 + f[0], y0 * 1e9 + f[1]] + [float(v) for v in f[2:]] for f in kept]
    return res
