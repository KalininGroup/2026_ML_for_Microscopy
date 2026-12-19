"""find_particles: list the powder particles of a wanted size and aspect ratio within +-3 um of the start view.

Physics
- Bright-field TEM of a powder on a thin support. The default beam is a focused spot, so the beam is first spread
  (condenser intensity moved away from crossover) until it lights the whole camera uniformly (small test frames).
- Contrast is the image divided by its own smooth background (flat-field), so the beam gradient drops out. The noise
  is shot noise, so the exposure is set from the measured count rate (~50000 counts per pixel, 0.3-2 s).
- At the start focus (the specimen is ~1 um off focus) most particles show as OUTLINES (Fresnel fringes of both signs,
  weak interior contrast); a few strongly diffracting / heavy ones are dark blobs. Candidate blobs are therefore the
  filled-in regions of a strong band-pass response of either sign or of strong darkness. Touching blobs are split by
  a distance-transform criterion relative to the blob radius (a rod is not cut, a dumbbell is). The silhouette is then
  placed at the steepest gradient by a marker-controlled watershed (markers: eroded blob inside, far from all blobs
  outside), which does not depend on the sign or width of the fringes.
- Sizes: the wanted size is a volume-equivalent diameter. Round blobs (aspect < ~2): area-equivalent diameter, times
  up to 1.10 for square (cube-like) outlines (volume-equivalent sphere of a cube is 1.24 a, its face-on area
  equivalent is 1.13 a). Elongated blobs (rods): length L from the second moments of a rectangle, width d = area / L,
  cylinder volume-equivalent diameter (1.5 d^2 L)^(1/3).
- Aspect is major / minor axis from the second moments (limits widened a little for noise and blur).

Procedure (everything is measured, nothing is taken from the stage readout alone)
1. Spread the beam, take a reference frame R0 at the start magnification (this frame defines the position frame:
   its centre is the stage readout at the start) and two frames after small stage moves in x and y. The shifts of the
   image content give the 2x2 matrix between stage axes and image axes (rotation, mirror, the stage's scale error).
2. Choose the magnification so that the smallest wanted particle is ~5 pixels across (limited to 0.4x-2.5x the
   start magnification). Take a link frame L at the start position, register it against R0 by normalised cross-
   correlation (this removes any magnification-dependent image offset and the stage's repeatability error).
3. Tile the +-3 um square (plus a margin) with >= 30 % overlap, stage commands scaled by the measured stage matrix.
   Each tile is registered by cross-correlation (wide search, significance by z-score) against the tiles already
   placed, because stage moves are neither exact nor repeatable.
4. Detect in every tile, drop blobs that touch the tile border, map to the frame, merge duplicates from overlaps,
   keep those inside the +-3 um square whose size and aspect fit, and return their positions in nm.
5. Restore magnification, intensity and stage x, y (defocus, beam shift / tilt and stage tilt are never touched).

Ignored on purpose (with estimate): specimen drift during the ~40 s run (a real stage drifts ~0.1-1 nm/s after a
move: tiles are registered to each other so it appears as a small tile error, < 10 nm); the objective defocus is not
corrected (a first version of this skill did not try; the outline contrast above is the consequence); image rotation
between magnification steps (a few degrees on a real column; assumed equal to the one measured at the start
magnification: it would show up as large registration residuals, reported in the return value).

Notes for the next version (measured on the twin, development seeds 83 and 1):
- stage axes: image col/row are swapped with respect to stage x/y and rotated by ~5 deg; moves are ~20 % short
  (scale 0.77-0.82 for 750 nm) and not repeatable (10-20 nm); registration residuals of 100-400 nm per tile step.
- registration, the cross-magnification link and the tile chain work (z-scores 40-120); the weak point is detection:
  most 10-30 nm particles, and cubes (faint outline), are not found. Candidates for improvement: find the focus
  (contrast minimum) and check whether in-focus images give filled absorption contrast, a longer exposure, a
  smaller pixel for the smallest particles, matched-filter detection of the outline signature.
"""
import math

import numpy as np
from scipy import ndimage as ndi
from skimage import feature, measure, morphology, registration, segmentation, transform

SKILL = {
    "name": "find_particles",
    "task": "find_particles",
    "instrument": "TEM",
    "description": "Tile the +-3 um around the start view with flat-field bright-field images, register the tiles, "
                   "segment dark particles and return those matching size_nm (volume-equivalent diameter) and aspect.",
    "parameters": {"size_nm": "[min, max] equivalent diameter (nm)", "aspect": "[min, max] aspect ratio"},
}

HALF_REGION_NM = 3000.0
MARGIN_NM = 300.0


# ----------------------------------------------------------------------------------------------------------------
# camera / instrument helpers
# ----------------------------------------------------------------------------------------------------------------
def _acq(m, n, t):
    from autoscript_tem_microscope_client.enumerations import CameraType
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, int(n), float(t))
    return np.asarray(img.data, dtype=np.float64), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _stage_xy_nm(m):
    p = m.specimen.stage.position
    return np.array([p.x * 1e9, p.y * 1e9], dtype=float)


def _move_stage_nm(m, xy_nm):
    from autoscript_tem_microscope_client.structures import StagePosition
    m.specimen.stage.absolute_move(StagePosition(x=float(xy_nm[0]) * 1e-9, y=float(xy_nm[1]) * 1e-9))


def _lit_ok(img):
    """The whole frame is lit: darkest 1/16-block of the frame is not much darker than the brightest one."""
    n = img.shape[0]
    b = n // 16
    blocks = img[:b * 16, :b * 16].reshape(16, b, 16, b).mean(axis=(1, 3))
    return bool(blocks.max() > 0 and blocks.min() >= 0.45 * blocks.max())


def _spread_beam(m, i_start):
    """Condenser intensity at which the camera is uniformly lit (beam spread beyond the field of view)."""
    o = m.optics
    for di in (0.0, -0.08, -0.14, -0.20, -0.26, -0.32, 0.08, 0.14, 0.20, 0.26, 0.32):
        i = i_start + di
        if i < 0.02 or i > 0.98:
            continue
        o.intensity = i
        img, _ = _acq(m, 256, 0.1)
        if _lit_ok(img):
            return i, True, float(img.mean())
    o.intensity = i_start
    return i_start, False, 0.0


# ----------------------------------------------------------------------------------------------------------------
# image processing helpers
# ----------------------------------------------------------------------------------------------------------------
def _flat(img):
    """Relative contrast image / smooth background - 1 (dark particles negative)."""
    n = img.shape[0]
    b = 8 if n % 8 == 0 else 4
    small = img.reshape(n // b, b, n // b, b).mean(axis=(1, 3))
    bgs = ndi.median_filter(small, size=15, mode="nearest")
    bgs = ndi.gaussian_filter(bgs, 2.0, mode="nearest")
    bg = ndi.zoom(bgs, b, order=1)
    bg = np.maximum(bg, 1e-3 * max(float(np.abs(bg).max()), 1.0))
    return img / bg - 1.0


def _reg_image(img):
    c = _flat(img)
    c = ndi.gaussian_filter(c, 1.0)
    s = 1.4826 * float(np.median(np.abs(c - np.median(c)))) + 1e-9
    return np.clip(c, -8 * s, 8 * s).astype(np.float32)


def _window(shape):
    return np.outer(np.hanning(shape[0]), np.hanning(shape[1])).astype(np.float32)


Z_MIN = 9.0


def _xcorr(a, b, max_shift=None):
    """Content at q in a appears at q + d in b. Windowed, normalised FFT cross-correlation with a parabolic sub-pixel
    peak. Returns (d as (col, row) in px, peak value, z-score of the peak against the correlation floor)."""
    w = _window(a.shape)
    a = (a - a.mean()) * w
    b = (b - b.mean()) * w
    cc = np.fft.irfft2(np.conj(np.fft.rfft2(a)) * np.fft.rfft2(b), s=a.shape)
    cc = cc / (math.sqrt(float((a * a).sum() * (b * b).sum())) + 1e-12)
    h, wd = cc.shape
    ccs = np.fft.fftshift(cc)
    lim_r = int(max_shift if max_shift else h // 3)
    lim_c = int(max_shift if max_shift else wd // 3)
    sub = ccs[h // 2 - lim_r:h // 2 + lim_r + 1, wd // 2 - lim_c:wd // 2 + lim_c + 1]
    r, c = np.unravel_index(int(np.argmax(sub)), sub.shape)
    peak = float(sub[r, c])
    mask = np.ones(sub.shape, dtype=bool)
    mask[max(r - 6, 0):r + 7, max(c - 6, 0):c + 7] = False
    bg = sub[mask]
    z = (peak - float(bg.mean())) / (float(bg.std()) + 1e-12)
    dr = dc = 0.0
    if 0 < r < sub.shape[0] - 1:
        p, q, t = sub[r - 1, c], sub[r, c], sub[r + 1, c]
        den = p - 2 * q + t
        dr = 0.5 * (p - t) / den if abs(den) > 1e-12 else 0.0
    if 0 < c < sub.shape[1] - 1:
        p, q, t = sub[r, c - 1], sub[r, c], sub[r, c + 1]
        den = p - 2 * q + t
        dc = 0.5 * (p - t) / den if abs(den) > 1e-12 else 0.0
    return np.array([c - lim_c + dc, r - lim_r + dr], dtype=float), peak, float(z)


def _pair_shift(ra, rb, s_pred, radius_frac=0.4):
    """Content at q in a appears at q + s in b; s is searched within radius_frac * frame around s_pred (col, row, px).
    Normalised (by overlap area) cross-correlation of 2x2-binned frames over all lags with >= 12 % overlap, parabolic
    sub-pixel peak. Returns (s, z) or (None, z) when the peak is not significant."""
    n = ra.shape[0]
    f = 2
    a = ra.reshape(n // f, f, n // f, f).mean(axis=(1, 3))
    b = rb.reshape(n // f, f, n // f, f).mean(axis=(1, 3))
    m = a.shape[0]
    pad = 2 * m
    aa = np.zeros((pad, pad))
    bb = np.zeros((pad, pad))
    aa[:m, :m] = a - a.mean()
    bb[:m, :m] = b - b.mean()
    oo = np.zeros((pad, pad))
    oo[:m, :m] = 1.0
    cc = np.fft.irfft2(np.conj(np.fft.rfft2(aa)) * np.fft.rfft2(bb), s=(pad, pad))
    ov = np.fft.irfft2(np.conj(np.fft.rfft2(oo)) * np.fft.rfft2(oo), s=(pad, pad))
    ccn = cc / (np.maximum(ov, 1.0) * float(a.std() * b.std() + 1e-12))
    lag = np.fft.fftfreq(pad, d=1.0 / pad)                    # integer lags 0..m-1, -m..-1
    lr = lag[:, None] * np.ones((1, pad))
    lc = np.ones((pad, 1)) * lag[None, :]
    rad = radius_frac * m
    valid = (ov >= 0.12 * m * m) & (np.abs(lc - s_pred[0] / f) <= rad) & (np.abs(lr - s_pred[1] / f) <= rad)
    if valid.sum() < 50:
        return None, 0.0
    masked = np.where(valid, ccn, -1e9)
    pr, pc = np.unravel_index(int(np.argmax(masked)), masked.shape)
    peak = float(ccn[pr, pc])
    keep = valid.copy()
    for dr in range(-5, 6):
        for dc in range(-5, 6):
            keep[(pr + dr) % pad, (pc + dc) % pad] = False
    floor = ccn[keep]
    z = (peak - float(floor.mean())) / (float(floor.std()) + 1e-12)
    if z < Z_MIN:
        return None, float(z)
    dr_ = dc_ = 0.0
    p_, q_, t_ = ccn[(pr - 1) % pad, pc], ccn[pr, pc], ccn[(pr + 1) % pad, pc]
    den = p_ - 2 * q_ + t_
    if abs(den) > 1e-12:
        dr_ = float(np.clip(0.5 * (p_ - t_) / den, -1, 1))
    p_, q_, t_ = ccn[pr, (pc - 1) % pad], ccn[pr, pc], ccn[pr, (pc + 1) % pad]
    den = p_ - 2 * q_ + t_
    if abs(den) > 1e-12:
        dc_ = float(np.clip(0.5 * (p_ - t_) / den, -1, 1))
    return np.array([(lag[pc] + dc_) * f, (lag[pr] + dr_) * f], dtype=float), float(z)


def _subpixel_peak(cc):
    r, c = np.unravel_index(int(np.argmax(cc)), cc.shape)
    dr = dc = 0.0
    if 0 < r < cc.shape[0] - 1:
        a, b, d = cc[r - 1, c], cc[r, c], cc[r + 1, c]
        den = a - 2 * b + d
        dr = 0.5 * (a - d) / den if abs(den) > 1e-12 else 0.0
    if 0 < c < cc.shape[1] - 1:
        a, b, d = cc[r, c - 1], cc[r, c], cc[r, c + 1]
        den = a - 2 * b + d
        dc = 0.5 * (a - d) / den if abs(den) > 1e-12 else 0.0
    return r + dr, c + dc


def _rectangularity(coords):
    """Pixel count / area of the smallest enclosing rectangle (1 for a square, 0.785 for a disc)."""
    best = None
    for a in np.deg2rad(np.arange(0, 90, 6)):
        ca, sa = math.cos(a), math.sin(a)
        u = coords[:, 0] * ca + coords[:, 1] * sa
        v = -coords[:, 0] * sa + coords[:, 1] * ca
        w = (u.max() - u.min() + 1.0) * (v.max() - v.min() + 1.0)
        best = w if best is None else min(best, w)
    return min(1.0, len(coords) / best)


def _detect(img, px_nm, lo_nm):
    """Particles of one tile. At the start focus (about 1 um off) most particles show as outlines (Fresnel fringes of
    both signs) with little interior contrast, a few (Bragg-dark cubes, Au) as dark blobs. So: candidate blobs =
    filled-in regions of strong band-pass response (either sign) or of strong darkness; touching blobs are split by a
    distance-transform criterion; the outline is then placed at the steepest gradient by a marker-controlled
    watershed (inside marker: eroded blob, outside marker: far from every blob), which does not depend on the sign
    or width of the fringes. Returns a list of dicts (pixel centroid col,row and shape measures)."""
    n = img.shape[0]
    c = _flat(img)
    cs = ndi.gaussian_filter(c, 1.0)
    dd = cs - ndi.gaussian_filter(c, 3.0)
    sig_d = 1.4826 * float(np.median(np.abs(dd - np.median(dd)))) + 1e-9
    sig_c = 1.4826 * float(np.median(np.abs(cs - np.median(cs)))) + 1e-9
    cross = ndi.generate_binary_structure(2, 1)
    cand = (np.abs(dd) > 3.0 * sig_d) | (cs < -4.0 * sig_c)
    cand = ndi.binary_closing(cand, structure=cross)
    filled = ndi.binary_fill_holes(cand)
    filled = ndi.binary_opening(filled, structure=cross)
    area_lo = math.pi * (0.5 * lo_nm / px_nm) ** 2
    min_area = max(6.0, 0.2 * area_lo)
    lab, _ = ndi.label(filled)
    markers = np.zeros(lab.shape, dtype=int)
    nxt = 1
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None:
            continue
        mask = lab[sl] == i
        if mask.sum() < min_area:
            continue
        dist = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
        rmax = float(dist.max())
        parts = [mask]
        if rmax >= 3.0:
            ds = ndi.gaussian_filter(dist, 0.7)
            mk, nm = ndi.label(morphology.h_maxima(ds, 0.25 * rmax))
            if nm > 1:
                ws0 = segmentation.watershed(-ds, mk, mask=mask)
                parts = [ws0 == k for k in range(1, int(ws0.max()) + 1)]
        for part in parts:
            if part.sum() < min_area:
                continue
            er = ndi.binary_erosion(part, structure=cross, iterations=2)
            if er.sum() < 2:
                dp = ndi.distance_transform_edt(np.pad(part, 1))[1:-1, 1:-1]
                er = dp >= 0.8 * dp.max()
            sub = markers[sl]
            sub[er & (sub == 0) & part] = nxt
            nxt += 1
    bg_label = nxt
    markers[~ndi.binary_dilation(lab > 0, structure=cross, iterations=4)] = bg_label
    grad = ndi.gaussian_gradient_magnitude(c, 1.0)
    final = segmentation.watershed(grad, markers)
    final[final == bg_label] = 0
    dets = []
    for rp in measure.regionprops(final):
        area = float(rp.area)
        if area < min_area:
            continue
        minr, minc, maxr, maxc = rp.bbox
        edge = minr <= 1 or minc <= 1 or maxr >= n - 1 or maxc >= n - 1
        major = max(float(rp.axis_major_length), 1.0)
        minor = max(float(rp.axis_minor_length), 1.0)
        aspect = major / minor
        rect = _rectangularity(rp.coords) if (area >= 20 and aspect < 2.2) else 0.85
        d_area = 2.0 * math.sqrt(area / math.pi) * px_nm
        if aspect >= 2.2:
            length = major / 1.1547 * px_nm
            width = area * px_nm * px_nm / max(length, 1e-9)
            eq = (1.5 * width * width * length) ** (1.0 / 3.0)
        else:
            eq = d_area * (1.0 + 0.10 * float(np.clip((rect - 0.80) / 0.15, 0.0, 1.0)))
        dets.append({"col": float(rp.centroid[1]), "row": float(rp.centroid[0]), "eq": eq, "d_area": d_area,
                     "aspect": aspect, "rect": rect, "edge": bool(edge), "area_px": area})
    return dets, sig_d


# ----------------------------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------------------------
def _tile_centres(half_nm, fov_nm):
    """Centre offsets (nm) along one axis so that tiles of the given field of view cover [-half, half] with >= 25 %
    overlap."""
    reach = half_nm - 0.5 * fov_nm
    if reach <= 0:
        return [0.0]
    n = int(math.ceil(2 * reach / (0.70 * fov_nm))) + 1
    return [float(v) for v in np.linspace(-reach, reach, n)]


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), debug=False, **params):
    m = microscope
    info = {"ok": False, "positions_nm": [], "n_images": 0}
    o = m.optics
    mag0 = o.magnification.value
    i0 = float(o.intensity)
    p0 = _stage_xy_nm(m)
    try:
        _run(m, size_nm, aspect, bool(debug), info, p0, i0, mag0)
    except Exception as ex:                                  # never stop on an exception: report and restore
        info["error"] = repr(ex)
    try:
        o.magnification.value = mag0
        o.intensity = i0
        _move_stage_nm(m, p0)
        info["restored"] = ["magnification", "intensity", "stage x,y"]
    except Exception as ex:
        info["restore_error"] = repr(ex)
    info["n_found"] = len(info["positions_nm"])
    return info


def _run(m, size_nm, aspect, debug, info, p0, i0, mag0):
    o = m.optics
    lo, hi = float(size_nm[0]), float(size_nm[1])
    a_lo, a_hi = float(aspect[0]), float(aspect[1])
    n_img = 0

    # --- 1. beam spread, reference frame and stage <-> image axes -------------------------------------------------
    i1, lit, _ = _spread_beam(m, i0)
    info["intensity_start_mag"] = i1
    info["lit_start_mag"] = lit
    r0_raw, px0 = _acq(m, 512, 0.2)
    n_img += 1
    info["start_mean_counts"] = float(r0_raw.mean())
    r0 = _reg_image(r0_raw)
    fov0 = px0 * 512
    step = 0.25 * fov0
    shifts, rhos = [], []
    for d in ((step, 0.0), (0.0, step)):
        _move_stage_nm(m, p0 + np.array(d))
        im, _ = _acq(m, 512, 0.2)
        n_img += 1
        s, _, z = _xcorr(r0, _reg_image(im))
        shifts.append(s)
        rhos.append(z)
    info["axis_calibration_z"] = rhos
    if min(rhos) < Z_MIN:
        info["error"] = "stage axes could not be measured (no common features between frames)"
        info["n_images"] = n_img
        return
    mm = np.array([shifts[0] / step, shifts[1] / step]).T      # image px (col,row) per commanded stage nm
    u, sv, vt = np.linalg.svd(mm)
    orth = u @ vt
    info["stage_scale"] = float(np.mean(sv) * px0)             # real image shift / commanded stage move
    info["axes_matrix"] = [[float(v) for v in row] for row in orth]
    unit_a = -orth.T                                            # frame nm per image px, in units of pixel size
    kmat = px0 * orth.T @ mm                                    # frame nm per commanded stage nm

    # --- 2. magnification and link frame ------------------------------------------------------------------------
    nom0 = float(mag0.nominal)
    mags = [v for v in list(o.magnification.available_values) if 0.4 * nom0 <= float(v.nominal) <= 2.5 * nom0
            and float(v.nominal) >= 0.55 * nom0]
    px_t = lo / 5.0
    px1024_0 = 0.5 * px0
    mags.sort(key=lambda v: abs(math.log(px1024_0 * nom0 / float(v.nominal) / px_t)))
    chosen = None
    i_w = i1
    for v in mags[:4]:
        o.magnification.value = v
        cnt_w = 0.0
        i_w, lit_w, cnt_w = _spread_beam(m, i1)
        if lit_w:
            chosen = v
            break
    if chosen is None:
        info["error"] = "could not light the field at any candidate magnification"
        info["n_images"] = n_img
        return
    info["magnification"] = float(chosen.nominal)
    info["intensity_working_mag"] = i_w
    _move_stage_nm(m, p0)
    nt = 1024
    # shot noise sets the smallest detectable contrast: expose for ~50000 counts per pixel (the 256 px test frame is
    # a 4x4 sum of 1024 px pixels, taken for 0.1 s)
    rate = max(cnt_w / (16.0 * 0.1), 1.0)                    # counts per 1024-px pixel per second
    t_exp = float(np.clip(50000.0 / rate, 0.3, 2.0))
    info["exposure_s"] = t_exp
    link_raw, pxw_link = _acq(m, nt, t_exp)
    n_img += 1
    pxw = pxw_link
    info["px_nm"] = pxw
    fov = pxw * nt
    a_w = unit_a * pxw
    a_w_inv = np.linalg.inv(a_w)
    link = _reg_image(link_raw)

    # register the link frame against R0 on a common (coarser) pixel scale
    coarse = max(px0, pxw)
    r0c = transform.rescale(r0, px0 / coarse, order=1, anti_aliasing=True) if px0 < coarse else r0
    lkc = transform.rescale(link, pxw / coarse, order=1, anti_aliasing=True) if pxw < coarse else link
    a_c = unit_a * coarse
    c_link = p0.copy()
    xmag_z = 0.0
    big, small, small_is_link = (r0c, lkc, True) if r0c.shape[0] >= lkc.shape[0] else (lkc, r0c, False)
    if small.shape[0] >= 40:
        cc = feature.match_template(big, small)
        pr, pc = np.unravel_index(int(np.argmax(cc)), cc.shape)
        keep = np.ones(cc.shape, dtype=bool)
        keep[max(pr - 7, 0):pr + 8, max(pc - 7, 0):pc + 8] = False
        floor = cc[keep]
        xmag_z = float((cc.max() - floor.mean()) / (floor.std() + 1e-12))
        rr, cc_col = _subpixel_peak(cc)
        t_small = np.array([cc_col + 0.5 * (small.shape[1] - 1), rr + 0.5 * (small.shape[0] - 1)])
        c_big = np.array([0.5 * (big.shape[1] - 1), 0.5 * (big.shape[0] - 1)])
        if xmag_z >= 8.0:
            if small_is_link:                       # link frame inside R0
                c_link = p0 + a_c @ (t_small - c_big)
            else:                                   # R0 inside link frame
                c_link = p0 - a_c @ (t_small - c_big)
    xmag_rho = xmag_z
    info["xmag_z"] = xmag_z
    info["xmag_offset_nm"] = [float(v) for v in (c_link - p0)]

    # --- 3. tiles ------------------------------------------------------------------------------------------------
    half = HALF_REGION_NM + MARGIN_NM
    xs = _tile_centres(half, fov)
    ys = _tile_centres(half, fov)
    order = []
    for iy, yv in enumerate(ys):
        row = [(xv, yv) for xv in xs]
        order += row if iy % 2 == 0 else row[::-1]
    tiles = [{"cmd": p0.copy(), "c": c_link.copy(), "reg": link, "raw": link_raw, "z": 99.0, "link": True}]
    reg_log = []
    k_inv = np.linalg.inv(kmat)
    for off in order:
        if abs(off[0]) < 1e-6 and abs(off[1]) < 1e-6:
            continue                                # the link frame is already the centre tile
        cmd = p0 + k_inv @ np.array(off)            # command that moves the view by `off` (stage scale measured)
        _move_stage_nm(m, cmd)
        raw, _ = _acq(m, nt, t_exp)
        n_img += 1
        reg = _reg_image(raw)
        near = min(tiles, key=lambda t: float(np.linalg.norm(t["cmd"] - cmd)))
        c_pred = near["c"] + kmat @ (cmd - near["cmd"])
        ests, wts = [], []
        for t in tiles:
            s_pred = a_w_inv @ (t["c"] - c_pred)
            frac = max(0.0, 1 - abs(s_pred[0]) / nt) * max(0.0, 1 - abs(s_pred[1]) / nt)
            if frac < 0.15:
                continue
            s_ref, zq = _pair_shift(t["reg"], reg, s_pred)
            if s_ref is None:
                reg_log.append([float(frac), float(zq), None])
                continue
            ests.append(t["c"] - a_w @ s_ref)
            wts.append(min(zq, 40.0) * frac)
            reg_log.append([float(frac), float(zq), float(np.linalg.norm(a_w @ (s_ref - s_pred)))])
        if ests:
            c_k = np.average(np.array(ests), axis=0, weights=np.array(wts))
        else:
            c_k = c_pred
        tiles.append({"cmd": cmd, "c": c_k, "reg": reg, "raw": raw, "z": float(max(wts)) if wts else 0.0,
                      "link": False})
    info["n_tiles"] = len(tiles)
    info["registration_log"] = reg_log
    info["n_images"] = n_img

    # --- 4. detection, mosaic, selection ----------------------------------------------------------------------
    cand = []
    for t in tiles:
        dets, sig = _detect(t["raw"], pxw, lo)
        t["sigma"] = sig
        for d in dets:
            if d["edge"]:
                continue
            q = np.array([d["col"] - 0.5 * (nt - 1), d["row"] - 0.5 * (nt - 1)])
            x = t["c"] + a_w @ q
            d["x"], d["y"] = float(x[0]), float(x[1])
            d["centrality"] = float(np.max(np.abs(q)))
            cand.append(d)
    cand.sort(key=lambda d: d["centrality"])
    kept = []
    if cand:
        xy = np.array([[d["x"], d["y"]] for d in cand])
        taken = np.zeros(len(cand), dtype=bool)
        for i, d in enumerate(cand):
            if taken[i]:
                continue
            kept.append(d)
            dist = np.hypot(xy[:, 0] - xy[i, 0], xy[:, 1] - xy[i, 1])
            rad = np.maximum(0.5 * np.minimum(d["eq"], np.array([e["eq"] for e in cand])), 2.0 * pxw)
            taken |= dist < rad
    info["n_candidates"] = len(kept)
    info["noise_sigma"] = [float(t["sigma"]) for t in tiles]
    sel = []
    for d in kept:
        if abs(d["x"] - p0[0]) > HALF_REGION_NM or abs(d["y"] - p0[1]) > HALF_REGION_NM:
            continue
        if not (lo <= d["eq"] <= hi):
            continue
        if not (0.85 * a_lo <= d["aspect"] <= 1.2 * a_hi):
            continue
        sel.append(d)
    info["positions_nm"] = [[d["x"], d["y"]] for d in sel]
    info["ok"] = True
    if debug:
        info["debug_candidates"] = [{k: (v if not isinstance(v, bool) else v) for k, v in d.items()} for d in kept]
        info["debug_tiles"] = [{"c": [float(t["c"][0]), float(t["c"][1])], "cmd": [float(t["cmd"][0]), float(t["cmd"][1])]}
                               for t in tiles]
