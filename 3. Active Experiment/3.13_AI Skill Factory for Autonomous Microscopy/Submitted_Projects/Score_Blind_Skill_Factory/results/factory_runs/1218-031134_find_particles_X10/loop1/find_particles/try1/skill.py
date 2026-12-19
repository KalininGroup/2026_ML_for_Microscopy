"""find_particles: tile a 6 x 6 um box with TEM images, stitch by registration, and list the particles that match a size
(volume-equivalent diameter) and aspect ratio.

Physics / procedure
1. Illumination. At the start the beam is converged (small bright disc). The C2 intensity is moved away from it in
   both directions (+-0.15) and the setting that lights the whole frame most strongly is used (spread beam, mass-
   thickness contrast: particles are dark on a flat background). The original intensity is restored at the end.
2. Magnification. The smallest wanted object sets the pixel size (smallest wanted object / 6 px, clipped to
   1.6-4.3 nm); among the magnifications the instrument offers, the one with the fewest tiles that is fine enough is
   used. Pixel sizes are the values the camera reports. Exposure grows as 1/pixel^2 to keep the counts per pixel.
3. Frame. The frame of the answer is the stage readout at the start plus the position in the image, with the centre
   of the start view as origin. The start view (start magnification) is registered against a view at the working
   magnification at the same stage position, which removes the magnification-dependent image offset.
4. Axes. Two small stage moves (a quarter of the field of view) give the 2 x 2 matrix between stage nm and image
   pixels. Its orthogonal part (rotation / mirror) turns image pixels into stage directions; its scale is the stage
   calibration factor (reported, not used for the answer: positions use the reported pixel size).
5. Tiles. A grid with 22 % or more overlap covers +-3 um (plus a small margin). Every tile is registered (phase
   correlation of flat-fielded, band-passed images) against the earlier overlapping tiles; the stage readout is only
   the prediction of where the overlap is, because the stage does not move exactly as commanded.
6. Detection per tile: flat-field (divide by a particle-masked Gaussian background), smooth, threshold dark pixels
   against the robust noise, split touching particles by watershed on the distance map, and take area and the
   second-moment axes of each object. Objects cut by the tile edge are dropped (the overlap shows them whole in a
   neighbour); duplicates from overlapping tiles are merged (the one farthest from its tile edge wins).
7. Size and aspect. Round objects (aspect < ~2): eqd = 1.08 * area-equivalent diameter (cube 1.10, sphere 1.00).
   Elongated objects: eqd of a cylinder = (1.5 w^2 L)^(1/3) from the moment width w and length L. The measured aspect
   is compared with the wanted range with a tolerance of 20-25 %.

Ignored on purpose (estimates for a real instrument): defocus of up to ~1 um changes the phase at the spatial
frequencies used here (>= 5 nm features) by pi*lambda*dz*k^2 = 0.04-0.25 rad, so no refocusing is done; Cs, drift and
specimen drift (< 0.05 nm/s expected after the stage settles) are below a pixel. Image rotation between the start
magnification and the working magnification is assumed to be the one the magnification record reports (it is read
and reported); it is not re-measured. The stage x/y is returned to the start position, and the magnification and the
C2 intensity are restored; beam tilt, beam shift, image shift, stage tilt and focus are never touched.
"""
import math

import numpy as np
from scipy import ndimage as ndi
from scipy.signal.windows import tukey
from skimage.feature import peak_local_max
from skimage.measure import label, regionprops
from skimage.morphology import h_maxima
from skimage.registration import phase_cross_correlation
from skimage.segmentation import watershed
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Tile +-3 um around the start view, stitch by registration, return the particles that match "
                        "size_nm (equivalent diameter) and aspect.",
         "parameters": {"size_nm": "[min, max] equivalent diameter", "aspect": "[min, max] length/width"}}

HALF_BOX_NM = 3000.0
MARGIN_NM = 100.0
_LAST = []  # DEBUG-HOOK


# ----------------------------------------------------------------------------------------------- image helpers
def _grab(m, n, t):
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, int(n), float(t))
    return np.asarray(img.data, dtype=np.float64), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _bin2(a):
    h, w = a.shape
    return a[:h // 2 * 2, :w // 2 * 2].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))


def _flat(a, sigma=40.0):
    """Relative contrast a / background - 1 with a background that ignores dark particles."""
    a = np.asarray(a, dtype=np.float64)
    bg = ndi.gaussian_filter(a, sigma, mode="nearest")
    c = a / np.maximum(bg, 1e-9) - 1.0
    s = 1.4826 * np.median(np.abs(c - np.median(c))) + 1e-12
    w = (ndi.gaussian_filter((c < -2.0 * s).astype(float), 2.0) < 0.05).astype(float)
    num = ndi.gaussian_filter(a * w, sigma, mode="nearest")
    den = ndi.gaussian_filter(w, sigma, mode="nearest")
    bg2 = np.where(den > 0.05, num / np.maximum(den, 1e-9), bg)
    return a / np.maximum(bg2, 1e-9) - 1.0


def _prep(a):
    """Registration image: soft map of the clearly dark blobs (particles); grain noise and film texture are cut off."""
    c = _flat(a)
    sm = ndi.gaussian_filter(c, 1.0)
    s = 1.4826 * np.median(np.abs(sm - np.median(sm))) + 1e-12
    p = np.clip(-sm / s - 2.5, 0.0, 8.0)
    return ndi.gaussian_filter(p, 1.5)


def _reg(ref, mov, pred):
    """Shift (sx, sy) in pixels, such that a feature at x in `mov` is at x + shift in `ref`, searched around the
    prediction `pred` = (sx, sy). Also returns a correlation score (0 = nothing found)."""
    sx0, sy0 = int(round(pred[0])), int(round(pred[1]))
    hr, wr = ref.shape
    hm, wm = mov.shape
    c0, c1 = max(0, -sx0), min(wm, wr - sx0)
    r0, r1 = max(0, -sy0), min(hm, hr - sy0)
    if c1 - c0 < 48 or r1 - r0 < 48:
        return (float(pred[0]), float(pred[1])), 0.0
    a = ref[r0 + sy0:r1 + sy0, c0 + sx0:c1 + sx0]
    b = mov[r0:r1, c0:c1]
    w = np.outer(tukey(a.shape[0], 0.3), tukey(a.shape[1], 0.3))
    a = (a - a.mean()) * w
    b = (b - b.mean()) * w
    try:
        d, _, _ = phase_cross_correlation(a, b, upsample_factor=10, normalization=None)
    except Exception:
        return (float(pred[0]), float(pred[1])), 0.0
    dy, dx = float(d[0]), float(d[1])
    # correlation score at the found shift
    iy, ix = int(round(dy)), int(round(dx))
    aa = a[max(0, iy):a.shape[0] + min(0, iy), max(0, ix):a.shape[1] + min(0, ix)]
    bb = b[max(0, -iy):b.shape[0] + min(0, -iy), max(0, -ix):b.shape[1] + min(0, -ix)]
    if aa.size < 400 or bb.shape != aa.shape:
        return (sx0 + dx, sy0 + dy), 0.0
    den = math.sqrt(float((aa ** 2).sum() * (bb ** 2).sum())) + 1e-12
    return (sx0 + dx, sy0 + dy), float((aa * bb).sum() / den)


def _resample(a, p, p_target):
    """Resample an image with pixel p (nm) to a pixel of about p_target (nm); returns (image, true new pixel)."""
    f = p / p_target
    n_out = max(8, int(round(a.shape[0] * f)))
    z = ndi.zoom(a, n_out / a.shape[0], order=1)
    return z, p * a.shape[0] / z.shape[0]


# ------------------------------------------------------------------------------------------------ detection
def _detect(img, pix, min_d_nm):
    """Dark objects on a flat background -> list of dicts (centre px, area px, major, minor, edge distance px)."""
    c = _flat(img)
    sig = 1.4826 * np.median(np.abs(c - np.median(c))) + 1e-12
    s_px = float(np.clip(0.25 * min_d_nm / pix, 0.8, 1.6))
    sm = ndi.gaussian_filter(c, s_px)
    sig_s = 1.4826 * np.median(np.abs(sm - np.median(sm))) + 1e-12
    mask = sm < -3.5 * sig_s
    mask = ndi.binary_opening(mask, structure=np.ones((2, 2))) if s_px > 1.0 else mask
    min_px = max(4, int(0.35 * math.pi * (0.5 * min_d_nm / pix) ** 2))
    lab0 = label(mask)
    if lab0.max() == 0:
        return [], sig
    dist = ndi.gaussian_filter(ndi.distance_transform_edt(mask), 0.7)
    hm = h_maxima(dist, 0.8)
    markers = label(hm & mask)
    lab = watershed(-dist, markers, mask=mask)
    # objects not reached by a marker keep their own label
    miss = mask & (lab == 0)
    if miss.any():
        extra = label(miss)
        lab[miss] = extra[miss] + lab.max()
    out = []
    n = img.shape[0]
    for r in regionprops(lab):
        if r.area < min_px:
            continue
        r0, c0, r1, c1 = r.bbox
        edge = min(r0, c0, n - r1, n - c1)
        if edge <= 1:
            continue
        cy, cx = r.centroid
        out.append({"x": cx, "y": cy, "area": float(r.area), "major": float(r.major_axis_length),
                    "minor": float(r.minor_axis_length), "edge": float(edge),
                    "depth": float(-sm[lab == r.label].min())})
    return out, sig


def _eqd_aspect(o, pix):
    """Equivalent diameter (volume-equivalent sphere, nm) and aspect of a detected object."""
    L = o["major"] / 1.1547 * pix
    w = max(o["minor"] / 1.1547 * pix, 1e-6)
    asp = max(L / w, 1.0)
    d_area = math.sqrt(4.0 * o["area"] * pix * pix / math.pi)
    if asp < 2.0:
        return 1.08 * d_area, asp
    return (1.5 * w * w * L) ** (1.0 / 3.0), asp


# --------------------------------------------------------------------------------------------------- run
def run(microscope, size_nm=(10.0, 30.0), aspect=(1.0, 1.6), **params):
    m = microscope
    log = {}
    lo, hi = float(size_nm[0]), float(size_nm[1])
    amin, amax = float(aspect[0]), float(aspect[1])
    stage = m.specimen.stage
    mag_ctl = m.optics.magnification
    p_start = stage.position
    x0n, y0n = p_start.x * 1e9, p_start.y * 1e9
    mag0 = mag_ctl.value
    inten0 = m.optics.intensity
    n_img = 0
    result = {"positions_nm": []}

    def goto(dx_nm, dy_nm):
        stage.absolute_move(StagePosition(x=(x0n + dx_nm) * 1e-9, y=(y0n + dy_nm) * 1e-9))

    try:
        # 1. illumination -------------------------------------------------------------------------------
        best, best_i = None, inten0
        for di in (0.15, -0.15, 0.3, -0.3):
            v = min(max(inten0 + di, 0.02), 0.98)
            m.optics.intensity = v
            a, _ = _grab(m, 256, 0.1)
            n_img += 1
            q = np.percentile(a, 99)
            lit = float((a > 0.5 * q).mean()) if q > 0 else 0.0
            ring = float(np.median(a[:32, :]) / max(np.median(a[112:144, 112:144]), 1e-9))
            if lit > 0.97 and ring > 0.6:
                if best is None or np.median(a) > best:
                    best, best_i = float(np.median(a)), v
                if di in (0.15, -0.15) and best is not None and di == -0.15:
                    break
        m.optics.intensity = best_i
        log["intensity"] = best_i
        log["illumination_found"] = best is not None

        # 2. start view and choice of magnification ------------------------------------------------------
        # (the twin, like a real camera, resolves small particles only with fine pixels: every image used for
        # registration is therefore a 1024 px image, binned 2 x 2 afterwards)
        s0raw, p_s0raw = _grab(m, 1024, 0.5)
        n_img += 1
        s0 = _bin2(s0raw)
        p_s0 = 2.0 * p_s0raw
        nom0 = float(mag0.calibrated) if mag0.calibrated else float(mag0.nominal)
        pix1024_start = p_s0raw
        target = float(np.clip(lo / 6.0, 1.6, 4.3))
        span = 2 * HALF_BOX_NM + 2 * MARGIN_NM
        cands = []
        for mg in list(mag_ctl.available_values):
            cal = float(mg.calibrated) if mg.calibrated else float(mg.nominal)
            if mg.nominal < 7000 or mg.nominal > 60000:
                continue
            pix = pix1024_start * nom0 / cal
            fov = pix * 1024.0
            n = max(2, int(math.ceil((span - fov) / (0.78 * fov))) + 1)
            cands.append((n, pix, mg))
        fine = [c for c in cands if c[1] <= target * 1.02] or [min(cands, key=lambda c: c[1])]
        nmin = min(c[0] for c in fine)
        n_t, pix_w, mag_w = max([c for c in fine if c[0] == nmin], key=lambda c: c[1])
        texp = float(np.clip(0.5 * (pix1024_start / pix_w) ** 2, 0.5, 1.5))
        mag_ctl.value = mag_w
        log["magnification"] = float(mag_w.nominal)
        log["tiles_per_axis"] = n_t
        log["exposure_s"] = texp

        # 3. tile grid. The first tile (nearest the centre) is followed by two short calibration moves (0.3 field of
        #    view, ~70 % overlap) that give the axes; then the first tile is tied to the start view.
        fov_t = pix_w * 1024.0
        half = max((span - fov_t) / 2.0, 0.2 * fov_t)
        offs = [float(v) for v in np.linspace(-half, half, n_t)]
        ix0 = min(range(n_t), key=lambda i: abs(offs[i]))
        rest = [(i, j) for j in range(n_t) for i in range(n_t) if (i, j) != (ix0, ix0)]
        rest.sort(key=lambda g: (math.hypot(offs[g[0]] - offs[ix0], offs[g[1]] - offs[ix0]), g[1], g[0]))
        order = [(ix0, ix0)] + rest
        tiles = []
        dets = []
        reg_scores = []
        min_d = max(lo * 0.8, 3.0)
        A = Q = None
        p_reg = 2.0 * pix_w

        def process(t):
            ds, _sig = _detect(t["img"], t["pix"], min_d)
            for o in ds:
                off = np.array([o["x"] - 511.5, o["y"] - 511.5]) * t["pix"]
                o["pos"] = t["pos"] + Q @ off
                o["pix"] = t["pix"]
                o["tile"] = (float(t["nom"][0]), float(t["nom"][1]))  # DEBUG-HOOK
                dets.append(o)
            t["img"] = None

        for k, (ix, iy) in enumerate(order):
            nom = np.array([offs[ix], offs[iy]])
            goto(nom[0], nom[1])
            img, p_img = _grab(m, 1024, texp)
            n_img += 1
            b = _bin2(img)
            t = {"nom": nom, "pos": None, "reg": _prep(b), "img": img, "pix": p_img}
            if k == 0:
                tiles.append(t)
                S = 0.3 * fov_t
                shs = []
                for dv in ((S, 0.0), (0.0, S)):
                    goto(nom[0] + dv[0], nom[1] + dv[1])
                    ci, _ = _grab(m, 1024, texp)
                    n_img += 1
                    shs.append(_reg(t["reg"], _prep(_bin2(ci)), (0.0, 0.0)))
                log["axes_scores"] = [round(shs[0][1], 3), round(shs[1][1], 3)]
                Sg = np.array([shs[0][0], shs[1][0]]).T
                if abs(np.linalg.det(Sg)) < 1e-6 or min(shs[0][1], shs[1][1]) < 0.15:
                    log["axes_failed"] = True
                    return dict(result, **log)
                A = Sg / S                                                # stage nm -> image px (cols, rows)
                U, sv, Vt = np.linalg.svd(np.linalg.inv(A))
                Q = U @ Vt                                                # image px -> stage direction (orthogonal)
                log["stage_scale"] = [round(float(v / p_reg), 4) for v in sv]
                log["image_to_stage"] = [[round(float(v), 4) for v in row] for row in Q]
                log["det_Q"] = round(float(np.linalg.det(Q)), 2)
                # first tile <-> start view (removes stage error and the magnification-dependent image offset)
                pc = max(p_s0, p_reg)
                S_z, pS = _resample(s0, p_s0, pc)
                T_z, pT = _resample(b, p_reg, pc)
                cS = np.array([(S_z.shape[1] - 1) / 2.0, (S_z.shape[0] - 1) / 2.0])
                cT = np.array([(T_z.shape[1] - 1) / 2.0, (T_z.shape[0] - 1) / 2.0])
                pred = (cS - cT) + (A @ nom) * (p_reg / pc)
                shift_st, sc_st = _reg(_prep(S_z), _prep(T_z), tuple(pred))
                d_px = np.array(shift_st) - (cS - cT)
                pos0 = Q @ d_px * 0.5 * (pS + pT)
                log["view_offset_score"] = round(sc_st, 3)
                if sc_st < 0.3:
                    # could not tie the tiles to the start view: fall back on the commanded stage position
                    pos0 = nom.copy()
                    log["start_registration_failed"] = True
                log["first_tile_pos_nm"] = [round(float(v), 1) for v in pos0]
                t["pos"] = pos0
                process(t)
                continue
            near = sorted(range(len(tiles)), key=lambda j: float(np.hypot(*(tiles[j]["nom"] - nom))))
            est = []
            for j in near[:3]:
                dn = nom - tiles[j]["nom"]
                if np.hypot(*dn) > 0.85 * fov_t and j != near[0]:
                    continue
                sh, sc = _reg(tiles[j]["reg"], t["reg"], tuple(A @ dn))
                reg_scores.append(round(sc, 2))
                if sc > 0.15:
                    est.append(tiles[j]["pos"] + Q @ np.array(sh) * p_reg)
                elif j == near[0]:
                    est.append(tiles[j]["pos"] + dn)
            t["pos"] = np.mean(est, axis=0) if est else tiles[near[0]]["pos"] + (nom - tiles[near[0]]["nom"])
            tiles.append(t)
            process(t)
        log["n_registrations"] = len(reg_scores)
        log["min_registration_score"] = float(min(reg_scores)) if reg_scores else None
        log["n_weak_registrations"] = int(sum(1 for v in reg_scores if v <= 0.15))

        # 5. merge duplicates, classify, filter ----------------------------------------------------------------------
        dets.sort(key=lambda o: -o["edge"])
        kept = []
        for o in dets:
            o["eqd"], o["asp"] = _eqd_aspect(o, o["pix"])
            dup = False
            for k in kept:
                r = max(4.0, 0.35 * min(o["eqd"], k["eqd"]))
                if abs(o["pos"][0] - k["pos"][0]) < r and abs(o["pos"][1] - k["pos"][1]) < r and \
                        math.hypot(*(o["pos"] - k["pos"])) < r:
                    dup = True
                    break
            if not dup:
                kept.append(o)
        _LAST[:] = kept  # DEBUG-HOOK
        out = []
        for o in kept:
            if abs(o["pos"][0]) > HALF_BOX_NM or abs(o["pos"][1]) > HALF_BOX_NM:
                continue
            if not (lo <= o["eqd"] <= hi):
                continue
            if not (amin * 0.8 <= o["asp"] <= amax * 1.25):
                continue
            out.append([float(x0n + o["pos"][0]), float(y0n + o["pos"][1])])
        result = {"positions_nm": out}
        log["n_detected"] = len(kept)
        log["n_returned"] = len(out)
        log["pixel_nm"] = pix_w
    except Exception as ex:                                                  # never stop on an exception
        log["error"] = repr(ex)
    finally:
        try:
            mag_ctl.value = mag0
            m.optics.intensity = inten0
            stage.absolute_move(StagePosition(x=p_start.x, y=p_start.y))
        except Exception as ex:
            log["restore_error"] = repr(ex)
    log["n_images"] = n_img
    return dict(result, **log)
