"""find_particles: one wide field of view instead of tiles.

Physics / procedure
1. Why one image. The stage does not move exactly as commanded (gain 0.7-0.9, differing per axis and per seed), so a
   mosaic of many tiles accumulates position errors of several hundred nm. The camera takes 4096 x 4096 px frames.
   At the lowest magnification the field of view is about 8 um, which holds the whole +-3 um box in ONE frame at about
   2 nm/px, i.e. no stage moves are needed for the positions.
2. Illumination. At the start the beam is converged (small bright disc). The C2 intensity is moved away from the start
   value (spread beam: mass-thickness contrast, dark particles on a flat background). At the working magnification
   small test frames show how far the lit disc reaches: the smallest spreading whose disc lights eight points of the
   box (edge midpoints and diagonal points; only the extreme corners may stay dark) is used, because a smaller disc
   means more dose per area and the wanted particles (MgO cubes, ZnO rods) have a contrast of only a few tenths of a
   percent. The counts scale as exposure x pixel area, so the exposure is set from the measured brightness to reach a
   fixed count level (shot noise ~0.5 %).
3. Frame. The answer frame is: stage readout at the start + position in the image, with the centre of the start view as
   origin. The start view (start magnification) is registered into the wide frame (normalised cross-correlation of
   flat-fielded images, with a small search over the relative rotation of the two magnifications). This removes the
   magnification-dependent image offset (tens of nm on the twin). The wide frame is taken before any stage move, so
   the stage calibration error does not enter the positions.
4. Axes. The image axes are tied to the specimen axes by stage moves at the working magnification. Coarse: two 1 um
   moves (x, y) registered on the large structures (holes of the carbon film; particles are not resolved in a 1024 px
   frame of this field). Fine: a second full-resolution frame after a 1.5 um x move, registered on the particles
   (sub-pixel, 0.01 deg over 1 um). The x move fixes the specimen x direction; the y direction is perpendicular to it
   and only its sign (mirror or not) is taken from the y move. Reason: the stage y move is not orthogonal to the x move
   (a skew of 3-9 deg on the twin, reported as axes_skew_deg; a real stage has 0.1-0.5 deg), and the orthogonal part of
   the whole matrix would then be wrong by half the skew (up to 4 deg = 200 nm at the box edge). The stage gain per axis
   (0.7-0.9 on the twin) is reported but not used: positions use the camera pixel size, which is the value the camera
   reports; a calibration error of 1-2 % would shift the box edge by 30-60 nm and is not corrected here.
5. Detection. Flat-field (divide by a masked Gaussian background), smooth, hysteresis threshold of dark pixels against
   the robust noise, split touching particles by watershed on the distance map, take area and second moments of each
   object. Round objects: eqd = 1.08 x area-equivalent diameter (cube 1.10, sphere 1.00). Elongated objects: eqd of a
   cylinder (1.5 w^2 L)^(1/3). Objects must match the wanted size and aspect (tolerance 20-25 %).

Ignored on purpose (estimates for a real instrument): defocus of up to ~1 um changes the phase at the spatial
frequencies used here (>= 5 nm features) by pi*lambda*dz*k^2 = 0.04-0.25 rad, so no refocusing is done; Cs, drift
(< 0.05 nm/s) and noise are below a pixel for 2 nm pixels. Image rotation between magnifications is measured (start
view registration), the rotation between image and stage is measured (axis calibration at the working magnification).
Restored at the end: stage x/y back to the start, magnification and C2 intensity; beam tilt, beam / image shift, stage
tilt and focus are never touched.
"""
import math

import numpy as np
from scipy import ndimage as ndi
from scipy.signal.windows import tukey
from skimage.feature import match_template
from skimage.filters import apply_hysteresis_threshold
from skimage.measure import label, regionprops
from skimage.morphology import h_maxima
from skimage.registration import phase_cross_correlation
from skimage.segmentation import watershed
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "One wide 4096 px frame at the lowest magnification covers +-3 um; detect dark particles, "
                        "return those matching size_nm (equivalent diameter) and aspect.",
         "parameters": {"size_nm": "[min, max] equivalent diameter", "aspect": "[min, max] length/width"}}

HALF_BOX_NM = 3000.0
BIG_PX = 4096


def _grab(m, n, t):
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, int(n), float(t))
    return np.asarray(img.data, dtype=np.float32), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _binn(a, k):
    h, w = a.shape
    return a[:h // k * k, :w // k * k].reshape(h // k, k, w // k, k).mean(axis=(1, 3))


def _robust_sigma(x):
    return 1.4826 * float(np.median(np.abs(x - np.median(x)))) + 1e-12


def _flat(a, sigma, valid=None):
    """Relative contrast a / background - 1; the background ignores dark particles and the invalid area."""
    a = np.asarray(a, dtype=np.float32)
    w0 = np.ones_like(a) if valid is None else valid.astype(np.float32)
    bg = ndi.gaussian_filter(a * w0, sigma, mode="nearest") / np.maximum(ndi.gaussian_filter(w0, sigma, mode="nearest"), 1e-3)
    c = a / np.maximum(bg, 1e-6) - 1.0
    s = _robust_sigma(c[w0 > 0][::7])
    w = w0 * (ndi.gaussian_filter((c < -2.0 * s).astype(np.float32), 2.0) < 0.05)
    num = ndi.gaussian_filter(a * w, sigma, mode="nearest")
    den = ndi.gaussian_filter(w, sigma, mode="nearest")
    bg2 = np.where(den > 0.05, num / np.maximum(den, 1e-6), bg)
    return (a / np.maximum(bg2, 1e-6) - 1.0).astype(np.float32)


def _prep(a):
    """Registration image: soft map of the clearly dark blobs (particles)."""
    c = _flat(a, 25.0)
    sm = ndi.gaussian_filter(c, 1.0)
    s = _robust_sigma(sm)
    p = np.clip(-sm / s - 2.0, 0.0, 8.0)
    return ndi.gaussian_filter(p, 1.5)


def _reg(ref, mov):
    """Shift (sx, sy) in px such that a feature at x in `mov` is at x + shift in `ref`, and a correlation score."""
    w = np.outer(tukey(ref.shape[0], 0.3), tukey(ref.shape[1], 0.3))
    a = (ref - ref.mean()) * w
    b = (mov - mov.mean()) * w
    try:
        d, _, _ = phase_cross_correlation(a, b, upsample_factor=20, normalization=None)
    except Exception:
        return (0.0, 0.0), 0.0
    dy, dx = float(d[0]), float(d[1])
    iy, ix = int(round(dy)), int(round(dx))
    aa = a[max(0, iy):a.shape[0] + min(0, iy), max(0, ix):a.shape[1] + min(0, ix)]
    bb = b[max(0, -iy):b.shape[0] + min(0, -iy), max(0, -ix):b.shape[1] + min(0, -ix)]
    if aa.size < 400 or bb.shape != aa.shape:
        return (dx, dy), 0.0
    den = math.sqrt(float((aa ** 2).sum() * (bb ** 2).sum())) + 1e-12
    return (dx, dy), float((aa * bb).sum() / den)


def _lowprep(a, s1=6.0, s2=60.0):
    """Registration image for frames whose pixels are too coarse to show particles: band-passed relative contrast of
    the large structures (holes in the carbon film, thickness steps)."""
    a = np.asarray(a, dtype=np.float32)
    bg = ndi.gaussian_filter(a, s2, mode="nearest")
    c = a / np.maximum(bg, 1e-6) - 1.0
    return ndi.gaussian_filter(c, s1) - ndi.gaussian_filter(c, s2)


def _axes(ref_img, cal_imgs, S, pb):
    """Stage nm -> image px matrix from two stage moves of S nm (x, then y) registered against ref_img."""
    ref = _lowprep(ref_img)[128:896, 128:896]
    shs = []
    for ci in cal_imgs:
        shs.append(_reg(ref, _lowprep(ci)[128:896, 128:896]))
    Sg = np.array([shs[0][0], shs[1][0]]).T
    return Sg / S, [shs[0][1], shs[1][1]], Sg


def _start_offset(big, pix, lit, s0, p_s0):
    """Position (col, row, in full-frame px) of the centre of the start view in the wide frame, the score and the
    relative rotation (deg) of the two magnifications."""
    b4 = _binn(big, 4)
    pb = pix * 4.0
    nz = int(round(1024 * p_s0 / pb))
    s0z = ndi.gaussian_filter(ndi.zoom(_flat(s0, 40.0), nz / 1024.0, order=1), 0.8)
    ref = ndi.gaussian_filter(_flat(b4, 20.0, _binn(lit.astype(np.float32), 4) > 0.99), 0.8)
    c0 = ref.shape[0] // 2
    hs = int(min(256, ref.shape[0] // 2 - 8))
    refc = ref[c0 - hs:c0 + hs, c0 - hs:c0 + hs]
    tsz = int(min(nz - 12, 2 * hs - 120))
    h0 = (nz - tsz) // 2
    best = None
    for ang in [0.0, -1.0, 1.0, -2.0, 2.0, -3.0, 3.0, -4.5, 4.5, -6.0, 6.0, -8.0, 8.0]:
        rot = ndi.rotate(s0z, ang, reshape=False, order=1, mode="nearest") if ang else s0z
        cc = match_template(refc, rot[h0:h0 + tsz, h0:h0 + tsz], pad_input=False)
        k = np.unravel_index(int(np.argmax(cc)), cc.shape)
        if best is None or cc[k] > best[0]:
            best = (float(cc[k]), ang, cc, k)
    score, ang, cc, (ky, kx) = best

    def parab(vm, v0, vp):
        d = vm - 2 * v0 + vp
        return 0.0 if abs(d) < 1e-12 else 0.5 * (vm - vp) / d

    dy = parab(cc[ky - 1, kx], cc[ky, kx], cc[ky + 1, kx]) if 0 < ky < cc.shape[0] - 1 else 0.0
    dx = parab(cc[ky, kx - 1], cc[ky, kx], cc[ky, kx + 1]) if 0 < kx < cc.shape[1] - 1 else 0.0
    cy_b = c0 - hs + ky + dy + (tsz - 1) / 2.0
    cx_b = c0 - hs + kx + dx + (tsz - 1) / 2.0
    return np.array([cx_b * 4.0 + 1.5, cy_b * 4.0 + 1.5]), score, ang


def _orient(Sg):
    """Image px -> specimen directions from the two calibration moves (columns of Sg: image shift for a stage x move
    and for a stage y move). The x move fixes the specimen x direction. The y direction is perpendicular to it, with
    the sign (mirror or not) taken from the y move. Reason: the y move of the stage is not orthogonal to the x move
    (a skew of several degrees, measured and reported), so the orthogonal part of the whole matrix would be wrong by
    half of the skew; the specimen frame is orthogonal by construction."""
    a = Sg[:, 0] / (np.hypot(*Sg[:, 0]) + 1e-12)
    b = np.array([-a[1], a[0]])
    if float(b @ Sg[:, 1]) < 0:
        b = -b
    return np.array([a, b])


def _eqd_aspect(major, minor, area, pix):
    L = major / 1.1547 * pix
    w = max(minor / 1.1547 * pix, 1e-6)
    asp = max(L / w, 1.0)
    d_area = math.sqrt(4.0 * area * pix * pix / math.pi)
    if asp < 2.0:
        return 1.08 * d_area, asp
    return (1.5 * w * w * L) ** (1.0 / 3.0), asp


def _detect(a, pix, lo, valid, k_hi=4.5, k_lo=2.5):
    """Dark objects on a flat background -> list of (cy, cx, area, major, minor, depth) in px of `a`.
    The image is smoothed at the scale of the smallest wanted object (0.2 x its diameter): faint particles (a few
    tenths of a percent contrast against ~1 % pixel noise) are only visible after averaging over their area."""
    c = _flat(a, 60.0, valid)
    sig = _robust_sigma(c[valid][::5])
    s_px = float(np.clip(0.2 * lo / pix, 0.8, 4.0))
    sm = ndi.gaussian_filter(c, s_px)
    sig_s = _robust_sigma(sm[valid][::5])
    mask = apply_hysteresis_threshold(-sm, k_lo * sig_s, k_hi * sig_s) & valid
    min_px = max(6, int(0.3 * math.pi * (0.5 * lo / pix) ** 2))
    if not mask.any():
        return [], sig
    mask = ndi.binary_opening(mask, structure=np.ones((2, 2)))
    dist = ndi.gaussian_filter(ndi.distance_transform_edt(mask).astype(np.float32), 0.7)
    markers = label(h_maxima(dist, max(0.8, 0.1 * lo / pix)) & mask)
    lab = watershed(-dist, markers, mask=mask)
    miss = mask & (lab == 0)
    if miss.any():
        ex = label(miss)
        lab[miss] = ex[miss] + lab.max()
    out = []
    n0, n1 = a.shape
    for r in regionprops(lab):
        if r.area < min_px:
            continue
        r0, c0, r1, c1 = r.bbox
        if min(r0, c0, n0 - r1, n1 - c1) <= 1:
            continue
        cy, cx = r.centroid
        out.append((cy, cx, float(r.area), float(r.axis_major_length), float(r.axis_minor_length),
                    float(-sm[lab == r.label].min() / sig_s)))
    return out, sig


def _edge_ratio(a, p_nm, pix):
    """Brightness at eight points of the box (edge midpoints at p_nm, diagonal points at 0.8 p_nm, i.e. radius 1.13
    p_nm) relative to the centre of a small frame; returns the smallest of the eight and the centre level. The extreme
    corners (radius 1.41 p_nm, ~3 % of the box area) are allowed to be dark: they would cost three times the dose."""
    n = a.shape[0]
    c = n // 2
    cen = float(np.median(a[c - 8:c + 8, c - 8:c + 8])) + 1e-9
    pts = [(p_nm, 0.0), (-p_nm, 0.0), (0.0, p_nm), (0.0, -p_nm)] + [(sx * 0.8 * p_nm, sy * 0.8 * p_nm)
                                                                      for sx in (-1, 1) for sy in (-1, 1)]
    vals = []
    for (px, py) in pts:
        xx, yy = int(round(c + px / pix)), int(round(c + py / pix))
        xx, yy = min(max(xx, 5), n - 6), min(max(yy, 5), n - 6)
        vals.append(float(np.median(a[yy - 4:yy + 5, xx - 4:xx + 5])) / cen)
    return min(vals), cen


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
    inten0 = float(m.optics.intensity)
    n_img = 0
    result = {"positions_nm": []}
    try:
        # working magnification: the lowest one (widest field of view) the instrument offers
        mags = list(mag_ctl.available_values)
        mag_w = min(mags, key=lambda v: float(v.nominal))
        mag_ctl.value = mag_w
        log["magnification"] = float(mag_w.nominal)

        # 1. illumination: smallest spreading that lights the four corners of the box (+ margin) ---------------
        t_test = 0.05
        best = None
        cands = [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, -0.15, -0.25, -0.35]
        for di in cands:
            v = min(max(inten0 + di, 0.02), 0.98)
            m.optics.intensity = v
            a, p256 = _grab(m, 256, t_test)
            n_img += 1
            n_test = a.shape[0]
            ratio, cen = _edge_ratio(a, HALF_BOX_NM + 150.0, p256)
            if best is None or ratio > best[0] + 0.05 or (ratio > 0.6 and best[0] <= 0.6):
                best = (ratio, v, cen, p256, di)
            if ratio > 0.6:
                best = (ratio, v, cen, p256, di)
                break
        ratio, v_i, cen256, p256, di = best
        m.optics.intensity = v_i
        log["intensity"] = v_i
        log["intensity_step"] = di
        log["edge_ratio"] = round(float(ratio), 3)
        # counts scale as exposure x pixel area: choose the exposure for ~45000 counts at the centre (the faint
        # particles have a contrast of a few tenths of a percent; the shot noise must be below that after averaging)
        target = 45000.0
        pix_big_nom = p256 * n_test / BIG_PX
        t_big = float(np.clip(target * t_test / max(cen256 * (pix_big_nom / p256) ** 2, 1e-9), 1.0, 8.0))
        log["exposure_s"] = round(t_big, 3)

        # 2. the wide frame ---------------------------------------------------------------------------------
        big, pix = _grab(m, BIG_PX, t_big)
        n_img += 1
        log["pixel_nm"] = pix
        cx_big = (BIG_PX - 1) / 2.0
        lit = big > 0.5 * float(np.median(big[1800:2300, 1800:2300]))
        lit = ndi.binary_erosion(lit, structure=np.ones((3, 3)), iterations=int(40))
        # crop: box + margin around the frame centre (the start view is within ~100 nm of it)
        half_c = int(min(BIG_PX // 2 - 8, (HALF_BOX_NM + 450.0) / pix))
        sl = slice(BIG_PX // 2 - half_c, BIG_PX // 2 + half_c)
        crop = big[sl, sl]
        valid = lit[sl, sl]
        log["lit_fraction_in_crop"] = round(float(valid.mean()), 3)

        # 3. start view -> wide frame (offset of the start-view centre, relative rotation of the magnifications)
        mag_ctl.value = mag0
        m.optics.intensity = v_i
        s0, p_s0 = _grab(m, 1024, 0.5)
        n_img += 1
        start_px, score_s, ang_s = _start_offset(big, pix, lit, s0, p_s0)
        log["start_view_score"] = round(score_s, 3)
        log["start_view_rotation_deg"] = ang_s
        log["start_view_offset_px"] = [round(float(start_px[0] - cx_big), 2), round(float(start_px[1] - cx_big), 2)]
        if score_s < 0.2:
            start_px = np.array([cx_big, cx_big])
            log["start_view_failed"] = True

        # 4. axes at the working magnification. Coarse: two 1 um stage moves registered on the large structures (the
        #    holes of the carbon film; particles are not resolved in a 1024 px frame of the same field). Fine: a second
        #    full-resolution frame after a 1.5 um x move, registered on the particles; it fixes the orientation.
        mag_ctl.value = mag_w
        m.optics.intensity = v_i
        pb = pix * 4.0
        S = 1000.0
        t_cal = float(np.clip(t_big, 0.5, 3.0))
        cal = []
        for dv in ((S, 0.0), (0.0, S)):
            stage.absolute_move(StagePosition(x=(x0n + dv[0]) * 1e-9, y=(y0n + dv[1]) * 1e-9))
            ci, pc = _grab(m, 1024, t_cal)
            n_img += 1
            cal.append(ci)
        A, sc_ax, Sg = _axes(_binn(big, 4), cal, S, pb)
        log["axes_scores"] = [round(float(v_), 3) for v_ in sc_ax]
        Sg = np.array(Sg)
        log["x_axis_source"] = "holes"
        try:
            stage.absolute_move(StagePosition(x=(x0n + 1.5 * S) * 1e-9, y=y0n * 1e-9))
            big2, _p2 = _grab(m, BIG_PX, t_big)
            n_img += 1
            sh_f, sc_f = _reg(_prep(_binn(big, 2)[512:1536, 512:1536]), _prep(_binn(big2, 2)[512:1536, 512:1536]))
            fine = np.array(sh_f) / 2.0 / 1.5                                 # image shift (binned-by-4 px) per 1 um
            log["fine_x_score"] = round(float(sc_f), 3)
            log["fine_x_shift_px"] = [round(float(v_), 2) for v_ in sh_f]
            if sc_f > 0.2 and np.hypot(*(fine - Sg[:, 0])) < 0.25 * np.hypot(*Sg[:, 0]) + 8.0:
                Sg[:, 0] = fine
                log["x_axis_source"] = "particles"
        except Exception as ex:
            log["fine_x_error"] = repr(ex)
        stage.absolute_move(StagePosition(x=p_start.x, y=p_start.y))
        mag_ok = all(0.3 < float(np.hypot(*Sg[:, i])) * pb / S < 1.7 for i in range(2))
        axes_ok = abs(np.linalg.det(Sg)) > 1e-9 and min(sc_ax) > 0.03 and mag_ok
        if not axes_ok:
            log["axes_failed"] = True
            return dict(result, **log)
        Q = _orient(Sg)                                                       # image px -> specimen direction
        log["stage_gain_per_axis"] = [round(float(np.hypot(*(Sg[:, i])) * pb / S), 4) for i in range(2)]
        cosang = float(Sg[:, 0] @ Sg[:, 1] / (np.hypot(*Sg[:, 0]) * np.hypot(*Sg[:, 1])))
        log["axes_skew_deg"] = round(float(math.degrees(math.asin(max(-1.0, min(1.0, cosang))))), 2)
        log["image_to_stage"] = [[round(float(v_), 4) for v_ in row] for row in Q]
        log["rotation_deg"] = round(float(math.degrees(math.atan2(Q[1, 0], Q[0, 0]))), 2)
        log["det_Q"] = round(float(np.linalg.det(Q)), 2)

        # 5. detection and classification -------------------------------------------------------------------
        objs, sig = _detect(crop, pix, max(lo * 0.8, 3.0), valid)
        log["noise_sigma"] = round(float(sig), 4)
        out = []
        n_det = 0
        origin = np.array([BIG_PX // 2 - half_c, BIG_PX // 2 - half_c], dtype=float)
        for (cy, cx, area, major, minor, depth) in objs:
            n_det += 1
            eqd, asp = _eqd_aspect(major, minor, area, pix)
            if not (lo <= eqd <= hi):
                continue
            if not (amin * 0.8 <= asp <= amax * 1.25):
                continue
            full = np.array([cx + origin[1], cy + origin[0]])
            off = Q @ ((full - start_px) * pix)
            if abs(off[0]) > HALF_BOX_NM or abs(off[1]) > HALF_BOX_NM:
                continue
            out.append([float(x0n + off[0]), float(y0n + off[1])])
        result = {"positions_nm": out}
        log["n_detected"] = n_det
        log["n_returned"] = len(out)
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
