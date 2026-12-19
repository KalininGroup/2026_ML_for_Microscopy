"""find_particles v1: list the particles of a given size / aspect ratio within +-3 um of the start view of a powder
specimen (MgO cubes, Au spheres, ZnO rods), as positions (nm) in the frame the skill can see (stage readback at the
start + position in the image).

Physics and procedure
1. Pixel size from the magnification. A particle needs about 6 pixels across to be seen and measured, so the
   magnification is chosen from the smallest wanted size (pixel ~ size_min / 6, from the pixel size the camera reports
   at the start magnification and the calibrated magnifications). The smallest wanted particles (10 nm) need ~1.7 nm
   pixels, a 1.7 um field: the 6 x 6 um region is tiled (overlap ~35 %); big particles (>= 40 nm) fit one field.
2. Illumination. The beam at the start is a focused spot; it is spread (condenser intensity up in 0.05 steps) until a
   small test frame is evenly lit over the field. The exposure follows from the measured counts (~5000 e/pixel, shot
   noise ~1.4 %), never beyond 4 s; intensity and magnification are restored at the end.
3. Axes and stage scale are measured, not assumed. After the first frame the stage is moved by 20 % of the field
   along x and then along y; the image shifts (phase correlation of flat-fielded frames) give the matrix S (pixels
   of feature shift per nm of stage command). Its orthogonal polar factor P says how image (row, col) axes are
   rotated / mirrored / swapped against the stage axes; its size is the stage scale (a stage move lands only a
   fraction of the command). A feature at pixel offset q from the centre of the start frame lies at r = -px P^T q from
   the view centre. Further tiles are placed closed-loop: the move for the next tile is computed from the measured
   position of the last tile and S, then the new tile is registered against the previous one (crop to the predicted
   overlap, phase correlation, quality = Pearson correlation of the overlap). If a registration fails the predicted
   shift is used and counted in the return value.
4. Detection per tile. Divide by the slowly varying background, smooth (1 px), robust noise (MAD), hysteresis on
   |contrast| (3 / 5 sigma: dark bodies and their Fresnel fringes alike), close and fill outlines up to the largest
   wanted size, split touching round objects (watershed on the distance transform, only objects with solidity < 0.85
   so rods stay whole). Objects touching the tile edge are dropped (cut particles have a wrong size), the other tiles
   see them whole. Per object: area A, moment ellipse -> aspect. Round (aspect < 2): 3-D equivalent diameter
   d = 1.18 sqrt(A) (sphere 1.128, cube 1.24: +-5 %). Rod (aspect >= 2): rectangle L x w from A and aspect,
   d = (1.5 w^2 L)^(1/3) (volume-equivalent diameter of a cylinder). The wanted class is chosen from `aspect`
   (needles when aspect[0] >= 2) and `size_nm`.
5. Merge. Detections of all tiles are put in one frame (chain of measured tile shifts), duplicates from the overlaps are
   merged (the detection farthest from its tile edge wins), and only positions within 3 um of the start view are
   returned.

Neglected on purpose (see return value): the defocus at the start (Fresnel fringes of ~1 um defocus are a few nm wide
here, and the dark body of a particle is independent of focus); the magnification-dependent image offset (measured on
the twin: < 2 nm between 20 kx and 150 kx, small against the tolerance of 0.5 d + 5 nm); drift (< 0.1 nm/s, a tile
takes ~3 s); image rotation is measured (P) rather than assumed. A real instrument with image rotation of any angle is
covered by P; the tile grid is laid out along the stage axes, so large rotation needs a little more overlap.
Restored at the end: magnification, intensity, stage x / y (stage tilt and z are never touched); the beam tilt and
shift are not touched. Nothing raises: on failure the best list found so far is returned together with the reason
(an empty list with ok False is returned when the axes could not be measured).
"""
import math
import warnings

import numpy as np
from scipy import ndimage as ndi
from skimage import feature, measure, morphology, segmentation
from skimage.filters import apply_hysteresis_threshold
from skimage.registration import phase_cross_correlation
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Find particles of a wanted size (nm, equivalent diameter) and aspect ratio within +-3 um of "
                        "the start view: magnification from the smallest wanted size, tiles registered against each "
                        "other with the stage axes and scale measured in situ, contrast segmentation, 3-D size "
                        "estimate per shape class.",
         "parameters": {"size_nm": "[min, max] equivalent diameter, nm", "aspect": "[min, max] aspect ratio"}}


def _grab(m, n, exp):
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, int(n), float(exp))
    return np.asarray(img.data, dtype=float), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _prep(a):
    """Flat-fielded, lightly smoothed contrast image (zero mean) for registration."""
    r = a / np.maximum(ndi.uniform_filter(a, 61), 1e-9) - 1.0
    r = ndi.gaussian_filter(r, 1.0)
    return r - r.mean()


def _win(a):
    return a * np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))


def _crops(ref, mov, d):
    """Overlapping crops of ref and mov for a feature shift d = (row, col): location in mov = location in ref + d."""
    n0, n1 = ref.shape
    dr, dc = int(round(d[0])), int(round(d[1]))
    r0, r1 = max(0, -dr), n0 - max(0, dr)
    c0, c1 = max(0, -dc), n1 - max(0, dc)
    if r1 - r0 < 96 or c1 - c0 < 96:
        return None, None
    return ref[r0:r1, c0:c1], mov[r0 + dr:r1 + dr, c0 + dc:c1 + dc]


def _pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum()) / den if den > 0 else 0.0


def _register(ref, mov, d_pred):
    """Feature shift d (row, col px; location in mov = location in ref + d) near d_pred, and its quality."""
    A, B = _crops(ref, mov, d_pred)
    if A is None:
        return None, 0.0
    sh, _, _ = phase_cross_correlation(_win(A), _win(B), upsample_factor=10)
    d = np.array([round(d_pred[0]), round(d_pred[1])], dtype=float) - np.asarray(sh, dtype=float)
    A2, B2 = _crops(ref, mov, d)
    if A2 is None:
        return None, 0.0
    return d, _pearson(ndi.gaussian_filter(A2, 1.0), ndi.gaussian_filter(B2, 1.0))


def _uniform(a):
    """Evenly lit field, corners included? (8 x 8 block means within 15 % of each other) and the median level. A beam
    edge inside the field would be a fixed feature that dominates the registration of the tiles."""
    h, w = (a.shape[0] // 8) * 8, (a.shape[1] // 8) * 8
    b = a[:h, :w].reshape(8, h // 8, 8, w // 8).mean(axis=(1, 3))
    return bool(b.min() > 0.85 * b.max() and b.max() > 0), float(np.median(a))


def _choose_mag(m, px_now, mag_now, px_target):
    """Available magnification whose predicted pixel size (calibrated magnification) is nearest the target."""
    vals = list(m.optics.magnification.available_values)

    def cal(v):
        try:
            c = float(v.calibrated)
        except Exception:
            c = 0.0
        return c if c > 0 else float(v.nominal)

    c0 = cal(mag_now)
    cand = [v for v in vals if 5000 <= float(v.nominal) <= 400000]
    return min(cand, key=lambda v: abs(math.log(px_now * c0 / cal(v) / px_target)))


def _contrast(a, bg):
    """Smoothed relative contrast image and its robust noise (MAD)."""
    g = ndi.gaussian_filter(a / np.maximum(bg, 1e-9) - 1.0, 1.0)
    return g, 1.4826 * float(np.median(np.abs(g - np.median(g)))) + 1e-12


def _detect(a, px, dmin, dmax, want_rods, asp_sel):
    """Objects of the wanted class in one tile: list of (row, col, d_nm, aspect, edge_px)."""
    n0, n1 = a.shape
    sb = max(10.0, 400.0 / px)
    g, mad = _contrast(a, ndi.gaussian_filter(a, sb))
    # second pass: the background without the particles (the dark particles pull a plain Gaussian background down
    # and leave positive halos of a few sigma around them)
    w = ~ndi.binary_dilation(np.abs(g) > 3.0 * mad, iterations=3)
    bg = ndi.gaussian_filter(a * w, sb) / np.maximum(ndi.gaussian_filter(w.astype(float), sb), 1e-3)
    g, mad = _contrast(a, bg)
    M = apply_hysteresis_threshold(np.abs(g) / mad, 3.0, 5.0)
    M = ndi.binary_closing(M, structure=np.ones((3, 3)))
    a_hole = int(math.pi / 4 * (1.3 * dmax / px) ** 2)
    M = morphology.remove_small_holes(M, a_hole)
    a_min = math.pi / 4 * (0.5 * dmin / px) ** 2
    M = morphology.remove_small_objects(M, max(4, int(a_min)))
    lab = measure.label(M)
    if lab.max() == 0:
        return [], 0.0, 0
    area_lo = math.pi / 4 * (dmin / px) ** 2
    flag = np.zeros(lab.max() + 1, bool)
    for p in measure.regionprops(lab):
        if p.solidity < 0.85 and p.area > 1.5 * area_lo and p.axis_major_length < 2.2 * p.axis_minor_length:
            flag[p.label] = True
    if flag.any():                                      # touching round particles: watershed on the distance map
        sub = flag[lab]
        dist = ndi.gaussian_filter(ndi.distance_transform_edt(sub), 1.0)
        pk = feature.peak_local_max(dist, min_distance=max(2, int(0.25 * dmin / px)), threshold_abs=0.25 * dmin / px,
                                    labels=np.where(sub, lab, 0), exclude_border=False)
        if len(pk):
            mk = np.zeros(lab.shape, int)
            mk[tuple(pk.T)] = np.arange(1, len(pk) + 1)
            ws = segmentation.watershed(-dist, mk, mask=sub)
            lab = np.where(sub & (ws > 0), ws + lab.max() + 1, lab)
            lab, _, _ = segmentation.relabel_sequential(lab)
    out, nall = [], 0
    ag = np.abs(g)
    for p0_ in measure.regionprops(lab):
        r0, c0, r1, c1 = p0_.bbox
        if r0 <= 2 or c0 <= 2 or r1 >= n0 - 2 or c1 >= n1 - 2:
            continue                                    # cut by the tile edge
        # the smoothing and the low threshold inflate the object: re-measure it at half of its own peak contrast
        # (the half-height contour of a blurred edge lies on the true edge)
        R0, C0, R1, C1 = max(0, r0 - 3), max(0, c0 - 3), min(n0, r1 + 3), min(n1, c1 + 3)
        own = lab[R0:R1, C0:C1] == p0_.label
        sub = ag[R0:R1, C0:C1]
        peak = float(np.percentile(sub[own], 90))
        ref = (sub > 0.5 * peak) & ndi.binary_dilation(own, iterations=2)
        l2, k2 = ndi.label(ref)
        if k2 == 0:
            continue
        if k2 > 1:
            ref = l2 == (1 + int(np.argmax(np.bincount(l2.ravel())[1:])))
        ref = ndi.binary_fill_holes(ref)
        p = measure.regionprops(ref.astype(np.uint8))[0]
        A = float(p.area)
        if A < 4:
            continue
        mi = max(float(p.axis_minor_length), 1e-6)
        asp = float(p.axis_major_length) / mi
        if asp >= 2.0:
            L, w = math.sqrt(A * asp), math.sqrt(A / asp)
            d = (1.5 * w * w * L) ** (1.0 / 3.0) * px
            if L * px > 6.0 * dmax:                     # film edge / long line
                continue
        else:
            d = 1.18 * math.sqrt(A) * px
            if d > 3.0 * dmax:
                continue
        nall += 1
        if not (dmin <= d <= dmax):
            continue
        if want_rods:
            if asp < asp_sel:
                continue
        elif asp > asp_sel:
            continue
        cr, cc = p.centroid[0] + R0, p.centroid[1] + C0
        out.append((cr, cc, d, asp, min(cr, cc, n0 - 1 - cr, n1 - 1 - cc)))
    return out, float(mad), nall


def _polar(S):
    U, _, Vt = np.linalg.svd(S)
    return U @ Vt


def _move(stage, x_nm, y_nm):
    stage.absolute_move(StagePosition(x=float(x_nm) * 1e-9, y=float(y_nm) * 1e-9))


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), half_nm=3000.0, px_per_dmin=6.0, step_frac=0.65,
        cal_frac=0.2, size=1024, target_counts=5000.0):
    warnings.simplefilter("ignore")                     # skimage deprecation notes of the morphology helpers
    m = microscope
    o = m.optics
    stage = m.specimen.stage
    dmin, dmax = float(size_nm[0]), float(size_nm[1])
    want_rods = float(aspect[0]) >= 2.0
    asp_sel = 0.85 * float(aspect[0]) if want_rods else max(1.7, 1.1 * float(aspect[1]))
    info = {"ok": False, "notes": []}
    notes = info["notes"]
    mag0, int0, p0 = None, None, None
    dets, tiles = [], []
    try:
        mag0 = o.magnification.value
    except Exception:
        pass
    try:
        int0 = float(o.intensity)
    except Exception:
        pass
    try:
        pp = stage.position
        p0 = (float(pp.x) * 1e9, float(pp.y) * 1e9)
    except Exception as e:
        notes.append("no_stage_readback " + repr(e)[:80])
        return {"positions_nm": [], **info}
    try:
        # --- 1. magnification from the smallest wanted size
        a0, px0 = _grab(m, 256, 0.1)
        if mag0 is not None:
            try:
                new = _choose_mag(m, px0 * 256.0 / size, mag0, dmin / px_per_dmin)
                o.magnification.value = new
                info["mag_nominal"] = float(new.nominal)
            except Exception as e:
                notes.append("mag_error " + repr(e)[:80])
        # --- 2. illumination: spread the beam until the test frame is evenly lit; exposure from the counts
        it = float(o.intensity)
        level, ok_u = 0.0, False
        for k in range(10):
            a, px_t = _grab(m, 256, 0.2)
            ok_u, level = _uniform(a)
            if not ok_u:
                it = min(it + 0.05, 1.0)
            elif level / 16.0 > 4.0 * target_counts and it < 0.95 and k < 8:
                it = min(it + 0.03, 1.0)                # far brighter than needed: spread a little more (dose)
            else:
                break
            o.intensity = it
        info["intensity"] = round(it, 3)
        info["uniform"] = ok_u
        exp = float(np.clip(target_counts * 16.0 * 0.2 / max(level, 1.0), 0.2, 4.0))
        info["exposure_s"] = round(exp, 2)
        # --- tile grid (stage axes, nm), tile 0 = the start view
        img0, px = _grab(m, size, exp)
        n = img0.shape[0]
        info["px_nm"] = round(px, 3)
        field = n * px
        half = half_nm
        mm = 0 if 2 * half <= 0.98 * field else int(math.ceil((half - field / 2.0) / (step_frac * field)))
        e = (half - field / 2.0) / mm if mm > 0 else 0.0
        grid = []
        for j in range(-mm, mm + 1):
            ys = range(-mm, mm + 1) if (j + mm) % 2 == 0 else range(mm, -mm - 1, -1)
            for i in ys:
                if (i, j) != (0, 0):
                    grid.append((j * e, i * e))         # (stage x, stage y) displacement of the view centre, nm
        info["tiles_planned"] = len(grid) + 3
        prep0 = _prep(img0)
        # --- 3. axes and stage scale from two short moves, registered blind against tile 0
        S, P = None, None
        for frac in (cal_frac, 1.6 * cal_frac):
            cs = frac * field
            cols, preps, ims = [], [], []
            good = True
            for ax in (0, 1):
                _move(stage, p0[0] + (cs if ax == 0 else 0.0), p0[1] + (cs if ax == 1 else 0.0))
                img, _ = _grab(m, size, exp)
                pr = _prep(img)
                d, q = _register(prep0, pr, (0.0, 0.0))
                notes.append("cal%d q=%.2f" % (ax, q))
                if d is None or q < 0.08 or not (0.3 * cs / px < float(np.hypot(*d)) < 1.4 * cs / px):
                    good = False
                    break
                cols.append(d / cs)
                preps.append((pr, d))
                ims.append(img)
            if good:
                S = np.array(cols).T                    # (feature shift rows/cols) per nm of command, columns x, y
                P = _polar(S)
                break
        if S is None:
            _move(stage, p0[0], p0[1])
            notes.append("axes_not_measured")
            return {"positions_nm": [], **info}
        info["axes_matrix_P"] = np.round(P, 3).tolist()
        info["stage_scale"] = round(float(np.sqrt(abs(np.linalg.det(S)))) * px, 3)
        # tile 0 and the two calibration tiles
        tiles.append((img0, np.zeros(2)))
        for (pr, d), img in zip(preps, ims):
            tiles.append((img, d))
        done = [(np.zeros(2), prep0), (preps[0][1], preps[0][0]), (preps[1][1], preps[1][0])]   # (feature shift, prep)
        cmd = np.array([0.0, cs])                       # stage command (nm, relative to p0) of the last tile
        d_cur = np.array(done[-1][0])
        nfail = 0
        todo = [np.array(T) for T in grid]
        # --- 4. the remaining tiles, closed loop. Flood fill: the next tile is always one that overlaps a tile that
        # was already measured, and it is registered against the nearest of those (never a jump over a gap).
        while todo:
            try:
                dts = [P @ T / px for T in todo]
                near = [min(float(np.hypot(*(dT - dr))) for dr, _ in done) for dT in dts]
                keys = [(round(nr / (0.05 * n)), float(np.hypot(*(dT - d_cur)))) for nr, dT in zip(near, dts)]
                k = min(range(len(todo)), key=lambda i: keys[i])
                T, d_T = todo.pop(k), dts[k]
                if near[k] < 0.12 * n:
                    continue                            # already covered by a measured tile
                dd = d_T - d_cur
                cmd = cmd + np.linalg.solve(S, dd)
                _move(stage, p0[0] + cmd[0], p0[1] + cmd[1])
                img, _ = _grab(m, size, exp)
                pr = _prep(img)
                refs = sorted(done, key=lambda t: float(np.hypot(*(d_T - t[0]))))[:3]
                d_new, qbest = None, 0.0
                for dr, pref in refs:
                    if float(np.hypot(*(d_T - dr))) > 0.8 * n:
                        continue
                    d_rel, q = _register(pref, pr, d_T - dr)
                    qbest = max(qbest, q)
                    if d_rel is not None and q >= 0.08 and float(np.hypot(*(d_rel - (d_T - dr)))) <= 0.35 * n:
                        d_new = dr + d_rel
                        break
                if d_new is None:
                    notes.append("reg_fail T=(%.0f,%.0f) q=%.2f pred=(%.0f,%.0f)" % (T[0], T[1], qbest, d_T[0], d_T[1]))
                    d_new = d_T
                    nfail += 1
                elif float(np.hypot(*dd)) > 0.2 * n:    # follow the stage scale
                    ratio = float(np.clip(((d_new - d_cur) @ dd) / (dd @ dd), 0.7, 1.3))
                    S = S * ratio ** 0.7
                d_cur = d_new
                done.append((d_new, pr))
                tiles.append((img, d_new.copy()))
            except Exception as ex:
                notes.append("tile_error " + repr(ex)[:80])
        info["registration_failures"] = nfail
        info["tiles"] = len(tiles)
        info["tile_shifts_px"] = [[round(float(t[1][0]), 1), round(float(t[1][1]), 1)] for t in tiles]
        # --- 5. detect, put in one frame, merge, clip to the region
        nall = 0
        mad = []
        for img, d in tiles:
            objs, mad_t, na = _detect(img, px, dmin, dmax, want_rods, asp_sel)
            mad.append(mad_t)
            nall += na
            for (cr, cc, dn, asp, edge) in objs:
                q0 = np.array([cr - (n - 1) / 2.0, cc - (n - 1) / 2.0]) - d
                X = -px * (P.T @ q0)
                dets.append((X[0], X[1], dn, asp, edge))
        info["objects_all_classes"] = nall
        info["noise_mad"] = round(float(np.median(mad)), 4)
        dets.sort(key=lambda t: -t[4])
        kept = []
        for (x, y, dn, asp, edge) in dets:
            if abs(x) > half_nm or abs(y) > half_nm:
                continue
            dup = False
            for (xk, yk, dk, _a, _e) in kept:
                if math.hypot(x - xk, y - yk) < 0.5 * min(dn, dk) + 1.5 * px:
                    dup = True
                    break
            if not dup:
                kept.append((x, y, dn, asp, edge))
        info["ok"] = True
        info["n_found"] = len(kept)
        info["median_diameter_nm"] = round(float(np.median([k[2] for k in kept])), 1) if kept else None
        pos = [[round(p0[0] + k[0], 1), round(p0[1] + k[1], 1)] for k in kept]
        return {"positions_nm": pos, "diameters_nm": [round(k[2], 1) for k in kept],
                "aspects": [round(k[3], 2) for k in kept], **info}
    except Exception as ex:
        notes.append("error " + repr(ex)[:160])
        pos = []
        return {"positions_nm": pos, **info}
    finally:
        try:
            _move(stage, p0[0], p0[1])
        except Exception:
            pass
        try:
            if mag0 is not None:
                o.magnification.value = mag0
        except Exception:
            pass
        try:
            if int0 is not None:
                o.intensity = int0
        except Exception:
            pass
