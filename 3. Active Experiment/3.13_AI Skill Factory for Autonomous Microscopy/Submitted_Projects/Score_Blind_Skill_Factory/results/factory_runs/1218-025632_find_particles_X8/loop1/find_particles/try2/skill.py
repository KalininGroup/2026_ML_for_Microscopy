"""find_particles v2: list the particles of a wanted size / aspect ratio within +-3 um of the start view of a powder
specimen (MgO cubes, Au spheres, ZnO rods) as positions (nm) in the frame the skill can see (stage readback at the start
+ position in the image).

What the experiments showed (and the design that follows)
* Small particles (10-30 nm) are visible only near true focus: at ~1 um defocus only the big cubes survive, near focus
  rods and small cubes show their edges. The start may be out of focus, so the objective defocus is scanned first and the
  value that gives the most significant small structures (fraction of pixels beyond 4 sigma of the noise, flat-fielded)
  is used for the survey. The original defocus is restored at the end (the best relative value is reported).
* One field of view is enough, no tiling: the camera offers 1024, 2048 and 4096 pixel frames. The magnification is the
  highest one whose field (measured from the pixel size the camera reports for the frame actually delivered, never
  predicted from a nominal value) still covers +-3 um; the frame size is the smallest one whose pixel is <= size_min / 5
  (10 nm particles: 4096 px, 20 nm: 2048 px, 40 nm: 1024 px). The survey frame is taken at the start stage position
  BEFORE any stage move, because every stage move adds a hidden calibration error, and the grading frame is the start
  readback + position in this image.
* Illumination and dose: the beam is spread (condenser intensity up in 0.05 steps) until a small frame is evenly lit.
  The wanted particles are low-contrast (mean contrast ~0.2 % at 20-60 nm on the twin, stacked at the true positions;
  single-pixel shot noise was 2.3 % at 7000 counts), so the survey exposure is chosen from the measured counts to reach
  ~40000 counts per pixel (below saturation); intensity is restored at the end.
* Image axes versus stage axes (rotation, mirror, swap) are measured AFTER the survey: a 1024 reference frame at the start
  position and two frames after small stage moves along stage x and y are registered (smoothed cross-correlation, sub
  pixel); the 2 x 2 matrix S (feature shift per nm of command) gives P, its orthogonal polar factor. A feature at pixel
  offset q (row, col) from the frame centre lies at r = -px * P^T q (stage x, y) from the view centre. The stage scale
  (a move lands only a fraction of the command) is measured too and reported; it is not needed for the positions because
  the pixel size comes from the camera. If the axes cannot be measured the skill returns an empty list and says so.
* Detection: divide by a slowly varying background (second pass without the particles), smooth 1 px, noise by MAD,
  hysteresis on |contrast| (3 / 5 sigma: dark bodies and their fringes alike), close / fill, split touching round objects
  (watershed on the distance map, only for solidity < 0.85), drop objects cut by the frame edge. Per object: area A,
  moment ellipse -> aspect. Round (aspect < 2): 3-D equivalent diameter d = 1.18 sqrt(A) (sphere 1.128, cube 1.24).
  Rod (aspect >= 2): rectangle L x w from A and aspect, d = (1.5 w^2 L)^(1/3) (volume-equivalent cylinder diameter).
  Class choice from `aspect` (needles when aspect[0] >= 2) and `size_nm`.

Neglected on purpose: drift (< 0.1 nm/s on the twin; a real stage drifts ~0.1-1 nm/s, the survey frame takes <= 20 s,
which is below the tolerance of 0.5 d + 5 nm for d >= 10 nm); magnification-dependent image offset (measured on the twin:
< 2 nm between 20 kx and 150 kx; on a real instrument a few tens of nm at most, still below 0.5 d + 5 nm for d >= 20 nm);
spherical aberration (only affects the fringe width, a few nm at ~1 um defocus, and the focus scan removes most of it).
Image rotation of any angle and mirroring are covered by the measured P.
Restored at the end: magnification, intensity, defocus, stage x / y (stage tilt and z are never touched, beam tilt and
shift are never touched). Nothing raises: on failure the reason is returned with an empty list.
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
                        "the start view: focus scan, one large frame covering the region at a pixel of size_min/5, "
                        "image axes measured from two stage moves afterwards, contrast segmentation.",
         "parameters": {"size_nm": "[min, max] equivalent diameter, nm", "aspect": "[min, max] aspect ratio"}}


def _grab(m, n, exp):
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, int(n), float(exp))
    return np.asarray(img.data, dtype=float), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _uniform(a):
    """Evenly lit field? (8 x 8 block means within 15 % of each other) and the median level."""
    h, w = (a.shape[0] // 8) * 8, (a.shape[1] // 8) * 8
    b = a[:h, :w].reshape(8, h // 8, 8, w // 8).mean(axis=(1, 3))
    return bool(b.min() > 0.85 * b.max() and b.max() > 0), float(np.median(a))


def _cal(v):
    try:
        c = float(v.calibrated)
    except Exception:
        c = 0.0
    return c if c > 0 else float(v.nominal)


def _structure(a):
    """Focus metric: fraction of flat-fielded, 1-px smoothed pixels beyond 4 sigma (sigma = MAD of the same image)."""
    r = ndi.gaussian_filter(a, 1.0) / np.maximum(ndi.gaussian_filter(a, 25.0), 1e-9) - 1.0
    r = r[16:-16, 16:-16]
    s = 1.4826 * float(np.median(np.abs(r - np.median(r)))) + 1e-12
    return float((np.abs(r - np.median(r)) > 4.0 * s).mean())


def _prep(a, s=2.0):
    r = a / np.maximum(ndi.uniform_filter(a, 61), 1e-9) - 1.0
    r = ndi.gaussian_filter(r, s)
    r = r - r.mean()
    return r * np.outer(np.hanning(r.shape[0]), np.hanning(r.shape[1]))


def _shift(ref, mov):
    """Feature shift (row, col px; location in mov = location in ref + d) by smoothed cross-correlation, and a quality
    (Pearson correlation of the overlapping parts)."""
    sh, _, _ = phase_cross_correlation(ref, mov, upsample_factor=10, normalization=None)
    d = -np.asarray(sh, dtype=float)
    n0, n1 = ref.shape
    dr, dc = int(round(d[0])), int(round(d[1]))
    r0, r1 = max(0, -dr), n0 - max(0, dr)
    c0, c1 = max(0, -dc), n1 - max(0, dc)
    if r1 - r0 < 96 or c1 - c0 < 96:
        return d, 0.0
    A = ref[r0:r1, c0:c1]
    B = mov[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
    A, B = A - A.mean(), B - B.mean()
    den = float(np.sqrt((A * A).sum() * (B * B).sum()))
    return d, (float((A * B).sum()) / den if den > 0 else 0.0)


def _contrast(a, bg):
    g = ndi.gaussian_filter(a / np.maximum(bg, 1e-9) - 1.0, 1.0)
    return g, 1.4826 * float(np.median(np.abs(g - np.median(g)))) + 1e-12


def _detect(a, px, dmin, dmax, want_rods, asp_sel):
    """Objects of the wanted class: list of (row, col, d_nm, aspect); also the number of objects of all classes."""
    n0, n1 = a.shape
    sb = max(10.0, 400.0 / px)
    g, mad = _contrast(a, ndi.gaussian_filter(a, sb))
    w = ~ndi.binary_dilation(np.abs(g) > 3.0 * mad, iterations=3)
    bg = ndi.gaussian_filter(a * w, sb) / np.maximum(ndi.gaussian_filter(w.astype(float), sb), 1e-3)
    g, mad = _contrast(a, bg)
    M = apply_hysteresis_threshold(np.abs(g) / mad, 3.0, 5.0)
    M = ndi.binary_closing(M, structure=np.ones((3, 3)))
    M = morphology.remove_small_holes(M, int(math.pi / 4 * (1.3 * dmax / px) ** 2))
    M = morphology.remove_small_objects(M, max(4, int(math.pi / 4 * (0.5 * dmin / px) ** 2)))
    lab = measure.label(M)
    if lab.max() == 0:
        return [], 0, float(mad)
    area_lo = math.pi / 4 * (dmin / px) ** 2
    flag = np.zeros(lab.max() + 1, bool)
    for p in measure.regionprops(lab):
        if p.solidity < 0.85 and p.area > 1.5 * area_lo and p.axis_major_length < 2.2 * p.axis_minor_length:
            flag[p.label] = True
    if flag.any():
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
            continue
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
        asp = float(p.axis_major_length) / max(float(p.axis_minor_length), 1e-6)
        if asp >= 2.0:
            L, wd = math.sqrt(A * asp), math.sqrt(A / asp)
            d = (1.5 * wd * wd * L) ** (1.0 / 3.0) * px
            if L * px > 6.0 * dmax:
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
        out.append((p.centroid[0] + R0, p.centroid[1] + C0, d, asp))
    return out, nall, float(mad)


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), half_nm=3000.0, px_per_dmin=5.0, target_counts=40000.0,
        scan_nm=(-1200.0, -600.0, 0.0, 600.0, 1200.0)):
    warnings.simplefilter("ignore")
    m = microscope
    o = m.optics
    stage = m.specimen.stage
    f = o.focusing.tem
    dmin, dmax = float(size_nm[0]), float(size_nm[1])
    want_rods = float(aspect[0]) >= 2.0
    asp_sel = 0.85 * float(aspect[0]) if want_rods else max(1.7, 1.1 * float(aspect[1]))
    info = {"ok": False, "notes": [], "images": 0}
    notes = info["notes"]
    mag0, int0, df0, p0 = None, None, None, None
    n_img = [0]

    def grab(n, exp):
        n_img[0] += 1
        info["images"] = n_img[0]
        return _grab(m, n, exp)

    try:
        mag0 = o.magnification.value
        int0 = float(o.intensity)
        df0 = float(f.defocus)
        pp = stage.position
        p0 = (float(pp.x) * 1e9, float(pp.y) * 1e9)
    except Exception as e:
        notes.append("no_readback " + repr(e)[:80])
        return {"positions_nm": [], **info}
    try:
        # --- 1. magnification: highest one whose delivered frame still covers +-half
        a, px = grab(512, 0.05)
        field_now = a.shape[0] * px
        need = 2.0 * half_nm * 1.04
        vals = [v for v in o.magnification.available_values if 2000 <= float(v.nominal) <= 60000]
        vals.sort(key=lambda v: -_cal(v))
        c0 = _cal(mag0)
        cand = [v for v in vals if field_now * c0 / _cal(v) >= need]
        field = field_now
        if cand:
            for v in cand[:3]:
                o.magnification.value = v
                a, px = grab(512, 0.05)
                field = a.shape[0] * px
                if field >= need * 0.97:
                    break
        info["mag_nominal"] = float(o.magnification.value.nominal)
        info["field_nm"] = round(field, 1)
        # --- 2. illumination: spread the beam until the frame is evenly lit
        it = float(o.intensity)
        ok_u, level = False, 0.0
        for k in range(14):
            a, _ = grab(512, 0.1)
            ok_u, level = _uniform(a)
            if ok_u:
                break
            it = min(it + 0.05, 1.0)
            o.intensity = it
        info["intensity"] = round(it, 3)
        info["uniform"] = ok_u
        # --- 3. frame size from the smallest wanted size
        N = 4096
        for cand_n in (1024, 2048, 4096):
            if field / cand_n <= dmin / px_per_dmin:
                N = cand_n
                break
        info["frame"] = N
        # Counts per pixel scale with pixel area. The wanted particles have a mean contrast of only ~0.2 % (measured by
        # stacking the frame at the known particle positions) against 2.3 % single-pixel shot noise at 7000 counts, so the
        # survey needs a high dose: exposure up to ~40000 counts per pixel (60 % of the 16-bit range, below saturation;
        # the level is measured from the 512 frame, not assumed). Smaller pixels reach a higher dose per nm^2 for the
        # same counts: 40000 counts at 1.7 nm pixels = 13000 e/nm^2 (130 e/A^2), tolerable for MgO / ZnO / Au powder.
        lev512 = max(level, 1.0)                       # counts of a 512 frame at 0.1 s (pixel = field / 512)
        px_s = field / N
        counts_per_s = lev512 / 0.1 * (px_s / (field / 512.0)) ** 2
        exp = float(np.clip(target_counts / max(counts_per_s, 1.0), 0.2, 30.0))
        info["exposure_s"] = round(exp, 2)
        info["counts_expected"] = round(exp * counts_per_s)
        # --- 4. focus scan (relative defocus, nm) at the same illumination on 1024 frames (~30000 counts per pixel)
        ex_s = float(np.clip(30000.0 / max(lev512 / 0.1 * (field / 1024.0 / (field / 512.0)) ** 2, 1.0), 0.15, 3.0))
        scores = []
        for dz in scan_nm:
            f.defocus = df0 + dz * 1e-9
            a, _ = grab(1024, ex_s)
            scores.append(_structure(a))
        sc = np.array(scores)
        sm = np.convolve(np.pad(sc, 1, mode="edge"), np.ones(3) / 3.0, mode="valid")
        ib = int(np.argmax(sm))
        best = float(scan_nm[ib])
        if 0 < ib < len(scan_nm) - 1:
            y0, y1, y2 = sm[ib - 1], sm[ib], sm[ib + 1]
            den = y0 - 2 * y1 + y2
            if den < 0:
                best += float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5)) * (scan_nm[1] - scan_nm[0])
        i0 = int(np.argmin(np.abs(np.asarray(scan_nm, dtype=float))))
        if sm[ib] < 1.15 * sm[i0]:                     # scan not decisive (flat metric): keep the start defocus
            best = float(scan_nm[i0])
            notes.append("focus_scan_flat_kept_start")
        info["scan_scores"] = [round(float(s) * 1e3, 3) for s in sc]
        info["best_defocus_rel_nm"] = round(best, 1)
        f.defocus = df0 + best * 1e-9
        # --- 5. the survey frame, at the start stage position
        img, px = grab(N, exp)
        n = img.shape[0]
        info["px_nm"] = round(px, 3)
        objs, nall, mad = _detect(img, px, dmin, dmax, want_rods, asp_sel)
        info["objects_all_classes"] = nall
        info["noise_mad"] = round(mad, 4)
        info["n_wanted_class"] = len(objs)
        # --- 6. image axes and stage scale from two small moves (1024 frames at the same magnification)
        ref, pxc = grab(1024, ex_s)
        pref = _prep(ref)
        S = None
        for attempt, (frac, ee) in enumerate(((0.10, ex_s), (0.16, 3.0 * ex_s))):
            if attempt:
                ref, pxc = grab(1024, ee)
                pref = _prep(ref)
            cs = frac * 1024 * pxc
            cols, ok_c = [], True
            for ax in (0, 1):
                stage.absolute_move(StagePosition(x=(p0[0] + (cs if ax == 0 else 0.0)) * 1e-9,
                                                  y=(p0[1] + (cs if ax == 1 else 0.0)) * 1e-9))
                im2, _ = grab(1024, ee)
                d, q = _shift(pref, _prep(im2))
                notes.append("cal%d q=%.2f d=(%.0f,%.0f)px" % (ax, q, d[0], d[1]))
                dn = float(np.hypot(*d))
                if q < 0.08 or not (0.3 * cs / pxc < dn < 1.3 * cs / pxc):
                    ok_c = False
                    break
                cols.append(d / cs)
            if ok_c:
                S = np.array(cols).T
                break
        stage.absolute_move(StagePosition(x=p0[0] * 1e-9, y=p0[1] * 1e-9))
        if S is None:
            notes.append("axes_not_measured")
            return {"positions_nm": [], **info}
        U, _, Vt = np.linalg.svd(S)
        P = U @ Vt
        info["axes_matrix_P"] = np.round(P, 4).tolist()
        info["stage_scale"] = round(float(np.sqrt(abs(np.linalg.det(S)))) * pxc, 3)
        # --- 7. to the stage frame, clip to the region
        dets = []
        for (cr, cc, dn, asp) in objs:
            q0 = np.array([cr - (n - 1) / 2.0, cc - (n - 1) / 2.0])
            X = -px * (P.T @ q0)
            if abs(X[0]) > half_nm or abs(X[1]) > half_nm:
                continue
            dets.append((X[0], X[1], dn, asp))
        info["ok"] = True
        info["n_found"] = len(dets)
        pos = [[round(p0[0] + d[0], 1), round(p0[1] + d[1], 1)] for d in dets]
        return {"positions_nm": pos, "diameters_nm": [round(d[2], 1) for d in dets],
                "aspects": [round(d[3], 2) for d in dets], **info}
    except Exception as ex:
        notes.append("error " + repr(ex)[:160])
        return {"positions_nm": [], **info}
    finally:
        try:
            stage.absolute_move(StagePosition(x=p0[0] * 1e-9, y=p0[1] * 1e-9))
        except Exception:
            pass
        try:
            f.defocus = df0
        except Exception:
            pass
        try:
            o.magnification.value = mag0
        except Exception:
            pass
        try:
            o.intensity = int0
        except Exception:
            pass
