"""find_particles: list the particles of a wanted size and aspect ratio within +-3 um of the start position.

Physics
- Particles (MgO cubes, Au spheres, ZnO rods) of a powder are imaged in bright-field TEM at the start magnification
  (about 3 um field at 20 kx).  Heavy / thick particles remove electrons, so they are DARK blobs on a flat bright
  background.  The beam must flood the whole field: at the start intensity the beam is converged to a disc that covers
  only part of the field, so the condenser intensity is stepped (crossing over to the spread-beam side) until the
  field is uniformly lit, and restored at the end.
- The stage readout is not exact and image axes may be rotated / mirrored w.r.t. the stage axes.  Two small stage
  moves (x and y) measured by image registration (FFT cross-correlation) give the 2x2 matrix G between stage
  displacement and feature shift in the image (rotation, mirroring and scale).  The pixel size reported by the camera
  gives the length scale inside a tile; G gives the orientation.
- The region (6 x 6 um) is covered by a grid of overlapping tiles.  Every tile is registered against the tiles already
  placed (the centre tile defines the frame = stage readout + position in the image), so stage calibration errors
  do not accumulate.  If registration is not trustworthy the commanded (readback) position is used and this is
  reported.
- Detection per tile: flat-field normalisation, small Gaussian smoothing, noise level from the median absolute
  deviation, threshold on dark pixels, watershed split of touching particles, then for each particle the area at half
  of its own peak contrast (an unbiased edge for a blurred object).  Size = equivalent diameter
  (circle of equal projected area, corrected in quadrature for the smoothing blur); for elongated objects (rods) the
  equivalent diameter of the volume of a cylinder d^2 L (L = major, d = minor axis) is used, which is how the
  equivalent diameter of a rod is defined.  Aspect = major / minor axis of the projected shape.
- What is ignored and why: specimen drift (a few 0.01 nm/s on the twin and a real column after settling, negligible
  against 3 nm pixels over ~30 s); defocus (particles are detected by amplitude contrast; defocus of ~1 um changes the
  edge by Fresnel fringes of ~ a few nm, below one pixel at 20 kx); beam-induced damage (dose is a few 10 e/A^2).
- The state that was changed (intensity, stage x/y) is restored; magnification, defocus, beam tilt/shift and apertures
  are never touched.
"""
import math

import numpy as np
from scipy import ndimage as ndi
from skimage import measure, segmentation, morphology
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Find particles of a given size range and aspect ratio within 3 um of the start position by "
                        "flooding the field, tiling with registered images, and blob detection.",
         "parameters": {"size_nm": "[min, max] equivalent diameter in nm", "aspect": "[min, max] length / width"}}


# ----------------------------------------------------------------------------------------------------------------------
# image helpers
# ----------------------------------------------------------------------------------------------------------------------
_COUNT = [0]


def _grab(m, n, t):
    _COUNT[0] += 1
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, int(n), float(t))
    return np.asarray(img.data, dtype=float), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _uniformity(a):
    """Dimmest 3 % of the field relative to the brightest 3 %: ~1 for a flooded field, ~0 for a converged disc."""
    g = ndi.gaussian_filter(a, max(1.0, a.shape[0] / 64.0))
    hi = float(np.percentile(g, 97))
    if hi <= 0:
        return 0.0, hi
    return float(np.percentile(g, 3) / hi), float(np.median(g))


def _flood(m, I0, log):
    """Step the condenser intensity (spread the beam) until the whole field is lit uniformly."""
    o = m.optics
    u0, _ = _uniformity(_grab(m, 128, 0.05)[0])
    log.append("uniformity at start intensity %.3f: %.2f" % (I0, u0))
    if u0 >= 0.85:
        return I0, u0
    for sign in (1.0, -1.0):
        for k in range(1, 11):
            I = I0 + sign * 0.05 * k
            if I < 0.02 or I > 0.98:
                break
            o.intensity = float(I)
            u, med = _uniformity(_grab(m, 128, 0.05)[0])
            log.append("I=%.3f uniformity %.2f median %.0f" % (I, u, med))
            if u >= 0.85:
                return float(I), u
    o.intensity = float(I0)
    return float(I0), u0


def _prep(a):
    """Flat-field normalised image r = a / background - 1 (dark particles negative)."""
    s = max(8.0, a.shape[0] / 12.0)
    w = np.ones_like(a)
    bg = None
    for _ in range(2):
        num = ndi.gaussian_filter(a * w, s)
        den = ndi.gaussian_filter(w, s) + 1e-9
        bg = num / den
        r = a / np.maximum(bg, 1e-9) - 1.0
        sig = 1.4826 * np.median(np.abs(r - np.median(r)))
        w = (np.abs(r) < 3.0 * sig).astype(float)
        w = ndi.binary_erosion(w > 0, iterations=1).astype(float)
    return r


def _xcorr_shift(A, B, max_shift=None):
    """Shift d (rows, cols) with B[x] ~ A[x - d]; returns (d, quality)."""
    def band(x):
        x = x - ndi.gaussian_filter(x, 12)
        x = ndi.gaussian_filter(x, 1.2)
        h = np.hanning(x.shape[0])[:, None] * np.hanning(x.shape[1])[None, :]
        return (x - x.mean()) * h
    a, b = band(A), band(B)
    Fa, Fb = np.fft.fft2(a), np.fft.fft2(b)
    cps = Fb * np.conj(Fa)
    cps /= np.abs(cps) ** 0.7 + 1e-12
    c = np.real(np.fft.ifft2(cps))
    c = ndi.gaussian_filter(c, 0.7, mode="wrap")
    H, W = c.shape
    if max_shift is not None:
        rr = np.fft.fftfreq(H, 1.0 / H)[:, None]
        cc = np.fft.fftfreq(W, 1.0 / W)[None, :]
        c = np.where((np.abs(rr) <= max_shift) & (np.abs(cc) <= max_shift), c, c.min())
    i = int(np.argmax(c))
    pr, pc = divmod(i, W)
    peak = c[pr, pc]
    mask = np.ones_like(c, dtype=bool)
    mask[max(0, pr - 3):pr + 4, max(0, pc - 3):pc + 4] = False
    mask[:3, :] = mask[:, :3] = True
    other = np.abs(c[mask])
    q = float((peak - np.median(c)) / (other.std() + 1e-12))

    def sub(vm, v0, vp):
        den = vm - 2 * v0 + vp
        return 0.0 if abs(den) < 1e-15 else 0.5 * (vm - vp) / den
    dr = sub(c[(pr - 1) % H, pc], peak, c[(pr + 1) % H, pc])
    dc = sub(c[pr, (pc - 1) % W], peak, c[pr, (pc + 1) % W])
    r = pr + dr
    cx = pc + dc
    if r > H / 2:
        r -= H
    if cx > W / 2:
        cx -= W
    return np.array([r, cx]), q


def _register(A, B, d_exp, margin=6):
    """Shift of B relative to A (rows, cols) near the expected shift d_exp, from the overlapping parts only."""
    H, W = A.shape
    dr, dc = int(round(d_exp[0])), int(round(d_exp[1]))
    if abs(dr) >= H - 60 or abs(dc) >= W - 60:
        return None, 0.0
    a0, a1 = max(0, dr), H + min(0, dr)
    b0, b1 = max(0, -dr), H + min(0, -dr)
    c0, c1 = max(0, dc), W + min(0, dc)
    e0, e1 = max(0, -dc), W + min(0, -dc)
    # A index x overlaps B index x + d  (B[x] = A[x - d]  ->  B[y] with y = x + d)
    Ao = A[b0:b1, e0:e1]
    Bo = B[a0:a1, c0:c1]
    h = min(Ao.shape[0], Bo.shape[0])
    w = min(Ao.shape[1], Bo.shape[1])
    if h < 80 or w < 80:
        return None, 0.0
    d_res, q = _xcorr_shift(Ao[:h, :w], Bo[:h, :w], max_shift=60)
    return np.array([dr, dc], float) + d_res, q


# ----------------------------------------------------------------------------------------------------------------------
# detection
# ----------------------------------------------------------------------------------------------------------------------
def _detect(a, px, lo_nm, k_sigma=4.0, smooth=1.0):
    """Dark particles of one tile.  Returns a list of dicts in pixel coordinates (row, col)."""
    r = _prep(a)
    g = ndi.gaussian_filter(r, smooth)
    sg = 1.4826 * np.median(np.abs(g - np.median(g)))
    mask0 = g < -k_sigma * sg
    mask0 = ndi.binary_opening(mask0, iterations=1) | (ndi.binary_dilation(mask0) & mask0)
    lab0 = measure.label(mask0)
    if lab0.max() == 0:
        return [], sg
    # markers: h-maxima of the smoothed distance transform of the dark mask (one marker per roundish particle,
    # touching particles give a neck and so two markers); flat-topped noisy large particles are not over-split
    dist = ndi.gaussian_filter(ndi.distance_transform_edt(mask0), 1.0)
    hm = morphology.h_maxima(dist, 0.8)
    markers = measure.label(hm & mask0)
    ws = segmentation.watershed(-dist, markers, mask=mask0)
    out = []
    H, W = a.shape
    for reg in measure.regionprops(ws, intensity_image=g):
        sl = reg.slice
        sub = (ws[sl] == reg.label)
        gv = g[sl]
        peak = gv[sub].min()
        half = sub & (gv < 0.5 * peak)
        lab = measure.label(half)
        if lab.max() == 0:
            continue
        if lab.max() > 1:
            sizes = np.bincount(lab.ravel())[1:]
            half = lab == (1 + int(np.argmax(sizes)))
        area = int(half.sum())
        if area < 3:
            continue
        rp = measure.regionprops(half.astype(np.uint8))[0]
        cy, cx = rp.centroid
        major, minor = max(rp.axis_major_length, 1e-3), max(rp.axis_minor_length, 1e-3)
        y0, x0 = sl[0].start, sl[1].start
        touch = (y0 + rp.bbox[0] <= 1 or x0 + rp.bbox[1] <= 1 or y0 + rp.bbox[2] >= H - 1 or x0 + rp.bbox[3] >= W - 1)
        out.append(dict(row=y0 + cy, col=x0 + cx, area=area, major=major, minor=minor, peak=float(-peak / sg),
                        touch=bool(touch)))
    return out, sg


def _measure(o, px, blur_px):
    """Equivalent diameter (nm) and aspect of a detection."""
    d_area = 2.0 * math.sqrt(o["area"] / math.pi)
    d_area = math.sqrt(max(d_area ** 2 - blur_px ** 2, (0.5 * d_area) ** 2))
    maj, mnr = o["major"], o["minor"]
    # quadrature removal of the smoothing blur from both axes
    mnr_c = math.sqrt(max(mnr ** 2 - blur_px ** 2, (0.5 * mnr) ** 2))
    maj_c = math.sqrt(max(maj ** 2 - blur_px ** 2, (0.5 * maj) ** 2))
    asp = maj_c / max(mnr_c, 1e-3)
    if asp >= 2.2:           # rod: equivalent diameter of a cylinder of diameter d and length L
        d_eq = (1.5 * (mnr_c * px) ** 2 * (maj_c * px)) ** (1.0 / 3.0)
    else:
        d_eq = d_area * px
    return d_eq, asp


# ----------------------------------------------------------------------------------------------------------------------
def run(microscope, size_nm=(10.0, 30.0), aspect=(1.0, 1.6), half_range_nm=3000.0, **params):
    m = microscope
    log = []
    res = {"positions_nm": [], "ok": False}
    o = m.optics
    st = m.specimen.stage
    p0 = st.position
    x0, y0 = float(p0.x) * 1e9, float(p0.y) * 1e9
    I0 = float(o.intensity)
    _COUNT[0] = 0
    lo, hi = float(size_nm[0]), float(size_nm[1])
    a_lo, a_hi = float(aspect[0]), float(aspect[1])
    try:
        # --- 1. flood the field --------------------------------------------------------------------------------------
        I1, u = _flood(m, I0, log)
        res["intensity_used"] = I1
        res["uniformity"] = u

        # --- 2. image size / exposure from the smallest wanted particle ---------------------------------------------
        probe, px512 = _grab(m, 512, 0.2)
        field = px512 * 512
        N = 1024 if lo <= 20.0 else 512
        texp = 0.5 if N == 1024 else 0.3
        px = field / N

        def move(xn, yn):
            st.absolute_move(StagePosition(x=xn * 1e-9, y=yn * 1e-9))
            p = st.position
            return float(p.x) * 1e9, float(p.y) * 1e9

        # --- 3. orientation: two small moves, registered against the centre image ------------------------------------
        step = 0.2 * field
        ref512, _ = _grab(m, 512, 0.2)
        cols = []
        for ax in (0, 1):
            tx, ty = (step, 0.0) if ax == 0 else (0.0, step)
            rx, ry = move(x0 + tx, y0 + ty)
            im, _ = _grab(m, 512, 0.2)
            t_read = np.array([rx - x0, ry - y0])
            d, q = _xcorr_shift(_prep(ref512), _prep(im), max_shift=int(0.45 * 512))
            # d = (rows, cols) shift in 512 px units; feature shift in nm as (x=cols, y=rows)
            s_nm = np.array([d[1], d[0]]) * px512
            cols.append((s_nm, t_read, q))
        move(x0, y0)
        T = np.array([cols[0][1], cols[1][1]]).T            # stage moves (columns)
        S = np.array([cols[0][0], cols[1][0]]).T            # feature shifts (columns), nm
        G = -S @ np.linalg.inv(T)                           # image offset = G (X - P)
        U, sv, Vt = np.linalg.svd(G)
        Gn = U @ Vt                                         # orthogonal part: rotation / mirroring
        scale = float(np.mean(sv))                          # image nm per stage nm (should be ~1)
        det = float(np.linalg.det(Gn))
        res["G_matrix"] = [[float(v) for v in row] for row in G]
        res["axes_mirrored"] = bool(det < 0)
        res["rotation_deg"] = float(math.degrees(math.atan2(Gn[1, 0], Gn[0, 0])))
        res["scale_image_per_stage"] = scale
        res["cal_quality"] = [float(cols[0][2]), float(cols[1][2])]
        if not (0.7 < scale < 1.4) or min(cols[0][2], cols[1][2]) < 3.0:
            log.append("orientation calibration weak: scale %.2f q %s" % (scale, res["cal_quality"]))
            if not (0.7 < scale < 1.4):
                Gn = np.eye(2)
                G = np.eye(2)
        Ginv = np.linalg.inv(Gn)      # image offset (nm) -> stage frame offset (nm), scale from the pixel size

        # --- 4. tile grid ---------------------------------------------------------------------------------------------
        FOV = px * N
        reach = half_range_nm + 150.0
        ovl = 0.3 * FOV
        n_ax = max(1, int(math.ceil((2 * reach - FOV) / (FOV - ovl))) + 1) if 2 * reach > FOV else 1
        pitch = (2 * reach - FOV) / (n_ax - 1) if n_ax > 1 else 0.0
        offs = [(-reach + FOV / 2 + i * pitch) for i in range(n_ax)] if n_ax > 1 else [0.0]
        # visit order: centre-most first so every tile has a placed neighbour
        cells = [(i, j) for i in range(n_ax) for j in range(n_ax)]
        cells.sort(key=lambda c: (offs[c[0]] ** 2 + offs[c[1]] ** 2))
        tiles = []     # dicts: img, prep, pose (stage frame nm of the image centre), px
        reg_fail = 0
        for (i, j) in cells:
            tx, ty = x0 + offs[j], y0 + offs[i]
            rx, ry = move(tx, ty)
            img, pxt = _grab(m, N, texp)
            pr = _prep(img)
            # initial pose from the stage readout
            pose = np.array([rx, ry])
            read = np.array([rx, ry])
            best_q, best = 0.0, None
            for ti, t in enumerate(tiles):
                dpos = read - t["read"]
                d_exp_nm = -(G @ dpos)                       # feature shift (x, y) in nm
                d_exp = np.array([d_exp_nm[1], d_exp_nm[0]]) / pxt
                d, q = _register(t["prep"], pr, d_exp)
                if d is None:
                    continue
                if q > best_q:
                    best_q, best = q, (ti, d)
            ref, s_nm = None, None
            if best is not None and best_q >= 5.0:
                ref = best[0]
                s_nm = np.array([best[1][1], best[1][0]]) * pxt
                pose = tiles[ref]["pose"] - Ginv @ s_nm
            else:
                if tiles:
                    reg_fail += 1
                pose = read.copy()
            if not tiles:
                pose = np.array([x0, y0])                    # the start view defines the frame
            tiles.append(dict(img=img, prep=pr, pose=pose, px=pxt, cell=(i, j), q=best_q, read=read, ref=ref,
                              s_nm=s_nm))

        # refine the orientation matrix with all tile moves (long moves: the stage jitter of the two short
        # calibration moves would otherwise rotate the whole mosaic by up to a degree), then re-chain the poses
        pairs = [(t["read"] - tiles[t["ref"]]["read"], t["s_nm"]) for t in tiles if t["ref"] is not None]
        pairs += [(cols[a][1], cols[a][0]) for a in (0, 1)]
        res["orientation_refit"] = False
        if len(pairs) >= 4:
            Dm = np.array([p[0] for p in pairs])
            Sm = np.array([p[1] for p in pairs])
            sol, _, rank, _ = np.linalg.lstsq(Dm, -Sm, rcond=None)
            G2 = sol.T
            U2, sv2, Vt2 = np.linalg.svd(G2)
            Gn2 = U2 @ Vt2
            if rank == 2 and 0.7 < float(np.mean(sv2)) < 1.4 and np.linalg.det(Gn2) * det > 0:
                resid = Sm + Dm @ G2.T
                res["orientation_refit"] = True
                res["orientation_refit_rms_nm"] = float(np.sqrt(np.mean(resid ** 2)))
                res["rotation_deg_refit"] = float(math.degrees(math.atan2(Gn2[1, 0], Gn2[0, 0])))
                res["G_matrix_refit"] = [[float(v) for v in row] for row in G2]
                Ginv = np.linalg.inv(Gn2)
                for t in tiles:
                    if t["ref"] is not None:
                        t["pose"] = tiles[t["ref"]]["pose"] - Ginv @ t["s_nm"]
        res["registration_failures"] = reg_fail
        res["tile_poses_nm"] = [[float(t["pose"][0]), float(t["pose"][1])] for t in tiles]
        res["tile_reg_quality"] = [float(t["q"]) for t in tiles]
        res["n_tiles"] = len(tiles)

        # --- 5. detection and size / aspect selection ------------------------------------------------------------------
        smooth = 1.0
        blur_px = smooth * 1.3
        found = []
        for t in tiles:
            dets, sg = _detect(t["img"], t["px"], lo, smooth=smooth)
            H = t["img"].shape[0]
            c0 = (H - 1) / 2.0
            for dd in dets:
                if dd["touch"]:
                    continue
                d_eq, asp = _measure(dd, t["px"], blur_px)
                q = np.array([(dd["col"] - c0) * t["px"], (dd["row"] - c0) * t["px"]])
                X = t["pose"] + Ginv @ q
                cen = math.hypot(dd["col"] - c0, dd["row"] - c0)
                found.append(dict(x=float(X[0]), y=float(X[1]), d=d_eq, asp=asp, cen=cen, peak=dd["peak"]))
        # de-duplicate detections from overlapping tiles (keep the one nearest to its tile centre)
        found.sort(key=lambda f: f["cen"])
        kept = []
        for f in found:
            dup = False
            for k in kept:
                if math.hypot(f["x"] - k["x"], f["y"] - k["y"]) < 0.5 * max(f["d"], k["d"], lo) + 4.0:
                    dup = True
                    break
            if not dup:
                kept.append(f)
        res["n_detected"] = len(kept)
        sel = []
        for f in kept:
            if abs(f["x"] - x0) > half_range_nm + 60 or abs(f["y"] - y0) > half_range_nm + 60:
                continue
            if lo <= f["d"] <= hi and a_lo * (0.9 if a_lo < 2 else 0.8) <= f["asp"] <= a_hi * (1.15 if a_hi < 2 else 1.0):
                sel.append(f)
        res["positions_nm"] = [[round(f["x"], 1), round(f["y"], 1)] for f in sel]
        res["n_found"] = len(sel)
        res["all_detections"] = [[round(f["x"], 1), round(f["y"], 1), round(f["d"], 1), round(f["asp"], 2)] for f in kept]
        res["ok"] = True
    except Exception as ex:   # never stop on an exception: restore and report
        res["error"] = repr(ex)
    finally:
        try:
            o.intensity = float(I0)
        except Exception:
            pass
        try:
            st.absolute_move(StagePosition(x=x0 * 1e-9, y=y0 * 1e-9))
        except Exception:
            pass
    res["n_images"] = _COUNT[0]
    res["log"] = log[-12:]
    res["note"] = ("intensity and stage x/y restored; magnification, defocus, beam tilt/shift untouched; positions in "
                   "the frame stage readout + image position at the start view; defocus not corrected")
    return res
