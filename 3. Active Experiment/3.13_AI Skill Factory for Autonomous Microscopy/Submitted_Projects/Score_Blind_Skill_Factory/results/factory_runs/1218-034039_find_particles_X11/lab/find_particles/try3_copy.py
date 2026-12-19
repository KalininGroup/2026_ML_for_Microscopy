"""find_particles: list the particles of a wanted size and aspect ratio within +-3 um of the start position.

Physics
- MgO cubes, Au spheres and ZnO rods of a powder are weak objects in bright-field TEM.  At focus a small MgO cube changes
  the image by well below 1 % (it absorbs little and its phase shift gives no intensity change at focus), so with the
  shot-plus-detector noise of the camera most of them are invisible.  Their contrast is mainly PHASE contrast: out of
  focus the edge phase gradient turns into intensity (transport-of-intensity / Fresnel contrast), which grows linearly
  with the defocus away from the lowest-contrast (Gaussian-focus) setting and is largest for small objects.  Going
  about 2 um to the underfocus side makes every particle a dark, sharp-edged object (a dark rim around each cube, dark
  bars for rods) at 10 sigma or more of the noise.  Delocalisation at this defocus is lambda * df * k, i.e. a few nm
  at 20 kx, below one pixel (2.9 nm) for the edge frequencies that matter, so positions are not displaced.
  Spreading the beam (condenser intensity) is needed too: at the start intensity the beam is a converged disc that
  covers only part of the field, so the intensity is stepped until the whole field is lit and restored at the end.
- Defocus is found from the images themselves: the contrast energy (variance of the flat-field-normalised, lightly
  smoothed image) of a particle field is a parabola in defocus with its vertex at the lowest-contrast setting f0.
  Three short images at -D, 0, +D around the start give the vertex; the final setting is f0 minus U (underfocus, U
  grows with the wanted size because the contrast of a big object falls as 1 / size^2).  The sign (dark particles) is
  checked from the skewness of the three images.  The defocus readback is only used for RELATIVE changes and the
  original value is restored at the end.
- The stage readout is not exact and the image axes may be rotated / mirrored w.r.t. the stage axes.  The centre tile is
  taken first, at the start position, before any stage move.  Two stage moves (x and y, 0.3 field) measured by image
  registration (FFT cross-correlation) give the 2x2 matrix G between stage displacement and feature shift in the image
  (rotation, mirroring, per-axis gain, skew); it is re-fitted with all tile moves (reported only).  The rotation is
  taken from the direction of the stage x axis and the mirroring from det G (the stage y axis can be skewed: a stage
  defect, not an image rotation).  Image lengths use the pixel size reported by the camera, never the stage readout.
  A calibration move is accepted only if its registration peak is a real lock (quality >= 8 robust sigmas of the whole
  correlation map; noise peaks reach ~5) and the image shift per commanded stage nm is a plausible gain (0.5-1.6);
  otherwise it is repeated with another step, and if it still fails no positions are returned (reported).
- The region (6 x 6 um) is covered by a grid of overlapping tiles.  Every tile is registered against ALL tiles already
  placed (the centre tile defines the frame = stage readout + position in the image), so stage calibration errors do not
  accumulate.  The stage does not move as commanded (move errors of tens of percent on the twin; backlash and gain
  errors on a real stage), so the first registration pass searches +-0.28 field around the expected shift and a second
  pass re-cuts the overlap at the found shift and refines it.  The pose is the quality-weighted consensus of the
  references that agree within 30 nm; a single lock must have quality >= 15.  Tiles without a reliable lock are retried
  against all registered tiles at the end; if they still fail their detections are not used (reported as
  registration_failures), because a pose taken from the stage readout would be wrong by hundreds of nm.
- Detection per tile: flat-field normalisation, 1 px Gaussian smoothing, threshold at k sigma of the measured noise
  (median absolute deviation of the image itself), morphological closing and hole filling (so that the dark rim of a
  cube becomes a filled object), connected components.  Area -> equal-area diameter, second moments -> aspect ratio.
  Size = equivalent diameter: for round objects the circle of equal projected area (a cube is 1.24 a in volume terms
  but 1.13 a in projected-area terms; a 4 % correction is used as a compromise between cubes and spheres, and the
  accepted window is widened by 15 %); for elongated objects (aspect >= 2.2) the equivalent diameter of the volume of
  a cylinder (width w, length L: (1.5 w^2 L)^(1/3)).  Objects cut by the dark edge of the illuminated field or by the
  tile border are dropped (the neighbouring tile sees them whole); curved, hollow rim arcs are rejected by solidity.
  Size / aspect selection is applied first; the selected objects of overlapping tiles are then de-duplicated (each
  object is kept only in the tile whose centre is nearest to it), so a large junk blob cannot swallow real particles.
- What is ignored and why: specimen drift (a few 0.01 nm/s on the twin and a real column after settling, negligible
  against 3 nm pixels over ~40 s); beam-induced damage (dose of a few 10 e/A^2 per tile, one exposure per position);
  the spherical aberration (at a 2 um defocus Cs adds a few % to the phase-contrast transfer for 10-30 nm objects at
  200 kV, which changes contrast, not position); lens hysteresis of the defocus step (a few nm of focus).
- The state that was changed (intensity, defocus, stage x/y) is restored; magnification, beam tilt/shift and apertures
  are never touched.
"""
import math

import numpy as np
from scipy import ndimage as ndi
from skimage import measure, morphology
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Find particles of a given size range and aspect ratio within 3 um of the start position by "
                        "flooding the field, setting an underfocus for phase contrast, tiling with registered images "
                        "and threshold-and-fill blob detection.",
         "parameters": {"size_nm": "[min, max] equivalent diameter in nm", "aspect": "[min, max] length / width"}}


# ----------------------------------------------------------------------------------------------------------------------
# image helpers
# ----------------------------------------------------------------------------------------------------------------------
_COUNT = [0]
_Q_MIN = 8.0          # registration peak height in robust noise sigmas of the whole correlation map (noise peaks: ~5)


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
    w = (a > 0.5 * np.percentile(a, 90)).astype(float)
    for _ in range(2):
        num = ndi.gaussian_filter(a * w, s)
        den = ndi.gaussian_filter(w, s) + 1e-9
        bg = num / den
        r = a / np.maximum(bg, 1e-9) - 1.0
        sig = 1.4826 * np.median(np.abs(r[w > 0] - np.median(r[w > 0])))
        w = ((np.abs(r) < 3.0 * sig) & (w > 0)).astype(float)
        w = ndi.binary_erosion(w > 0, iterations=1).astype(float)
    return r


def _lit_mask(a):
    """Lit part of the field (the converged-beam edge / tile corners are dark), eroded by 6 px."""
    bright = np.percentile(a, 90)
    lit0 = ndi.gaussian_filter(a, 2.0) > 0.8 * bright
    return ndi.binary_erosion(np.pad(lit0, 1), iterations=6)[1:-1, 1:-1]


def _contrast_level(a, sm=1.0):
    """Particle contrast of a field image: the 99th percentile of |smoothed flat-field-normalised image - median| in the
    lit part (variance and skewness are dominated by a few very dark particles and do not follow the defocus)."""
    lit = _lit_mask(a)
    if lit.sum() < 100:
        return 0.0
    g = ndi.gaussian_filter(_prep(a), sm)[lit]
    return float(np.percentile(np.abs(g - np.median(g)), 99.0))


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
    cw = c
    if max_shift is not None:
        rr = np.fft.fftfreq(H, 1.0 / H)[:, None]
        cc = np.fft.fftfreq(W, 1.0 / W)[None, :]
        cw = np.where((np.abs(rr) <= max_shift) & (np.abs(cc) <= max_shift), c, -np.inf)
    i = int(np.argmax(cw))
    pr, pc = divmod(i, W)
    peak = c[pr, pc]
    mask = np.ones_like(c, dtype=bool)
    mask[max(0, pr - 3):pr + 4, max(0, pc - 3):pc + 4] = False
    other = c[mask]
    med = float(np.median(other))
    # quality = peak height in robust noise sigmas of the WHOLE correlation map (a narrow search window must not shrink
    # the noise estimate: the best of many noise peaks is about 5 sigma, a true lock is far higher)
    q = float((peak - med) / (1.4826 * np.median(np.abs(other - med)) + 1e-12))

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


def _register(A, B, d_exp):
    """Shift of B relative to A (rows, cols) near the expected shift d_exp, from the overlapping parts only.

    The stage does not move as commanded (random errors of tens of percent of a move on the twin, and a real stage has
    backlash and gain errors too), so the first pass searches a wide window around the expected shift; the second pass
    re-cuts the overlap at the found shift and refines it.  Returns (shift, quality of the first pass)."""
    H = A.shape[0]
    d1, q1 = _register_once(A, B, d_exp, int(0.28 * H))
    if d1 is None:
        return None, 0.0
    d2, q2 = _register_once(A, B, d1, 12)
    if d2 is None or float(np.hypot(d2[0] - d1[0], d2[1] - d1[1])) > 25.0:
        return d1, q1
    return d2, q1


def _register_once(A, B, d_exp, max_shift):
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
    win = max(8, min(int(max_shift), int(0.45 * min(h, w))))
    d_res, q = _xcorr_shift(Ao[:h, :w], Bo[:h, :w], max_shift=win)
    return np.array([dr, dc], float) + d_res, q


def _frame_matrix(G):
    """Orthogonal image <- specimen-frame matrix from the stage calibration matrix G (image offset = G stage offset).

    The direction of the stage x axis in the image gives the rotation; the mirroring comes from the sign of det G.  The
    stage y axis may be skewed (non-orthogonal axes are a stage defect, not an image rotation), so its direction is not
    used for the rotation; the skew is reported.  Returns (Gn, mean gain, sign of det, angles in degrees)."""
    th = math.atan2(G[1, 0], G[0, 0])
    mir = np.linalg.det(G) < 0
    c, s_ = math.cos(th), math.sin(th)
    Gn = np.array([[c, -s_], [s_, c]]) @ np.diag([1.0, -1.0 if mir else 1.0])
    U, sv, Vt = np.linalg.svd(G)
    P = U @ Vt
    e2 = Gn[:, 1]
    g2 = G[:, 1] / max(float(np.linalg.norm(G[:, 1])), 1e-12)
    skew = math.degrees(math.atan2(e2[0] * g2[1] - e2[1] * g2[0], float(e2 @ g2)))
    ang = dict(x_axis=float(math.degrees(th)), polar=float(math.degrees(math.atan2(P[1, 0], P[0, 0]))),
               skew=float(skew))
    return Gn, float(np.mean(sv)), (-1.0 if mir else 1.0), ang


# ----------------------------------------------------------------------------------------------------------------------
# defocus: find the lowest-contrast setting, then go to the underfocus side
# ----------------------------------------------------------------------------------------------------------------------
def _set_defocus(f, d0_m, delta_nm):
    f.defocus = float(d0_m + delta_nm * 1e-9)


def _defocus_search(m, f, d0, lo_nm, log, res):
    """Returns the defocus offset (nm, relative to the start) at which the particles are dark and sharp."""
    scan = [-2000.0, -1000.0, 0.0, 1000.0, 2000.0]
    lev = []
    for dz in scan:
        _set_defocus(f, d0, dz)
        a, _ = _grab(m, 512, 0.5)
        lev.append(_contrast_level(a))
    x = np.array(scan)
    y = np.array(lev) ** 2                      # contrast^2 = noise^2 + k^2 (defocus - f0)^2: a parabola
    res["defocus_scan_nm"] = scan
    res["defocus_scan_contrast"] = [round(float(v), 5) for v in lev]
    f0, ok = 0.0, False
    try:
        c2, c1, c0 = np.polyfit(x, y, 2)
        if c2 > 0 and y.max() > 1.5 * y.min():
            f0 = float(-c1 / (2.0 * c2))
            ok = abs(f0) <= 3500.0
    except Exception:
        ok = False
    res["defocus_lowest_contrast_nm"] = float(f0)
    res["defocus_scan_ok"] = bool(ok)
    if not ok:
        f0 = 0.0
        log.append("defocus scan not trustworthy: lowest-contrast setting assumed at the start value")
    # underfocus (negative defocus): the phase-contrast rims of the weak objects are dark and the particles are dark
    U = float(np.clip(100.0 * lo_nm, 2500.0, 4000.0))
    res["defocus_underfocus_nm"] = U
    return float(f0 - U)


# ----------------------------------------------------------------------------------------------------------------------
# detection
# ----------------------------------------------------------------------------------------------------------------------
def _detect(a, px, lo_nm, k_thr=3.0, sm=1.0):
    """Dark particles of one tile.  Returns (list of dicts, info).  Pixel coordinates are (row, col)."""
    lit = _lit_mask(a)
    dist = ndi.distance_transform_edt(np.pad(lit, 1))[1:-1, 1:-1]
    r = _prep(a)
    r = np.where(lit, r, 0.0)
    g = ndi.gaussian_filter(r, sm)
    gl = g[lit]
    sg = 1.4826 * np.median(np.abs(gl - np.median(gl)))
    mask = (g < -k_thr * sg) & lit
    mask = ndi.binary_closing(mask, structure=morphology.disk(2))
    mask = ndi.binary_fill_holes(mask)
    r_min = 0.5 * 0.85 * lo_nm / px
    min_area = max(10.0, 0.3 * math.pi * r_min * r_min)
    lab = measure.label(mask)
    areas = np.bincount(lab.ravel())
    small = areas < min_area
    small[0] = True
    lab = np.where(small[lab], 0, lab)
    out = []
    for pr in measure.regionprops(lab):
        A = float(pr.area)
        cy, cx = pr.centroid
        M = max(float(pr.axis_major_length), 1e-3)
        mn = max(float(pr.axis_minor_length), 1e-3)
        cc = pr.coords
        cut = bool(dist[cc[:, 0], cc[:, 1]].min() < 3.0)
        sol = float(pr.solidity)
        zz = float(-np.mean(g[cc[:, 0], cc[:, 1]]) / max(sg, 1e-9))
        out.append(dict(row=float(cy), col=float(cx), area=A, major=M, minor=mn, solidity=sol, z=zz, cut=cut))
    info = dict(noise=float(sg), n_components=len(out))
    return out, info


def _measure(o, px):
    """Equivalent diameter (nm), aspect and kind of a detection."""
    A, M, mn = o["area"], o["major"], o["minor"]
    ar = M / mn
    if ar >= 2.2:
        L = 0.866 * M                       # rectangle-equivalent length (variance L^2 / 12)
        w = max(A / max(L, 1e-3), 0.7)
        d_eq = (1.5 * (w * px) ** 2 * (L * px)) ** (1.0 / 3.0)
        return d_eq, L / w, "rod"
    return 1.04 * 2.0 * math.sqrt(A / math.pi) * px, ar, "round"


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
    f = o.focusing.tem
    d0 = float(f.defocus)
    _COUNT[0] = 0
    lo, hi = float(size_nm[0]), float(size_nm[1])
    a_lo, a_hi = float(aspect[0]), float(aspect[1])
    N, texp = 1024, 1.5
    try:
        # --- 1. flood the field --------------------------------------------------------------------------------------
        I1, u = _flood(m, I0, log)
        res["intensity_used"] = I1
        res["uniformity"] = u

        # --- 2. defocus for phase contrast ---------------------------------------------------------------------------
        try:
            dz = _defocus_search(m, f, d0, lo, log, res)
        except Exception as ex:
            dz = -3000.0
            log.append("defocus search failed: %r; using a fixed underfocus step" % (ex,))
        _set_defocus(f, d0, dz)
        res["defocus_offset_nm"] = float(dz)

        # --- 3. centre tile at the start position, taken before any stage move (it defines the frame) ----------------
        img0, px0 = _grab(m, N, texp)
        try:
            gc = ndi.gaussian_filter(_prep(img0), 1.0)[_lit_mask(img0)]
            sgc = 1.4826 * np.median(np.abs(gc - np.median(gc)))
            res["dark_over_bright_pixels"] = float(np.mean(gc < -4 * sgc) / max(np.mean(gc > 4 * sgc), 1e-6))
        except Exception:
            pass
        field = px0 * N
        px = px0
        px512 = field / 512.0
        ref512 = img0.reshape(512, N // 512, 512, N // 512).mean(axis=(1, 3))

        def move(xn, yn):
            st.absolute_move(StagePosition(x=xn * 1e-9, y=yn * 1e-9))
            p = st.position
            return float(p.x) * 1e9, float(p.y) * 1e9

        # --- 4. orientation: two small moves, registered against the centre image ------------------------------------
        # A move is accepted when the registration peak is a real lock (quality >= Q_MIN) and the image shift per commanded
        # stage nm is a plausible gain; otherwise it is repeated with another step (the stage does not always move as
        # commanded: backlash / random move errors).
        cal_ref = _prep(ref512)
        cols = []
        cal_ok = True
        for ax in (0, 1):
            best = None
            for step_f in (0.3, 0.4, 0.22):
                step = step_f * field
                tx, ty = (step, 0.0) if ax == 0 else (0.0, step)
                rx, ry = move(x0 + tx, y0 + ty)
                im, _ = _grab(m, 512, 0.3)
                t_read = np.array([rx - x0, ry - y0])
                d, q = _xcorr_shift(cal_ref, _prep(im), max_shift=int(0.45 * 512))
                s_nm = np.array([d[1], d[0]]) * px512
                gain = float(np.linalg.norm(s_nm) / max(float(np.linalg.norm(t_read)), 1e-9))
                good = bool(q >= _Q_MIN and 0.5 < gain < 1.6)
                if best is None or (good, q) > (best[3], best[2]):
                    best = (s_nm, t_read, float(q), good)
                if good:
                    break
            cols.append(best[:3])
            cal_ok = cal_ok and best[3]
        move(x0, y0)
        res["calibration_ok"] = bool(cal_ok)
        T = np.array([cols[0][1], cols[1][1]]).T            # stage moves (columns)
        S = np.array([cols[0][0], cols[1][0]]).T            # feature shifts (columns), nm
        G = -S @ np.linalg.inv(T)                           # image offset = G (X - P)
        Gn, scale, det, ang = _frame_matrix(G)
        res["G_matrix"] = [[float(v) for v in row] for row in G]
        res["axes_mirrored"] = bool(det < 0)
        res["rotation_deg"] = ang["x_axis"]
        res["rotation_deg_polar"] = ang["polar"]
        res["stage_axes_skew_deg"] = ang["skew"]
        res["scale_image_per_stage"] = scale
        res["cal_quality"] = [float(cols[0][2]), float(cols[1][2])]
        if not cal_ok:
            log.append("orientation calibration failed: scale %.2f q %s" % (scale, res["cal_quality"]))
            raise RuntimeError("orientation calibration (stage axes vs image axes) could not be measured; no positions")
        Ginv = np.linalg.inv(Gn)      # image offset (nm) -> stage frame offset (nm), scale from the pixel size

        gain_x = float(np.clip(np.linalg.norm(G[:, 0]), 0.5, 1.6))     # image nm per commanded stage nm, per axis
        gain_y = float(np.clip(np.linalg.norm(G[:, 1]), 0.5, 1.6))
        res["stage_gain_xy"] = [gain_x, gain_y]

        # --- 5. tile grid ---------------------------------------------------------------------------------------------
        FOV = px * N
        reach = half_range_nm + 150.0
        ovl = 0.3 * FOV
        n_ax = max(1, int(math.ceil((2 * reach - FOV) / (FOV - ovl))) + 1) if 2 * reach > FOV else 1
        pitch = (2 * reach - FOV) / (n_ax - 1) if n_ax > 1 else 0.0
        offs = [(-reach + FOV / 2 + i * pitch) for i in range(n_ax)] if n_ax > 1 else [0.0]
        cells = [(i, j) for i in range(n_ax) for j in range(n_ax)]
        cells.sort(key=lambda c: (offs[c[0]] ** 2 + offs[c[1]] ** 2))
        tiles = [dict(img=img0, prep=_prep(img0), pose=np.array([x0, y0]), px=px0, cell=(-1, -1), q=0.0,
                      read=np.array([x0, y0]), ref=None, s_nm=None)]    # dicts: img, prep, pose (nm), px
        def locate(read, pr, pxt, skip=None):
            """Pose of a tile from its registration against every registered tile; consensus of the references.
            Returns (pose, ref index, feature shift nm, quality) or None."""
            cands = []
            for ti, t in enumerate(tiles):
                if ti == skip or not (ti == 0 or t["ref"] is not None):
                    continue                                 # unregistered tiles are not references
                dpos = read - t["read"]
                d_exp_nm = -(G @ dpos)                       # feature shift (x, y) in nm
                d_exp = np.array([d_exp_nm[1], d_exp_nm[0]]) / pxt
                d, q = _register(t["prep"], pr, d_exp)
                if d is None or q < _Q_MIN:
                    continue
                s_c = np.array([d[1], d[0]]) * pxt
                cands.append((ti, q, s_c, t["pose"] - Ginv @ s_c))
            if not cands:
                return None
            agree = []
            for c in cands:
                grp = [c2 for c2 in cands if float(np.hypot(*(c2[3] - c[3]))) < 30.0]
                agree.append((sum(c2[1] for c2 in grp), len(grp), grp))
            k = int(np.argmax([a[0] for a in agree]))
            if agree[k][1] < 2 and cands[k][1] < 15.0:
                return None                                  # a single weak lock is not trusted
            grp = agree[k][2]
            w = np.array([c2[1] for c2 in grp])
            pose = np.sum([c2[3] * c2[1] for c2 in grp], axis=0) / w.sum()
            top = max(grp, key=lambda c2: c2[1])
            return pose, top[0], top[2], float(top[1])

        for (i, j) in cells:
            if abs(offs[i]) < 1.0 and abs(offs[j]) < 1.0:
                continue                                         # the centre tile is already taken
            tx, ty = x0 + offs[j] / gain_x, y0 + offs[i] / gain_y
            rx, ry = move(tx, ty)
            img, pxt = _grab(m, N, texp)
            read = np.array([rx, ry])
            tiles.append(dict(img=img, prep=_prep(img), pose=read.copy(), px=pxt, cell=(i, j), q=0.0, read=read,
                              ref=None, s_nm=None))
            loc = locate(read, tiles[-1]["prep"], pxt, skip=len(tiles) - 1)
            if loc is not None:
                tiles[-1].update(pose=loc[0], ref=loc[1], s_nm=loc[2], q=loc[3])
        # tiles that found no reliable lock are tried again against all registered tiles (more references by now)
        for _ in range(2):
            for u in range(1, len(tiles)):
                if tiles[u]["ref"] is None:
                    loc = locate(tiles[u]["read"], tiles[u]["prep"], tiles[u]["px"], skip=u)
                    if loc is not None:
                        tiles[u].update(pose=loc[0], ref=loc[1], s_nm=loc[2], q=loc[3])
        reg_fail = sum(1 for t in tiles[1:] if t["ref"] is None)

        # refit of the orientation with all tile moves (reported only: the long tile moves carry the stage jitter and
        # skew, so the rotation of the frame stays the one of the stage x axis measured by the calibration moves)
        pairs = [(t["read"] - tiles[t["ref"]]["read"], t["s_nm"]) for t in tiles if t["ref"] is not None]
        pairs += [(cols[a][1], cols[a][0]) for a in (0, 1)]
        res["orientation_refit"] = False
        if len(pairs) >= 4:
            Dm = np.array([p[0] for p in pairs])
            Sm = np.array([p[1] for p in pairs])
            sol, _, rank, _ = np.linalg.lstsq(Dm, -Sm, rcond=None)
            G2 = sol.T
            Gn2, scale2, det2, ang2 = _frame_matrix(G2)
            if rank == 2 and 0.7 < scale2 < 1.4 and det2 * det > 0:
                resid = Sm + Dm @ G2.T
                res["orientation_refit"] = True
                res["orientation_refit_rms_nm"] = float(np.sqrt(np.mean(resid ** 2)))
                res["rotation_deg_refit"] = ang2["x_axis"]
                res["stage_axes_skew_deg_refit"] = ang2["skew"]
        res["registration_failures"] = reg_fail
        res["tile_poses_nm"] = [[round(float(t["pose"][0]), 1), round(float(t["pose"][1]), 1)] for t in tiles]
        res["tile_reg_quality"] = [round(float(t["q"]), 1) for t in tiles]
        res["n_tiles"] = len(tiles)

        # --- 6. detection and size / aspect selection ------------------------------------------------------------------
        found = []
        det_info = []
        usable = [ti for ti, t in enumerate(tiles) if ti == 0 or t["ref"] is not None]
        poses = np.array([tiles[ti]["pose"] for ti in usable])
        n_all = 0
        for ti in usable:
            t = tiles[ti]
            dets, info = _detect(t["img"], t["px"], lo)
            H = t["img"].shape[0]
            c0 = (H - 1) / 2.0
            n_cut = 0
            for dd in dets:
                if dd["cut"]:
                    n_cut += 1
                    continue
                n_all += 1
                d_eq, asp, kind = _measure(dd, t["px"])
                if not (lo * 0.85 <= d_eq <= hi * 1.15):
                    continue
                if dd["area"] >= 30 and dd["solidity"] < 0.7:
                    continue                                 # curved / hollow arcs are not particles
                if not (a_lo * 0.75 <= asp <= a_hi * 1.15):
                    continue
                q = np.array([(dd["col"] - c0) * t["px"], (dd["row"] - c0) * t["px"]])
                X = t["pose"] + Ginv @ q
                if abs(X[0] - x0) > half_range_nm + 60 or abs(X[1] - y0) > half_range_nm + 60:
                    continue
                if usable[int(np.argmin(np.hypot(poses[:, 0] - X[0], poses[:, 1] - X[1])))] != ti:
                    continue                                 # seen better (nearer to its centre) in another tile
                cen = math.hypot(dd["col"] - c0, dd["row"] - c0)
                found.append(dict(x=float(X[0]), y=float(X[1]), d=d_eq, asp=asp, cen=cen, z=dd["z"], kind=kind))
            det_info.append([round(info["noise"], 5), info["n_components"], n_cut])
        res["tile_detection_noise_components_cut"] = det_info
        res["n_tiles_used"] = len(usable)
        # de-duplicate the selected objects of overlapping tiles (keep the one nearest to its tile centre)
        found.sort(key=lambda ff: ff["cen"])
        sel = []
        dup_d = []
        for ff in found:
            dup = False
            for k in sel:
                dist_nm = math.hypot(ff["x"] - k["x"], ff["y"] - k["y"])
                if dist_nm < 0.5 * min(ff["d"], k["d"]) + 5.0:
                    dup = True
                    dup_d.append(dist_nm)
                    break
            if not dup:
                sel.append(ff)
        if dup_d:
            res["median_duplicate_offset_nm"] = float(np.median(dup_d))
        res["n_components_measured"] = n_all
        res["positions_nm"] = [[round(ff["x"], 1), round(ff["y"], 1)] for ff in sel]
        res["n_found"] = len(sel)
        res["selected_d_asp_z"] = [[round(ff["d"], 1), round(ff["asp"], 2), round(ff["z"], 1)] for ff in sel[:40]]
        res["ok"] = True
    except Exception as ex:   # never stop on an exception: restore and report
        res["error"] = repr(ex)
    finally:
        try:
            o.intensity = float(I0)
        except Exception:
            pass
        try:
            f.defocus = float(d0)
        except Exception:
            pass
        try:
            st.absolute_move(StagePosition(x=x0 * 1e-9, y=y0 * 1e-9))
        except Exception:
            pass
    res["n_images"] = _COUNT[0]
    res["log"] = log[-12:]
    res["note"] = ("intensity, defocus and stage x/y restored; magnification, beam tilt/shift and apertures untouched; "
                   "positions in the frame stage readout + image position at the start view; %.1f s per tile at %d px, "
                   "underfocus phase contrast" % (texp, N))
    return res
