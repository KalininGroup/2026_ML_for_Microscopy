"""find_particles: locate particles of a given size / shape class within +-3 um of the start position.

Physics and procedure
- Thin oxide / metal particles on carbon give almost no amplitude contrast in focus (MgO, ZnO are light), so the
  image is taken under-focused: Fresnel fringes outline every particle edge (phase contrast). Part of the image noise
  is shot noise, so a long exposure (4 s) is used.
- Under-focus also blurs every edge: the geometric blur (defocus x illumination semi-angle) plus the fringe widen
  every particle by a halo h on its diameter, so an area-equivalent blob diameter is dA = D + h with h = k x (true
  under-focus). The slope k (nm per um) depends on the instrument (aperture, coherence, voltage), so the skill
  MEASURES it instead of assuming it: the start field is imaged at two known under-focus values (3 um and 1 um below
  the found focus), blobs are paired by position (mutual nearest, after registering the two images), and
  k = median(dA_3um - dA_1um) / (3 um - 1 um) over the compact paired blobs. The halo at the working defocus is
  h = k x 3 um and every size is corrected by it: D = dA - h (compact objects, area based) and d = W/1.155 - h,
  l = L - h (rods; the second-moment width of a rectangle is 4/sqrt(12) = 1.155 times its width, and a dilation by
  h/2 per side adds h to both width and length). No separate constants for gold, cubes or spheres are used: a
  uniform dilation is what the halo is physically.
- The defocus read-back has an arbitrary zero, so "-3 um on the read-back" is an unknown true defocus. The skill finds
  focus itself: a 7-point defocus scan (-3..+3 um about the start read-back, 512 px, 0.5 s) of the lag-3 covariance
  of the flat-fielded, high-passed image. White shot noise has no covariance, so this measures the correlated
  particle / film contrast, maximal at focus and falling on both sides. The peak is taken as the mean of a parabola
  vertex and a half-height centroid. The working defocus is then f0 - 3 um. The focus error (a few 0.1 um) moves the
  halo by k x error, about 1-2 nm, which is the main remaining size uncertainty (reported as focus_found_um).
- The condenser (C2 intensity) is raised until the beam floods the whole camera field.
- The +-3 um area is covered by a 3 x 3 stage raster at ~20 kx (1024 px, ~2.9 nm/px) with a step of 2/3 of the
  measured field of view (n x pixel size). The stage travels only ~75-105 % of the commanded distance, so tiles are
  placed by phase correlation of their overlaps (the alias of the correlation peak is chosen by the normalised
  correlation on the overlap), not by the stage readback.
- The camera axes are rotated against the stage axes. The raster is a spiral of pure stage-x and pure stage-y steps,
  so the image displacement of each step gives the exact camera direction of that stage axis (independent of the
  travel error); the two directions form the image->stage matrix.
- Particles: |local deviation| > 3 sigma marks fringes, closing + hole filling gives particle areas; outline pieces
  of one weak cube are merged by a coarser closing. Sizes: see _classify. Hole edges of the support (very long
  objects) are dropped and counted.
- Positions = start readback + image->stage matrix x (pixel offset from the first tile's centre) x pixel size.
  Limitation: the readback is the commanded position; the true start position differs by the stage travel error
  of earlier moves (tens to hundreds of nm), which no image can reveal.
- State: magnification, intensity, defocus and stage position are restored at the end (the result says which were).
  Beam tilt / shift, apertures and stage tilt are never touched.
Limitations (stated, not hidden)
- The halo is modelled as linear in defocus (h = k x under-focus), measured between 1 and 3 um. If the two
  measurements cannot be paired (fewer than 15 compact pairs or k outside 0.5-15 nm/um) the result says
  halo_measured = False and the typical value k = 4.6 nm/um seen on the twin is used as a labelled fallback.
- The size rules use the blob mask of the 3 sigma fringe detection; the fringe-threshold, the closing radii, the
  rod aspect gate (moment aspect > 1.6) and the 600 nm length cut for support-hole edges are image-processing choices
  made in development on the twin, not measured on each run. On another instrument (other pixel size, noise) they
  must be re-checked.
- Rods thinner than about 3 pixels and objects whose fringes do not close are lost or mis-sized; for large rods
  (D 40-120 nm, aspect >= 3) the class is a few tens of objects among about 1000 and precision is low (not solved).
- Spherical aberration and astigmatism are ignored: at 20 kx with fringes of 10 nm and a ~3 um defocus, Cs (1-2 mm)
  changes the phase by a fraction of the defocus term (<~10 %); astigmatism of a few nm gives a few nm of
  elongation of 20 nm halos, below the 1.6 aspect rule's margin. Drift (<0.3 nm / s) is small against 2.9 nm/px.
"""
import math
import time

import numpy as np
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Find particles of a given equivalent-diameter range and aspect-ratio range within +-3 um of "
                        "the start; returns their stage positions in nm.",
         "parameters": {"size_nm": "[min, max] volume-equivalent diameter in nm",
                        "aspect": "[min, max] length / width"}}

CAM = CameraType.BM_CETA
_COUNT = [0]

# image-processing choices (see the docstring, "Limitations")
ROD_ASP = 1.6          # moment aspect above which an object is treated as a rod
RECT_W = 4.0 / math.sqrt(12.0)   # second-moment width of a rectangle in units of its width (4 sigma)
L_MAX = 600.0          # nm: longer objects are support-hole edges
K_FALLBACK = 4.6       # nm of halo per um of under-focus, only used (and flagged) if the measurement fails
MIN_PAIRS = 15


def _grab(m, n, exp):
    _COUNT[0] += 1
    im = m.acquisition.acquire_camera_image(CAM, n, exp)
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


def _lag_cov(d, lag=3):
    """Covariance of the flat-fielded, high-passed image between pixels `lag` apart (rows and columns averaged).
    Shot / read noise is white, so it contributes nothing at lag >= 1; what is left is the correlated contrast of
    particles and film on scales >= lag x pixel (3 x 5.9 nm = 18 nm at 512 px). Plain variance is ~90 % noise at
    the short exposures used here and is too flat to locate focus."""
    x = _prep(d)
    r = x - ndi.gaussian_filter(x, 8)
    r = r[20:-20, 20:-20]
    return float(0.5 * (np.mean(r[:, :-lag] * r[:, lag:]) + np.mean(r[:-lag, :] * r[lag:, :])))


def _focus_from_scan(offsets_um, vs):
    """Peak of the correlated contrast versus defocus. Returns (offset of focus in um, bracketed).
    Mean of two estimators: vertex of a parabola through the 5 points around the maximum, and the centroid of the
    part of the curve above half height."""
    o = np.asarray(offsets_um, dtype=float)
    v = np.asarray(vs, dtype=float)
    i = int(np.argmax(v))
    k = min(5, len(v))
    lo = max(0, min(i - k // 2, len(v) - k))
    sl = slice(lo, lo + k)
    a, b, _ = np.polyfit(o[sl], v[sl], 2)
    if a < 0:
        p = float(np.clip(-b / (2 * a), o[sl].min(), o[sl].max()))
    else:
        p = float(o[i])
    half = v.min() + 0.5 * (v.max() - v.min())
    w = np.where(v > half, v - half, 0.0)
    cen = float((w * o).sum() / w.sum()) if w.sum() > 0 else float(o[i])
    bracketed = bool(a < 0 and 0 < i < len(v) - 1)
    return 0.5 * (p + cen), bracketed


def _find_focus(m, f_start, offsets_um=(-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0), n=512, exposure=0.5):
    """Defocus scan about the start read-back. Returns (focus read-back in metres, bracketed, scan values)."""
    vs = []
    for o in offsets_um:
        m.optics.focusing.tem.defocus = f_start + o * 1e-6
        d, _ = _grab(m, n, exposure)
        vs.append(_lag_cov(d))
    vertex, bracketed = _focus_from_scan(offsets_um, vs)
    return f_start + vertex * 1e-6, bracketed, vs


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
    """(volume-equivalent diameter nm, aspect L/d) from the halo-inflated measurements, or None (not a particle).
    h is the measured halo (nm on the diameter) at the working defocus.
    - elongated (moment L/W > ROD_ASP): rod. Width d = W / 1.155 - h (rectangle moment width, halo removed),
      length l = L - h; eqd of a cylinder = (1.5 d^2 l)^(1/3).
    - compact: area-equivalent diameter D = dA - h (a sphere, a cube seen along an axis: equal-area circle;
      the volume-equivalent diameter of a cube is 1.2407 a while the area-equivalent one is 1.128 a, a 10 % effect
      that is part of the remaining size uncertainty).
    - very long objects (> L_MAX) are hole edges of the support, not particles."""
    if L > L_MAX:
        return "long"
    asp = L / max(W, 1e-6)
    if asp > ROD_ASP:
        dr = max(W / RECT_W - h, 4.0)
        lr = max(L - h, dr)
        return (1.5 * dr * dr * lr) ** (1.0 / 3.0), lr / dr
    return max(dA - h, 1.0), 1.0


def _detect(x, px, k=3.0, close_fine=4, close_coarse=9, dark_au=-2.5, rod_asp=1.9):
    """Particles in one tile. Returns (row, col, dA, L, W, dark) (nm; dark = mean deviation / noise).
    Under-focus makes every particle edge a Fresnel fringe: |local deviation| > k sigma marks the edges, closing +
    hole filling turns them into particle areas. Large weak (light-element) cubes often show only their outline;
    their pieces are merged with a coarser closing."""
    pxn = px * 1e9
    s = ndi.gaussian_filter(x, 1.0)
    r = s - ndi.gaussian_filter(s, 12)
    sig = 1.4826 * np.median(np.abs(r - np.median(r)))
    dev = ndi.gaussian_filter(np.abs(r), 1.0)
    edge = dev > k * sig
    fine = ndi.binary_opening(ndi.binary_fill_holes(ndi.binary_closing(edge, iterations=close_fine)), iterations=1)
    yy, xx = np.mgrid[-close_coarse:close_coarse + 1, -close_coarse:close_coarse + 1]
    disk = (yy * yy + xx * xx) <= close_coarse * close_coarse
    pad = close_coarse + 1
    cf = ndi.binary_closing(np.pad(fine, pad), structure=disk)[pad:-pad, pad:-pad]
    coarse = ndi.binary_opening(ndi.binary_fill_holes(cf), iterations=2)
    fl, nf = ndi.label(fine)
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


def _measure_halo(xa, xb, dets_a, px, under_a_um, under_b_um):
    """Halo slope k (nm of diameter per um of under-focus) from the same field imaged at two under-focus values.
    xa: working-defocus image (under_a_um), xb: shallower image (under_b_um). Returns a dict."""
    out = {"measured": False, "k_nm_per_um": None, "n_pairs": 0, "diff_nm": None, "shift_px": [0.0, 0.0]}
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


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), step_nm=None, n=1024, exposure=4.0,
        defocus_um=-3.0, cal_defocus_um=-1.0, mag=20000, debug=False):
    m = microscope
    t0 = time.time()
    _COUNT[0] = 0
    notes = []
    p0 = m.specimen.stage.position
    x0, y0 = p0.x, p0.y
    # remember what we change, to restore it at the end
    f_start = None; mag_start = None; int_start = None
    try:
        f_start = float(m.optics.focusing.tem.defocus)
    except Exception:
        notes.append("defocus read-back unavailable")
    try:
        mag_start = m.optics.magnification.value
    except Exception:
        pass
    try:
        int_start = float(m.optics.intensity)
    except Exception:
        pass
    try:
        mags = list(m.optics.magnification.available_values)
        m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / mag)))
    except Exception:
        notes.append("magnification not set")

    # spread the beam so that the whole field is lit: raise the intensity from its start value until flooded
    px = None
    try:
        d, px = _grab(m, 256, 0.05)
        lit = (d > 0.3 * np.percentile(d, 99)).mean()
        flooded = lit >= 0.97
        if not flooded and int_start is not None:
            it = int_start
            for _ in range(20):
                it += 0.03
                if it > 1.0:
                    break
                m.optics.intensity = it
                d, px = _grab(m, 256, 0.05)
                if (d > 0.3 * np.percentile(d, 99)).mean() >= 0.97:
                    flooded = True
                    break
        if not flooded:
            notes.append("beam does not flood the field")
    except Exception:
        notes.append("illumination step failed")

    # focus: lag-3 covariance of the flat-fielded image peaks at focus
    f_focus = None; bracketed = False; fvars = []
    work_f = None
    x_cal = None
    if f_start is not None:
        try:
            f_focus, bracketed, fvars = _find_focus(m, f_start)
            work_f = f_focus + defocus_um * 1e-6
            if not bracketed:
                notes.append("focus scan not bracketed; working defocus is a best guess")
        except Exception:
            notes.append("focus scan failed")
            work_f = f_start + defocus_um * 1e-6
        # shallower image of the start field for the halo measurement (same stage position as raster tile 0)
        if f_focus is not None:
            try:
                m.optics.focusing.tem.defocus = f_focus + cal_defocus_um * 1e-6
                d_cal, px = _grab(m, n, exposure)
                x_cal = _prep(d_cal)
            except Exception:
                notes.append("shallow calibration image failed")
        try:
            m.optics.focusing.tem.defocus = work_f
        except Exception:
            notes.append("working defocus not set")

    # tile step = 2/3 of the measured field of view (33 % overlap); 3 x 3 tiles cover +-3 um for fields >= 2.6 um
    field_nm = n * px * 1e9 if px else 3000.0
    if step_nm is None:
        step_nm = (2.0 / 3.0) * field_nm
    if (step_nm + 0.5 * field_nm) < 3000.0:
        notes.append("field of view too small to cover +-3 um with 3 x 3 tiles")

    # 3 x 3 raster as a spiral: every step is a pure stage-x or pure stage-y move, so the image displacement
    # of each step gives the exact direction of that stage axis on the camera (the travel length is not exact)
    grid = [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
    tiles = []
    for (i, j) in grid:
        try:
            m.specimen.stage.absolute_move(StagePosition(x=x0 + i * step_nm * 1e-9, y=y0 + j * step_nm * 1e-9))
        except Exception:
            continue
        d, px = _grab(m, n, exposure)
        tiles.append(dict(ij=(i, j), x=_prep(d)))

    restored = []
    try:
        m.specimen.stage.absolute_move(StagePosition(x=x0, y=y0))
        restored.append("stage")
    except Exception:
        notes.append("stage not restored")
    if f_start is not None:
        try:
            m.optics.focusing.tem.defocus = f_start
            restored.append("defocus")
        except Exception:
            notes.append("defocus not restored")
    if int_start is not None:
        try:
            m.optics.intensity = int_start
            restored.append("intensity")
        except Exception:
            notes.append("intensity not restored")
    if mag_start is not None:
        try:
            m.optics.magnification.value = mag_start
            restored.append("magnification")
        except Exception:
            notes.append("magnification not restored")

    if not tiles or px is None:
        return {"positions_nm": [], "error": "no tiles acquired", "notes": notes, "restored": restored,
                "n_images": _COUNT[0], "seconds": time.time() - t0}
    res = _analyse(tiles, px, n, x0, y0, size_nm, aspect, x_cal, abs(defocus_um), abs(cal_defocus_um), notes, debug)
    res["seconds"] = time.time() - t0
    res["n_images"] = _COUNT[0]
    res["restored"] = restored
    res["notes"] = notes
    res["focus_found_um"] = None if (f_focus is None or f_start is None) else (f_focus - f_start) * 1e6
    res["focus_bracketed"] = bracketed
    res["focus_scan_lag3_cov"] = [float(v) for v in fvars]
    res["working_defocus_um_from_focus"] = defocus_um
    res["tile_step_nm"] = float(step_nm)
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
    halo = {"measured": False, "k_nm_per_um": None, "n_pairs": 0, "diff_nm": None}
    if x_cal is not None and 0 in dets_all:
        halo = _measure_halo(tiles[0]["x"], x_cal, dets_all[0], px, under_work, under_cal)
    if halo["measured"]:
        k_halo = float(halo["k_nm_per_um"])
    else:
        k_halo = K_FALLBACK
        notes.append("halo slope not measured (pairs %d); fallback %.1f nm/um used" % (halo["n_pairs"], K_FALLBACK))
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
            if ca == "long":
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
    pos = []
    for f in kept:
        vx, vy, eqd, a = f[:4]
        if not (size_nm[0] <= eqd <= size_nm[1] and aspect[0] <= a <= aspect[1]):
            continue
        if abs(vx) > 3000 or abs(vy) > 3000:
            continue
        pos.append([x0 * 1e9 + vx, y0 * 1e9 + vy])
    eq = np.array([f[2] for f in kept]) if kept else np.zeros(0)
    asp_all = np.array([f[3] for f in kept]) if kept else np.zeros(0)
    res = {"positions_nm": pos, "n_tiles": len(tiles), "n_linked_tiles": len(linked), "n_detected": len(kept),
           "image_to_stage": Rimg.T.tolist(), "links": len(eqs), "axes_measured": axes_ok,
           "n_returned": len(pos), "n_rejected_too_long": n_long,
           "halo_measured": bool(halo["measured"]), "halo_k_nm_per_um": float(k_halo),
           "halo_offset_nm": float(h), "halo_pairs": int(halo["n_pairs"]), "halo_diff_nm": halo["diff_nm"],
           "eqd_hist_nm_0_10_20_30_40_60_80_120_inf": np.histogram(eq, bins=[0, 10, 20, 30, 40, 60, 80, 120, 1e9])[0].tolist(),
           "aspect_hist_0_1.2_1.6_2_3_5_inf": np.histogram(asp_all, bins=[0, 1.2, 1.6, 2, 3, 5, 1e9])[0].tolist(),
           "size_window_nm": [float(size_nm[0]), float(size_nm[1])],
           "aspect_window": [float(aspect[0]), float(aspect[1])]}
    if not axes_ok:
        res["error"] = "camera axes could not be measured; positions use an identity matrix"
    if debug:
        res["detections"] = [[x0 * 1e9 + f[0], y0 * 1e9 + f[1]] + [float(v) for v in f[2:]] for f in kept]
    return res
