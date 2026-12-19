"""find_particles: locate particles of a given size / shape class within +-3 um of the start position.

Physics and procedure
- Thin oxide / metal particles on carbon give almost no amplitude contrast in focus, so the image is taken strongly
  under-focused (-3 um relative to the start readback): Fresnel fringes outline every particle edge (phase contrast).
  The fringes are delocalised by delta ~ defocus x objective-aperture angle (order 10 nm at -3 um), so every object
  looks larger than it is by a blur P (about 2 delta). P is MEASURED in the skill from the images: a third of the
  population is point-like (small dense particles of a few nm), so the width of the smallest 10 % of the detected
  blobs is the point-spread P of this image. It is not a stored constant: it follows the true defocus and the camera.
- The condenser (C2 intensity) is raised until the beam floods the whole camera field (restored at the end).
- The +-3 um area is covered by a 3 x 3 stage raster at the start magnification (1024 px, ~2.9 nm/px). The first
  tile is taken without moving the stage (no added stage error). The stage travels only ~75-105 % of the commanded
  distance, so tiles are placed by phase correlation of their overlaps (the alias of the correlation peak is chosen
  by the normalised correlation on the overlap), not by the stage readback.
- The camera axes are rotated (~84 deg, mirrored) against the stage axes. The raster is a spiral of pure stage-x and
  pure stage-y steps, so the image displacement of each step gives the camera direction of that stage axis
  (independent of the travel error); the two directions form the image->stage matrix.
- Particles: |local deviation| > 3 sigma marks fringes, closing + hole filling gives particle areas; outline pieces
  of one weak cube are merged by a coarser closing. Hole edges of the support (very long objects) are dropped.
- Sizes (second moments of the blob mask, L and W = 4 sigma along / across the principal axis):
  * rod (elongated blob): the mask of a rectangle w x l blurred by P has W = 1.155 (w + P), so the rod width is
    w = W / 1.155 - P; the ragged fringe ends make the length L_m ~ l + P, so l = L_m - P. The volume-equivalent
    diameter of a cylinder is D = (1.5 w^2 l)^(1/3) and its aspect is l / w.
  * compact blob: area-equivalent diameter dA of the mask; the blur adds in quadrature in the area,
    d = sqrt(dA^2 - P^2); a cube of side s has D = 1.2407 s and d = 1.128 s, a sphere D = d; the mean factor 1.05
    is used because the two cannot be told apart from one projection.
  * accept windows are the requested ones widened by the propagated measurement noise (width +-4 nm, length
    +-17 nm of an isolated rod; ~15 % in D, ~25 % in aspect), so a particle is not lost for measurement scatter.
- Positions = start readback + image->stage matrix x (pixel offset from the first tile's centre) x pixel size.
  Limitation: the readback is the commanded position; the true start position differs by the stage travel error
  of earlier moves (tens to hundreds of nm), which no image can reveal; the first tile is taken without a move.
- Ignored on purpose: image drift (< 0.3 nm in the ~25 s of a run, far below a pixel), Cs (the fringe model above
  is the defocus term, Cs adds < 1 nm at these small angles), image rotation of the camera (measured), noise
  (a 4 s exposure, 3 sigma threshold).
- Restored at the end: stage position, defocus readback and C2 intensity (the magnification is not changed).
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
RECT_MOMENT = 2.0 / math.sqrt(3.0)          # 4 sigma of a uniform rod of width 1 = 1.155
CUBE_D_OVER_AREA_D = 1.2407 / 1.1284        # D_eq of a cube / its projected area-equivalent diameter
SIG_W, SIG_L = 4.0, 17.0                    # nm, scatter of the measured rod width and length (isolated rods)
ROD_MOMENT_ASPECT = 1.6                     # blobs with moment L/W above this are treated as rods


def _grab(m, n, exp):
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


def _classify(dA, L, W, P):
    """(volume-equivalent diameter nm, aspect) of one blob after removing the measured blur P (nm), or None."""
    if L > 300.0:                         # hole edge of the support film, not a particle
        return None
    if L / max(W, 1e-6) > ROD_MOMENT_ASPECT:
        w = max(W / RECT_MOMENT - P, 2.0)
        l = max(L - P, w)
        return (1.5 * w * w * l) ** (1.0 / 3.0), l / w
    d = math.sqrt(max(dA * dA - P * P, 0.0))
    return 0.5 * (1.0 + CUBE_D_OVER_AREA_D) * d, 1.0       # sphere factor 1, cube factor 1.10


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), step_nm=2000.0, n=1024, exposure=4.0,
        defocus_um=-3.0, debug=False):
    m = microscope
    t0 = time.time()
    notes = []
    n_img = 0
    p0 = m.specimen.stage.position
    x0, y0 = p0.x, p0.y
    try:
        df0 = float(m.optics.focusing.tem.defocus)
    except Exception:
        df0 = None
    try:
        int0 = float(m.optics.intensity)
    except Exception:
        int0 = None
    try:
        m.optics.focusing.tem.defocus = (df0 or 0.0) + defocus_um * 1e-6
    except Exception:
        notes.append("defocus not set")
    # spread the beam so that the whole field is lit
    try:
        d, px = _grab(m, 256, 0.05); n_img += 1
        lit = (d > 0.3 * np.percentile(d, 99)).mean()
        if lit < 0.97:
            for it in (0.6, 0.65, 0.55, 0.7, 0.3):
                m.optics.intensity = it
                d, px = _grab(m, 256, 0.05); n_img += 1
                if (d > 0.3 * np.percentile(d, 99)).mean() > 0.97:
                    break
    except Exception:
        notes.append("illumination search failed")

    # 3 x 3 raster as a spiral: every step is a pure stage-x or pure stage-y move, so the image displacement
    # of each step gives the direction of that stage axis on the camera (the travel length is not exact)
    grid = [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
    tiles = []
    px = 0.0
    for (i, j) in grid:
        if (i, j) != (0, 0):
            try:
                m.specimen.stage.absolute_move(StagePosition(x=x0 + i * step_nm * 1e-9, y=y0 + j * step_nm * 1e-9))
            except Exception:
                notes.append("move failed %s" % ((i, j),))
                continue
        try:
            d, px = _grab(m, n, exposure); n_img += 1
        except Exception:
            notes.append("image failed %s" % ((i, j),))
            continue
        tiles.append(dict(ij=(i, j), x=_prep(d)))
    # restore the instrument
    try:
        m.specimen.stage.absolute_move(StagePosition(x=x0, y=y0))
    except Exception:
        notes.append("stage not restored")
    try:
        if df0 is not None:
            m.optics.focusing.tem.defocus = df0
    except Exception:
        notes.append("defocus not restored")
    try:
        if int0 is not None:
            m.optics.intensity = int0
    except Exception:
        notes.append("intensity not restored")
    if not tiles or px <= 0:
        return {"positions_nm": [], "error": "no image taken", "notes": notes, "n_images": n_img}
    res = _analyse(tiles, px, n, x0, y0, size_nm, aspect, debug)
    res["n_images"] = n_img
    res["notes"] = notes
    res["seconds"] = time.time() - t0
    if debug:
        res["tiles"] = [(t["ij"], t["x"].astype(np.float32)) for t in tiles]
        res["px"] = px; res["x0y0"] = (x0, y0)
    return res


def _analyse(tiles, px, n, x0, y0, size_nm, aspect, debug=False):
    """stitch the tiles, detect and classify particles; positions in stage nm."""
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
    raw = []
    edge = 10
    for k, t in enumerate(tiles):
        if k not in linked:
            continue
        for det in _detect(t["x"], px):
            r, c = det[:2]
            de = min(r, c, n - 1 - r, n - 1 - c)
            if de < edge:
                continue
            pr = off[k, 0] + r - (n - 1) / 2.0
            pc = off[k, 1] + c - (n - 1) / 2.0
            v = np.array([pr, pc]) * pxn @ Rimg.T
            raw.append((v[0], v[1], de) + tuple(det[2:]))     # vx, vy, de, dA, L, W, dark
    # merge duplicates from overlaps: keep the copy farthest from its tile edge
    raw.sort(key=lambda f: -f[2])
    kept = []
    for f in raw:
        if all(math.hypot(f[0] - g[0], f[1] - g[1]) > max(0.5 * max(f[3], g[3]), 12.0) for g in kept):
            kept.append(f)
    # measured blur of this image: the narrowest 10 % of the detected blobs are point-like objects
    P = None
    if len(kept) >= 20:
        P = float(np.percentile([f[5] for f in kept], 10))
        P = min(max(P, 4.0), 40.0)
    pos, dbg = [], []
    if P is not None:
        lo, hi = float(size_nm[0]), float(size_nm[1])
        a_lo, a_hi = float(aspect[0]), float(aspect[1])
        for f in kept:
            vx, vy, de, dA, L, W, dark = f
            ca = _classify(dA, L, W, P)
            if ca is None:
                continue
            eqd, a = ca
            dbg.append([x0 * 1e9 + vx, y0 * 1e9 + vy, eqd, a, de, dA, L, W, dark])
            # the requested window widened by the propagated measurement scatter (~15 % in D, ~25 % in aspect)
            if not (lo / 1.15 <= eqd <= hi * 1.15):
                continue
            if a_lo > 1.5:
                ok = a >= a_lo / 1.25 and a <= a_hi * 1.25
            else:
                ok = a <= a_hi * 1.25
            if not ok:
                continue
            if abs(vx) > 3000 or abs(vy) > 3000:
                continue
            pos.append([x0 * 1e9 + vx, y0 * 1e9 + vy])
    res = {"positions_nm": pos, "n_tiles": len(tiles), "n_detected": len(kept),
           "image_to_stage": Rimg.T.tolist(), "links": len(eqs), "blur_P_nm": P, "axes_measured": axes_ok,
           "pixel_nm": pxn}
    if P is None:
        res["error"] = "too few objects to measure the blur"
    if debug:
        res["detections"] = dbg
    return res
