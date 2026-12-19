"""find_particles: locate particles of a given size / shape class within +-3 um of the start position.

Physics and procedure
- Thin oxide / metal particles on carbon give almost no amplitude contrast in focus (MgO, ZnO are light), so the
  image is taken strongly under-focused (-3 um relative to the start): Fresnel fringes outline every particle edge
  (phase contrast; fringe width ~ sqrt(lambda * defocus), about 2-3 nm at 200 kV and 3 um).
  Part of the image noise is shot noise, so a long exposure (4 s) is used.
- The condenser (C2 intensity) is set so that the beam floods the whole camera field.
- The +-3 um area is covered by a 3 x 3 stage raster at ~20 kx (1024 px, ~2.9 nm/px). The stage travels only
  ~75-105 % of the commanded distance, so tiles are placed by phase correlation of their overlaps (the alias of the
  correlation peak is chosen by the normalised correlation on the overlap), not by the stage readback.
- The camera axes are rotated (~84 deg, mirrored) against the stage axes. The raster is a spiral of pure stage-x and
  pure stage-y steps, so the image displacement of each step gives the camera direction of that stage axis
  (independent of the travel error); the two directions form the image->stage matrix (measured, returned).
- Particles: |local deviation| > 3 sigma marks fringes, closing + hole filling gives particle areas; outline pieces
  of one weak cube are merged by a coarser closing. Hole edges of the support (long lines) are dropped.
- Size: the fringe-inflated outline is converted to the volume-equivalent diameter by shape rules (_classify). Those
  conversion factors are EMPIRICAL for this twin's fringe width (they depend on defocus, voltage, pixel size); on
  another instrument they must be re-measured with particles of known size. They are returned in the result.
- The size window is widened by +-0.5 pixel (edge localisation uncertainty of one outline: +-0.5 px per side
  = +-1 px in diameter in the worst case, +-0.5 px as a typical bias), so that particles near the window edges are
  not lost to rounding of the outline; the aspect window is used as given.
- Positions = start readback + image->stage matrix x (pixel offset from the first tile's centre) x pixel size.
  Limitation: the readback is the commanded position; the true start position differs by the stage travel error
  of earlier moves (tens to hundreds of nm), which no image can reveal.
- Not modelled (and why it is acceptable): drift (<= 0.2 nm over a run, 0.07 px); Cs (only changes the fringe pattern
  by a fraction of a pixel at 20 kx); image rotation is measured (not assumed); noise is handled by the 3 sigma
  threshold on a locally measured sigma.
- State: magnification, intensity (brightness), defocus and the stage position are restored at the end (also on
  error). Beam shift / tilt and stage tilt are never touched. Apertures are never touched. Lens hysteresis can leave
  a residual of a few nm in true defocus after the -3 um excursion (measured 0.001-6 nm on the twin, far below the
  50 nm focus tolerance); the readback is set back exactly.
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


def _grab(m, n, exp):
    im = m.acquisition.acquire_camera_image(CAM, n, exp)
    _COUNT[0] += 1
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


RULE = dict(rod_asp=1.6, f_au=0.48, f_round=0.72, au_dark=-1.5, au_max=36.0, f_rodk=0.9, l_max=300.0)


def _classify(dA, L, W, dark, rule=RULE):
    """(volume-equivalent diameter nm, aspect L/d) from the fringe-inflated measurements, or None (not a particle).
    - elongated (moment L/W > rod_asp): rod. Fringes add ~1x the width on each side and the projected length is a
      bit short; eqd of a cylinder = (1.5 d^2 L)^(1/3).
    - compact and very dark and small: dense metal sphere, strong halo: eqd ~ f_au * dA.
    - other compact ones (cubes): eqd ~ f_round * dA.
    - very long objects (> l_max) are hole edges of the support film, not particles.
    The numeric factors are empirical for this twin's fringe width (see the module docstring)."""
    if L > rule["l_max"]:
        return None
    asp = L / max(W, 1e-6)
    if asp > rule["rod_asp"]:
        dr = max((W - 1.85) / 2.16, 2.0)
        lr = max((L + 8.5) / 1.16, dr)
        return rule["f_rodk"] * (1.5 * dr * dr * lr) ** (1.0 / 3.0), max(lr / dr, asp)
    if dark < rule["au_dark"] and dA < rule["au_max"]:
        return rule["f_au"] * dA, 1.0
    return rule["f_round"] * dA, 1.0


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


def _read(getter):
    try:
        return getter()
    except Exception:
        return None


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), step_nm=2000.0, n=1024, exposure=4.0,
        defocus_um=-3.0, mag=20000, debug=False):
    m = microscope
    t0 = time.time()
    _COUNT[0] = 0
    p0 = m.specimen.stage.position
    x0, y0 = p0.x, p0.y
    # remember what the operator had, to restore it at the end
    mag0 = _read(lambda: m.optics.magnification.value)
    int0 = _read(lambda: m.optics.intensity)
    def0 = _read(lambda: m.optics.focusing.tem.defocus)
    try:
        res = _measure_all(m, x0, y0, size_nm, aspect, step_nm, n, exposure, defocus_um, mag, debug, def0)
    except Exception as ex:
        res = {"positions_nm": [], "error": repr(ex)}
    finally:
        try:
            m.specimen.stage.absolute_move(StagePosition(x=x0, y=y0))
        except Exception:
            pass
        restored = {"magnification": False, "intensity": False, "defocus": False}
        if mag0 is not None:
            try:
                m.optics.magnification.value = mag0
                restored["magnification"] = True
            except Exception:
                pass
        if int0 is not None:
            try:
                m.optics.intensity = int0
                restored["intensity"] = True
            except Exception:
                pass
        if def0 is not None:
            try:
                m.optics.focusing.tem.defocus = def0
                restored["defocus"] = True
            except Exception:
                pass
    res["restored"] = restored
    res["n_images"] = _COUNT[0]
    res["seconds"] = time.time() - t0
    return res


def _measure_all(m, x0, y0, size_nm, aspect, step_nm, n, exposure, defocus_um, mag, debug, def0):
    px = 2.9e-9
    try:
        mags = list(m.optics.magnification.available_values)
        m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / mag)))
    except Exception:
        pass
    try:
        m.optics.focusing.tem.defocus = (def0 if def0 is not None else 0.0) + defocus_um * 1e-6
    except Exception:
        pass
    # spread the beam so that the whole field is lit
    lit_ok = None
    try:
        d, px = _grab(m, 256, 0.05)
        lit_ok = bool((d > 0.3 * np.percentile(d, 99)).mean() >= 0.97)
        if not lit_ok:
            for it in (0.6, 0.65, 0.55, 0.7, 0.3):
                m.optics.intensity = it
                d, px = _grab(m, 256, 0.05)
                lit_ok = bool((d > 0.3 * np.percentile(d, 99)).mean() > 0.97)
                if lit_ok:
                    break
    except Exception:
        pass

    # 3 x 3 raster as a spiral: every step is a pure stage-x or pure stage-y move, so the image displacement
    # of each step gives the direction of that stage axis on the camera (the travel length is not exact)
    grid = [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
    tiles = []
    for (i, j) in grid:
        try:
            m.specimen.stage.absolute_move(StagePosition(x=x0 + i * step_nm * 1e-9, y=y0 + j * step_nm * 1e-9))
        except Exception:
            continue
        d, px = _grab(m, n, exposure)
        tiles.append(dict(ij=(i, j), x=_prep(d)))
    res = _analyse(tiles, px, n, x0, y0, size_nm, aspect, debug)
    res["illumination_flat"] = lit_ok
    res["pixel_size_nm"] = px * 1e9
    res["defocus_step_um"] = defocus_um
    res["size_rules"] = dict(RULE)
    if debug:
        res["tiles"] = [(t["ij"], t["x"].astype(np.float32)) for t in tiles]
        res["px"] = px; res["x0y0"] = (x0, y0)
    return res


def _analyse(tiles, px, n, x0, y0, size_nm, aspect, debug=False, rule=None):
    """stitch the tiles, detect and classify particles; positions in stage nm."""
    rule = rule or RULE
    pxn = px * 1e9
    tol = 0.5 * pxn   # +-0.5 px edge localisation tolerance on the equivalent diameter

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
    axes_measured = bool(np.hypot(*ux) > 0 and np.hypot(*uy) > 0)
    if axes_measured:
        B = np.vstack([ux / np.hypot(*ux), uy / np.hypot(*uy)])  # rows: camera (row, col) direction of stage +x, +y
    else:
        B = np.eye(2)
    U, _, Vt = np.linalg.svd(B)
    Rimg = U @ Vt  # stage vector -> image vector (row, col) is v_stage @ Rimg; inverse is the transpose
    found = []
    edge = 10
    for k, t in enumerate(tiles):
        if k not in linked:
            continue
        for det in _detect(t["x"], px):
            r, c = det[:2]
            ca = _classify(*det[2:], rule=rule)
            if ca is None:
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
        if not (size_nm[0] - tol <= eqd <= size_nm[1] + tol and aspect[0] <= a <= aspect[1]):
            continue
        if abs(vx) > 3000 or abs(vy) > 3000:
            continue
        pos.append([x0 * 1e9 + vx, y0 * 1e9 + vy])
    res = {"positions_nm": pos, "n_tiles": len(tiles), "n_linked_tiles": len(linked), "n_detected": len(kept),
           "image_to_stage": Rimg.T.tolist(), "axes_measured": axes_measured, "links": len(eqs),
           "size_tolerance_nm": tol,
           "image_rotation_deg": float(math.degrees(math.atan2(Rimg.T[1][0], Rimg.T[0][0])))}
    if debug:
        res["detections"] = [[x0 * 1e9 + f[0], y0 * 1e9 + f[1]] + [float(v) for v in f[2:]] for f in kept]
    return res
