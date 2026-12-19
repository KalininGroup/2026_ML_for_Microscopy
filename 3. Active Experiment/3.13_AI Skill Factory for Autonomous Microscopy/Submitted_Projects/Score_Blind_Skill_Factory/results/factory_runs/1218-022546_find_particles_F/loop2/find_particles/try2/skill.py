"""find_particles: locate particles of a given size / shape class within +-3 um of the start position.

Physics and procedure
- Particles (MgO, ZnO, Au) are dense compared with the carbon film, so in a near-focus image they are dark
  silhouettes (mass-thickness contrast); the focus readback zero is arbitrary (true defocus up to ~1 um off), so
  light particles may show only a ring of Fresnel fringes: the ring is closed and filled. Image-based focus
  finding from the film texture was tried and is too flat to be useful, so the defocus is left as it is.
- The condenser (C2 intensity) is set so that the beam floods the whole camera field.
- The +-3 um area is covered by a 3 x 3 stage raster at ~20 kx (1024 px, ~2.9 nm/px). The stage travels only
  ~75-105 % of the commanded distance, so tiles are placed by phase correlation of their overlaps (the alias of the
  correlation peak is chosen by the normalised correlation on the overlap), not by the stage readback.
- The camera axes are rotated (~84 deg, mirrored) against the stage axes. The raster is a spiral of pure stage-x and
  pure stage-y steps, so the image displacement of each step gives the exact camera direction of that stage axis
  (independent of the travel error); the two directions form the image->stage matrix.
- Particles: pixels deviating from the local background by more than k sigma (hysteresis: seed 5, extent 3 sigma). Each blob is measured by its area and second moments. Round blobs: area-equivalent diameter
  (cube / sphere average). Rods: length from the moments of a rectangle (4 sigma = 1.155 l), width = area / length,
  volume-equivalent diameter of a cylinder (1.5 d^2 l)^(1/3). Very long objects (hole edges of the support film)
  are dropped.
- Positions = start readback + image->stage matrix x (pixel offset from the first tile's centre) x pixel size.
  Limitation: the readback is the commanded position; the true start position differs by the stage travel error
  of earlier moves (tens to hundreds of nm), which no image can reveal.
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
    """normalised, flattened, slightly smoothed image for correlation / detection"""
    bg = ndi.gaussian_filter(d, 40)
    x = d / np.maximum(bg, 1e-9) - 1.0
    return x


def _texture(d):
    """robust band-passed texture level of an image (carbon film contrast), noise floor not removed"""
    x = d / max(d.mean(), 1e-9)
    b = ndi.gaussian_filter(x, 1.5) - ndi.gaussian_filter(x, 8)
    return 1.4826 * float(np.median(np.abs(b - np.median(b))))


def _focus(m, base, n=512, exp=0.5, span=1.6, npts=5):
    """true focus as a readback value: minimum of the film texture (parabola in defocus). Returns readback (m)."""
    rs = np.linspace(base - span, base + span, npts)
    vals = []
    for r in rs:
        m.optics.focusing.tem.defocus = float(r) * 1e-6
        d, _ = _grab(m, n, exp)
        vals.append(_texture(d) ** 2)
    c = np.polyfit(rs - base, np.array(vals), 2)
    if c[0] <= 0:
        return None
    v = -c[1] / (2 * c[0]) + base
    if abs(v - base) > span:
        return None
    return float(v)


def _measure(sub_mask, sl, r, sig, pxn):
    rr, cc = np.nonzero(sub_mask)
    rr = rr + sl[0].start; cc = cc + sl[1].start
    area = len(rr)
    r0, c0 = rr.mean(), cc.mean()
    cov = np.cov(np.vstack([rr - r0, cc - c0])) if area > 2 else np.eye(2)
    ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
    L = 4.0 * math.sqrt(max(ev[0], 1e-6)) * pxn
    W = 4.0 * math.sqrt(max(ev[1], 1e-6)) * pxn
    return r0, c0, area, L, W


def _classify(area, L, W, pxn, rod_asp=2.2, l_max=450.0):
    """(volume-equivalent diameter nm, aspect) of a dark silhouette, or None.
    - elongated (moment L/W > rod_asp): rod; length l = L / 1.155 (rectangle), width d = area / l,
      eqd of a cylinder = (1.5 d^2 l)^(1/3), aspect l / d.
    - compact: area-equivalent diameter (sphere) .. cube (1.24 a, a = sqrt(area)): mean of the two, aspect 1.
    - very long objects (> l_max) are hole edges of the support film, not particles."""
    if L > l_max:
        return None
    A = area * pxn * pxn
    asp = L / max(W, 1e-6)
    if asp > rod_asp:
        l = L / 1.155
        d = max(A / l, 1.0)
        l = max(l, d)
        return (1.5 * d * d * l) ** (1.0 / 3.0), l / d
    dA = math.sqrt(4 * A / math.pi)
    return 0.5 * (dA + 1.2407 * math.sqrt(A)), 1.0


def _detect(x, px, k_hi=5.0, k_lo=3.0, min_px=8):
    """Silhouettes in one tile. Returns (row, col, area_px, L, W) (nm).
    Particles are dark; away from focus (the true defocus is unknown, up to ~1 um) light particles show only a ring
    of Fresnel fringes, so |deviation| is used: hysteresis mask (seed k_hi sigma, extent k_lo sigma), closing of
    small gaps and hole filling turn rings into filled silhouettes."""
    pxn = px * 1e9
    s = ndi.gaussian_filter(x, 1.0)
    r = s - ndi.gaussian_filter(s, 20)
    sig = 1.4826 * np.median(np.abs(r - np.median(r)))
    a = np.abs(r)
    weak = a > k_lo * sig
    strong = a > k_hi * sig
    mask = ndi.binary_propagation(strong, mask=weak)
    mask = ndi.binary_fill_holes(ndi.binary_closing(mask, iterations=2))
    mask = ndi.binary_opening(mask, iterations=1)
    lab, nl = ndi.label(mask)
    out = []
    if nl == 0:
        return out
    for kk, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        sub = lab[sl] == kk
        if sub.sum() < min_px:
            continue
        r0, c0, area, L, W = _measure(sub, sl, r, sig, pxn)
        out.append((r0, c0, area, L, W))
    return out


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), step_nm=2000.0, n=1024, exposure=2.0,
        mag=20000, debug=False):
    m = microscope
    t0 = time.time()
    p0 = m.specimen.stage.position
    x0, y0 = p0.x, p0.y
    try:
        mags = list(m.optics.magnification.available_values)
        m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / mag)))
    except Exception:
        pass
    # spread the beam so that the whole field is lit
    try:
        d, px = _grab(m, 256, 0.05)
        lit = (d > 0.3 * np.percentile(d, 99)).mean()
        if lit < 0.97:
            for it in (0.6, 0.65, 0.55, 0.7, 0.3):
                m.optics.intensity = it
                d, px = _grab(m, 256, 0.05)
                if (d > 0.3 * np.percentile(d, 99)).mean() > 0.97:
                    break
    except Exception:
        pass
    focus = 0.0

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
    try:
        m.specimen.stage.absolute_move(StagePosition(x=x0, y=y0))
    except Exception:
        pass
    res = _analyse(tiles, px, n, x0, y0, size_nm, aspect, debug)
    res["focus_readback_um"] = focus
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
                a = ndi.gaussian_filter(t["x"], 1.5)
                b = ndi.gaussian_filter(tiles[idx[nb]]["x"], 1.5)
                s, pk, ncc = _shift(a, b)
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
    ok = bool(np.hypot(*ux) > 0 and np.hypot(*uy) > 0)
    if ok:
        B = np.vstack([ux / np.hypot(*ux), uy / np.hypot(*uy)])  # rows: camera (row, col) direction of stage +x, +y
    else:
        B = np.eye(2)
    U, _, Vt = np.linalg.svd(B)
    Rimg = U @ Vt  # stage vector -> image vector (row, col) is v_stage @ Rimg; inverse is the transpose
    found = []
    edge = 8
    for k, t in enumerate(tiles):
        if k not in linked:
            continue
        for det in _detect(t["x"], px):
            r, c = det[:2]
            ca = _classify(det[2], det[3], det[4], pxn)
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
    want_rod = aspect[0] >= 2.0
    pos = []
    for f in kept:
        vx, vy, eqd, a = f[:4]
        if not (size_nm[0] / 1.1 <= eqd <= size_nm[1] * 1.1):
            continue
        if want_rod:
            if a < aspect[0] / 1.2 or a > aspect[1]:
                continue
        elif a > 1.6:
            continue
        if abs(vx) > 3000 or abs(vy) > 3000:
            continue
        pos.append([x0 * 1e9 + vx, y0 * 1e9 + vy])
    res = {"positions_nm": pos, "n_tiles": len(tiles), "n_detected": len(kept),
           "image_to_stage": Rimg.T.tolist(), "links": len(eqs), "frame_measured": ok}
    if debug:
        res["detections"] = [[x0 * 1e9 + f[0], y0 * 1e9 + f[1]] + [float(v) for v in f[2:]] for f in kept]
    return res
