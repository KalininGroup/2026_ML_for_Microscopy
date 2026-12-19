"""find_particles: list the powder particles (MgO cubes, ZnO rods, Au spheres) that match a size and aspect range within
+-3 um of the start view, in the frame the skill can observe (stage readout at the start + position in the image, nm).

Physics
- Particles are thicker/denser than the support, so in bright-field they are dark blobs on a bright, noisy background.
  Counts per pixel scale with (dose per nm^2) x (pixel area) x (exposure), so the exposure is set from a measured count
  rate to reach a fixed counts-per-pixel target (a fixed signal-to-noise), not a fixed time.
- A focused beam lights only part of the field. The condenser intensity is raised (coarse steps, 512 px probes) only until
  the four corners are as bright as the centre (>= 85 %); a residual shading is divided out with a smooth flat field.
- The field (about 3 um at 20 kx) is smaller than the 6 um x 6 um search area, so a 3 x 3 grid of tiles with a step of half
  a field (50 % overlap) is taken. The stage does NOT move as commanded (gain 0.65 - 1.0, different per axis and per
  move: calibration error and hysteresis), so the position of every tile comes from registering the images against the
  tiles already placed, never from the command. Registration is a masked, normalised cross-correlation computed by FFT over
  all shifts (so a wrong prediction of the stage move cannot hide the peak) and then refined at the full binned resolution.
  The peak must be well above the second-highest peak (otherwise the tile is not placed and is retaken with a shorter step).
- Calibration of the stage-to-image map: one pure stage-x move and one pure stage-y move from the start position (about
  1 um, 67 % overlap), each registered against the first tile. A failed registration is retried with a different step.
  The tile offsets (image coordinates, nm) are then fitted again by least squares (image offset = K x commanded move) after
  every tile, and used only to predict the next tile.
- Image axes versus specimen axes (rotation + mirroring) are measured, not assumed: the image direction of the stage x axis
  gives the rotation, the sign of det[kx, ky] (kx, ky = image offset per commanded nm of x and y moves) gives the mirror.
  The skew between the axes is measured and returned (the specimen frame is taken as orthogonal; the twin shows < 0.1 deg).
  If the y move cannot be registered the mirror sign is NOT measured: this is flagged in the return value.
- Pixel size: chosen so that the smallest wanted particle spans >= 6 pixels (>= 8 across for needles): 512, 1024 or 2048
  px over the same field.
- Segmentation: smoothed, flat-fielded contrast thresholded with hysteresis (noise sigma from the MAD of the image itself),
  holes filled, touching particles split by watershed on the distance transform (h-maxima, so thin rods are not split).
  Detections touching the invalid/edge region are dropped and each particle is kept only in the tile whose centre is
  nearest to it.
- Size and aspect: the minimum-area bounding rectangle gives L and W (a cube turned by 45 deg still gives L = W). The
  equivalent diameter is that of the sphere of equal volume: cube (fill > 0.88) D = 1.2407 sqrt(A); sphere
  D = 2 sqrt(A / pi); rod (L/W >= 1.7, cylinder) D = (1.5 W^2 L)^(1/3).
  A blurred, thresholded blob has a width uncertain by about +-0.5 px per side; for the thinnest wanted rod (6-8 px wide)
  that is about +-10 % in D, so the size window is widened by 10 %. The measured aspect of a blurred rod is always lower
  than the real one (the width is inflated by blur), so the lower aspect bound is divided by 1.8; round particles stay near
  1 and only noise raises them, so the upper bound is multiplied by 1.35.
  Known limit (reported, not hidden): a particle whose contrast is below the support-texture noise at the dose used
  cannot be seen, and the shape of rods only a few pixels wide is noisy; both lower recall / precision.

Ignored on purpose (and why)
- Defocus: pixels are 1.5 - 6 nm; blur of |df| x objective semi-angle (1 um x 5 mrad = 5 nm) is comparable to one pixel
  only for the smallest class; the segmentation is done on the blurred image anyway. On a real instrument a quick
  through-focus contrast check would be added for sizes < 20 nm.
- Specimen drift: exposures are <= 3 s and tiles are registered, so a drift of 0.1 nm/s moves a tile by < 1 nm.
- Spherical aberration does not matter for blob positions at this resolution (delocalisation < 1 nm).

Restored at the end: stage position, condenser intensity. Magnification, defocus, beam shift/tilt are never changed.
Returned: positions plus the measured quantities (axis vectors, skew, mirror, gains, pixel size, exposure, intensity used,
tile offsets and registration quality, number of images, candidates)."""
import math

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import match_template
from skimage.filters import apply_hysteresis_threshold
from skimage.morphology import h_maxima
from skimage.segmentation import watershed
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Find powder particles of a given equivalent diameter and aspect ratio within +-3 um of the "
                        "start view by tiled bright-field imaging with registered tiles.",
         "parameters": {"size_nm": "[min, max] equivalent diameter, nm", "aspect": "[min, max] length / width"}}

ROI_NM = 3000.0
TARGET_COUNTS = 30000.0
NCC_MIN = 0.3
D_TOL = 1.1         # +-0.5 px per side on the width of the thinnest wanted rod -> about +-10 % in equivalent diameter
D_RODCUT = 1.1     # lower size bound divisor for elongated blobs whose ends are cut by noise
A_LOW = 1.8         # measured aspect of a blurred, thresholded rod is 20 - 55 % below the real one (width inflated by blur)
A_HIGH = 1.35       # measured aspect of a round blob (cube / sphere) stays near 1: only noise raises it


def _acq(m, n, t):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, int(n), float(t))
    return np.asarray(im.data, dtype=float), float(im.metadata.binary_result.pixel_size.x) * 1e9


def _illum(d):
    """(corner/centre brightness ratio, centre counts) of a probe image."""
    h = d.shape[0]
    c = float(np.median(d[int(0.4 * h):int(0.6 * h), int(0.4 * h):int(0.6 * h)]))
    p = max(2, int(0.08 * h))
    cs = [d[:p, :p], d[:p, -p:], d[-p:, :p], d[-p:, -p:]]
    return min(float(np.median(x)) for x in cs) / max(c, 1e-9), c


def _bin(x, f):
    n = x.shape[0] // f
    return x[:n * f, :n * f].reshape(n, f, n, f).mean(axis=(1, 3))


def _flat(d):
    """Smooth illumination (flat field) computed on a binned copy, excluding dark particles."""
    n = d.shape[0]
    f = max(1, n // 128)
    small = _bin(d, f)
    s = max(2.0, small.shape[0] / 10.0)
    b = ndi.gaussian_filter(small, s, mode="nearest")
    keep = (small > 0.95 * b).astype(float)
    num = ndi.gaussian_filter(small * keep, s, mode="nearest")
    den = ndi.gaussian_filter(keep, s, mode="nearest")
    b = num / np.maximum(den, 1e-6)
    bg = ndi.zoom(b, f, order=1, mode="nearest") if f > 1 else b
    return bg[:n, :n]


def _prep(d):
    """Relative contrast image (d / flat - 1), flat field and the mask of usable pixels."""
    n = d.shape[0]
    bg = _flat(d)
    cen = float(np.median(bg[n // 4:3 * n // 4, n // 4:3 * n // 4]))
    valid = bg > 0.5 * cen
    valid[:3, :] = False
    valid[-3:, :] = False
    valid[:, :3] = False
    valid[:, -3:] = False
    rel = d / np.maximum(bg, 1e-9) - 1.0
    return rel, bg, valid


def _regimgs(rel, valid):
    """Registration images: 512 px (smoothed contrast, valid mask) and the same binned once more to 256 px."""
    f = max(1, rel.shape[0] // 512)
    r = _bin(np.where(valid, rel, 0.0), f)
    mk = (_bin(valid.astype(float), f) > 0.99).astype(float)
    r = ndi.gaussian_filter(r, 1.0) * mk
    return {"r512": r, "m512": mk, "r256": _bin(r, 2), "m256": (_bin(mk, 2) > 0.99).astype(float)}


def _corr(x, y, p):
    """c[s] = sum_q x(q) y(q + s), s = index - p/2 (zero padded)."""
    fx = np.fft.rfft2(x, (p, p))
    fy = np.fft.rfft2(y, (p, p))
    return np.fft.fftshift(np.fft.irfft2(np.conj(fx) * fy, (p, p)))


def _sub(a, i):
    if 0 < i < len(a) - 1:
        den = a[i - 1] - 2.0 * a[i] + a[i + 1]
        if den < 0:
            return float(0.5 * (a[i - 1] - a[i + 1]) / den)
    return 0.0


def _register(ref, mov, pred, rad, min_frac):
    """Content shift (rows, cols; 512-px units) of tile `mov` relative to tile `ref`: the feature at q in `ref` is at q + s
    in `mov`. Masked normalised cross-correlation over all shifts at 256 px (peak limited to |s - pred| <= rad, pred and rad
    in 512-px units; pred None = anywhere), refined at 512 px. Returns (sr, sc, ncc, second/peak) or None."""
    ra, ma, rb, mb = ref["r256"], ref["m256"], mov["r256"], mov["m256"]
    n = ra.shape[0]
    p = 2 * n
    a, b = ra * ma, rb * mb
    cnt = _corr(ma, mb, p)
    sa, sb = _corr(a, mb, p), _corr(ma, b, p)
    sab, saa, sbb = _corr(a, b, p), _corr(a * a, mb, p), _corr(ma, b * b, p)
    nn = np.maximum(cnt, 1.0)
    va, vb, cv = saa - sa * sa / nn, sbb - sb * sb / nn, sab - sa * sb / nn
    ok = (cnt >= max(min_frac * float(ma.sum()), 200.0)) & (va > 1e-9) & (vb > 1e-9)
    ncc = np.where(ok, cv / np.sqrt(np.maximum(va * vb, 1e-18)), -1.0)
    idx = np.arange(p) - n
    if pred is not None:
        rr = np.abs(idx - pred[0] / 2.0)[:, None] <= rad / 2.0
        cc = np.abs(idx - pred[1] / 2.0)[None, :] <= rad / 2.0
        ncc = np.where(rr & cc, ncc, -1.0)
    pr, pc = np.unravel_index(int(np.argmax(ncc)), ncc.shape)
    peak = float(ncc[pr, pc])
    if peak < 0.05:
        return None
    n2 = ncc.copy()
    n2[max(0, pr - 5):pr + 6, max(0, pc - 5):pc + 6] = -1.0
    second = float(n2.max())
    s2r, s2c = idx[pr] + _sub(ncc[:, pc], pr), idx[pc] + _sub(ncc[pr, :], pc)
    sr, sc = int(round(2.0 * s2r)), int(round(2.0 * s2c))
    # refine at 512 px: template = the overlapping part of `mov`, searched +-m px around the coarse shift
    r5a, r5b = ref["r512"], mov["r512"]
    n5 = r5a.shape[0]
    m = 5
    r0, r1 = max(0, sr), min(n5, n5 + sr)
    c0, c1 = max(0, sc), min(n5, n5 + sc)
    if r1 - r0 - 2 * m < 48 or c1 - c0 - 2 * m < 48:
        return float(2.0 * s2r), float(2.0 * s2c), peak, second / max(peak, 1e-9)
    win = r5a[r0 - sr:r1 - sr, c0 - sc:c1 - sc]
    tpl = r5b[r0 + m:r1 - m, c0 + m:c1 - m]
    if tpl.std() < 1e-9 or win.std() < 1e-9:
        return float(2.0 * s2r), float(2.0 * s2c), peak, second / max(peak, 1e-9)
    cm = match_template(win, tpl)
    qr, qc = np.unravel_index(int(np.argmax(cm)), cm.shape)
    dr, dc = _sub(cm[:, qc], qr), _sub(cm[qr, :], qc)
    return float(sr + m - (qr + dr)), float(sc + m - (qc + dc)), max(peak, float(cm[qr, qc])), second / max(peak, 1e-9)


def _rect(coords):
    """Length and width (px) of the minimum-area bounding rectangle of pixel coordinates (rows, cols)."""
    best = None
    for th in np.deg2rad(np.arange(0.0, 90.0, 3.0)):
        c, s = math.cos(th), math.sin(th)
        u = coords[:, 1] * c + coords[:, 0] * s
        v = -coords[:, 1] * s + coords[:, 0] * c
        eu, ev = float(u.max() - u.min()) + 1.0, float(v.max() - v.min()) + 1.0
        if best is None or eu * ev < best[0]:
            best = (eu * ev, eu, ev)
    return max(best[1], best[2]), min(best[1], best[2])


def _diameter(area, length, width):
    """Equivalent (equal-volume sphere) diameter and aspect from the 2-D projection."""
    asp = length / max(width, 1e-9)
    if asp < 1.7:
        if area / max(length * width, 1e-9) > 0.88:
            return 1.2407 * math.sqrt(area), asp
        return 2.0 * math.sqrt(area / math.pi), asp
    return (1.5 * width * width * length) ** (1.0 / 3.0), asp


def _detect(rel, valid, px, lo):
    """Dark blobs of one tile. Returns (list of dicts, noise sigma of the smoothed contrast)."""
    n = rel.shape[0]
    sm = 1.0 if lo / px < 12 else 1.5
    rs = ndi.gaussian_filter(rel, sm)
    v = rs[valid]
    sig = max(1.4826 * float(np.median(np.abs(v - np.median(v)))), 1e-6)
    hi_k = 3.8 if lo >= 20.0 else 4.5          # peak contrast needed to seed a blob (sigma units); stricter for tiny particles
    mask = apply_hysteresis_threshold(-rs, 2.5 * sig, hi_k * sig) & valid
    mask = ndi.binary_fill_holes(mask)
    near_bad = ndi.binary_dilation(~valid, iterations=2)
    min_px = max(10, int(0.3 * lo * lo / (px * px)))
    lab, nl = ndi.label(mask, structure=np.ones((3, 3)))
    out = []
    if nl == 0:
        return out, sig
    for i, sl in enumerate(ndi.find_objects(lab)):
        r0, c0 = max(sl[0].start - 1, 0), max(sl[1].start - 1, 0)
        r1, c1 = min(sl[0].stop + 1, n), min(sl[1].stop + 1, n)
        comp = lab[r0:r1, c0:c1] == (i + 1)
        if comp.sum() < min_px:
            continue
        dist = ndi.gaussian_filter(ndi.distance_transform_edt(np.pad(comp, 1))[1:-1, 1:-1], 0.7)
        pieces = comp.astype(int)
        try:
            mk, nm = ndi.label(h_maxima(dist, max(1.0, 0.35 * float(dist.max()))))
            if nm > 1:
                pieces = watershed(-dist, mk, mask=comp)
        except Exception:
            pieces = comp.astype(int)
        for k in range(1, int(pieces.max()) + 1):
            co = np.argwhere(pieces == k)
            if len(co) < min_px:
                continue
            co = co + np.array([r0, c0])
            area = float(len(co)) * px * px
            length, width = _rect(co.astype(float))
            length, width = length * px, width * px
            dd, asp = _diameter(area, length, width)
            cr, cc = co.mean(axis=0)
            out.append({"x": (cc - (n - 1) / 2.0) * px, "y": (cr - (n - 1) / 2.0) * px, "D": dd, "asp": asp,
                        "L": length, "W": width, "edge": bool(near_bad[co[:, 0], co[:, 1]].any())})
    return out, sig


def _collect(m, lo, a_lo, res):
    """Take the tiles. Returns a dict with the tiles (contrast image, valid mask, offset in image coordinates in nm with
    x = column, y = row, relative to the start tile centre) and the measured image-to-specimen matrix A."""
    stage = m.specimen.stage
    o = m.optics
    p0 = stage.position
    x0, y0 = float(p0.x) * 1e9, float(p0.y) * 1e9
    i0 = float(o.intensity)
    st = {"x0": x0, "y0": y0, "i0": i0}

    def acq(n, t):
        res["n_images"] += 1
        return _acq(m, n, t)

    def goto(c):
        stage.absolute_move(StagePosition(x=(x0 + float(c[0])) * 1e-9, y=(y0 + float(c[1])) * 1e-9))

    # 1. spread the beam just enough to light the whole field (coarse steps); measure the count rate
    covered, px512, c512, ratio = False, 0.0, 0.0, 0.0
    for k in range(0, 18):
        v = i0 + 0.03 * k
        if v > 1.0:
            break
        o.intensity = v
        d, px512 = acq(512, 0.03)
        ratio, c512 = _illum(d)
        if ratio >= 0.85 and c512 > 0:
            covered = True
            break
    if not covered:
        o.intensity = i0
        d, px512 = acq(512, 0.03)
        ratio, c512 = _illum(d)
        res["notes"].append("illumination never covered the field; kept the start intensity")
    res["intensity_used"] = float(o.intensity)
    res["corner_to_centre"] = float(ratio)
    field = px512 * 512.0                                     # physical field of view, from the image metadata
    res["field_nm"] = field
    rate512 = max(c512, 1e-6) / 0.03                          # counts / pixel / s at 512 px

    # 2. pixel size from the smallest wanted particle, exposure from the count rate
    pxmax = lo / (8.0 if a_lo >= 2.0 else 6.0)
    n_work = 512
    while field / n_work > pxmax and n_work < 2048:
        n_work *= 2
    px_work = field / n_work
    px_b = field / 512.0
    t_work = float(min(3.0, max(0.03, TARGET_COUNTS / (rate512 * (512.0 / n_work) ** 2))))
    res.update({"pixel_nm": px_work, "image_px": n_work, "exposure_s": t_work})
    st.update({"field": field, "px_work": px_work, "n_work": n_work})

    def grab(cmd):
        d, _ = acq(n_work, t_work)
        rel, bg, valid = _prep(d)
        t = {"rel": rel, "valid": valid, "cmd": np.array(cmd, dtype=float), "o": np.zeros(2), "ok": False, "n": 0,
             "ncc": []}
        t.update(_regimgs(rel, valid))
        return t

    # 3. start tile: its centre is the origin of the frame
    t0 = grab([0.0, 0.0])
    t0["ok"] = True
    tiles = [t0]

    def move_tile(cmd):
        goto(cmd)
        return grab(cmd)

    # 4. calibration: pure x and pure y moves from the start position, registered against the start tile
    def calibrate(axis):
        for dmove in (1000.0, 500.0, 1500.0):
            cmd = [dmove, 0.0] if axis == 0 else [0.0, dmove]
            t = move_tile(cmd)
            r = _register(t0, t, None, 0.0, 0.25)
            if r is not None and r[2] >= NCC_MIN and r[3] < 0.85:
                t["o"] = -np.array([r[1] * px_b, r[0] * px_b])
                t["ok"], t["n"], t["ncc"] = True, 1, [round(float(r[2]), 2)]
                tiles.append(t)
                return t["o"] / dmove, float(r[2])
            res["notes"].append("calibration move %s %.0f nm not registered (%s)" % ("xy"[axis], dmove,
                                                                                    "none" if r is None else
                                                                                    "ncc %.2f second %.2f" % (r[2], r[3])))
        return None, 0.0

    kx, nx = calibrate(0)
    ky, ny = calibrate(1)
    cal_ok = kx is not None
    if kx is None:
        res["error"] = "stage x calibration move could not be registered"
        st["A"] = np.eye(2)
        st["tiles"] = tiles
        res["coverage"] = 0.0
        return st
    res["cal_x_ncc"], res["cal_y_ncc"] = float(nx), float(ny)
    ex = kx / max(float(np.linalg.norm(kx)), 1e-9)
    if ky is None:
        res["mirrored_measured"] = False
        res["notes"].append("y calibration failed: mirror sign NOT measured, the typical (mirrored) sense is assumed")
        ky = np.array([ex[1], -ex[0]]) * float(np.linalg.norm(kx))
    else:
        res["mirrored_measured"] = True
    cross = float(kx[0] * ky[1] - kx[1] * ky[0])
    ey = np.array([-ex[1], ex[0]]) if cross > 0 else np.array([ex[1], -ex[0]])
    A = np.array([ex, ey])                                   # specimen offset (nm) = A @ image offset (nm)
    cosang = abs(float(np.dot(kx, ky))) / max(float(np.linalg.norm(kx) * np.linalg.norm(ky)), 1e-9)
    res["axis_skew_deg"] = float(math.degrees(math.asin(min(1.0, cosang))))
    res["stage_axis_x_image"] = [round(float(kx[0]), 4), round(float(kx[1]), 4)]
    res["stage_axis_y_image"] = [round(float(ky[0]), 4), round(float(ky[1]), 4)]
    res["image_to_specimen_matrix"] = A.round(4).tolist()
    res["mirrored"] = bool(cross < 0)
    res["x_axis_deg_in_image"] = float(math.degrees(math.atan2(ex[1], ex[0])))
    res["stage_gain_cal"] = [round(float(np.linalg.norm(kx)), 3), round(float(np.linalg.norm(ky)), 3)]
    st["A"] = A

    def fit_k():
        ts = [t for t in tiles if t["ok"] and (t["cmd"] != 0).any()]
        if len(ts) < 2:
            return np.stack([kx, ky], axis=1)
        C = np.array([t["cmd"] for t in ts])
        O = np.array([t["o"] for t in ts])
        kfit, *_ = np.linalg.lstsq(C, O, rcond=None)         # O = C @ kfit
        kk = kfit.T
        if np.linalg.cond(kk) > 20.0:
            return np.stack([kx, ky], axis=1)
        return kk

    def place(cmd_target, prev):
        """Move to the commanded position, take a tile and register it against the placed tiles. If nothing registers,
        retake it once from the same neighbour with a 40 % shorter step."""
        K = fit_k()
        cmd = np.asarray(cmd_target, dtype=float)
        for attempt in range(2):
            if attempt == 1:
                cmd = prev["cmd"] + 0.6 * (cmd - prev["cmd"])
                res["retaken_tiles"] = res.get("retaken_tiles", 0) + 1
            t = move_tile(cmd)
            pred_o = prev["o"] + K @ (cmd - prev["cmd"])
            cand = []
            for ti in tiles:
                if not ti["ok"]:
                    continue
                s_nm = -(pred_o - ti["o"])                    # predicted content shift (x = col, y = row)
                if abs(s_nm[0]) > 0.8 * field or abs(s_nm[1]) > 0.8 * field:
                    continue
                cand.append((abs(s_nm[0]) + abs(s_nm[1]), ti, s_nm))
            cand.sort(key=lambda e: e[0])
            ests, nccs = [], []
            for _, ti, s_nm in cand[:4]:
                r = _register(ti, t, (s_nm[1] / px_b, s_nm[0] / px_b), 0.3 * 512.0, 0.12)
                if r is None or r[2] < NCC_MIN or r[3] > 0.85:
                    continue
                ests.append((r[2], ti["o"] - np.array([r[1] * px_b, r[0] * px_b])))
                nccs.append(round(float(r[2]), 2))
            if ests:
                best = max(ests, key=lambda e: e[0])
                good = [e for e in ests if float(np.hypot(*(e[1] - best[1]))) < 60.0]
                w = np.array([e[0] ** 2 for e in good])
                t["o"] = sum(wi * e[1] for wi, e in zip(w, good)) / w.sum()
                t["ok"], t["n"], t["ncc"] = True, len(good), nccs
                tiles.append(t)
                return t
        t["ok"], t["n"], t["ncc"] = False, 0, []
        tiles.append(t)
        return None

    # 5. 3 x 3 grid with a step of half a field (specimen frame), along a ring so that every tile has a placed neighbour
    step = 0.5 * field
    ring = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
    prev = tiles[-1] if tiles[-1]["ok"] else t0
    for (i, j) in ring:
        K = fit_k()
        o_target = A.T @ np.array([i * step, j * step])
        cmd = np.linalg.solve(K, o_target)
        near = min([t for t in tiles if t["ok"]], key=lambda t: float(np.hypot(*(t["o"] - o_target))))
        pt = place(cmd, near)
        if pt is not None:
            prev = pt

    # 6. holes of the 6 um x 6 um region (specimen frame) not covered by any placed tile: fill the largest hole
    half = 0.47 * field
    cells = np.arange(-ROI_NM + 50.0, ROI_NM, 100.0)
    P = np.array([[a, b] for a in cells for b in cells])
    U = P @ A                                                 # image coordinates of the cells (A orthogonal)
    cov = np.zeros(len(P), dtype=bool)
    for extra in range(5):
        cov = np.zeros(len(P), dtype=bool)
        for ti in tiles:
            if ti["ok"]:
                cov |= (np.abs(U[:, 0] - ti["o"][0]) <= half) & (np.abs(U[:, 1] - ti["o"][1]) <= half)
        grid = (~cov).reshape(len(cells), len(cells))
        lab, nl = ndi.label(grid)
        if nl == 0:
            break
        sizes = ndi.sum(grid, lab, index=np.arange(1, nl + 1))
        kbig = int(np.argmax(sizes)) + 1
        if sizes[kbig - 1] < 0.015 * len(P):
            break
        hole = U[(lab == kbig).ravel()]
        tgt = hole.mean(axis=0)
        okt = [t for t in tiles if t["ok"]]
        near = min(okt, key=lambda t: float(np.hypot(*(t["o"] - tgt))))
        d = tgt - near["o"]
        dist = float(np.hypot(*d))
        if dist > 0.75 * field:
            tgt = near["o"] + d * (0.75 * field / dist)
        K = fit_k()
        cmd = near["cmd"] + np.linalg.solve(K, tgt - near["o"])
        place(cmd, near)
        res["extra_tiles"] = res.get("extra_tiles", 0) + 1
    cov = np.zeros(len(P), dtype=bool)
    for ti in tiles:
        if ti["ok"]:
            cov |= (np.abs(U[:, 0] - ti["o"][0]) <= half) & (np.abs(U[:, 1] - ti["o"][1]) <= half)
    res["coverage"] = float(cov.mean())
    K = fit_k()
    res["stage_matrix_fit"] = K.round(4).tolist()
    res["stage_gain_fit"] = [round(float(np.linalg.norm(K[:, 0])), 3), round(float(np.linalg.norm(K[:, 1])), 3)]
    st["tiles"] = tiles
    return st


def _analyse(st, lo, hi, a_lo, a_hi, res):
    px = st["px_work"]
    A = st["A"]
    tiles = [t for t in st["tiles"] if t["ok"]]
    cands = []
    for ki, ti in enumerate(tiles):
        dl, _sig = _detect(ti["rel"], ti["valid"], px, lo)
        for dd in dl:
            if dd["edge"]:
                continue
            u = np.array([dd["x"], dd["y"]]) + ti["o"]
            own = min(range(len(tiles)), key=lambda kk: float(np.abs(u - tiles[kk]["o"]).max()))
            if own != ki:
                continue
            g = A @ u
            if abs(g[0]) > ROI_NM or abs(g[1]) > ROI_NM:
                continue
            # an elongated blob is often cut short by noise at its ends, which lowers D = (1.5 W^2 L)^(1/3) more than W
            d_lo = lo / D_RODCUT if (a_lo >= 2.0 and dd["asp"] >= a_lo / 1.3) else lo / D_TOL
            good = (d_lo <= dd["D"] <= hi * D_TOL) and (a_lo / A_LOW <= dd["asp"] <= a_hi * A_HIGH)
            cands.append([round(float(g[0]), 1), round(float(g[1]), 1), round(dd["D"], 1), round(dd["asp"], 2),
                          bool(good)])
    res["candidates"] = cands
    res["n_candidates"] = len(cands)
    res["positions_nm"] = [[st["x0"] + c[0], st["y0"] + c[1]] for c in cands if c[4]]
    res["n_found"] = len(res["positions_nm"])
    res["unregistered_tiles"] = [k for k, tt in enumerate(st["tiles"]) if not tt["ok"]]
    res["tile_offsets_nm"] = [[round(float(t["o"][0]), 1), round(float(t["o"][1]), 1), t["n"], t.get("ncc")]
                              for t in st["tiles"]]
    res["tiles"] = len(st["tiles"])


def run(m, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), **params):
    lo, hi = float(size_nm[0]), float(size_nm[1])
    a_lo, a_hi = float(aspect[0]), float(aspect[1])
    res = {"positions_nm": [], "n_images": 0, "notes": []}
    stage = m.specimen.stage
    o = m.optics
    p0 = stage.position
    x0, y0 = float(p0.x) * 1e9, float(p0.y) * 1e9
    i0 = float(o.intensity)
    try:
        st = _collect(m, lo, a_lo, res)
        _analyse(st, lo, hi, a_lo, a_hi, res)
    except Exception as ex:
        res["error"] = repr(ex)
    try:
        stage.absolute_move(StagePosition(x=x0 * 1e-9, y=y0 * 1e-9))
    except Exception as ex:
        res["notes"].append("stage not restored: " + repr(ex))
    try:
        o.intensity = i0
    except Exception as ex:
        res["notes"].append("intensity not restored: " + repr(ex))
    res["restored"] = ["stage x,y", "intensity"]
    return res
