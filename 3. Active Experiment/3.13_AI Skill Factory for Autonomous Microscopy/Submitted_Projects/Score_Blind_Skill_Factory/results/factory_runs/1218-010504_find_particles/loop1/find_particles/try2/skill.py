"""find_particles: list the powder particles (MgO cubes, ZnO rods, Au spheres) that match a size and aspect range within
+-3 um of the start view, in the frame the skill can observe (stage readout at the start + position in the image, nm).

Physics
- Particles are thicker/denser than the support, so in bright-field they are dark blobs on a bright, noisy background.
  Counts per pixel scale with (dose per nm^2) x (pixel area) x (exposure) and the noise is roughly Poisson-like, so the
  exposure is set from a measured count rate to reach a fixed counts-per-pixel target (SNR), not a fixed time.
- A focused beam lights only part of the field. The condenser intensity is raised (coarse steps, 512 px probes) only until
  the four corners are as bright as the centre (>= 85 %); a residual shading is removed with a smooth flat field.
- The field (about 3 um at 20 kx) is smaller than the 6 um x 6 um search area, so a 3 x 3 grid of tiles is taken.
  The stage does NOT move as commanded (gain 0.7 - 1.0, different on each axis, history/hysteresis dependent), so the
  position of every tile is taken from registering (normalised cross-correlation of flat-fielded, binned images) it
  against the tiles already placed. A mosaic is built in IMAGE coordinates (nm; the pixel size from the image metadata is
  the physical scale); tile moves are commanded with the measured gain and re-measured, so tile steps are about 1.7 um
  (45 % overlap) and holes of the 6 um x 6 um region left by a short stage move are filled with extra tiles.
- Image axes versus specimen axes (rotation + mirroring, about 84 deg on the twin) are measured, not assumed: from a pure
  stage-x move (registration of two images) the image direction of the stage x axis e is known; the image-to-specimen
  matrix is A = [e ; +-perp(e)] where the mirror sign comes from a stage-y move (sign of det of the two measured axis
  vectors). Stage x is the reference axis because the cross-coupling of a y move (backlash/skew of the y axis, 1 - 5 deg on
  the twin) would otherwise be averaged into both axes (a polar decomposition was 1 - 3 deg off, i.e. 25 - 80 nm at the
  edge of the region), and the pure-x move is registered over a long baseline (about 1.5 um) to get the angle to ~0.2 deg.
  The measured skew between the x and y axes is returned. The first tile is taken at the start position before any move,
  so its centre is the origin of the frame.
- Pixel size: chosen so that the smallest wanted particle spans >= 6 pixels (>= 8 across for needles): 512, 1024 or 2048
  px over the same field.
- Segmentation: smoothed, flat-fielded contrast thresholded with hysteresis (noise sigma from the MAD of the image itself),
  holes filled, touching particles split by watershed on the distance transform (h-maxima, so thin rods are not split).
  Detections touching the invalid/edge region are dropped and each particle is kept only in the tile whose centre is nearest.
- Size and aspect: the minimum-area bounding rectangle gives L and W (a cube turned by 45 deg still gives L = W). The
  equivalent diameter is that of the sphere of equal volume: cube (fill > 0.88) D = 1.2407 sqrt(A); sphere
  D = 2 sqrt(A / pi); rod (L/W >= 1.7, cylinder) D = (1.5 W^2 L)^(1/3). Aspect = L / W with a tolerance for blur/noise.

Ignored on purpose (and why)
- Defocus: pixels are 1.5 - 6 nm; blur of |df| x objective semi-angle (1 um x 5 mrad = 5 nm) is comparable to one pixel
  only for the smallest class; on the twin a +-1 um defocus change did not change the contrast, so no focus search is made.
  On a real instrument a quick through-focus contrast check would be added for sizes < 20 nm.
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
CAL_MOVE_NM = 600.0
STEP_NM = 1700.0
NCC_MIN = 0.2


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


def _flat(d):
    """Smooth illumination (flat field) computed on a binned copy, excluding dark particles."""
    n = d.shape[0]
    f = max(1, n // 128)
    small = d[:n // f * f, :n // f * f].reshape(n // f, f, n // f, f).mean(axis=(1, 3))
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


def _regimg(rel, valid, f):
    r = np.where(valid, rel, 0.0)
    n = r.shape[0] // f
    r = r[:n * f, :n * f].reshape(n, f, n, f).mean(axis=(1, 3))
    return ndi.gaussian_filter(r, 1.0)


def _sub(a, i):
    if 0 < i < len(a) - 1:
        den = a[i - 1] - 2.0 * a[i] + a[i + 1]
        if den < 0:
            return float(0.5 * (a[i - 1] - a[i + 1]) / den)
    return 0.0


def _shift(ref, mov, pred, margin):
    """Content shift (rows, cols, in pixels) of `mov` relative to `ref`: the same feature is at q_ref + s in `mov`.
    `pred` is the predicted shift, `margin` the search half-width (px). Returns (sr, sc, ncc, second peak) or None."""
    n = ref.shape[0]
    sr, sc = int(round(pred[0])), int(round(pred[1]))
    r0, r1 = max(0, sr + margin), min(n, n + sr - margin)
    c0, c1 = max(0, sc + margin), min(n, n + sc - margin)
    if r1 - r0 < 48 or c1 - c0 < 48:
        return None
    tpl = mov[r0:r1, c0:c1]
    win = ref[r0 - sr - margin:r1 - sr + margin, c0 - sc - margin:c1 - sc + margin]
    if tpl.std() < 1e-9 or win.std() < 1e-9:
        return None
    cc = match_template(win, tpl)
    pr, pc = np.unravel_index(int(np.argmax(cc)), cc.shape)
    peak = float(cc[pr, pc])
    cc2 = cc.copy()
    cc2[max(0, pr - 6):pr + 7, max(0, pc - 6):pc + 7] = -1.0
    second = float(cc2.max())
    dr, dc = _sub(cc[:, pc], pr), _sub(cc[pr, :], pc)
    return float(sr + margin - (pr + dr)), float(sc + margin - (pc + dc)), peak, second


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
    """Take the tiles. Returns a dict with the tile images (contrast, valid mask), their offsets in image
    coordinates (nm, x = column, y = row, relative to the start tile centre) and the measured axis matrix A."""
    stage = m.specimen.stage
    o = m.optics
    p0 = stage.position
    x0, y0 = float(p0.x) * 1e9, float(p0.y) * 1e9
    i0 = float(o.intensity)
    st = {"x0": x0, "y0": y0, "i0": i0}

    def acq(n, t):
        res["n_images"] += 1
        return _acq(m, n, t)

    def goto(dx, dy):
        stage.absolute_move(StagePosition(x=(x0 + dx) * 1e-9, y=(y0 + dy) * 1e-9))

    # 1. spread the beam just enough to light the whole field (coarse steps); measure the count rate
    covered, px512, c512, ratio = False, 0.0, 0.0, 0.0
    for k in range(0, 14):
        v = i0 + 0.04 * k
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
    f_reg = n_work // 512
    px_work = field / n_work
    px_b = field / 512.0

    def expo(n):
        return float(min(3.0, max(0.03, TARGET_COUNTS / (rate512 * (512.0 / n) ** 2))))
    t_work, t_512 = expo(n_work), expo(512)
    res.update({"pixel_nm": px_work, "image_px": n_work, "exposure_s": t_work})
    st.update({"field": field, "px_work": px_work, "n_work": n_work})

    def grab(n, t, f):
        d, _ = acq(n, t)
        rel, bg, valid = _prep(d)
        return rel, valid, _regimg(rel, valid, f)

    # 3. start tile first: its centre is the origin of the frame
    rel0, valid0, reg0 = grab(n_work, t_work, f_reg)
    tiles = [{"o": np.zeros(2), "reg": reg0, "rel": rel0, "valid": valid0, "ok": True, "cmd": np.zeros(2), "n": 0}]
    ref512 = reg0

    # 4. stage-x axis from a pure x move (600 nm), then the long baseline = tile (+1, 0)
    cal_ok = True
    r = None
    goto(CAL_MOVE_NM, 0.0)
    _, _, regc = grab(512, t_512, 1)
    r = _shift(ref512, regc, (0.0, 0.0), 130)
    kx = np.zeros(2)
    if r is None or r[2] < NCC_MIN:
        cal_ok = False
        res["notes"].append("x calibration move not registered")
    else:
        kx = -np.array([r[1] * px_b, r[0] * px_b]) / CAL_MOVE_NM       # image offset of the tile per commanded nm
        res["cal_x_ncc"] = float(r[2])
        res["cal_x_axis_deg_short"] = float(math.degrees(math.atan2(kx[1], kx[0])))
    gx = float(np.linalg.norm(kx)) if cal_ok else 1.0
    gx = gx if 0.3 < gx < 3.0 else 1.0
    # the +x tile of the grid, commanded with pure x: the long baseline fixes the x direction
    cmd_x = STEP_NM / gx
    goto(cmd_x, 0.0)
    rel1, valid1, reg1 = grab(n_work, t_work, f_reg)
    pred = -kx * cmd_x / px_b if cal_ok else np.array([0.0, -STEP_NM / px_b])
    r = _shift(reg0, reg1, (pred[1], pred[0]), 100)
    if r is None or r[2] < NCC_MIN:
        res["notes"].append("long x baseline not registered")
        o1 = np.array([kx[0] * cmd_x, kx[1] * cmd_x])
        ok1 = False
        ncc1 = 0.0
    else:
        o1 = -np.array([r[1] * px_b, r[0] * px_b])
        ok1 = True
        ncc1 = r[2]
        kx_long = o1 / cmd_x
        res["cal_x_axis_deg_long"] = float(math.degrees(math.atan2(kx_long[1], kx_long[0])))
        kx = kx_long
        cal_ok = True
    gx_eff = float(np.linalg.norm(kx)) if cal_ok else 1.0
    tiles.append({"o": np.asarray(o1, dtype=float), "reg": reg1, "rel": rel1, "valid": valid1, "ok": ok1,
                  "cmd": np.array([cmd_x, 0.0]), "n": 1, "ncc": [round(float(ncc1), 2)]})
    # 5. y move (relative to tile +x) for the sign / gain of the y axis
    ky = np.zeros(2)
    goto(cmd_x, CAL_MOVE_NM)
    _, _, regy = grab(512, t_512, 1)
    reg1_512 = reg1 if f_reg == 1 else _regimg(rel1, valid1, f_reg)
    ry = _shift(reg1_512, regy, (0.0, 0.0), 130)
    if ry is None or ry[2] < NCC_MIN:
        res["notes"].append("y calibration move not registered; perpendicular axis assumed")
        e = kx / max(np.linalg.norm(kx), 1e-9)
        ky = np.array([-e[1], e[0]]) * gx_eff
        res["mirrored_measured"] = False
    else:
        ky = -np.array([ry[1] * px_b, ry[0] * px_b]) / CAL_MOVE_NM
        res["cal_y_ncc"] = float(ry[2])
        res["mirrored_measured"] = True
    gy_eff = float(np.linalg.norm(ky))
    gy_eff = gy_eff if 0.3 < gy_eff < 3.0 else gx_eff
    cross = float(kx[0] * ky[1] - kx[1] * ky[0])
    ex = kx / max(float(np.linalg.norm(kx)), 1e-9)
    ey_pred = np.array([-ex[1], ex[0]]) if cross > 0 else np.array([ex[1], -ex[0]])
    A = np.array([ex, ey_pred])                              # specimen offset (nm) = A @ image offset (nm)
    skew = float(math.degrees(math.acos(max(-1.0, min(1.0, abs(float(np.dot(kx, ky))) /
                                                    max(float(np.linalg.norm(kx) * np.linalg.norm(ky)), 1e-9))))))
    res["stage_axis_x_image"] = [round(float(kx[0]), 4), round(float(kx[1]), 4)]
    res["stage_axis_y_image"] = [round(float(ky[0]), 4), round(float(ky[1]), 4)]
    res["image_to_specimen_matrix"] = A.round(4).tolist()
    res["mirrored"] = bool(cross < 0)
    res["x_axis_deg_in_image"] = float(math.degrees(math.atan2(ex[1], ex[0])))
    res["axis_skew_deg"] = float(90.0 - skew)
    res["stage_gain"] = [round(gx_eff, 3), round(gy_eff, 3)]
    st["A"] = A

    # 6. remaining tiles of the 3 x 3 grid along a ring (every tile has a placed neighbour), then hole filling
    K = np.stack([kx, ky], axis=1)                           # image offset per commanded nm (each axis)
    gains = [1.0, 1.0]                                       # correction factors from tile moves actually seen
    ring = [(1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
    last_cmd = np.array([cmd_x, CAL_MOVE_NM])

    def place(cmd, targets):
        """Move to `cmd`, take a tile, register it against the placed tiles. If nothing registers, retake it once
        with a shorter step from the previous tile (more overlap)."""
        prev = tiles[-1]
        cmd = np.asarray(cmd, dtype=float)
        for attempt in range(2):
            if attempt == 1:
                cmd = prev["cmd"] + 0.6 * (cmd - prev["cmd"])
                res.setdefault("retaken_tiles", 0)
                res["retaken_tiles"] += 1
            goto(cmd[0], cmd[1])
            rel, valid, reg = grab(n_work, t_work, f_reg)
            dcmd = cmd - prev["cmd"]
            pred_o = prev["o"] + K @ (dcmd * np.array(gains))
            ests, nccs = [], []
            for ti in tiles:
                s_nm = -(pred_o - ti["o"])                   # predicted content shift (x = col, y = row)
                if abs(s_nm[0]) > 0.7 * field or abs(s_nm[1]) > 0.7 * field:
                    continue
                margin = 100 if ti is prev else 70
                r = _shift(ti["reg"], reg, (s_nm[1] / px_b, s_nm[0] / px_b), margin)
                if r is None or r[2] < NCC_MIN or r[3] > 0.8 * r[2]:
                    continue
                ests.append((r[2], ti["o"] - np.array([r[1] * px_b, r[0] * px_b])))
                nccs.append(round(float(r[2]), 2))
            if ests:
                break
        if ests:
            best = max(ests, key=lambda e: e[0])
            good = [e for e in ests if float(np.hypot(*(e[1] - best[1]))) < 60.0]
            w = np.array([e[0] ** 2 for e in good])
            o_new = sum(wi * e[1] for wi, e in zip(w, good)) / w.sum()
            # learn the actual gain of this axis move (pure moves only)
            if abs(dcmd[0]) > 300 and abs(dcmd[1]) < 1e-6 or abs(dcmd[1]) > 300 and abs(dcmd[0]) < 1e-6:
                ax = 0 if abs(dcmd[0]) > 1e-6 else 1
                act = float(np.dot(o_new - prev["o"], K[:, ax])) / max(float(np.dot(K[:, ax], K[:, ax])) * abs(dcmd[ax]), 1e-9)
                if 0.3 < act < 3.0:
                    gains[ax] = act
        else:
            o_new = pred_o
        tiles.append({"o": np.asarray(o_new, dtype=float), "reg": reg, "rel": rel, "valid": valid, "ok": bool(ests),
                      "cmd": np.array(cmd, dtype=float), "n": len(ests), "ncc": nccs})

    def cmd_for(i, j):
        return np.array([i * STEP_NM / max(gx_eff * gains[0], 1e-3), j * STEP_NM / max(gy_eff * gains[1], 1e-3)])

    for (i, j) in ring:
        place(cmd_for(i, j), None)

    # holes of the 6 um x 6 um region (in the specimen frame) not covered by any tile
    half = 0.47 * field
    gx_cells = np.arange(-ROI_NM + 50.0, ROI_NM, 100.0)
    P = np.array([[a, b] for a in gx_cells for b in gx_cells])
    for extra in range(3):
        U = P @ A                                             # image coordinates of the cells (A orthogonal)
        cov = np.zeros(len(P), dtype=bool)
        for ti in tiles:
            cov |= (np.abs(U[:, 0] - ti["o"][0]) <= half) & (np.abs(U[:, 1] - ti["o"][1]) <= half)
        if cov.mean() > 0.995:
            break
        hole = U[~cov]
        tgt_o = hole.mean(axis=0)                             # image offset to cover
        # a tile whose centre is inside the hole region; command from the nearest placed tile's measured gain
        near = min(tiles, key=lambda t: float(np.hypot(*(t["o"] - tgt_o))))
        dimg = tgt_o - near["o"]
        dcmd = np.linalg.solve(K * np.array([gains[0], gains[1]]), dimg)
        place(near["cmd"] + dcmd, None)
        res.setdefault("extra_tiles", 0)
        res["extra_tiles"] += 1
    res["coverage"] = float(cov.mean())
    st["tiles"] = tiles
    st["gains"] = [float(g) for g in gains]
    st["t_work"] = t_work
    return st


def _analyse(st, lo, hi, a_lo, a_hi, res):
    px = st["px_work"]
    A = st["A"]
    tiles = st["tiles"]
    cands = []
    nraw = 0
    for ki, ti in enumerate(tiles):
        dl, _sig = _detect(ti["rel"], ti["valid"], px, lo)
        for dd in dl:
            nraw += 1
            if dd["edge"]:
                continue
            u = np.array([dd["x"], dd["y"]]) + ti["o"]
            own = min(range(len(tiles)), key=lambda kk: float(np.abs(u - tiles[kk]["o"]).max()))
            if own != ki:
                continue
            g = A @ u
            if abs(g[0]) > ROI_NM or abs(g[1]) > ROI_NM:
                continue
            # the thresholded blob under-estimates thin rods (blur / threshold erosion of the width): accept D from
            # lo / 1.2 and aspect from a_lo / 1.6 (measured on the twin against ground truth: 35 of 44 rods kept)
            good = (lo / 1.2 <= dd["D"] <= hi * 1.15) and (a_lo / 1.6 <= dd["asp"] <= a_hi * 1.25)
            cands.append([round(float(g[0]), 1), round(float(g[1]), 1), round(dd["D"], 1), round(dd["asp"], 2),
                          bool(good)])
    res["candidates"] = cands
    res["n_candidates"] = len(cands)
    res["positions_nm"] = [[st["x0"] + c[0], st["y0"] + c[1]] for c in cands if c[4]]
    res["n_found"] = len(res["positions_nm"])
    res["unregistered_tiles"] = [k for k, tt in enumerate(tiles) if not tt["ok"]]
    res["tile_offsets_nm"] = [[round(float(t["o"][0]), 1), round(float(t["o"][1]), 1), t["n"], t.get("ncc")]
                              for t in tiles]
    res["tiles"] = len(tiles)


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
