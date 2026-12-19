"""find_particles: list the particles of a powder (MgO cubes, ZnO rods, Au spheres) that match a size and aspect range
within +-3 um of the start view, in the frame the skill can observe (stage readout at the start + position in the
image, nm).

Physics
- Particles are thicker/denser than the support, so in bright-field they are dark blobs on a bright, noisy
  background. Counts per pixel scale with (dose per nm^2) * (pixel area) * (exposure), and the camera noise is
  roughly Poisson-like, so the exposure is set from a measured count rate to reach a fixed counts-per-pixel target
  (SNR), not from a fixed time.
- A focused beam lights only part of the field. The illumination is spread (condenser intensity raised in small
  steps) only until the four corners of the field are as bright as the centre (>= 85 %), because spreading further
  just wastes dose. A residual shading is removed with a smooth flat field.
- The field at the starting magnification (about 3 um at 20 kx) is smaller than the 6 um x 6 um search area, so a
  3x3 grid of tiles is taken (step 2/3 of the field, 1/3 overlap). The stage does not move exactly as commanded,
  and the image axes may be rotated/mirrored relative to the stage axes, so:
    * the 2x2 matrix T (stage displacement -> image content shift, including rotation / mirroring / scale) is
      measured from two small stage moves (600 nm in x and in y) registered against the start image;
    * its orthogonal part O (polar decomposition) converts image offsets to stage-frame nm (pixel size from the
      image metadata is the physical scale; the commanded stage scale is not trusted);
    * every tile is registered (normalised cross-correlation of flat-fielded, binned images) against the tiles
      already placed, starting from the prediction of T, and its true position is taken from the registration
      (the nominal position is used only if no registration is reliable, and this is reported).
  The first tile is taken at the start position before any move, so its centre is the origin of the frame.
- Pixel size: chosen so that the smallest wanted particle spans >= 6 pixels (>= 8 across for needles): 512, 1024 or
  2048 px over the same field.
- Segmentation: smoothed, flat-fielded contrast thresholded with hysteresis (2.5 / 4.5 noise sigma, sigma from the
  MAD of the image itself), holes filled, touching particles split by watershed on the distance transform
  (h-maxima, so long thin rods are not split). Detections that touch the invalid/edge region are dropped and each
  particle is kept only in the tile whose centre is nearest (so overlaps cause no duplicates and no particle is cut).
- Size and aspect: the minimum-area bounding rectangle gives length L and width W (a cube rotated by 45 deg still
  gives L = W). The equivalent diameter is that of the sphere of equal volume: cube (square projection, fill > 0.88)
  D = 1.2407 sqrt(A); sphere (round projection) D = 2 sqrt(A / pi); rod (L/W >= 1.7, cylinder) D = (1.5 W^2 L)^(1/3).
  Aspect = L / W with a tolerance for blur/noise (accepted from a_min / 1.3 to a_max * 1.25).

Ignored on purpose (and why)
- Defocus: at this magnification the field is micrometres and pixels are 1.5 - 6 nm. An out-of-focus phase-contrast
  fringe or blur of a few nm (|df| x objective semi-angle, about 1 um x 5 mrad = 5 nm) is comparable to a pixel only
  for the smallest class; on the twin a +-1 um defocus change did not change the image contrast at all, so no focus
  search is made. On a real instrument a quick through-focus contrast check would be added for sizes < 20 nm.
- Specimen drift / hysteresis: exposures are <= 3 s and tiles are registered, so a drift of 0.1 nm/s moves a tile by
  < 1 nm, far below the tolerance (0.5 D + 5 nm).
- Image rotation and mirroring are measured (T, O), not ignored. Spherical aberration does not matter for blob
  positions at this resolution (delocalisation < 1 nm).

Restored at the end: stage position, condenser intensity. Magnification, defocus, beam shift/tilt are never changed.
Returned: positions plus the measured quantities (T, pixel size, exposure, intensity used, tile corrections, number
of images, counts of candidates)."""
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
    `pred` is the predicted shift, `margin` the search half-width (px). Returns (sr, sc, ncc) or None."""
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
    dr, dc = _sub(cc[:, pc], pr), _sub(cc[pr, :], pc)
    return float(sr + margin - (pr + dr)), float(sc + margin - (pc + dc)), peak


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
    mask = apply_hysteresis_threshold(-rs, 2.5 * sig, 4.5 * sig) & valid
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


def run(m, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), **params):
    lo, hi = float(size_nm[0]), float(size_nm[1])
    a_lo, a_hi = float(aspect[0]), float(aspect[1])
    res = {"positions_nm": [], "n_images": 0, "notes": []}
    stage = m.specimen.stage
    o = m.optics
    p0 = stage.position
    x0, y0 = float(p0.x) * 1e9, float(p0.y) * 1e9
    i0 = float(o.intensity)

    def acq(n, t):
        res["n_images"] += 1
        return _acq(m, n, t)

    def goto(dx, dy):
        stage.absolute_move(StagePosition(x=(x0 + dx) * 1e-9, y=(y0 + dy) * 1e-9))

    try:
        # 1. spread the beam just enough to light the whole field; measure the count rate
        # (probes are 512 px: smaller frames are a central crop of the field, 512 px and up span the whole field)
        covered, px512, c512 = False, 0.0, 0.0
        for k in range(0, 46):
            v = i0 + 0.01 * k
            if v > 1.0:
                break
            o.intensity = v
            d, px512 = acq(512, 0.05)
            ratio, c512 = _illum(d)
            if ratio >= 0.85 and c512 > 0:
                covered = True
                break
        if not covered:
            o.intensity = i0
            d, px512 = acq(512, 0.05)
            ratio, c512 = _illum(d)
            res["notes"].append("illumination never covered the field; kept the start intensity")
        res["intensity_used"] = float(o.intensity)
        res["corner_to_centre"] = float(ratio)
        field = px512 * 512.0                                 # physical field of view, from the image metadata
        res["field_nm"] = field
        rate512 = max(c512, 1e-6) / 0.05                      # counts / pixel / s at 512 px

        # 2. pixel size from the smallest wanted particle, exposure from the count rate
        pxmax = lo / (8.0 if a_lo >= 2.0 else 6.0)
        n_work = 512
        while field / n_work > pxmax and n_work < 2048:
            n_work *= 2
        f_reg = n_work // 512
        px_work = field / n_work
        px_b = field / 512.0

        def expo(n):
            return float(min(3.0, max(0.05, TARGET_COUNTS / (rate512 * (512.0 / n) ** 2))))
        t_work, t_512 = expo(n_work), expo(512)
        res.update({"pixel_nm": px_work, "image_px": n_work, "exposure_s": t_work})

        def grab_tile(n, t, f):
            d, _ = acq(n, t)
            rel, bg, valid = _prep(d)
            return rel, valid, _regimg(rel, valid, f)

        # 3. start tile first: its centre is the origin of the frame
        rel0, valid0, reg0 = grab_tile(n_work, t_work, f_reg)
        tiles = {(0, 0): {"D": np.zeros(2), "reg": reg0, "reg_ok": True}}
        dets = {}
        det0, sig0 = _detect(rel0, valid0, px_work, lo)
        dets[(0, 0)] = det0
        res["noise_sigma"] = float(sig0)

        # 4. stage -> image matrix from two small moves, registered against the start tile
        T = np.eye(2)
        cal_ok = True
        cols = []
        for dx, dy in ((CAL_MOVE_NM, 0.0), (0.0, CAL_MOVE_NM)):
            goto(dx, dy)
            _, _, regc = grab_tile(512, t_512, 1)
            r = _shift(reg0, regc, (0.0, 0.0), 110)
            if r is None or r[2] < 0.15:
                cal_ok = False
                break
            cols.append(np.array([r[1] * px_b, r[0] * px_b]) / -CAL_MOVE_NM)    # T e_i = -(content shift) / move
            res.setdefault("cal_ncc", []).append(r[2])
        if cal_ok:
            T = np.stack(cols, axis=1)
            S = np.linalg.svd(T, compute_uv=False)
            if not (0.5 < S.min() and S.max() < 2.0):
                T, cal_ok = np.eye(2), False
        if not cal_ok:
            res["notes"].append("stage/image matrix not measured; identity assumed")
        U, S, Vt = np.linalg.svd(T)
        O = U @ Vt
        res["stage_to_image_matrix"] = T.round(4).tolist()
        res["stage_scale"] = [float(S[0]), float(S[1])]
        res["mirrored"] = bool(np.linalg.det(O) < 0)

        # 5. tile grid, registration, detection
        step = 0.667 * field
        k = int(math.ceil(2.0 * ROI_NM / step))
        k += 1 - k % 2
        idx = [(i - (k - 1) // 2) for i in range(k)]
        order = sorted([(a, b) for a in idx for b in idx if (a, b) != (0, 0)],
                       key=lambda ab: (max(abs(ab[0]), abs(ab[1])), math.atan2(ab[1], ab[0]) % (2 * math.pi)))
        res["tiles"] = len(order) + 1
        corr = {}
        for key in order:
            nom = np.array([key[0] * step, key[1] * step])
            goto(nom[0], nom[1])
            rel, valid, reg = grab_tile(n_work, t_work, f_reg)
            ests = []
            for ki, ti in tiles.items():
                s_nm = -T @ (nom - ti["D"])                           # predicted content shift (x = col, y = row)
                if abs(s_nm).max() > 0.8 * field:
                    continue
                r = _shift(ti["reg"], reg, (s_nm[1] / px_b, s_nm[0] / px_b), 60)
                if r is None or r[2] < 0.2:
                    continue
                meas = np.array([r[1] * px_b, r[0] * px_b])
                ests.append((r[2], ti["D"] - O.T @ meas))
            if ests:
                w = np.array([e[0] ** 2 for e in ests])
                Dt = sum(wi * e[1] for wi, e in zip(w, ests)) / w.sum()
            else:
                Dt = nom
            tiles[key] = {"D": Dt, "reg": reg, "reg_ok": bool(ests)}
            corr[str(key)] = [round(float(Dt[0] - nom[0]), 1), round(float(Dt[1] - nom[1]), 1), len(ests)]
            dets[key], _ = _detect(rel, valid, px_work, lo)
        res["tile_corrections_nm"] = corr

        # 6. global positions, one owner tile per particle, size / aspect selection
        cands = []
        for key, dl in dets.items():
            for dd in dl:
                if dd["edge"]:
                    continue
                g = O.T @ np.array([dd["x"], dd["y"]]) + tiles[key]["D"]
                if abs(g[0]) > ROI_NM or abs(g[1]) > ROI_NM:
                    continue
                own = min(tiles, key=lambda kk: float(np.abs(O @ (g - tiles[kk]["D"])).max()))
                if own != key:
                    continue
                good = (lo <= dd["D"] <= hi) and (a_lo / 1.3 <= dd["asp"] <= a_hi * 1.25)
                cands.append([round(float(g[0]), 1), round(float(g[1]), 1), round(dd["D"], 1), round(dd["asp"], 2),
                              bool(good)])
        res["candidates"] = cands
        res["n_candidates"] = len(cands)
        res["positions_nm"] = [[x0 + c[0], y0 + c[1]] for c in cands if c[4]]
        res["n_found"] = len(res["positions_nm"])
        res["unregistered_tiles"] = [str(kk) for kk, tt in tiles.items() if not tt["reg_ok"]]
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
