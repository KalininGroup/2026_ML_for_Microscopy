"""find_particles: dark (mass-thickness) particles in a 3x3 mosaic of high-dose images at the start magnification.

Physics / procedure
1. Dose decides detectability: faint 10-30 nm particles are only a few sigma deep, and shot noise falls as
   1/sqrt(dose).  The start beam is a small converged disc; intensity is raised towards the brightest setting whose
   field is still reasonably even (corner/centre >= 0.5) and not clipped, so each 1024 px tile is clean (earlier wide,
   low-dose frames were pure speckle).  Intensity, stage and nothing else are restored at the end.
2. The search box is +-3 um but one field at the start magnification is only ~3 um, so a 3x3 mosaic is taken.  The
   stage moves only a fraction (gain 0.5-1) of the commanded distance, so the first two tiles (+x and +y of the
   start tile) are probes: FFT phase correlation (annulus search) gives the image shift per commanded nm, i.e. the
   matrix K.  The direction of its x column (plus the handedness from the y column) gives the rotation / mirror /
   axis swap between image and stage (the y axis is skewed by a few degrees, so it is not used for the angle); the scale comes from the reported pixel size, the gain from |K|.  The remaining commands are scaled by
   1/gain so tiles overlap by ~45 %.  Every further tile is registered against an already placed neighbour (window
   around the K prediction, wider search if weak, prediction as the last resort), so stage errors do not matter.
3. Detection per tile: flat-field by a wide Gaussian, smooth, dark threshold on a robust (MAD) noise estimate, outline
   at half the peak depth, area and second moments -> aspect (major/minor) and volume-equivalent diameter
   (flat-lying cube/rod: (1.5 d^2 L)^(1/3)).  Blobs near a tile edge are dropped (the neighbour sees them whole),
   duplicates from the overlap are merged, size and aspect windows from the parameters are applied.
4. Position (nm) = start stage readback + px * (-O)^T (q - N/2), q in the start tile's pixel frame.
"""
import numpy as np
from scipy import ndimage as ndi

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "3x3 mosaic of high-dose flat-ish images registered by phase correlation; dark-blob "
                        "detection with size and aspect filter; positions in nm in the start frame.",
         "parameters": {"size_nm": [20.0, 60.0], "aspect": [1.0, 1.6]}}

N = 1024
EXPOSURE = 1.5
HALF_NM = 3000.0
PROBE_NM = 1000.0          # commanded probe step; real step is gain times this
TARGET_STEP_NM = 1650.0    # wanted real tile spacing (field ~3 um -> ~45 % overlap)
DET_SIGMA = 3.5
EDGE_PX = 14
MERGE_NM = 40.0
MIN_Z = 12.0


def _acq(m, n, t):
    from autoscript_tem_microscope_client.enumerations import CameraType
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    return np.array(img.data, dtype=float), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _even_and_unclipped(d):
    n = d.shape[0]
    a = max(n // 8, 4)
    cen = d[n // 2 - a:n // 2 + a, n // 2 - a:n // 2 + a].mean()
    cor = np.mean([d[:a, :a].mean(), d[:a, -a:].mean(), d[-a:, :a].mean(), d[-a:, -a:].mean()])
    mx = d.max()
    clip = float(np.mean(d >= 0.999 * mx)) if mx > 0 else 1.0
    return cor / max(cen, 1e-9), clip


def _prep(d):
    d = d / max(np.median(d), 1e-9)
    bg = ndi.gaussian_filter(d, 40)
    return d / np.maximum(bg, 1e-3)


def _corr_surface(a, b):
    """C[dy, dx] with b(x) ~ a(x - s): content moved by +s from a to b."""
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    A = np.fft.fft2((ndi.gaussian_filter(a, 1.0) - ndi.gaussian_filter(a, 4.0)) * w)
    B = np.fft.fft2((ndi.gaussian_filter(b, 1.0) - ndi.gaussian_filter(b, 4.0)) * w)
    R = B * np.conj(A)
    R = R / (np.abs(R) ** 0.7 + 1e-12)        # partial whitening: full whitening locks on noise
    return np.fft.fftshift(np.fft.ifft2(R).real)


def _register(a, b, pred=None, rad=80.0, rmin=None, rmax=None):
    """Shift (dx, dy) of content from a to b and a z-score.  pred restricts to a window, else an annulus."""
    C = _corr_surface(a, b)
    n = C.shape[0]
    yy, xx = np.mgrid[:n, :n]
    dx, dy = xx - n // 2, yy - n // 2
    if pred is not None:
        msk = np.hypot(dx - pred[0], dy - pred[1]) <= rad
    else:
        r = np.hypot(dx, dy)
        msk = (r >= rmin) & (r <= rmax)
    msk &= (np.abs(dx) < n * 0.85) & (np.abs(dy) < n * 0.85)
    if not msk.any():
        return None, 0.0
    i = np.unravel_index(np.argmax(np.where(msk, C, -np.inf)), C.shape)
    med = np.median(C)
    sd = 1.4826 * np.median(np.abs(C - med)) + 1e-12
    z = (C[i] - med) / sd
    y0, x0 = i
    sx, sy = float(dx[i]), float(dy[i])
    if 1 <= y0 < n - 1 and 1 <= x0 < n - 1:
        cx_ = C[y0, x0 - 1] - 2 * C[y0, x0] + C[y0, x0 + 1]
        cy_ = C[y0 - 1, x0] - 2 * C[y0, x0] + C[y0 + 1, x0]
        if cx_ < 0:
            sx += 0.5 * (C[y0, x0 - 1] - C[y0, x0 + 1]) / cx_
        if cy_ < 0:
            sy += 0.5 * (C[y0 - 1, x0] - C[y0 + 1, x0]) / cy_
    return (sx, sy), float(z)


def _candidates(a, b, rmin, rmax, k=6):
    """Top-k separated correlation peaks (dx, dy, z) in an annulus: the true stage shift is not always the highest,
    because stationary beam/background structure also correlates."""
    C = _corr_surface(a, b)
    n = C.shape[0]
    yy, xx = np.mgrid[:n, :n]
    dx, dy = xx - n // 2, yy - n // 2
    r = np.hypot(dx, dy)
    ok = (r >= rmin) & (r <= rmax)
    med = np.median(C)
    sd = 1.4826 * np.median(np.abs(C - med)) + 1e-12
    W = np.where(ok, C, -np.inf)
    out = []
    for _ in range(k):
        i = np.unravel_index(np.argmax(W), C.shape)
        if not np.isfinite(W[i]):
            break
        y0, x0 = i
        sx, sy = float(dx[i]), float(dy[i])
        if 1 <= y0 < n - 1 and 1 <= x0 < n - 1:
            cx_ = C[y0, x0 - 1] - 2 * C[y0, x0] + C[y0, x0 + 1]
            cy_ = C[y0 - 1, x0] - 2 * C[y0, x0] + C[y0 + 1, x0]
            if cx_ < 0:
                sx += 0.5 * (C[y0, x0 - 1] - C[y0, x0 + 1]) / cx_
            if cy_ < 0:
                sy += 0.5 * (C[y0 - 1, x0] - C[y0 + 1, x0]) / cy_
        out.append((sx, sy, float((C[i] - med) / sd)))
        W[np.hypot(dx - dx[i], dy - dy[i]) < 12] = -np.inf
    return out


def _pick_pair(c0, c1):
    """Choose one candidate per probe so that the two image shifts are near-orthogonal with similar length (the image
    is a rotated / mirrored copy of the stage frame).  Returns (v0, v1, z0, z1, ok)."""
    best, bs = None, -1e9
    for a in c0:
        for b in c1:
            na, nb = np.hypot(a[0], a[1]), np.hypot(b[0], b[1])
            if na < 1 or nb < 1:
                continue
            cos = (a[0] * b[0] + a[1] * b[1]) / (na * nb)
            ratio = abs(na / nb - 1.0)
            if abs(cos) > 0.4 or ratio > 0.45:
                continue
            sc = min(a[2], b[2]) - 60.0 * abs(cos) - 20.0 * ratio
            if sc > bs:
                bs, best = sc, (a, b)
    if best is None:
        a = max(c0, key=lambda t: t[2])
        b = max(c1, key=lambda t: t[2])
        return a, b, False
    return best[0], best[1], bs >= 5.0


def _detect(g, px, lo_nm, thr):
    """Dark blobs -> list of (col, row, eq_diameter_nm, aspect)."""
    sig = float(np.clip(0.3 * lo_nm / px, 1.0, 2.5))
    s = ndi.gaussian_filter(g, sig)
    core = s[40:-40, 40:-40]
    med = np.median(core)
    noise = 1.4826 * np.median(np.abs(core - med)) + 1e-9
    dark = (med - s) / noise
    lab, n = ndi.label(dark > thr)
    out = []
    if n == 0:
        return out
    fine = ndi.gaussian_filter(g, 1.0)
    for k, sl in enumerate(ndi.find_objects(lab), start=1):
        sub = lab[sl] == k
        if sub.sum() < 3:
            continue
        pad = 8
        r0, r1 = max(sl[0].start - pad, 0), min(sl[0].stop + pad, g.shape[0])
        c0, c1 = max(sl[1].start - pad, 0), min(sl[1].stop + pad, g.shape[1])
        patch = med - fine[r0:r1, c0:c1]
        subp = np.pad(sub, ((sl[0].start - r0, r1 - sl[0].stop), (sl[1].start - c0, c1 - sl[1].stop)))
        depth = patch[subp].max()
        if depth <= 0:
            continue
        pk = np.unravel_index(np.argmax(np.where(subp, patch, -1e9)), patch.shape)
        l2, _ = ndi.label(patch > 0.5 * depth)
        m2 = l2 == l2[pk]
        area = float(m2.sum())
        if area < 5:
            continue
        rr, cc = np.nonzero(m2)
        cy, cx = rr.mean(), cc.mean()
        cov = np.cov(np.vstack([cc - cx, rr - cy]))
        ev = np.sort(np.linalg.eigvalsh(cov))
        asp = float(np.sqrt(max(ev[1], 1e-6) / max(ev[0], 1e-3)))
        a_nm2 = area * px * px
        d_ = np.sqrt(a_nm2 / asp)
        L_ = np.sqrt(a_nm2 * asp)
        ed = (1.5 * d_ * d_ * L_) ** (1.0 / 3.0)
        out.append((c0 + cx, r0 + cy, ed, asp))
    return out


def _finish(info, result):
    return {"positions_nm": result, "n_found": len(result), "measured": info}


def run(microscope, **params):
    m = microscope
    size = list(params.get("size_nm", [20.0, 60.0]))
    aspect = list(params.get("aspect", [1.0, 1.6]))
    info = {"images": 0}
    result = []
    from autoscript_tem_microscope_client.structures import StagePosition
    st = m.specimen.stage
    p0 = st.position
    x0, y0 = p0.x * 1e9, p0.y * 1e9
    i0 = m.optics.intensity
    try:
        # 1. brightest even, unclipped beam
        chosen = None
        for f in (0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5, 0.4):
            m.optics.intensity = i0 * f
            t, _ = _acq(m, 256, 0.1)
            info["images"] += 1
            ratio, clip = _even_and_unclipped(t)
            if ratio >= 0.5 and clip < 0.002:
                chosen = f
                break
        if chosen is None:
            chosen = 0.6
            m.optics.intensity = i0 * chosen
        info["intensity_factor"] = chosen

        tiles = {}      # (i, j) -> (prepped image, offset (ox, oy) of its origin in the start-tile frame)

        def take(cmd):
            st.absolute_move(StagePosition(x=(x0 + cmd[0]) * 1e-9, y=(y0 + cmd[1]) * 1e-9))
            d, px_ = _acq(m, N, EXPOSURE)
            info["images"] += 1
            return _prep(d), px_

        ref, px = take((0.0, 0.0))
        info["px_nm"] = px
        tiles[(0, 0)] = (ref, np.zeros(2))
        # 2. probes: +x and +y
        nom = PROBE_NM / px
        cands, probe_imgs = [], []
        for ij, cmd in (((1, 0), (PROBE_NM, 0.0)), ((0, 1), (0.0, PROBE_NM))):
            img, _ = take(cmd)
            probe_imgs.append(img)
            cands.append(_candidates(ref, img, 0.25 * nom, 1.2 * nom))
        if not cands[0] or not cands[1]:
            info["error"] = "no probe correlation peaks"
            return _finish(info, result)
        a, b, pair_ok = _pick_pair(cands[0], cands[1])
        info["pair_ok"] = bool(pair_ok)
        zs = [round(a[2], 1), round(b[2], 1)]
        v0, v1 = np.array(a[:2]), np.array(b[:2])
        if not pair_ok:
            # trust the stronger column; complete the other one orthogonally (image handedness = the sign of the
            # cross product of the two measured columns, or mirrored if that is ambiguous)
            cr = v0[0] * v1[1] - v0[1] * v1[0]
            s_ = 1.0 if cr > 0 and min(a[2], b[2]) > 12 else -1.0
            if a[2] >= b[2]:
                v1 = s_ * np.array([-v0[1], v0[0]])
            else:
                v0 = -s_ * np.array([-v1[1], v1[0]])
        tiles[(1, 0)] = (probe_imgs[0], -v0)
        tiles[(0, 1)] = (probe_imgs[1], -v1)
        K = np.zeros((2, 2))
        K[:, 0] = v0 / PROBE_NM
        K[:, 1] = v1 / PROBE_NM
        info["probe_z"] = zs
        u0 = K[:, 0] / np.linalg.norm(K[:, 0])
        u1 = K[:, 1] / np.linalg.norm(K[:, 1])
        sg = 1.0 if (u0[0] * u1[1] - u0[1] * u1[0]) > 0 else -1.0
        # Orientation comes from the x probe alone: the stage y axis is skewed against x by a few degrees (measured
        # on the twin: the y column deviates 2-8 deg from orthogonal, the x column is accurate to < 0.3 deg), so
        # averaging the two columns would rotate the whole map.  The y probe only gives the handedness (mirror).
        O = np.column_stack([u0, sg * np.array([-u0[1], u0[0]])])
        gain = float(np.mean([np.linalg.norm(K[:, 0]), np.linalg.norm(K[:, 1])]) * px)
        info["gain"] = gain
        info["K_px_per_nm"] = K.tolist()
        info["det_orth"] = float(np.linalg.det(O))
        gain = float(np.clip(gain, 0.3, 1.3))
        step_cmd = TARGET_STEP_NM / (gain * 1.0)
        # tile commands on a grid; the probes keep their own (PROBE_NM) command
        cmds = {(0, 0): (0.0, 0.0), (1, 0): (PROBE_NM, 0.0), (0, 1): (0.0, PROBE_NM)}
        order = [(-1, 0), (-1, 1), (-1, -1), (0, -1), (1, -1), (1, 1)]
        # the probes are at +-PROBE_NM*gain; tiles at +-step: use step_cmd for the new ones, and refit the
        # prediction from the probes (linear stage)
        zt = {}
        for ij in order:
            done = False
            for shrink in (1.0, 0.8, 0.62):
                # a tile that cannot be registered is retaken closer to the placed tiles (more overlap)
                cmd = (ij[0] * step_cmd * shrink, ij[1] * step_cmd * shrink)
                img, _ = take(cmd)
                cmds[ij] = cmd
                cand = sorted(tiles.keys(), key=lambda k: abs(k[0] - ij[0]) + abs(k[1] - ij[1]))
                best = None
                for nb in cand[:4]:
                    a_img, a_off = tiles[nb]
                    dcmd = np.array(cmd) - np.array(cmds[nb])
                    pred = K @ dcmd
                    s, z = _register(a_img, img, tuple(pred), rad=150.0)
                    if s is None or z < MIN_Z:
                        s2, z2 = _register(a_img, img, tuple(pred), rad=300.0)
                        if s2 is not None and z2 > z:
                            s, z = s2, z2
                    if s is None or z < MIN_Z:
                        npred = float(np.hypot(pred[0], pred[1]))
                        for cs in _candidates(a_img, img, max(0.3 * npred, 20.0), 1.7 * npred + 20.0, k=8):
                            if np.hypot(cs[0] - pred[0], cs[1] - pred[1]) < 400.0 and cs[2] > z:
                                s, z = (cs[0], cs[1]), cs[2]
                    near_pred = s is not None and np.hypot(s[0] - pred[0], s[1] - pred[1]) < 50.0
                    if s is not None and (z >= MIN_Z or (z >= 7.0 and near_pred)):
                        if best is None or z > best[0]:
                            best = (z, a_off - np.array(s))
                        if z >= 3 * MIN_Z:
                            break
                if best is not None:
                    tiles[ij] = (img, best[1])
                    zt[ij] = round(best[0], 1)
                    done = True
                    break
            if not done:
                zt[ij] = -1.0
        info["tile_z"] = {"%d,%d" % k: v for k, v in zt.items()}

        # 3. detect in each tile and merge in the start-tile frame
        Ot = (-O).T
        blobs = []
        for ij, (img, off) in tiles.items():
            trust = 1000.0 if ij in ((0, 0), (1, 0), (0, 1)) else zt.get(ij, 0.0)
            for (c, r, ed, asp) in _detect(img, px, size[0], 6.0 if aspect[1] <= 2.0 else 4.0):
                if c < EDGE_PX or r < EDGE_PX or c > N - EDGE_PX or r > N - EDGE_PX:
                    continue
                q = np.array([c, r]) + off
                blobs.append((q[0], q[1], ed, asp, trust * 10000.0 + min(c, r, N - c, N - r)))
        info["blobs_raw"] = len(blobs)
        # merge duplicates from the overlap: keep the one furthest from its tile edge
        blobs.sort(key=lambda b: -b[4])
        kept = []
        for b in blobs:
            dup = False
            for k in kept:
                if np.hypot(b[0] - k[0], b[1] - k[1]) * px < MERGE_NM:
                    dup = True
                    break
            if not dup:
                kept.append(b)
        info["blobs_merged"] = len(kept)
        amin, amax = aspect
        round_case = amax <= 2.0
        for (qx, qy, ed, asp, _e) in kept:
            if not (0.75 * size[0] <= ed <= 1.25 * size[1]):
                continue
            if round_case:
                if asp > 1.9:
                    continue
            elif asp < 0.75 * amin:
                continue
            X = px * (Ot @ (np.array([qx, qy]) - N / 2.0))
            if abs(X[0]) <= HALF_NM and abs(X[1]) <= HALF_NM:
                result.append([float(x0 + X[0]), float(y0 + X[1])])
        info["selected"] = len(result)
        return _finish(info, result)
    except Exception as ex:
        info["error"] = repr(ex)
        return _finish(info, result)
    finally:
        try:
            st.absolute_move(StagePosition(x=p0.x, y=p0.y))
        except Exception:
            pass
        try:
            m.optics.intensity = i0
        except Exception:
            pass
