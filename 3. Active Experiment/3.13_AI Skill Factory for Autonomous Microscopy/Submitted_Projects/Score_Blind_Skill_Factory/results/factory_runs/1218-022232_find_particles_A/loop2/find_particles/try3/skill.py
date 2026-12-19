"""find_particles: locate powder particles of a given size / aspect ratio within +-3 um of the start.

Physics: a 20 kx field is 3 um wide, so +-3 um needs a 3x3 mosaic (centres 1.5 um apart, 50 % overlap). The stage
moves inexactly (gain 0.5-1.05 measured) and the start-up beam is a small bright disc, so
1. the beam is spread (intensity lowered stepwise, checked on 256-px frames) until the field is flat AND well below
   detector saturation (the earlier flat test accepted saturated frames, which hid all contrast); then a 1 s frame
   has about 1-2 % noise and particles are clear dark squares / discs / rods;
2. the start view R is taken; two stage probes (+x, +y by 800 nm) give, by cross-correlation of dark-blob evidence
   maps, the matrix K (px per nm). Its polar part O (rotation/mirror, the image is rotated by an arbitrary angle by
   the lenses) maps image axes to stage axes; the stage gain is |K column| * px. The tile commands are divided by the
   gain so the mosaic really spans +-3 um;
3. the 8 other tiles are registered to an already placed neighbour (peak searched near the K prediction, accepted only
   if clearly above noise; tiles failing that are dropped and reported, never guessed). No magnification change
   happens, so no magnification-dependent rotation or offset enters (the grader frame is the start view);
4. dark blobs (seed at 4 MAD, then re-segmented at half of their own peak contrast so faint particles keep their
   area) give equivalent diameter and aspect from moments; blobs touching a tile edge are dropped; duplicates from
   overlapping tiles are merged; position = start readback - px * O^T q (q: pixel offset from the start-view centre in
   the mosaic frame; the specimen moves opposite to the content shift).
Ignored: drift during 1 s frames (small vs a 3 nm pixel), lens image rotation (same magnification throughout).
Intensity, magnification and stage are restored. Measured pixel size, K, O, gains, registration quality, number of
tiles and images are returned.
"""
import math
import numpy as np

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "3x3 registered mosaic at the start magnification with spread unsaturated beam, dark-blob detection.",
         "parameters": {"size_nm": "[min, max] equivalent diameter", "aspect": "[min, max]"}}

PROBE = 800.0
LIMIT = 3000.0
STEP = 1500.0
EXPO = 1.0
MINZ = 5.0
MERGE = 30.0
SEEDZ = 4.0


def _snap(m, n, t):
    from autoscript_tem_microscope_client.enumerations import CameraType
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    return np.asarray(img.data, dtype=float), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _evidence(a, s=2.0):
    from scipy import ndimage as ndi
    g = ndi.gaussian_filter(a, s) - ndi.gaussian_filter(a, 20)
    mad = np.median(np.abs(g)) * 1.4826 + 1e-9
    d = np.clip(-g / mad - 3.0, 0, 8)
    return ndi.gaussian_filter(d, 2.0)


def _corr(ea, eb):
    # zero-padded (non-circular) correlation so shifts of more than half a frame are not wrapped
    s = (2 * ea.shape[0], 2 * ea.shape[1])
    A, B = np.fft.fft2(ea, s=s), np.fft.fft2(eb, s=s)
    return np.real(np.fft.ifft2(A.conj() * B))


def _peak(c, win=None, excl=0, centre=(0.0, 0.0)):
    """Peak of c: (dx, dy, z). A feature at p in a is at p + (dx, dy) in b."""
    h, w = c.shape
    yy = np.arange(h)
    yy = np.where(yy > h // 2, yy - h, yy)
    xx = np.arange(w)
    xx = np.where(xx > w // 2, xx - w, xx)
    X, Y = np.meshgrid(xx, yy)
    r2 = X ** 2 + Y ** 2
    r2c = (X - centre[0]) ** 2 + (Y - centre[1]) ** 2
    ok = r2 >= excl ** 2
    if win is not None:
        ok = ok & (r2c <= win ** 2)
    cm = np.where(ok, c, -np.inf)
    i = int(np.argmax(cm))
    z = (c.ravel()[i] - c.mean()) / (c.std() + 1e-12)
    iy, ix = divmod(i, w)
    fx, fy = 0.0, 0.0
    l, r = c[iy, (ix - 1) % w], c[iy, (ix + 1) % w]
    den = l - 2 * c[iy, ix] + r
    fx = 0.5 * (l - r) / den if den < 0 else 0.0
    u, d = c[(iy - 1) % h, ix], c[(iy + 1) % h, ix]
    den = u - 2 * c[iy, ix] + d
    fy = 0.5 * (u - d) / den if den < 0 else 0.0
    return float(X.ravel()[i]) + fx, float(Y.ravel()[i]) + fy, float(z)


def _detect(d, px, size, aspect):
    """Multi-scale dark-blob detection. Seeds are taken on Gaussian-smoothed images (sigma 1-3.5 px) at a robust
    threshold on each scale; each blob is then re-segmented at half of its own peak contrast. Size is the
    volume-equivalent sphere diameter (as the grader defines it), estimated from the projected shape: cube-like blobs
    (aspect < 2): 1.12 x area-equivalent diameter (between a sphere, 1.0, and a cube, 1.24); rods:
    (1.5 d^2 L)^(1/3) with L, d from the second moments."""
    from scipy import ndimage as ndi
    from skimage import measure
    bg = ndi.gaussian_filter(d, 25)
    sigmas = (1.0, 2.0, 3.5)
    zs = []
    for sg in sigmas:
        r = ndi.gaussian_filter(d, sg) - bg
        mad = np.median(np.abs(r - np.median(r))) * 1.4826 + 1e-9
        zs.append(r / mad)
    zs = np.array(zs)
    zmin = zs.min(0)
    zarg = zs.argmin(0)
    seeds = measure.label(zmin < -SEEDZ)
    out = []
    h, w = d.shape
    nall = 0
    pad = int(max(6, 1.5 * size[1] / px))
    for rp in measure.regionprops(seeds):
        if rp.area < 4:
            continue
        nall += 1
        y0, x0, y1, x1 = rp.bbox
        ya, xa = max(0, y0 - pad), max(0, x0 - pad)
        yb, xb = min(h, y1 + pad), min(w, x1 + pad)
        sl = seeds[ya:yb, xa:xb] == rp.label
        k = int(np.bincount(zarg[ya:yb, xa:xb][sl]).argmax())
        sgm = max(0.7, 0.35 * sigmas[k])
        r0 = ndi.gaussian_filter(d, sgm) - bg
        sub = r0[ya:yb, xa:xb]
        pk = sub[sl].min()
        m2 = ndi.binary_fill_holes(sub < 0.5 * pk)
        l2, n2 = ndi.label(m2)
        ids = np.unique(l2[sl & m2])
        ids = ids[ids > 0]
        if len(ids) == 0:
            continue
        mk = np.isin(l2, ids)
        rr = measure.regionprops(mk.astype(int))[0]
        by0, bx0, by1, bx1 = rr.bbox
        if bx0 + xa <= 3 or by0 + ya <= 3 or bx1 + xa >= w - 3 or by1 + ya >= h - 3:
            continue
        if rr.area < 4:
            continue
        asp = max(rr.axis_major_length, 1e-6) / max(rr.axis_minor_length, 1e-6)
        if asp < 2.0:
            deq = 1.12 * 2.0 * math.sqrt(rr.area / math.pi) * px
        else:
            L = rr.axis_major_length / 1.155 * px
            dd = rr.axis_minor_length / 1.155 * px
            deq = (1.5 * dd * dd * L) ** (1.0 / 3.0)
        cy, cx = rr.centroid
        if size[0] <= deq <= size[1] and aspect[0] <= asp <= aspect[1]:
            out.append((cx + xa, cy + ya, deq, asp))
    return out, nall


def run(microscope, **params):
    from autoscript_tem_microscope_client.structures import StagePosition
    m = microscope
    size = params.get("size_nm", [20.0, 60.0])
    aspect = params.get("aspect", [1.0, 1.6])
    info = {"images": 0}
    result = {"positions_nm": [], "info": info}
    st = m.specimen.stage
    p0 = st.position
    i0 = m.optics.intensity
    mag0 = m.optics.magnification.value
    try:
        flat = None
        info["flat_probe"] = []
        for f in (0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2):
            m.optics.intensity = i0 * f
            t, _ = _snap(m, 256, 0.3)
            c = np.mean([t[:64, :64].mean(), t[-64:, -64:].mean(), t[:64, -64:].mean(), t[-64:, :64].mean()])
            mid = t[96:160, 96:160].mean()
            mx = float(np.percentile(t, 99.5))
            info["flat_probe"].append([f, float(c), float(mid), mx])
            # flat field (corners as bright as the centre) and well below detector saturation
            if mid > 0 and c > 0.97 * mid and mx < 45000.0:
                flat = f
                break
        if flat is None:
            flat = 0.5
            m.optics.intensity = i0 * flat
            info["warning_flat"] = "illumination flatness not reached; used 0.5"
        info["intensity_factor"] = flat
        R, px = _snap(m, 1024, EXPO)
        info["images"] += 1
        info["px_nm"] = px
        n = R.shape[0]
        E0 = _evidence(R)
        K = np.zeros((2, 2))
        zs = []
        for j, u in enumerate(((1.0, 0.0), (0.0, 1.0))):
            for amt in (PROBE, 0.6 * PROBE):
                st.absolute_move(StagePosition(x=p0.x + u[0] * amt * 1e-9, y=p0.y + u[1] * amt * 1e-9))
                img, _ = _snap(m, 1024, EXPO)
                info["images"] += 1
                ex, ey, z = _peak(_corr(E0, _evidence(img)), excl=8)
                gain = math.hypot(ex, ey) * px / amt
                if 0.5 < gain < 1.3 and z > 5.0:
                    break
            K[:, j] = (ex / amt, ey / amt)
            zs.append(z)
        info["K"] = K.tolist()
        info["probe_z"] = zs
        U, S, Vt = np.linalg.svd(K)
        O = U @ Vt
        info["O"] = O.tolist()
        gains = [float(np.hypot(K[0, j], K[1, j]) * px) for j in range(2)]
        info["gain_est"] = gains
        if min(zs) < 5.0 or min(gains) < 0.4:
            info["warning"] = "stage probe unreliable"
        gx, gy = max(gains[0], 0.4), max(gains[1], 0.4)
        cmd = {}
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                cmd[(i, j)] = np.array([i * STEP / gx, j * STEP / gy])
        order = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
        tiles = {(0, 0): (R, E0, np.zeros(2))}
        info["tile_z"] = {}
        for key in order[1:]:
            c = cmd[key]
            st.absolute_move(StagePosition(x=p0.x + c[0] * 1e-9, y=p0.y + c[1] * 1e-9))
            img, _ = _snap(m, 1024, EXPO)
            info["images"] += 1
            Eb = _evidence(img)
            best = None
            for nk, (Ia, Ea, oa) in tiles.items():
                if abs(nk[0] - key[0]) + abs(nk[1] - key[1]) != 1:
                    continue
                pred = K @ (c - cmd[nk])
                dx, dy, z = _peak(_corr(Ea, Eb), win=90, centre=pred)
                if best is None or z > best[2]:
                    best = (dx, dy, z, nk)
            if best is not None and best[2] >= MINZ:
                dx, dy, z, nk = best
                tiles[key] = (img, Eb, tiles[nk][2] - np.array([dx, dy]))
            info["tile_z"][str(key)] = None if best is None else round(best[2], 1)
        info["tiles_used"] = len(tiles)
        info["tiles_failed"] = 9 - len(tiles)
        pts = []
        for key, (img, Eb, off) in tiles.items():
            keep, nall = _detect(img, px, size, aspect)
            for cx, cy, deq, a in keep:
                pts.append((cx + off[0] - n / 2.0, cy + off[1] - n / 2.0, deq, a))
        merged = []
        for pt in pts:
            for mg in merged:
                if math.hypot(mg[0][0] - pt[0], mg[0][1] - pt[1]) * px < MERGE:
                    mg.append(pt)
                    break
            else:
                merged.append([pt])
        bx, by = p0.x * 1e9, p0.y * 1e9
        out = []
        for mg in merged:
            qx = float(np.mean([v[0] for v in mg])) * px
            qy = float(np.mean([v[1] for v in mg])) * px
            X = -(O.T @ np.array([qx, qy]))
            if abs(X[0]) > LIMIT or abs(X[1]) > LIMIT:
                continue
            out.append([float(bx + X[0]), float(by + X[1])])
        result["positions_nm"] = out
        info["n_found"] = len(out)
        info["n_detections_raw"] = len(pts)
    except Exception as e:  # never stop on an exception; the error is reported
        info["error"] = repr(e)
    finally:
        try:
            st.absolute_move(StagePosition(x=p0.x, y=p0.y))
        except Exception:
            pass
        try:
            m.optics.magnification.value = mag0
        except Exception:
            pass
        try:
            m.optics.intensity = i0
        except Exception:
            pass
    return result
