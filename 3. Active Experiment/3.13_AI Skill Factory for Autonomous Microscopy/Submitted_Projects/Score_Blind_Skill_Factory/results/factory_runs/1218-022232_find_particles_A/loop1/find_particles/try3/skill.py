"""find_particles: locate powder particles of a given size / aspect ratio within +-3 um of the start.

Physics: at the start the beam is nearly focused (small saturated disc on the camera). Spreading the beam
(intensity x0.8) gives flat illumination. Particles are dark blobs on a speckled, noisy film. The stage moves
inexactly (gain 0.7-0.9, small cross-talk) and the image axes are swapped / mirrored relative to the stage axes, so
the stage->image mapping is measured, and every tile is registered against already placed tiles.

Procedure:
1. Spread the beam (restored at the end). Take the centre tile at the start position.
2. Probe: move +x and +y by 1.1 um; the global peak of the cross-correlation of "dark-blob evidence" maps gives
   the content shift per command (matrix K, px/nm). Tiles then step 1.5x the probe move (about 1.2-1.5 um true, ~50 % overlap).
3. Tile a 3x3 grid (command offsets i*c1 + j*c2). Each new tile is registered against the nearest placed tile, searching
   only a window around the K prediction (so a strong wrong peak is not picked). Falls back to the prediction.
4. Tile pixel p (from its centre) lies at centre-frame pixel q = p - d_tile; stage offset X = -px * O^T q with O the
   orthogonal part of K (rotation/mirror). Result = start stage readback + X.
5. Detect dark blobs (smoothed, background-subtracted, robust threshold), equivalent diameter and aspect from the
   region moments, keep matching ones, drop ones cut by the tile edge, merge duplicates between tiles.
"""
import math
import numpy as np

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Spread beam, measure stage->image matrix, register 3x3 tiles at 20 kx, detect dark blobs, filter by size/aspect.",
         "parameters": {"size_nm": "[min, max] equivalent diameter", "aspect": "[min, max]"}}

N = 1024
EXPO = 0.5
PROBE = 1100.0
STEP = 1.4   # tile step = STEP x probe move


def _snap(m):
    from autoscript_tem_microscope_client.enumerations import CameraType
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, N, EXPO)
    return np.asarray(img.data, dtype=float), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _evidence(a):
    """Smooth dark-blob evidence map used for registration."""
    from scipy import ndimage as ndi
    g = ndi.gaussian_filter(a, 2.0) - ndi.gaussian_filter(a, 20)
    mad = np.median(np.abs(g)) * 1.4826 + 1e-9
    d = np.clip(-g / mad - 3.0, 0, 8)
    return ndi.gaussian_filter(d, 2.0)


def _corr(ea, eb):
    A, B = np.fft.fft2(ea), np.fft.fft2(eb)
    return np.real(np.fft.ifft2(A.conj() * B))


def _peak(c, pred=None, win=90, excl=15):
    """Peak of correlation c: (dx, dy, z). Feature at p in a is at p + (dx, dy) in b."""
    h, w = c.shape
    yy = np.arange(h); yy = np.where(yy > h // 2, yy - h, yy)
    xx = np.arange(w); xx = np.where(xx > w // 2, xx - w, xx)
    X, Y = np.meshgrid(xx, yy)
    if pred is None:
        ok = (X ** 2 + Y ** 2) > excl ** 2
    else:
        ok = ((X - pred[0]) ** 2 + (Y - pred[1]) ** 2) < win ** 2
    cm = np.where(ok, c, -np.inf)
    i = np.argmax(cm)
    z = (c.ravel()[i] - c.mean()) / (c.std() + 1e-12)
    return float(X.ravel()[i]), float(Y.ravel()[i]), float(z)


def _detect(d, px, size, aspect):
    from scipy import ndimage as ndi
    from skimage import measure
    g = ndi.gaussian_filter(d, 1.5)
    r = g - ndi.gaussian_filter(d, 25)
    mad = np.median(np.abs(r - np.median(r))) * 1.4826 + 1e-9
    mask = r < -4.0 * mad
    mask = ndi.binary_closing(mask, iterations=1)
    mask = ndi.binary_fill_holes(mask)
    lab = measure.label(mask)
    out = []
    h, w = d.shape
    amin = max(4.0, math.pi * (0.5 * size[0] / px) ** 2 * 0.4)
    for rp in measure.regionprops(lab):
        if rp.area < amin:
            continue
        y0, x0, y1, x1 = rp.bbox
        if x0 <= 3 or y0 <= 3 or x1 >= w - 3 or y1 >= h - 3:
            continue
        deq = 2.0 * math.sqrt(rp.area / math.pi) * px
        asp = max(rp.axis_major_length, 1e-6) / max(rp.axis_minor_length, 1e-6)
        cy, cx = rp.centroid
        out.append((cx, cy, deq, asp))
    keep = [o for o in out if size[0] <= o[2] <= size[1] and aspect[0] <= o[3] <= aspect[1]]
    return keep, len(out)


def run(microscope, **params):
    from autoscript_tem_microscope_client.structures import StagePosition
    m = microscope
    size = params.get("size_nm", [20.0, 60.0])
    aspect = params.get("aspect", [1.0, 1.6])
    orient = params.get("orient", "polar")
    info = {"images": 0}
    st = m.specimen.stage
    p0 = st.position
    i0 = m.optics.intensity
    result = {"positions_nm": [], "info": info}

    def goto(c):
        st.absolute_move(StagePosition(x=p0.x + c[0] * 1e-9, y=p0.y + c[1] * 1e-9))

    try:
        m.optics.intensity = i0 * 0.8
        ref, px = _snap(m)
        info["images"] += 1
        E0 = _evidence(ref)
        # probes
        cs, K = [], np.zeros((2, 2))
        probe_imgs = []
        for j, u in enumerate(((1.0, 0.0), (0.0, 1.0))):
            c = np.array(u) * PROBE
            goto(c)
            img, _ = _snap(m)
            info["images"] += 1
            Ei = _evidence(img)
            dx, dy, z = _peak(_corr(E0, Ei))
            K[:, j] = (dx / PROBE, dy / PROBE)
            cs.append(c)
            probe_imgs.append((img, Ei, (dx, dy), z))
            info["probe%d" % j] = [dx, dy, z]
        info["K"] = K.tolist()
        U, S, Vt = np.linalg.svd(K)
        O = U @ Vt
        if orient == "round":
            # nearest signed permutation matrix
            Or = np.zeros((2, 2))
            if abs(O[0, 0]) + abs(O[1, 1]) > abs(O[0, 1]) + abs(O[1, 0]):
                Or[0, 0], Or[1, 1] = np.sign(O[0, 0]), np.sign(O[1, 1])
            else:
                Or[0, 1], Or[1, 0] = np.sign(O[0, 1]), np.sign(O[1, 0])
            O = Or
        info["O"] = O.tolist()
        # tiles: (i, j) -> command i*c1 + j*c2
        placed = {(0, 0): (ref, E0, np.zeros(2))}
        order = [(1, 0), (0, 1), (1, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
        zs = []
        for (i, j) in order:
            cmd = STEP * (i * cs[0] + j * cs[1])
            pred = K @ cmd
            goto(cmd)
            img, _ = _snap(m)
            info["images"] += 1
            Ei = _evidence(img)
            # register against every placed tile (window around the K prediction), keep the best peak
            best = None
            for kk, (_, Ek, dk) in placed.items():
                pr = pred - dk
                if abs(pr[0]) > 0.85 * N or abs(pr[1]) > 0.85 * N:
                    continue
                dx, dy, z = _peak(_corr(Ek, Ei), pred=pr, win=110)
                if best is None or z > best[2]:
                    best = (dk + np.array([dx, dy]), kk, z)
            zs.append(best[2] if best else 0.0)
            d = best[0] if best is not None and best[2] >= 6.0 else pred
            placed[(i, j)] = (img, Ei, d)
        info["z"] = zs
        found = []
        n_all = 0
        cen = N / 2.0
        for k, (img, _, d) in placed.items():
            keep, n = _detect(img, px, size, aspect)
            n_all += n
            for cx, cy, deq, a in keep:
                q = np.array([cx - cen, cy - cen]) - d
                X = -(O.T @ q) * px
                found.append((float(X[0]), float(X[1]), deq))
        info["blobs_all"] = n_all
        out = []
        for x, y, deq in found:
            if any(math.hypot(x - u, y - v) < max(0.5 * deq + 5, 25.0) for u, v, _ in out):
                continue
            out.append((x, y, deq))
        bx, by = p0.x * 1e9, p0.y * 1e9
        result["positions_nm"] = [[float(bx + x), float(by + y)] for x, y, _ in out]
        info["n_found"] = len(out)
    except Exception as e:  # never stop on an exception
        info["error"] = repr(e)
    finally:
        try:
            st.absolute_move(StagePosition(x=p0.x, y=p0.y))
        except Exception:
            pass
        try:
            m.optics.intensity = i0
        except Exception:
            pass
    return result
