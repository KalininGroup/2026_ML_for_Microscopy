"""find_particles: locate powder particles of a given size / aspect ratio within +-3 um of the start.

Physics: at the start the beam is nearly focused (C2 crossover), so the camera sees a small saturated disc. Spreading
the beam (weaker C2, intensity x0.8) gives flat illumination over the camera. Particles are dark blobs (mass-thickness
contrast) on a speckled noisy film. The stage moves inexactly (gain ~0.7-0.8, axes rotated ~90 deg relative to the image),
so the mapping between stage commands and image shifts is measured, not assumed.

Procedure:
1. Spread the beam (intensity x0.8, restored at the end).
2. Take a reference image, then move the stage by ~1000 nm along x and along y; phase-correlate (smoothed) to get the
   content shift per commanded nm: matrix K (px per nm). Large enough moves are used so the correlation peak is not the
   zero-shift noise peak; shifts that are implausible are rejected and the probe is repeated with a bigger move.
3. Tile a 3x3 grid (true spacing ~1.5 um; field is 3 um) around the start. Tile k true shift s_k = K c_k.
   A feature at tile pixel p (relative to centre) is at start-frame pixel q = p - s_k, i.e. stage offset
   X = -O^T q * px, where O is the orthogonal part of K (rotation / mirror), px the known pixel size.
4. Detect dark blobs in each tile (smoothed, background-subtracted, robust threshold), area-based equivalent diameter
   and ellipse aspect ratio, keep matching ones, drop those cut by the tile edge, merge duplicates.
5. Return positions in nm = start stage readback + X. Stage and intensity are restored.
"""
import math
import numpy as np

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Spread beam, measure stage->image matrix, tile 3x3 at 20 kx, detect blobs, filter by size/aspect.",
         "parameters": {"size_nm": "[min, max] equivalent diameter", "aspect": "[min, max]"}}

N = 1024
EXPO = 0.5
STEP_TRUE = 1500.0
PROBE = 1000.0


def _snap(m, n=N, t=EXPO):
    from autoscript_tem_microscope_client.enumerations import CameraType
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    return np.asarray(img.data, dtype=float), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _shift(a, b, sig=2.5):
    """Content shift (dx, dy) px: a feature at p in a is at p + (dx, dy) in b. Also a peak quality."""
    from scipy import ndimage as ndi
    a = ndi.gaussian_filter(a, sig) - ndi.gaussian_filter(a, 15)
    b = ndi.gaussian_filter(b, sig) - ndi.gaussian_filter(b, 15)
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    R = np.fft.fft2(a * w).conj() * np.fft.fft2(b * w)
    R /= np.abs(R) + 1e-9
    c = np.real(np.fft.ifft2(R))
    h, w_ = c.shape
    c[0, 0] = 0.0                      # drop the zero-shift (fixed pattern) bin
    iy, ix = np.unravel_index(np.argmax(c), c.shape)
    dy = iy - h if iy > h // 2 else iy
    dx = ix - w_ if ix > w_ // 2 else ix
    srt = np.sort(c.ravel())
    return float(dx), float(dy), float(c[iy, ix] / (srt[-50] + 1e-12))


def _detect(d, px, size, aspect):
    from scipy import ndimage as ndi
    from skimage import measure
    # particles show with either polarity (diffraction / phase contrast on a noisy film), so use |contrast|
    g = ndi.gaussian_filter(d, 2.0)
    bg = ndi.gaussian_filter(d, 30)
    r = g - bg
    mad = np.median(np.abs(r - np.median(r))) * 1.4826 + 1e-9
    mask = np.abs(r) > 3.5 * mad
    mask = ndi.binary_opening(mask, iterations=1)
    mask = ndi.binary_fill_holes(mask)
    lab = measure.label(mask)
    out = []
    h, w = d.shape
    for rp in measure.regionprops(lab):
        if rp.area < 5:
            continue
        y0, x0, y1, x1 = rp.bbox
        if x0 <= 2 or y0 <= 2 or x1 >= w - 2 or y1 >= h - 2:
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
    info = {"images": 0}
    st = m.specimen.stage
    p0 = st.position
    i0 = m.optics.intensity
    result = {"positions_nm": [], "info": info}

    def goto(cx, cy):
        st.absolute_move(StagePosition(x=p0.x + cx * 1e-9, y=p0.y + cy * 1e-9))

    try:
        m.optics.intensity = i0 * 0.8
        ref, px = _snap(m)
        info["images"] += 1
        info["pixel_nm"] = px
        # 2. probe: content shift per commanded nm
        K = np.zeros((2, 2))
        for j, (ux, uy) in enumerate(((1.0, 0.0), (0.0, 1.0))):
            dist = PROBE
            for attempt in range(2):
                goto(ux * dist, uy * dist)
                img, _ = _snap(m)
                info["images"] += 1
                sx, sy, q = _shift(ref, img)
                expect = dist * 0.55 / px
                if math.hypot(sx, sy) > 0.4 * dist / px and q > 1.3:
                    break
                dist *= 1.5
            K[:, j] = (sx / dist, sy / dist)
            info["probe%d" % j] = [sx, sy, q, dist]
        info["K"] = K.tolist()
        U, S, Vt = np.linalg.svd(K)
        O = U @ Vt
        Ot = O.T
        # commanded offsets for true spacing STEP_TRUE along each stage axis
        gains = [np.hypot(K[0, j], K[1, j]) * px for j in range(2)]
        info["gains"] = gains
        steps = [STEP_TRUE / max(g, 0.3) for g in gains]
        found = []
        n_all = 0
        cen = np.array([N / 2.0, N / 2.0])
        for iy in (-1, 0, 1):
            for ix in (-1, 0, 1):
                cmd = np.array([ix * steps[0], iy * steps[1]])
                if ix == 0 and iy == 0:
                    d = ref
                    cmd = np.zeros(2)
                    goto(0.0, 0.0)
                else:
                    goto(cmd[0], cmd[1])
                    d, _ = _snap(m)
                    info["images"] += 1
                s = K @ cmd
                keep, n = _detect(d, px, size, aspect)
                n_all += n
                for cx, cy, deq, a in keep:
                    q = np.array([cx, cy]) - cen - s
                    X = -(Ot @ q) * px
                    found.append((X[0], X[1], deq))
        info["blobs_all"] = n_all
        out = []
        for x, y, deq in found:
            if any(math.hypot(x - u, y - v) < 0.5 * deq + 5 for u, v, _ in out):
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
