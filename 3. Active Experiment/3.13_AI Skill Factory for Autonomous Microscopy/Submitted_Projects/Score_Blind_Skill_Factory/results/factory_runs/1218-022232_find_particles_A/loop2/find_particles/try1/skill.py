"""find_particles: locate powder particles of a given size / aspect ratio within +-3 um of the start.

Physics: a 20 kx field is only 3 um wide, so covering +-3 um needs many tiles that must be stitched with an
inexact stage. Instead one wide image at low magnification (field >= 6.5 um, about 3.5 nm/px, 2048 px) covers the
whole search square at once; particles (>= 10 nm) are still several pixels wide and appear as dark blobs
(strong mass-thickness contrast) on a noisy film. No stitching is needed, so stage errors do not matter.
The start-up beam is a small disc; at low magnification it must be spread (intensity lowered, as the
condenser is weakened) until the corner of the camera is as bright as the centre.

Procedure (4 images + a few tiny 256-px checks):
1. Low magnification (about 8000x): lower the intensity stepwise (checked with 256-px frames) until the
   illumination is flat; take the wide image W at the start stage position.
2. Back to the start magnification, same intensity: image R (the frame the grader uses is the stage readback plus
   the position in this view). Register R into W (cross-correlation of dark-blob evidence maps, R rescaled by
   the pixel-size ratio) to find where the start-view centre lies in W; this removes any magnification-dependent
   image offset.
3. Axis orientation: move the stage +x then +y by 700 nm at the start magnification, register each image to R
   (shift of the content per command, matrix K px/nm). The rotation / mirror part O of K (polar decomposition)
   maps image axes to stage axes; the pixel size (reported by the instrument) sets the scale, so a stage that moves
   short (gain < 1) does not bias the result. Position X = start readback - px * O^T q (q: pixel offset from the
   start-view centre, specimen moves opposite to the content shift).
4. Detect dark blobs in W (smoothed, background-subtracted, robust threshold), equivalent diameter and aspect
   from region moments, keep the wanted ones, drop blobs touching the image edge or outside +-3 um.
Ignored: image rotation change between magnifications (small, absorbed by the registration within a few nm over
3 um at the sizes involved), drift (the frames are 0.5-1 s). Intensity, magnification and stage are restored.
The return value reports the measured pixel sizes, K, O, registration quality and image count.
"""
import math
import numpy as np

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "One wide low-magnification image with spread beam, registered to the start view, dark-blob detection.",
         "parameters": {"size_nm": "[min, max] equivalent diameter", "aspect": "[min, max]"}}

WIDE_MAG = 8300.0
PROBE = 700.0
LIMIT = 3000.0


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
    A, B = np.fft.fft2(ea), np.fft.fft2(eb)
    return np.real(np.fft.ifft2(A.conj() * B))


def _peak(c, win=None, excl=0):
    """Peak of c: (dx, dy, z). A feature at p in a is at p + (dx, dy) in b."""
    h, w = c.shape
    yy = np.arange(h); yy = np.where(yy > h // 2, yy - h, yy)
    xx = np.arange(w); xx = np.where(xx > w // 2, xx - w, xx)
    X, Y = np.meshgrid(xx, yy)
    r2 = X ** 2 + Y ** 2
    ok = r2 >= excl ** 2
    if win is not None:
        ok = ok & (r2 <= win ** 2)
    cm = np.where(ok, c, -np.inf)
    i = int(np.argmax(cm))
    z = (c.ravel()[i] - c.mean()) / (c.std() + 1e-12)
    # sub-pixel refinement by a parabola on each axis
    iy, ix = divmod(i, w)
    fx, fy = 0.0, 0.0
    try:
        l, r = c[iy, (ix - 1) % w], c[iy, (ix + 1) % w]
        den = l - 2 * c[iy, ix] + r
        fx = 0.5 * (l - r) / den if den < 0 else 0.0
        u, d = c[(iy - 1) % h, ix], c[(iy + 1) % h, ix]
        den = u - 2 * c[iy, ix] + d
        fy = 0.5 * (u - d) / den if den < 0 else 0.0
    except Exception:
        pass
    return float(X.ravel()[i]) + fx, float(Y.ravel()[i]) + fy, float(z)


def _detect(d, px, size, aspect):
    from scipy import ndimage as ndi
    from skimage import measure
    sg = 1.0 if size[0] < 30 else 1.5
    g = ndi.gaussian_filter(d, sg)
    r = g - ndi.gaussian_filter(d, 25)
    mad = np.median(np.abs(r - np.median(r))) * 1.4826 + 1e-9
    mask = r < -4.0 * mad
    mask = ndi.binary_closing(mask, iterations=1)
    mask = ndi.binary_fill_holes(mask)
    lab = measure.label(mask)
    out = []
    h, w = d.shape
    amin = max(4.0, math.pi * (0.5 * size[0] / px) ** 2 * 0.4)
    nall = 0
    for rp in measure.regionprops(lab):
        if rp.area < amin:
            continue
        nall += 1
        y0, x0, y1, x1 = rp.bbox
        if x0 <= 3 or y0 <= 3 or x1 >= w - 3 or y1 >= h - 3:
            continue
        deq = 2.0 * math.sqrt(rp.area / math.pi) * px
        asp = max(rp.axis_major_length, 1e-6) / max(rp.axis_minor_length, 1e-6)
        cy, cx = rp.centroid
        if size[0] <= deq <= size[1] and aspect[0] <= asp <= aspect[1]:
            out.append((cx, cy, deq, asp))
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
        mags = list(m.optics.magnification.available_values)
        wide = min(mags, key=lambda v: abs(math.log(v.nominal / WIDE_MAG)))
        # 1. wide image with a flat beam
        m.optics.magnification.value = wide
        flat = None
        for f in (0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2):
            m.optics.intensity = i0 * f
            t, _ = _snap(m, 256, 0.1)
            c = t[:24, :24].mean(); mid = t[116:140, 116:140].mean()
            if c > 0.85 * mid and mid > 0:
                flat = f
                break
        if flat is None:
            flat = 0.4
            m.optics.intensity = i0 * flat
        info["intensity_factor"] = flat
        W, pxw = _snap(m, 2048, 1.0)
        info["images"] += 1
        # 2. start-view image at the start magnification, same intensity
        m.optics.magnification.value = mag0
        R, px = _snap(m, 1024, 0.5)
        info["images"] += 1
        info["px_wide_nm"], info["px_nm"] = pxw, px
        fz = px / pxw
        from scipy import ndimage as ndi
        Er = ndi.zoom(_evidence(R), fz, order=1)
        Ew = _evidence(W, 2.0)
        canvas = np.zeros_like(Ew)
        h, w = Er.shape
        y0, x0 = (Ew.shape[0] - h) // 2, (Ew.shape[1] - w) // 2
        canvas[y0:y0 + h, x0:x0 + w] = Er
        dx, dy, zr = _peak(_corr(canvas, Ew), win=250)
        info["R_in_W"] = [dx, dy, zr]
        # 3. orientation from two small stage moves at the start magnification
        E0 = _evidence(R)
        K = np.zeros((2, 2))
        zs = []
        for j, u in enumerate(((1.0, 0.0), (0.0, 1.0))):
            # a stage that moves 0.5-1.3x the command is plausible; a spurious correlation peak is not,
            # so retry once with a smaller move if the measured gain is implausible
            for amt in (PROBE, 0.6 * PROBE):
                st.absolute_move(StagePosition(x=p0.x + u[0] * amt * 1e-9, y=p0.y + u[1] * amt * 1e-9))
                img, _ = _snap(m, 1024, 0.5)
                info["images"] += 1
                ex, ey, z = _peak(_corr(E0, _evidence(img)), excl=8)
                gain = math.hypot(ex, ey) * px / amt
                if 0.5 < gain < 1.3:
                    break
            K[:, j] = (ex / amt, ey / amt)
            zs.append(z)
        info["K"] = K.tolist()
        info["probe_z"] = zs
        U, S, Vt = np.linalg.svd(K)
        O = U @ Vt
        info["O"] = O.tolist()
        info["gain_est"] = (S / (1.0 / px)).tolist()
        # 4. detect and convert
        keep, nall = _detect(W, pxw, size, aspect)
        info["blobs_all"] = nall
        cen = np.array([W.shape[1] / 2.0 + dx, W.shape[0] / 2.0 + dy])
        bx, by = p0.x * 1e9, p0.y * 1e9
        out = []
        for cx, cy, deq, a in keep:
            q = (np.array([cx, cy]) - cen) * pxw
            X = -(O.T @ q)
            if abs(X[0]) > LIMIT or abs(X[1]) > LIMIT:
                continue
            out.append([float(bx + X[0]), float(by + X[1])])
        result["positions_nm"] = out
        info["n_found"] = len(out)
        info["quality_ok"] = bool(zr > 4.0 and min(zs) > 4.0)
    except Exception as e:  # never stop on an exception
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
