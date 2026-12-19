"""find_particles: locate powder particles of a given size / aspect ratio within +-3 um of the start.

Physics: at the start the beam is nearly focused (C2 crossover), so the camera sees a small saturated disc and no
specimen. Lowering the intensity (weaker C2, i.e. spreading the beam) gives flat, unsaturated illumination over the
whole field. Particles then appear as darker blobs (mass-thickness contrast) on a smooth film. Ignored: drift and
beam-induced motion (small over a few images at 20 kx; < 1 pixel, ~3 nm, on a real column too).

Procedure:
1. Spread the beam: scale intensity down by steps until the frame is flat (low percentile close to the median, no
   saturation). The original intensity is restored at the end.
2. Take a 2x2 grid of 1024 px tiles at 20 kx, centres +-1.4 um from the start (field ~3 um, so +-2.9 um is covered).
3. Register tiles to each other by phase correlation (overlap ~1.6 um). From the commanded moves and the measured pixel
   shifts, fit the 2x2 matrix pixel -> stage nm (this gives rotation / mirroring / scale without assuming them), and
   chain the true tile offsets, so the stage's inexact motion is not trusted.
4. Per tile: background-subtract, threshold dark blobs, label, compute equivalent diameter (area based) and aspect
   ratio (ellipse axes), keep blobs matching the requested ranges, drop blobs cut by the tile edge, merge duplicates
   from overlapping tiles.
5. Positions are returned in nm in the stage-readback frame (start readback + position in the tiles). The stage and
   magnification are restored.
"""
import math
import numpy as np

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Spread the beam, tile 2x2 at 20 kx, register tiles, detect blobs, filter by size/aspect.",
         "parameters": {"size_nm": "[min, max] equivalent diameter", "aspect": "[min, max]"}}

N = 1024
EXPO = 0.5
STEP_NM = 1400.0   # tile centre offset from the start in each axis


def _snap(m, n=N, t=EXPO):
    from autoscript_tem_microscope_client.enumerations import CameraType
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    return np.asarray(img.data, dtype=float), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _flat(d):
    med = np.median(d)
    return med > 0 and np.percentile(d, 2) > 0.5 * med and d.max() < 3.0 * med


def _shift(a, b):
    """Pixel shift (dx, dy) such that content of b appears at (x + dx, y + dy) relative to a."""
    from scipy import ndimage as ndi
    a = ndi.gaussian_filter(a - ndi.gaussian_filter(a, 20), 1.5)
    b = ndi.gaussian_filter(b - ndi.gaussian_filter(b, 20), 1.5)
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    A, B = np.fft.fft2(a * w), np.fft.fft2(b * w)
    R = A.conj() * B
    R /= np.abs(R) + 1e-9
    c = np.real(np.fft.ifft2(R))
    c = ndi.gaussian_filter(c, 1.0, mode="wrap")
    iy, ix = np.unravel_index(np.argmax(c), c.shape)
    h, w_ = c.shape
    dy = iy - h if iy > h // 2 else iy
    dx = ix - w_ if ix > w_ // 2 else ix
    # a feature at p in a is at p + (dx, dy) in b; quality = peak / median
    q = c[iy, ix] / (np.median(np.abs(c)) + 1e-12)
    return float(dx), float(dy), float(q)


def _detect(d, px, size, aspect):
    from scipy import ndimage as ndi
    from skimage import measure
    g = ndi.gaussian_filter(d, 1.0)
    bg = ndi.gaussian_filter(d, 25)
    r = (g - bg) / (np.median(bg) + 1e-9)
    mad = np.median(np.abs(r - np.median(r))) * 1.4826 + 1e-9
    mask = r < -max(4.0 * mad, 0.02)
    mask = ndi.binary_opening(mask, iterations=1)
    mask = ndi.binary_fill_holes(mask)
    lab = measure.label(mask)
    out = []
    h, w = d.shape
    for rp in measure.regionprops(lab):
        if rp.area < 6:
            continue
        y0, x0, y1, x1 = rp.bbox
        if x0 <= 1 or y0 <= 1 or x1 >= w - 1 or y1 >= h - 1:
            continue
        deq = 2.0 * math.sqrt(rp.area / math.pi) * px
        a = max(rp.axis_major_length, 1e-6) / max(rp.axis_minor_length, 1e-6)
        cy, cx = rp.centroid
        out.append((cx, cy, deq, a))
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
    try:
        # 1. spread the beam
        info["intensity_start"] = float(i0)
        used = None
        for f in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4):
            m.optics.intensity = i0 * f
            d, px = _snap(m, 256, 0.1)
            info["images"] += 1
            if _flat(d):
                used = f
                break
        if used is None:
            m.optics.intensity = i0 * 0.7
            info["warning"] = "beam never became flat"
            used = 0.7
        else:
            m.optics.intensity = i0 * min(used, 0.8)     # a margin away from the crossover edge
        info["intensity_factor"] = used
        info["intensity_used"] = float(m.optics.intensity)

        # 2a. probe the real stage gain (moved distance / commanded distance) with one small move
        dA, pxa = _snap(m, 512, 0.3)
        st.absolute_move(StagePosition(x=p0.x + 600e-9, y=p0.y))
        dB, pxa = _snap(m, 512, 0.3)
        info["images"] += 2
        sp = _shift(dA, dB)
        gain = math.hypot(sp[0], sp[1]) * pxa / 600.0
        info["stage_gain_probe"] = gain
        if not (0.15 <= gain <= 3.0) or sp[2] < 5:
            gain = 1.0
            info["warning_gain"] = "probe failed, gain=1 assumed"
        step_nm = STEP_NM / gain
        # 2b. tiles
        offs = [(-1, -1), (1, -1), (-1, 1), (1, 1)]
        tiles, pos = [], []
        for ox, oy in offs:
            st.absolute_move(StagePosition(x=p0.x + ox * step_nm * 1e-9, y=p0.y + oy * step_nm * 1e-9))
            d, px = _snap(m)
            info["images"] += 1
            tiles.append(d)
            q = st.position
            pos.append((q.x * 1e9, q.y * 1e9))
        info["pixel_nm"] = px

        # 3. register: shifts of tile1,2 relative to tile0; tile3 relative to tile1
        s01 = _shift(tiles[0], tiles[1])
        s02 = _shift(tiles[0], tiles[2])
        s13 = _shift(tiles[1], tiles[3])
        info["shift_quality"] = [s01[2], s02[2], s13[2]]
        # stage deltas (nm), readback based
        c01 = (pos[1][0] - pos[0][0], pos[1][1] - pos[0][1])
        c02 = (pos[2][0] - pos[0][0], pos[2][1] - pos[0][1])
        c13 = (pos[3][0] - pos[1][0], pos[3][1] - pos[1][1])
        # features move opposite to the stage: pixel shift s = K * stage delta ; fit K (2x2) from three pairs
        S = np.array([[s01[0], s01[1]], [s02[0], s02[1]], [s13[0], s13[1]]])
        C = np.array([c01, c02, c13])
        Kt, *_ = np.linalg.lstsq(C, S, rcond=None)      # S ~= C @ Kt
        K = Kt.T                                         # s = K @ c  (px per nm)
        info["pixel_per_nm_matrix"] = K.tolist()
        try:
            Minv = np.linalg.inv(K)                      # nm stage per pixel shift of content
        except Exception:
            Minv = None
        good = Minv is not None and min(s01[2], s02[2], s13[2]) > 5
        if not good:
            info["warning"] = "registration weak; falling back to pixel size and readback"
            Minv = np.eye(2) * (-px)
        # tile pixel offsets relative to tile 0, from registration (content shift) -> tile origin shift
        t_off = [np.zeros(2),
                 np.array(s01[:2]),
                 np.array(s02[:2]),
                 np.array(s01[:2]) + np.array(s13[:2])]
        if not good:
            t_off = [np.array([-(pos[k][0] - pos[0][0]) / px, -(pos[k][1] - pos[0][1]) / px]) for k in range(4)]
        # content in tile k at pixel p appears in tile0's pixel frame at p - t_off[k]
        # image pixel (x,y) -> stage nm: content displacement of -Minv... p_nm = centre_nm + Minv @ (-(p - c))
        cen = np.array([N / 2.0, N / 2.0])
        found = []
        n_all = 0
        for k in range(4):
            keep, n = _detect(tiles[k], px, size, aspect)
            n_all += n
            for cx, cy, deq, a in keep:
                p0f = np.array([cx, cy]) - t_off[k]          # in tile-0 pixel frame
                dnm = Minv @ (-(p0f - cen))                  # nm relative to tile-0 centre (stage frame)
                x = pos[0][0] + dnm[0]
                y = pos[0][1] + dnm[1]
                found.append((x, y, deq))
        info["blobs_all"] = n_all
        # merge duplicates
        out = []
        for x, y, deq in found:
            if any(math.hypot(x - u, y - v) < 0.5 * deq + 5 for u, v, _ in out):
                continue
            out.append((x, y, deq))
        # frame: stage readback frame (start readback frame is the reference)
        result["positions_nm"] = [[float(x), float(y)] for x, y, _ in out]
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
