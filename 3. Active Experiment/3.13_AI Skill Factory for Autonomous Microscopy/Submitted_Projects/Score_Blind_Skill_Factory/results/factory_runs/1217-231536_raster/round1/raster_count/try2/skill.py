"""raster_count: tile the 2 x 2 um region, stitch by image registration, count the Au particles.

Physics used
- The beam is a disk unless the condenser (C2 "intensity") is defocused: the camera sees a lit disk smaller than the
  field. Lowering the intensity from the start value spreads the beam; the highest intensity whose disk still fills
  the whole camera field (all four corners lit) is used (bisection on 128 px frames) - that keeps the dose per area
  as high as possible.
- Au particles are thick/dense: they scatter electrons out of the objective aperture and appear as small DARK dots on
  the flat carbon film.  A particle of ~7 nm is only 2-3 px at 20 kx, so the magnification is raised until the pixel
  is ~1.6 nm (from the pixel size in the image metadata); this needs several tiles.
- The stage does not go where it is told (100-400 nm errors per move, history dependent).  Neighbouring tiles
  overlap by ~50 %; the true shift between them is measured by FFT cross-correlation of the high-passed images
  (searched near the prediction from the commanded move), and each tile is placed relative to the first one.
  The pixel <-> stage-axis mapping is measured on the first two moves, not assumed.
- Dark dots are found as local maxima of (background - smoothed image) / robust noise.  Bright 'dots' of the same
  size are counted too: the carbon texture is symmetric about the mean while Au is only dark, so bright counts
  measure the false-positive level of the dark counts at the same threshold.
- No double counting: a detection is kept only in the tile whose centre is nearest to it (Chebyshev distance), and
  only if it lies inside the requested region (in the frame of the first tile, which is at the region centre).

Caveat (measured on dev seeds 11-14): at k=4 the raw dark count is returned. Its false alarms (the bright count, ~13 %
at 1.6 nm/px, ~25 % at 1.26 nm/px) and the undetected faint small particles (dark - bright is only ~0.8 of the true
number) roughly cancel; the faint-particle loss is NOT corrected by a fitted factor and is a known weak point.

Steps: unblank -> measure pixel size -> choose magnification -> fit beam spread -> 3 x 3 tiles (spiral order) ->
register -> detect -> count inside region.
"""
import math

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "raster_count", "task": "raster_count", "instrument": "TEM",
         "description": "Tile the region, stitch by cross-correlation, count dark Au particles.",
         "parameters": {"region_nm": "[x0, y0, x1, y1] in nm"}}

NPIX = 1024
TARGET_PX_NM = 1.25      # finer pixels -> small (5 nm) particles are resolved; 36 kx (1.6 nm) detected only ~75 %
EXPOSURE_S = 2.0
STEP_FRAC = 0.68         # tile step as a fraction of the field of view (overlap ~32 %, registration conf was 30-58 at 50 %)
K_SIGMA = 4.0            # detection threshold (robust sigma units); bright counts at the same k give the false-alarm level
KS = (3.5, 4.0, 4.5, 5.0, 6.0)


def _img(m, n, t):
    return m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)


def _px_nm(img):
    try:
        return float(img.metadata.binary_result.pixel_size.x) * 1e9
    except Exception:
        return None


def _set_mag(m, target):
    mags = list(m.optics.magnification.available_values)
    v = min(mags, key=lambda v: abs(math.log(v.nominal / target)))
    m.optics.magnification.value = v
    return v.nominal


def _fit_intensity(m, lo=0.2):
    """Highest condenser intensity (<= start value) whose lit disk covers all four corners of the camera."""
    hi = float(m.optics.intensity)

    def filled(val):
        m.optics.intensity = val
        a = _img(m, NPIX, 0.05).data.astype(float)   # same frame (= same field of view) as the tiles
        a = ndi.gaussian_filter(a, 2.0)
        ref = np.percentile(a, 99)
        c = 24
        corners = [a[:c, :c], a[:c, -c:], a[-c:, :c], a[-c:, -c:]]
        return all((q > 0.5 * ref).mean() > 0.9 for q in corners) and ref > 0

    if filled(hi):
        return hi
    best = lo
    for _ in range(6):
        mid = 0.5 * (lo + hi)
        if filled(mid):
            lo = mid
            best = mid
        else:
            hi = mid
    m.optics.intensity = best
    return best


def _prep(a):
    """high-passed, windowed copy for registration and a validity mask (lit area)."""
    sm = ndi.gaussian_filter(a, 1.0)
    med = np.median(sm)
    valid = ndi.binary_erosion(ndi.gaussian_filter(a, 4) > 0.5 * med, iterations=6)
    hp = sm - ndi.gaussian_filter(a, 10.0)
    hp = np.where(valid, hp, 0.0)
    n = a.shape[0]
    ramp = np.minimum(1.0, np.minimum(np.arange(n), np.arange(n)[::-1]) / 40.0)
    hp = hp * ramp[:, None] * ramp[None, :]
    return hp.astype(np.float32), valid


def _xcorr(A, B):
    n = A.shape[0]
    fa = np.fft.rfft2(A, s=(2 * n, 2 * n))
    fb = np.fft.rfft2(B, s=(2 * n, 2 * n))
    c = np.fft.irfft2(fa * np.conj(fb), s=(2 * n, 2 * n))
    return c


def _register(A, B, expected):
    """shift s (sy, sx) with A(y+s) ~ B(y), searched in windows around each expected shift; returns (s, confidence)."""
    n = A.shape[0]
    c = _xcorr(A, B)
    sy = np.fft.fftfreq(2 * n, 1.0 / (2 * n)).astype(int)   # 0..n-1, -n..-1
    SY, SX = np.meshgrid(sy, sy, indexing="ij")
    ov = np.maximum(n - np.abs(SY), 0) * np.maximum(n - np.abs(SX), 0)
    score = np.where(ov > 0.15 * n * n, c / np.maximum(ov, 1), -np.inf)
    mask = np.zeros_like(score, bool)
    for (ey, ex) in expected:
        r = max(25.0, 0.3 * math.hypot(ey, ex))
        mask |= (SY - ey) ** 2 + (SX - ex) ** 2 <= r * r
    sc = np.where(mask, score, -np.inf)
    i = int(np.argmax(sc))
    best = sc.flat[i]
    vals = score[mask & np.isfinite(score)]
    noise = 1.4826 * np.median(np.abs(vals - np.median(vals))) + 1e-12
    conf = (best - np.median(vals)) / noise
    return (int(SY.flat[i]), int(SX.flat[i])), float(conf)


def _detect(a, valid):
    """dark and bright peaks: arrays of (y, x, z)."""
    sm = ndi.gaussian_filter(a, 1.2)
    bg = ndi.gaussian_filter(a, 12.0)
    d = bg - sm
    core = d[valid]
    if core.size < 1000:
        return np.zeros((0, 3)), np.zeros((0, 3))
    sd = 1.4826 * np.median(np.abs(core - np.median(core)))
    z = d / max(sd, 1e-9)
    z = np.where(valid, z, 0.0)
    out = []
    for sgn in (1.0, -1.0):
        zz = sgn * z
        pk = peak_local_max(zz, min_distance=2, threshold_abs=min(KS), exclude_border=False)
        out.append(np.c_[pk, zz[pk[:, 0], pk[:, 1]]] if len(pk) else np.zeros((0, 3)))
    return out[0], out[1]


def run(microscope, region_nm=None, **params):
    m = microscope
    result = {"count": 0}
    try:
        try:
            m.optics.unblank()
        except Exception:
            pass
        x0, y0, x1, y1 = [float(v) for v in region_nm]
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        half = 0.5 * max(x1 - x0, y1 - y0)
        area_nm2 = (x1 - x0) * (y1 - y0)

        def goto(x_nm, y_nm):
            m.specimen.stage.absolute_move(StagePosition(x=x_nm * 1e-9, y=y_nm * 1e-9))

        goto(cx, cy)
        # pixel size now -> magnification for ~TARGET_PX_NM
        # (the pixel size depends on the camera frame size, so measure it with the frame size used later)
        px_1024 = _px_nm(_img(m, NPIX, 0.05))
        try:
            mag_now = m.optics.magnification.value.nominal
        except Exception:
            mag_now = None
        if px_1024 and mag_now:
            _set_mag(m, float(mag_now) * px_1024 / TARGET_PX_NM)
        _fit_intensity(m)

        # first tile (anchor, at the region centre)
        im = _img(m, NPIX, EXPOSURE_S)
        px = _px_nm(im) or TARGET_PX_NM
        fov = px * NPIX
        step = STEP_FRAC * fov
        a0 = im.data.astype(np.float64)
        order = [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
        tiles = {}     # idx -> dict(a, hp, valid, pos(y,x), cmd(x,y))
        hp, valid = _prep(a0)
        tiles[(0, 0)] = dict(a=a0, hp=hp, valid=valid, pos=(0.0, 0.0), cmd=(cx, cy))
        u = None       # px shift per nm of stage x move (sy, sx)
        v = None       # per nm of stage y move
        prev = (0, 0)
        info = []
        for idx in order[1:]:
            cmd = (cx + idx[0] * step, cy + idx[1] * step)
            goto(*cmd)
            a = _img(m, NPIX, EXPOSURE_S).data.astype(np.float64)
            hp, valid = _prep(a)
            pc = tiles[prev]
            dx, dy = cmd[0] - pc["cmd"][0], cmd[1] - pc["cmd"][1]
            L = math.hypot(dx, dy) / px
            if u is not None and v is not None:
                exp_list = [(dx * u[0] + dy * v[0], dx * u[1] + dy * v[1])]
            elif u is not None and abs(dy) > 1 and abs(dx) < 1:
                # first y move: the y axis is perpendicular to the x axis in the image (rotation + sign unknown)
                exp_list = [(-u[1] * dy, u[0] * dy), (u[1] * dy, -u[0] * dy)]
            else:
                exp_list = [(0.0, L), (0.0, -L), (L, 0.0), (-L, 0.0)]
            s, conf = _register(pc["hp"], hp, exp_list)
            info.append((idx, s, round(conf, 1)))
            if conf < 4.0 and u is not None and v is not None:
                s = (int(round(exp_list[0][0])), int(round(exp_list[0][1])))
            if u is None and abs(dx) > 1 and abs(dy) < 1:
                u = (s[0] / dx, s[1] / dx)
            elif v is None and abs(dy) > 1 and abs(dx) < 1:
                v = (s[0] / dy, s[1] / dy)
            tiles[idx] = dict(a=a, hp=hp, valid=valid, pos=(pc["pos"][0] + s[0], pc["pos"][1] + s[1]), cmd=cmd)
            prev = idx
        # detection and assignment
        centres = {k: (t["pos"][0] + NPIX / 2, t["pos"][1] + NPIX / 2) for k, t in tiles.items()}
        R = half / px
        ry0, ry1 = NPIX / 2 - R, NPIX / 2 + R
        rx0, rx1 = NPIX / 2 - R, NPIX / 2 + R
        dark = {k: 0 for k in KS}
        bright = {k: 0 for k in KS}
        for k, t in tiles.items():
            pd, pb = _detect(t["a"], t["valid"])
            for arr, store in ((pd, dark), (pb, bright)):
                if not len(arr):
                    continue
                gy = arr[:, 0] + t["pos"][0]
                gx = arr[:, 1] + t["pos"][1]
                keep = (gy >= ry0) & (gy < ry1) & (gx >= rx0) & (gx < rx1)
                # nearest tile centre (Chebyshev)
                dd = np.stack([np.maximum(np.abs(gy - c[0]), np.abs(gx - c[1])) for kk, c in centres.items()], 0)
                keys = list(centres.keys())
                own = np.array([keys[i] == k for i in np.argmin(dd, 0)]) if len(arr) else keep
                # edge of the own tile must be valid: the peak itself was found inside valid
                for kk in KS:
                    store[kk] += int(((arr[:, 2] >= kk) & keep & own).sum())
        count = dark[K_SIGMA]
        result = {"count": int(count), "dark": dark, "bright": bright, "px_nm": px, "tiles": info}
    except Exception as e:  # keep the best state we have
        result = dict(result)
        result["error"] = repr(e)
    return result
