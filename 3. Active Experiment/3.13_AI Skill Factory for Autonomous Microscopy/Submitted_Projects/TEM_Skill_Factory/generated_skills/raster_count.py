import math
import importlib.util
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation
from skimage.measure import label, regionprops
from skimage.filters import threshold_otsu
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "raster_count", "task": "raster_count", "instrument": "TEM",
         "description": "Fix eucentric height (tilt method), then image a 3x3 tile grid at ~59 kx with -5 um "
                        "defocus, detect dark Au blobs (>4.5 sigma) on clean film only (hole edges/interiors "
                        "excluded) and return detected density x region area.",
         "parameters": {"region_nm": [0, 0, 2000, 2000], "thr": 4.5, "exposure": 1.0}}


def _pos(m):
    p = m.specimen.stage.position
    return [float(p.x or 0.0), float(p.y or 0.0), float(p.z or 0.0), float(p.a or 0.0), float(p.b or 0.0)]


def _move(m, x, y, z, a, b):
    m.specimen.stage.absolute_move(StagePosition(x=float(x), y=float(y), z=float(z), a=float(a), b=float(b)))
    return _pos(m)


def _set_mag(m, target):
    mags = list(m.optics.magnification.available_values)
    v = min(mags, key=lambda q: abs(float(q.nominal) - target))
    m.optics.magnification.value = v
    return v


def _img(m, size, exp):
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exp)
    d = np.asarray(img.data, dtype=float)
    try:
        px = float(img.metadata.binary_result.pixel_size.x)
    except Exception:
        px = None
    return d, px


def _pcc(a, b):
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    s, err, _ = phase_cross_correlation((a - a.mean()) * w, (b - b.mean()) * w, upsample_factor=20)
    return np.array(s, dtype=float), float(err)


def _load_skill(name):
    dirs = []
    try:
        here = Path(__file__).resolve().parent
        dirs = [here, here.parent]
    except Exception:
        pass
    dirs.append(Path.cwd())
    for d in dirs:
        p = d / name
        if p.exists():
            spec = importlib.util.spec_from_file_location(name[:-3] + "_mod", str(p))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    return None


# ---------------- fallback eucentric height ----------------
def _measure_h(m, x, y, z, b, ang=math.radians(0.25)):
    _move(m, x, y, z, ang, b)
    pa = _pos(m)[3]
    i1, px = _img(m, 512, 0.5)
    _move(m, x, y, z, -ang, b)
    pb = _pos(m)[3]
    i2, _ = _img(m, 512, 0.5)
    _move(m, x, y, z, 0.0, b)
    s, err = _pcc(i1, i2)
    ds = math.sin(pa) - math.sin(pb)
    if abs(ds) < 1e-6 or px is None:
        return None
    return s * px / ds


def _h2(m, x, y, z, b):
    h1 = _measure_h(m, x, y, z, b)
    h2 = _measure_h(m, x, y, z, b)
    if h1 is None or h2 is None:
        return None
    if np.linalg.norm(h1 - h2) < 2e-6:
        return 0.5 * (h1 + h2)
    h3 = _measure_h(m, x, y, z, b)
    if h3 is None:
        return None
    pairs = [(h1, h2), (h1, h3), (h2, h3)]
    best = min(pairs, key=lambda q: np.linalg.norm(q[0] - q[1]))
    if np.linalg.norm(best[0] - best[1]) < 2e-6:
        return 0.5 * (best[0] + best[1])
    return None


def _fallback_eucentric(m):
    f = m.optics.focusing.tem
    knob0 = float(f.defocus)
    int0 = float(m.optics.intensity)
    mag0 = m.optics.magnification.value
    try:
        m.optics.intensity = 0.0
        _set_mag(m, 20000)
        x, y, z, a, b = _pos(m)
        h = None
        for knob in (30e-6, -30e-6):
            f.defocus = knob
            h = _h2(m, x, y, z, b)
            print(f"fallback euc knob {knob*1e6:+.0f}um h={None if h is None else (h*1e6).round(2)}")
            if h is not None:
                break
        if h is None:
            print("fallback euc: no good data, keep Z")
            return
        z1 = z + 10e-6
        _move(m, x, y, z1, 0.0, b)
        h1 = _h2(m, x, y, z1, b)
        if h1 is None:
            print("fallback euc: calib junk, keep Z")
            _move(m, x, y, z, 0.0, b)
            return
        k = (h1 - h) / 10e-6
        print(f"fallback euc k={k.round(3)} |k|={np.linalg.norm(k):.2f}")
        if not (0.7 < np.linalg.norm(k) < 1.4):
            _move(m, x, y, z, 0.0, b)
            return
        err = float(np.dot(h1, k) / np.dot(k, k))
        zt = z1 - err
        p = _move(m, x, y, zt, 0.0, b)
        hv = _h2(m, x, y, p[2], b)
        if hv is not None:
            e2 = float(np.clip(np.dot(hv, k) / np.dot(k, k), -3e-6, 3e-6))
            p = _move(m, x, y, p[2] - e2, 0.0, b)
        print(f"fallback euc final z={p[2]*1e6:.2f}um")
    finally:
        f.defocus = knob0
        m.optics.intensity = int0
        m.optics.magnification.value = mag0
        p = _pos(m)
        _move(m, p[0], p[1], p[2], 0.0, p[4])


# ---------------- detection ----------------
def _detect(im, px_nm, thr):
    sm = ndi.gaussian_filter(im, max(0.7, 2.0 / px_nm))
    bg = ndi.gaussian_filter(im, 30.0 / px_nm)
    d = bg - sm
    sig = 1.4826 * np.median(np.abs(d - np.median(d))) + 1e-9
    mask = d > thr * sig
    lab = label(mask)
    H, W = im.shape
    edge = np.zeros_like(mask)
    blobs = []
    for r in regionprops(lab):
        L = r.major_axis_length * px_nm
        mi = max(r.minor_axis_length, 0.5)
        if L > 150.0:
            edge[lab == r.label] = True
            continue
        if r.area < 3:
            continue
        if L > 80.0 and r.major_axis_length / mi > 3.5:
            continue
        blobs.append(r.centroid)
    # hole interior by brightness
    S = ndi.gaussian_filter(im, 40.0 / px_nm)
    p1, p50, p99 = np.percentile(S, [1, 50, 99])
    hole = np.zeros_like(mask)
    hole_info = ""
    if (p99 - p1) / max(p50, 1e-9) > 0.08:
        t = threshold_otsu(S)
        lo, hi = S[S <= t].mean(), S[S > t].mean()
        hole_info = f"otsu lo={lo:.0f} hi={hi:.0f}"
        if hi > 1.05 * lo:
            hole = S > t
            hl = label(hole)
            for r in regionprops(hl):
                if r.area * px_nm * px_nm < 100.0 * 100.0:
                    hole[hl == r.label] = False
    excl = np.zeros_like(mask)
    if edge.any():
        excl |= ndi.distance_transform_edt(~edge) * px_nm < 250.0
    if hole.any():
        excl |= ndi.distance_transform_edt(~hole) * px_nm < 60.0
    bm = max(2, int(round(15.0 / px_nm)))
    border = np.ones_like(mask)
    border[bm:H - bm, bm:W - bm] = False
    clean = ~(excl | border)
    n = sum(1 for (cy, cx) in blobs if clean[int(cy), int(cx)])
    area_nm2 = float(clean.sum()) * px_nm * px_nm
    info = (f"sig={sig:.2f} blobs={len(blobs)} edgepx={int(edge.sum())} holepx={int(hole.sum())} "
            f"Srange={(p99-p1)/max(p50,1e-9):.3f} {hole_info} clean={clean.mean():.2f}")
    return n, area_nm2, info


def run(microscope, region_nm=(0, 0, 2000, 2000), thr=4.5, exposure=1.0, **_):
    m = microscope
    f = m.optics.focusing.tem
    knob0 = float(f.defocus)
    int0 = float(m.optics.intensity)
    mag0 = m.optics.magnification.value
    p0 = _pos(m)
    print(f"start pos x={p0[0]*1e9:.0f}nm y={p0[1]*1e9:.0f}nm z={p0[2]*1e6:.2f}um a={math.degrees(p0[3]):.2f} "
          f"knob={knob0*1e6:.2f}um int={int0:.3f}")
    try:
        # 1) eucentric height
        done = False
        try:
            mod = _load_skill("eucentric_height.py")
            if mod is not None:
                r = mod.run(m)
                print("eucentric_height.py result:", r)
                done = True
            else:
                print("eucentric_height.py not found")
        except Exception as e:
            print("eucentric_height.py failed:", repr(e))
        if not done:
            _fallback_eucentric(m)
        p = _pos(m)
        if abs(p[3]) > 1e-4:
            p = _move(m, p[0], p[1], p[2], 0.0, p[4])
        print(f"after height z={p[2]*1e6:.2f}um a={math.degrees(p[3]):.3f}")
        z, b = p[2], p[4]

        # 2) imaging settings
        m.optics.intensity = 0.35
        mv = _set_mag(m, 59000)
        f.defocus = -5e-6
        print(f"mag={mv.nominal} int={float(m.optics.intensity):.3f} knob={float(f.defocus)*1e6:.2f}um")

        x0, y0, x1, y1 = [float(v) for v in region_nm]
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        W, H = x1 - x0, y1 - y0
        region_area = W * H
        tiles = []
        exp = float(exposure)
        for j in range(3):
            for i in range(3):
                cx = (x0 + (i + 0.5) * W / 3) * 1e-9
                cy = (y0 + (j + 0.5) * H / 3) * 1e-9
                pr = _move(m, cx, cy, z, 0.0, b)
                im, px = _img(m, 512, exp)
                if not tiles and im.mean() < 100 and exp < 3:
                    print(f"low counts mean={im.mean():.1f}; exposure -> 3 s")
                    exp = 3.0
                    im, px = _img(m, 512, exp)
                px_nm = (px * 1e9) if px else 2.0
                px_nm *= 512.0 / im.shape[1] if px is None else 1.0
                n, a, info = _detect(im, px_nm, thr)
                dens = n / a if a > 0 else 0.0
                tiles.append((n, a, dens))
                print(f"tile {i},{j} cmd=({cx*1e9:.0f},{cy*1e9:.0f}) rb=({pr[0]*1e9:.0f},{pr[1]*1e9:.0f}) "
                      f"shape={im.shape} px={px_nm:.2f}nm mean={im.mean():.0f} n={n} area={a/1e6:.3f}um2 "
                      f"dens={dens*1e6:.1f}/um2 | {info}")

        good = [t for t in tiles if t[1] > 0.2 * 1.0e6]
        if not good:
            good = [t for t in tiles if t[1] > 0]
        med = float(np.median([t[2] for t in good])) if good else 0.0
        use = [t for t in good if t[2] >= 0.3 * med] if med > 0 else good
        print(f"tiles used {len(use)}/{len(tiles)} median dens={med*1e6:.1f}/um2")
        N = sum(t[0] for t in use)
        A = sum(t[1] for t in use)
        dens = N / A if A > 0 else 0.0
        count = int(round(dens * region_area))
        print(f"detected {N} on {A/1e6:.3f} um2 -> dens {dens*1e6:.2f}/um2, region {region_area/1e6:.3f} um2 "
              f"-> count {count}")
        return {"count": count}
    finally:
        try:
            p = _pos(m)
            _move(m, p[0], p[1], p[2], 0.0, p[4])
            f.defocus = knob0
            m.optics.intensity = int0
            m.optics.magnification.value = mag0
            print(f"restored knob={float(f.defocus)*1e6:.2f}um int={float(m.optics.intensity):.3f}")
        except Exception as e:
            print("restore failed:", repr(e))
