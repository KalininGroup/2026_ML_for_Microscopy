import json, math, time, sys
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
from skimage import io as skio
from scipy import ndimage as ndi
from skimage.feature import peak_local_max

LAB = "<repo>/results/factory_runs/1217-231536_raster/lab/raster_count/"
sk = bench()
seed = 7

def save(a, name, lo, hi):
    skio.imsave(LAB + name, (np.clip((a - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8), check_contrast=False)

def fit_intensity(m, lo=0.25, hi=0.455):
    """highest intensity whose beam still fills the camera field (bisection on lit-fraction)."""
    for _ in range(7):
        mid = 0.5 * (lo + hi)
        m.optics.intensity = mid
        a = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 128, 0.05).data.astype(float)
        lit = ndi.gaussian_filter(a, 1) > 0.5 * np.percentile(a, 99)
        # corners lit?
        c = 16
        corners = [lit[:c, :c], lit[:c, -c:], lit[-c:, :c], lit[-c:, -c:]]
        if all(x.mean() > 0.9 for x in corners):
            lo = mid
        else:
            hi = mid
    return lo

with twin(slot=19) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "raster_count", seed)
    x0, y0, x1, y1 = params["region_nm"]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    cfg = m.service.autoscript.server.configuration
    last = lambda: json.loads(cfg.get_value("twin.mtruth"))["last"]
    st = m.specimen.stage
    st.absolute_move(StagePosition(x=cx * 1e-9, y=cy * 1e-9))
    mags = list(m.optics.magnification.available_values)
    for (mag, exp) in ((20000, 2.0), (36000, 2.0), (36000, 6.0), (59000, 4.0)):
        v = min(mags, key=lambda v: abs(math.log(v.nominal / mag)))
        m.optics.magnification.value = v
        t0 = time.time()
        inten = fit_intensity(m)
        m.optics.intensity = inten
        t1 = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, exp)
        dt = time.time() - t1
        a = img.data.astype(float)
        L = last()
        px = L["px_nm"]; ctr = np.array(L["centre_nm"]); N = a.shape[0]
        parts = [q for q in L["objects"]["particles"]]
        P = np.array([[q["x_nm"], q["y_nm"], q["equivalent_diameter_nm"]] for q in parts])
        # strictly inside FOV with margin
        ok = (np.abs(P[:, 0] - ctr[0]) < N * px / 2 - 40) & (np.abs(P[:, 1] - ctr[1]) < N * px / 2 - 40)
        P = P[ok]
        print("mag", v.nominal, "exp", exp, "int %.3f" % inten, "px %.2f nm" % px, "FOV %.0f nm" % (N * px), "fit %.1fs img %.1fs" % (t1 - t0, dt),
              "median counts %.0f" % np.median(a), "true particles in FOV", len(P), "area-expected", round(56e-6 * (N * px) ** 2))
        # blob detector
        best = None
        for s in (1.0, 1.5, 2.0):
            g = ndi.gaussian_filter(a, s)
            bgm = ndi.gaussian_filter(a, 12)
            d = bgm - g
            core = d[100:-100, 100:-100]
            sd = 1.4826 * np.median(np.abs(core - np.median(core)))
            z = d / sd
            for thr in (3.5, 4.5, 5.5):
                pk = peak_local_max(z, min_distance=2, threshold_abs=thr, exclude_border=20)
                # orientation test (once)
                if best is None:
                    scores = {}
                    for fx in (1, -1):
                        for fy in (1, -1):
                            ix = N / 2 + fx * (P[:, 0] - ctr[0]) / px
                            iy = N / 2 + fy * (P[:, 1] - ctr[1]) / px
                            tr = np.c_[iy, ix]
                            dd = np.sqrt(((pk[:, None, :] - tr[None, :, :]) ** 2).sum(-1))
                            scores[(fx, fy)] = int((dd.min(1) < 2.5).sum())
                    best = max(scores, key=scores.get)
                    print("  orientation scores", scores, "->", best)
                fx, fy = best
                ix = N / 2 + fx * (P[:, 0] - ctr[0]) / px
                iy = N / 2 + fy * (P[:, 1] - ctr[1]) / px
                tr = np.c_[iy, ix]
                dd = np.sqrt(((pk[:, None, :] - tr[None, :, :]) ** 2).sum(-1)) if len(pk) else np.zeros((0, len(tr)))
                hit = (dd < 2.5).any(0) if len(pk) else np.zeros(len(tr), bool)
                fp = int((dd.min(1) >= 2.5).sum()) if len(pk) else 0
                msg = " ".join("d<%d:%d/%d" % (hi, hit[(P[:, 2] >= lo) & (P[:, 2] < hi)].sum(), ((P[:, 2] >= lo) & (P[:, 2] < hi)).sum())
                               for lo, hi in ((0, 6), (6, 8), (8, 10), (10, 30)))
                print("  s=%.1f thr=%.1f  peaks %d  hit %d/%d (%.2f)  fp %d   %s" % (s, thr, len(pk), hit.sum(), len(P), hit.mean(), fp, msg))
        sm = ndi.gaussian_filter(a, 1.0)
        save(sm, "exp6_%d_%g.png" % (v.nominal, exp), *np.percentile(sm[100:-100, 100:-100], [0.5, 99.5]))
