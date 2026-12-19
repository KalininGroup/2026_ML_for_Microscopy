import json, math, time, sys
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
from scipy import ndimage as ndi

sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7
cfgs = [(20000, 2.0), (36000, 2.0)]

def fit_intensity(m, lo=0.25, hi=0.455):
    for _ in range(7):
        mid = 0.5 * (lo + hi)
        m.optics.intensity = mid
        a = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 128, 0.05).data.astype(float)
        lit = ndi.gaussian_filter(a, 1) > 0.5 * np.percentile(a, 99)
        c = 16
        corners = [lit[:c, :c], lit[:c, -c:], lit[-c:, :c], lit[-c:, -c:]]
        lo, hi = (mid, hi) if all(x.mean() > 0.9 for x in corners) else (lo, mid)
    return lo

with twin(slot=19) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "raster_count", seed)
    x0, y0, x1, y1 = params["region_nm"]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    cfg = m.service.autoscript.server.configuration
    last = lambda: json.loads(cfg.get_value("twin.mtruth"))["last"]
    m.specimen.stage.absolute_move(StagePosition(x=cx * 1e-9, y=cy * 1e-9))
    mags = list(m.optics.magnification.available_values)
    for mag, exp in cfgs:
        m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / mag)))
        inten = fit_intensity(m); m.optics.intensity = inten
        a = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, exp).data.astype(float)
        L = last(); px = L["px_nm"]; ctr = np.array(L["centre_nm"]); N = 1024; mg = 60
        half = (N / 2 - mg) * px
        ps = sk._particles("Au_on_holey_carbon", ctr[0] - half, ctr[1] - half, ctr[0] + half, ctr[1] + half)
        P = np.array([[q["x_nm"], q["y_nm"], q["equivalent_diameter_nm"]] for q in ps])
        print("mag", mag, "px %.2f" % px, "n_true inner", len(P), "diam pct", np.percentile(P[:, 2], [10, 50, 90]).round(1))
        sm = ndi.gaussian_filter(a, 1.0)
        inner = sm[mg:-mg, mg:-mg]
        med = np.median(inner); sd = 1.4826 * np.median(np.abs(inner - med))
        print("  med %.0f sd %.0f (rel %.4f)  min z %.1f" % (med, sd, sd / med, (inner.min() - med) / sd))
        for k in (3, 4, 5, 6, 8, 10):
            mask = np.zeros_like(sm, bool); mask[mg:-mg, mg:-mg] = inner < med - k * sd
            lab, n = ndi.label(mask)
            areas = ndi.sum(mask, lab, range(1, n + 1)) if n else np.array([])
            print("  k=%d comps %d  area>=3: %d  area>=6: %d" % (k, n, (areas >= 3).sum(), (areas >= 6).sum()))
        # 8 orientation test using z at truth positions
        z = (med - sm) / sd
        best = None
        for tr in range(2):
            for fx in (1, -1):
                for fy in (1, -1):
                    dx = (P[:, 0] - ctr[0]) / px; dy = (P[:, 1] - ctr[1]) / px
                    if tr: dx, dy = dy, dx
                    ix = np.round(N / 2 + fx * dx).astype(int); iy = np.round(N / 2 + fy * dy).astype(int)
                    ok = (ix >= mg) & (ix < N - mg) & (iy >= mg) & (iy < N - mg)
                    zz = np.array([z[max(iy[i]-1,0):iy[i]+2, max(ix[i]-1,0):ix[i]+2].max() for i in np.where(ok)[0]])
                    big = P[ok, 2]
                    print("  transform tr=%d fx=%d fy=%d  mean z %.2f  median z %.2f  frac z>5: %.2f" % (tr, fx, fy, zz.mean(), np.median(zz), (zz > 5).mean()))
