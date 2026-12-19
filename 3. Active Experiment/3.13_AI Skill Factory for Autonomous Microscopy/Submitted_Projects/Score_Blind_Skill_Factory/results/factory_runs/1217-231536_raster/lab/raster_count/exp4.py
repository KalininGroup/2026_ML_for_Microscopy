import json, math, time, sys
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
from skimage import io as skio
from scipy import ndimage as ndi

LAB = "<repo>/results/factory_runs/1217-231536_raster/lab/raster_count/"
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7

def save(a, name, lo=None, hi=None):
    if lo is None:
        lo, hi = np.percentile(a, [0.5, 99.5])
    skio.imsave(LAB + name, (np.clip((a - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8), check_contrast=False)

with twin(slot=19) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "raster_count", seed)
    x0, y0, x1, y1 = params["region_nm"]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    cfg = m.service.autoscript.server.configuration
    last = lambda: json.loads(cfg.get_value("twin.mtruth"))["last"]
    o = m.optics
    o.intensity = 0.40
    st = m.specimen.stage
    print("region", params["region_nm"])
    # stage reliability: command the region centre, read true image centre
    for k in range(3):
        st.absolute_move(StagePosition(x=cx * 1e-9, y=cy * 1e-9))
        p = st.position
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 256, 0.1)
        L = last()
        print("cmd", round(cx), round(cy), "reported", round(p.x * 1e9, 1), round(p.y * 1e9, 1), "true centre", np.round(L["centre_nm"], 1),
              "err", np.round(np.array(L["centre_nm"]) - [cx, cy], 1))
    # image with different exposures
    for exp in (0.5, 2.0):
        t0 = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, exp)
        dt = time.time() - t0
        a = img.data.astype(float)
        L = last()
        px = L["px_nm"]
        ctr = np.array(L["centre_nm"])
        parts = L["objects"]["particles"]
        print("exp", exp, "dt %.1f" % dt, "mean %.0f" % np.median(a), "n objects in view", len(parts), "lit frac", (ndi.gaussian_filter(a, 4) > 0.5 * np.median(a)).mean())
        # local contrast per particle for 4 orientations
        sm1 = ndi.gaussian_filter(a, 1.0)
        bg = ndi.median_filter(ndi.zoom(a, 0.125, order=1), 5)  # coarse bg
        bg = ndi.zoom(bg, 8, order=1)
        N = a.shape[0]
        sig = np.std(a - ndi.gaussian_filter(a, 6)) / math.sqrt(1 + 1 / (4 * math.pi * 36))
        res = {}
        for fx in (1, -1):
            for fy in (1, -1):
                zs = []
                for q in parts:
                    ix = int(round(N / 2 + fx * (q["x_nm"] - ctr[0]) / px))
                    iy = int(round(N / 2 + fy * (q["y_nm"] - ctr[1]) / px))
                    if 3 <= ix < N - 3 and 3 <= iy < N - 3:
                        zs.append((q["equivalent_diameter_nm"], (a[iy - 3:iy + 4, ix - 3:ix + 4].mean() - np.median(a[iy - 15:iy + 16, ix - 15:ix + 16])) / (np.median(a) ** 0.5)))
                res[(fx, fy)] = zs
        best = min(res, key=lambda k: np.mean([z for d, z in res[k]]))
        print("  orientation best", best, {k: round(float(np.mean([z for d, z in v])), 3) for k, v in res.items()})
        zs = np.array(res[best])
        for lo, hi in ((0, 5), (5, 7), (7, 9), (9, 12), (12, 30)):
            sel = zs[(zs[:, 0] >= lo) & (zs[:, 0] < hi)]
            if len(sel):
                print("  d in [%d,%d): n=%d  mean patch contrast/sqrt(I) = %.2f" % (lo, hi, len(sel), sel[:, 1].mean()))
        save(a, f"exp4_exp{exp}.png", *np.percentile(a[ndi.binary_erosion(ndi.gaussian_filter(a, 4) > 0.5 * np.median(a), iterations=20)], [0.5, 99.5]))
        # blob detection on smoothed image
        for s in (1.0, 1.5, 2.0):
            g = ndi.gaussian_filter(a, s)
            bgm = ndi.gaussian_filter(a, 10)
            d = (bgm - g)
            sd = np.std(d[200:-200, 200:-200])
            for k in (3.0, 4.0, 5.0):
                mask = d > k * sd
                lab, n = ndi.label(mask)
                print("  blobs s=%.1f k=%.0f: %d (of %d in view)" % (s, k, n, len(parts)))
