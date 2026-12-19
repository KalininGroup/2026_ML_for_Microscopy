import importlib.util, json, math, sys, time
import numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
SK = "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop1/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("skill_try2", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seed = 193
P = np.array([[-0.9959, 0.09], [-0.09, -0.9959]])
with twin(slot=37) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    o = m.optics
    f = o.focusing.tem
    ox, oy = truth["offset_nm"]
    cx, cy = truth["centre_nm"][0] + ox, truth["centre_nm"][1] + oy
    ps = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
    want = [p for p in ps if 20 <= p["equivalent_diameter_nm"] <= 60 and (p["size_nm"]["L"] / p["size_nm"]["d"] if "L" in p["size_nm"] else 1.0) <= 1.6]
    print("true wanted", len(want), "pop", {k: sum(1 for p in want if p["population"] == k) for k in {p["population"] for p in want}})
    d0 = f.defocus
    mag = min(o.magnification.available_values, key=lambda v: abs(v.nominal - 8300))
    o.magnification.value = mag
    o.intensity = 0.707
    for dz in (-1500.0, -1000.0, -600.0, 600.0, 1000.0, 1500.0):
        tdf = sk.metrics(m)["defocus_nm"]
        f.defocus = f.defocus - (tdf - dz) * 1e-9          # true defocus -> dz
        tdf2 = sk.metrics(m)["defocus_nm"]
        t0 = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 2048, 0.5)
        a = img.data.astype(float)
        px = float(img.metadata.binary_result.pixel_size.x) * 1e9
        n = a.shape[0]
        mt = json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"]
        np.save(LAB + "t2e3_dz%d.npy" % dz, a.astype(np.float32))
        # contrast at true positions
        g = ndi.gaussian_filter(a, 1.5)
        r = g / ndi.gaussian_filter(a, 40) - 1
        mad = 1.4826 * np.median(np.abs(r - np.median(r)))
        zs, dd = [], []
        for p in want:
            q = np.array([p["x_nm"] - cx, p["y_nm"] - cy])
            # stage frame -> image: X = -px P^T qpix  =>  qpix = -P X / px
            qp = -(P @ q) / px
            row, col = (n - 1) / 2 + qp[0], (n - 1) / 2 + qp[1]
            if 5 < row < n - 5 and 5 < col < n - 5:
                zs.append(r[int(round(row)) - 1:int(round(row)) + 2, int(round(col)) - 1:int(round(col)) + 2].mean() / mad)
                dd.append(p["equivalent_diameter_nm"])
        zs, dd = np.array(zs), np.array(dd)
        print("true df %.0f dt %.1f px %.3f mad %.4f  mean-z at wanted: all %.2f" % (tdf2, time.time() - t0, px, mad, zs.mean()),
              " | frac z<-3 by d bin:", [(lo, round(float((zs[(dd >= lo) & (dd < hi)] < -3).mean()), 2), int(((dd >= lo) & (dd < hi)).sum())) for lo, hi in ((20, 30), (30, 45), (45, 60))])
        objs, nall, mad2 = mod._detect(a, px, 20.0, 60.0, False, 1.76)
        # match detections
        found = []
        for (cr, cc, dn, asp) in objs:
            q0 = np.array([cr - (n - 1) / 2.0, cc - (n - 1) / 2.0])
            X = -px * (P.T @ q0)
            found.append((cx + X[0], cy + X[1]))
        used, tp = set(), 0
        for x, y in found:
            for i, p in enumerate(want):
                if i not in used and math.hypot(p["x_nm"] - x, p["y_nm"] - y) <= 0.5 * p["equivalent_diameter_nm"] + 5:
                    used.add(i); tp += 1
                    break
        print("   detect: all-class %d, wanted-class %d, matched %d" % (nall, len(objs), tp))
