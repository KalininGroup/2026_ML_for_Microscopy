import importlib.util, json, math, sys, time
import numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench

LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
sk = bench()
spec = importlib.util.spec_from_file_location("skill_try", "results/factory_runs/1218-030747_find_particles_X9/loop1/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = int(sys.argv[1])
A = np.array([[0.1085, 0.9941], [0.9941, -0.1085]])


def analyse(d, px, cen, parts, lo, hi, label):
    n = d.shape[0]
    r, valid = mod._flat(d, px)
    out = {}
    for sm_nm in (4.0, 6.0, 9.0):
        s = sm_nm / px
        rs = ndi.gaussian_filter(r, s)
        sig = 1.4826 * np.median(np.abs(rs[valid] - np.median(rs[valid])))
        z = rs / sig
        off = (A @ (parts[:, :2] - cen).T).T
        col = np.rint(off[:, 0] / px + (n - 1) / 2).astype(int)
        row = np.rint(off[:, 1] / px + (n - 1) / 2).astype(int)
        ins = (col > 20) & (col < n - 20) & (row > 20) & (row < n - 20)
        zm = ndi.minimum_filter(z, size=3)
        w = ins & (parts[:, 2] >= lo) & (parts[:, 2] <= hi) & (parts[:, 3] <= 1.6)
        zz = zm[row[w], col[w]]
        # false alarm rate: local minima below threshold >= 12 nm away from any particle
        res = {"sig_rel": round(float(sig), 5), "n_want": int(w.sum()), "z_med": round(float(np.median(zz)), 2),
               "frac<-3": round(float(np.mean(zz < -3)), 2), "frac<-4": round(float(np.mean(zz < -4)), 2),
               "frac<-5": round(float(np.mean(zz < -5)), 2)}
        # by size
        for a, b in ((10, 15), (15, 20), (20, 30)):
            q = w & (parts[:, 2] >= a) & (parts[:, 2] < b)
            if q.any():
                zq = zm[row[q], col[q]]
                res["z_med_%d_%d" % (a, b)] = round(float(np.median(zq)), 2)
                res["f<-4_%d_%d" % (a, b)] = round(float(np.mean(zq < -4)), 2)
        mn = (z == ndi.minimum_filter(z, size=int(max(3, 2 * 8 / px)) | 1)) & (z < -4) & valid
        mr, mc = np.where(mn)
        res["n_minima<-4"] = int(len(mr))
        out["sm%.0f" % sm_nm] = res
    print(label, "mean counts %.1f std %.1f" % (d.mean(), d.std()))
    for k, v in out.items():
        print("   ", k, v)


with twin(slot=25) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params)
    log = {"images": 0}
    mod._spread_beam(m, log)
    print("intensity", m.optics.intensity, "spot", m.optics.spot_size_index)
    ox, oy = truth["offset_nm"]
    lo, hi = params["size_nm"]
    for label, spot, exp in (("base spot3 1.0s", 3, 1.0), ("spot3 4.0s", 3, 4.0), ("spot1 1.0s", 1, 1.0)):
        try:
            m.optics.spot_size_index = spot
        except Exception as ex:
            print("spot fail", ex)
        t0 = time.time()
        d, px = mod._grab(m, 1024, exp)
        dt = time.time() - t0
        cc = json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"]["centre_nm"]
        cen = np.array([cc[0], cc[1]])
        parts_d = sk._particles("MgO_Au_ZnO_powder", cen[0] - 2000, cen[1] - 2000, cen[0] + 2000, cen[1] + 2000)
        parts = np.array([[p["x_nm"], p["y_nm"], p["equivalent_diameter_nm"], sk._aspect(p)] for p in parts_d])
        print(label, "time %.1fs" % dt, "spot", m.optics.spot_size_index, "lit?", mod._lit_fraction(d))
        np.save(LAB + "D_s%d_%s.npy" % (seed, label.replace(" ", "_")), d)
        analyse(d, px, cen, parts, lo, hi, label)
