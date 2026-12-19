import importlib.util, json, math, sys, time
import numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench

LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
sk = bench()
spec = importlib.util.spec_from_file_location("skill_try", "results/factory_runs/1218-030747_find_particles_X9/loop1/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seeds = [int(s) for s in sys.argv[1:]]
A = np.array([[0.1085, 0.9941], [0.9941, -0.1085]])
STEPS = [-2000, -1500, -1000, -500, 0, 500, 1000, 1500, 2000]

with twin(slot=25) as port:
    m = sk.connect(port)
    f = m.optics.focusing.tem
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        lo, hi = params["size_nm"]
        asp = params["aspect"]
        print("seed", seed, params, "metrics defocus", sk.metrics(m)["defocus_nm"])
        log = {"images": 0}
        mod._spread_beam(m, log)
        base = float(f.defocus)
        for dz in STEPS:
            f.defocus = base + dz * 1e-9
            d, px = mod._grab(m, 1024, 1.0)
            cc = json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"]["centre_nm"]
            cen = np.array([cc[0], cc[1]])
            true_df = sk.metrics(m)["defocus_nm"]
            parts_d = sk._particles("MgO_Au_ZnO_powder", cen[0] - 2000, cen[1] - 2000, cen[0] + 2000, cen[1] + 2000)
            parts = np.array([[p["x_nm"], p["y_nm"], p["equivalent_diameter_nm"], sk._aspect(p)] for p in parts_d])
            n = d.shape[0]
            r, valid = mod._flat(d, px)
            s = 6.0 / px
            rs = ndi.gaussian_filter(r, s)
            sig = 1.4826 * np.median(np.abs(rs[valid] - np.median(rs[valid])))
            z = rs / sig
            zm = ndi.minimum_filter(z, size=3)
            off = (A @ (parts[:, :2] - cen).T).T
            col = np.rint(off[:, 0] / px + (n - 1) / 2).astype(int)
            row = np.rint(off[:, 1] / px + (n - 1) / 2).astype(int)
            ins = (col > 20) & (col < n - 20) & (row > 20) & (row < n - 20)
            w = ins & (parts[:, 2] >= lo) & (parts[:, 2] <= hi) & (parts[:, 3] >= asp[0]) & (parts[:, 3] <= asp[1])
            zz = zm[row[w], col[w]]
            # image sharpness: std of the high-passed flat image
            hp = r - ndi.gaussian_filter(r, 3.0)
            sharp = float(np.std(hp[valid]))
            mn = (z == ndi.minimum_filter(z, size=int(max(3, 2 * 8 / px)) | 1)) & (z < -4) & valid
            print("  dz %5d true_df %8.1f | want %3d  z_med %5.2f  f<-3 %.2f f<-4 %.2f f<-5 %.2f | minima<-4: %4d | sig %.5f sharp %.5f"
                  % (dz, true_df, int(w.sum()), float(np.median(zz)), float(np.mean(zz < -3)), float(np.mean(zz < -4)), float(np.mean(zz < -5)),
                     int(mn.sum()), sig, sharp))
            if dz in (-1500, 0, 500, 1000):
                np.save(LAB + "F_s%d_dz%d.npy" % (seed, dz), d)
        f.defocus = base
