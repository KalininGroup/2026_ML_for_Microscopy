import importlib.util, json, math, sys
import numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench

LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
spec = importlib.util.spec_from_file_location("base", "results/factory_runs/1218-030747_find_particles_X9/loop2/find_particles/try3/skill.py")
base = importlib.util.module_from_spec(spec); spec.loader.exec_module(base)
from autoscript_tem_microscope_client.enumerations import CameraType

seed = int(sys.argv[1])
targets = [float(v) for v in sys.argv[2:]]
sk = bench()
out = {}
with twin(slot=25) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params)
    m.optics.intensity = 0.397138
    ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]; cx += ox; cy += oy
    from mlm3 import skills as S
    ps = S._particles("MgO_Au_ZnO_powder", cx - 1500, cy - 1500, cx + 1500, cy + 1500)
    wanted = [p for p in ps if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
              and params["aspect"][0] <= S._aspect(p) <= params["aspect"][1]]
    others = [p for p in ps if p not in wanted]
    print("particles in view", len(ps), "wanted", len(wanted))
    f = m.optics.focusing.tem
    b0 = float(f.defocus)
    d0 = S.metrics(m)["defocus_nm"]
    f.defocus = b0 + 100e-9
    d1 = S.metrics(m)["defocus_nm"]
    slope = (d1 - d0) / 100.0
    print("metrics defocus start", d0, "after +100 nm readback", d1, "slope", slope)
    A = np.array([[0.1085, 0.9941], [0.9941, -0.1085]])
    for tg in targets:
        cur = S.metrics(m)["defocus_nm"]
        f.defocus = float(f.defocus) + (tg - cur) / slope * 1e-9
        got = S.metrics(m)["defocus_nm"]
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 1.0)
        d = np.asarray(img.data, float); px = float(img.metadata.binary_result.pixel_size.x) * 1e9
        np.save(LAB + "E3_s%d_dz%d.npy" % (seed, tg), d)
        r, valid = base._flat(d, px)
        n = d.shape[0]
        hp = ndi.gaussian_filter(r, base.EDGE_BAND_NM[0] / px) - ndi.gaussian_filter(r, base.EDGE_BAND_NM[1] / px)
        lo = params["size_nm"][0]
        es = ndi.gaussian_filter(hp * hp, max(1.5, 0.12 * lo / px))
        med = np.median(es[valid]); mad = 1.4826 * np.median(np.abs(es[valid] - med)) + 1e-12
        zf = (es - med) / mad
        s = max(0.8, base._smooth_nm(lo) / px)
        rs = ndi.gaussian_filter(r, s)
        sig = 1.4826 * np.median(np.abs(rs[valid] - np.median(rs[valid]))) + 1e-12
        zd = rs / sig
        # wanted-particle positions in pixels
        res = {}
        for name, grp in (("wanted", wanted), ("others", others)):
            vz, vd = [], []
            for p in grp:
                off = A @ (np.array([p["x_nm"], p["y_nm"]]) - np.array([cx, cy]))
                col = off[0] / px + (n - 1) / 2; row = off[1] / px + (n - 1) / 2
                rr = max(2.0, 0.5 * p["equivalent_diameter_nm"] / px)
                if not (rr + 8 < col < n - rr - 8 and rr + 8 < row < n - rr - 8):
                    continue
                yy, xx = np.mgrid[int(row - rr - 1):int(row + rr + 2), int(col - rr - 1):int(col + rr + 2)]
                m_ = np.hypot(yy - row, xx - col) <= rr + 1
                vz.append(float(zf[yy[m_], xx[m_]].max())); vd.append(float(zd[yy[m_], xx[m_]].min()))
            vz, vd = np.array(vz), np.array(vd)
            res[name] = {"n": int(len(vz)), "fringe_z_median": float(np.median(vz)) if len(vz) else None,
                         "frac_fringe_z>6": float(np.mean(vz > 6)) if len(vz) else None,
                         "dark_z_median": float(np.median(vd)) if len(vd) else None,
                         "frac_dark_z<-4.5": float(np.mean(vd < -4.5)) if len(vd) else None}
        res["bg_fringe_frac>6"] = float(np.mean(zf[valid] > 6))
        res["got_defocus"] = got
        print("target", tg, json.dumps(res))
        out[str(tg)] = res
json.dump(out, open(LAB + "e3_s%d.json" % seed, "w"))
