import importlib.util, json, math, sys, time, pickle
import numpy as np
from factory.twin import twin, bench

ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
SKILL = ROOT + "loop1/find_particles/try2/skill.py"
seeds = [int(s) for s in sys.argv[1:]] or [226]
sk = bench()
spec = importlib.util.spec_from_file_location("skill_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class Acq:
    def __init__(self, acq, rec, m):
        self._a, self._rec, self._m = acq, rec, m

    def acquire_camera_image(self, cam, n, t):
        img = self._a.acquire_camera_image(cam, n, t)
        d = np.asarray(img.data).astype(np.float32)
        self._rec.append(dict(n=n, t=t, data=d if d.shape[0] >= 1024 else d[:4, :4],
                              shape=d.shape, pix=img.metadata.binary_result.pixel_size.x * 1e9))
        return img

    def __getattr__(self, k):
        return getattr(self._a, k)


class Proxy:
    def __init__(self, m, rec):
        self._m = m
        self.acquisition = Acq(m.acquisition, rec, m)

    def __getattr__(self, k):
        return getattr(self._m, k)


with twin(slot=33) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        rec = []
        t0 = time.time()
        out = mod.run(Proxy(m, rec), **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        ps = sk._particles("MgO_Au_ZnO_powder", cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
        tr = [dict(x=p["x_nm"] - ox, y=p["y_nm"] - oy, eqd=float(p["equivalent_diameter_nm"]), asp=float(sk._aspect(p)),
                   shape=p["shape"], size=p["size_nm"]) for p in ps]
        print("seed", seed, params, "ok", ok, "%.1f s" % dt, det, "images", len(rec))
        print({k: v for k, v in out.items() if k != "positions_nm"})
        print("metrics after", sk.metrics(m))
        keep = [r for r in rec if r["data"].shape[0] >= 1024]
        pickle.dump(dict(seed=seed, params=params, truth=truth, out=out, rec=keep, particles=tr, det=det, seconds=dt,
                         pos=(truth["centre_nm"])),
                    open(LAB + "e6_seed%d.pkl" % seed, "wb"))
