import pickle, sys, importlib.util, math, time
from types import SimpleNamespace as NS
import numpy as np
ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
SKILL = ROOT + "loop1/find_particles/try1/skill.py"

NOMS = [8300.0, 11000.0, 14000.0, 17500.0, 21500.0, 28500.0, 36000.0, 46000.0, 59000.0, 74000.0, 94000.0, 120000.0,
        20000.0, 15000.0, 7300.0]
CAL = {n: n * 0.98 for n in NOMS}
CAL[20000.0] = 19600.0


class FakeM:
    def __init__(self, rec, start):
        self.rec, self.k = rec, 0
        self.last = None
        self.start = start
        mags = [NS(nominal=n, calibrated=CAL[n], rotation=0) for n in NOMS]
        self.mags = mags
        cur = [m for m in mags if m.nominal == 20000.0][0]
        outer = self

        class Mag:
            available_values = mags

            @property
            def value(self):
                return cur_holder[0]

            @value.setter
            def value(self, v):
                cur_holder[0] = v
        cur_holder = [cur]
        self.optics = NS(magnification=Mag(), intensity=0.457138)
        self.pos = NS(x=start[0] * 1e-9, y=start[1] * 1e-9)

        class Stage:
            @property
            def position(s):
                return outer.pos

            def absolute_move(s, p):
                outer.pos = NS(x=p.x, y=p.y)
        self.specimen = NS(stage=Stage())

        class Acq:
            def acquire_camera_image(s, cam, n, t):
                recs = outer.rec
                if n == 256:
                    r = [q for q in recs if q["n"] == 256][outer.k]
                    outer.k += 1
                    return NS(data=r["data"].astype(np.float64), metadata=NS(binary_result=NS(pixel_size=NS(x=r["pix"] * 1e-9))))
                if outer.optics.magnification.value.nominal == 20000.0:      # start view, recorded at 512 px
                    r = [q for q in recs if q["n"] == 512][0]
                    a = np.repeat(np.repeat(r["data"].astype(np.float64), 2, 0), 2, 1) / 4.0
                    return NS(data=a, metadata=NS(binary_result=NS(pixel_size=NS(x=r["pix"] * 0.5e-9))))
                tl = [q for q in recs if q["n"] == 1024]
                cur = np.array([outer.pos.x * 1e9, outer.pos.y * 1e9])
                r = min(tl, key=lambda q: float(np.hypot(*(np.array(q["stage"]) - cur))))
                if float(np.hypot(*(np.array(r["stage"]) - cur))) >= 60.0 and outer.last is not None:
                    # synthetic calibration image: the last tile shifted as the stage move would shift it
                    from scipy import ndimage as ndi
                    dv = cur - outer.last[0]
                    Qt = np.array([[0.1378, 0.9905], [0.9905, -0.1378]])
                    sh = Qt.T @ dv / r["pix"]                     # (cols, rows)
                    a = ndi.shift(outer.last[1]["data"].astype(np.float64), (-sh[1], -sh[0]), order=1, mode="nearest")
                    return NS(data=a, metadata=NS(binary_result=NS(pixel_size=NS(x=outer.last[1]["pix"] * 1e-9))))
                assert float(np.hypot(*(np.array(r["stage"]) - cur))) < 60.0, ("no recorded tile at", cur)
                outer.last = (cur.copy(), r)
                return NS(data=r["data"].astype(np.float64), metadata=NS(binary_result=NS(pixel_size=NS(x=r["pix"] * 1e-9))))
        self.acquisition = Acq()


def score(d, out, verbose=True):
    params = d["params"]
    tr = d["particles"]
    ps = [p for p in tr if params["size_nm"][0] <= p["eqd"] <= params["size_nm"][1]
          and params["aspect"][0] <= p["asp"] <= params["aspect"][1]]
    found = [tuple(v) for v in out.get("positions_nm", [])]
    used, tp = set(), 0
    for x, y in found:
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p["x"] - x, p["y"] - y) <= 0.5 * p["eqd"] + 5:
                used.add(i); tp += 1
                break
    prec = tp / len(found) if found else 0.0
    rec = tp / len(ps) if ps else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(true=len(ps), found=len(found), matched=tp, prec=round(prec, 3), rec=round(rec, 3), f1=round(f1, 3))


def run_seed(mod, seed):
    d = pickle.load(open(LAB + "exp3_seed%d.pkl" % seed, "rb"))
    start = d["truth"]["centre_nm"]
    fm = FakeM(d["rec"], start)
    t0 = time.time()
    out = mod.run(fm, **d["params"])
    return d, out, time.time() - t0


if __name__ == "__main__":
    spec = importlib.util.spec_from_file_location("skill_try", SKILL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for seed in [int(s) for s in sys.argv[1:]] or [270, 2, 226]:
        d, out, dt = run_seed(mod, seed)
        print("seed", seed, d["params"], score(d, out), "(%.0fs)" % dt)
        print("   ", {k: v for k, v in out.items() if k != "positions_nm"})
