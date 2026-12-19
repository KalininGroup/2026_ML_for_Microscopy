import sys, time; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M, lupini as L
from concurrent.futures import ProcessPoolExecutor
ap, dx = R.geometry(45)
TU = np.array([7, 7, 7, 116, 116, 348, 348, 15500, 15500, 15500])
SETS = {"300": [300], "+-300": [300, -300], "+-200": [200, -200], "+-150": [150, -150]}
def one(k):
    rng = np.random.default_rng(500 + k)
    ph = R.film(dx, rng=rng)
    out = []
    for scale in (0, 0.03):
        hid = M.to_vec(draws.draw(rng, scale))
        ab = M.to_ab(hid)
        for name, Ds in SETS.items():
            t = time.time()
            ims = {Dn * 10: R.ronch(dict(ab, C1=ab["C1"] + Dn), phase=ph) for Dn in Ds}
            c, _ = L.fit_global(ims)
            out.append((scale, name, hid / TU, (c - hid) / TU, time.time() - t))
    return out
if __name__ == "__main__":
  err = {}
  with ProcessPoolExecutor(10) as ex:
    for o in ex.map(one, range(10)):
        for scale, name, h, e, t in o:
            err.setdefault((scale, name), []).append(e)
            print(f"scale {scale} {name:6s} {t:4.1f}s true " + " ".join(f"{x:6.2f}" for x in h) + "  | err " + " ".join(f"{x:6.2f}" for x in e))
  for key, e in err.items():
      print(key, "rms error by component:", " ".join(f"{x:5.2f}" for x in np.sqrt(np.mean(np.array(e)**2, 0))))
