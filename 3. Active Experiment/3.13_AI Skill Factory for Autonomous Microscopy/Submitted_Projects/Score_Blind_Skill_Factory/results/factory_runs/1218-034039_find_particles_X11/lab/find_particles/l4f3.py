import os, sys, time, math
os.environ["TAG"] = "e2"
sys.path.insert(0, "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles")
from l4f import *

blur = res["blur_allowance_nm"]
print("blur", blur)


def mk(wl, wh, iso_f, sol=0.7, zmin=0.0, asp_max=1.84):
    def pred(dd, d_eq, asp, kind):
        d_est = 2.0 * math.sqrt(dd["area"] / math.pi) * px - blur
        if not (LO * wl <= d_est <= HI * wh):
            return False
        if dd["area"] >= 30 and dd["solidity"] < sol:
            return False
        if asp >= 2.2 or asp > asp_max:
            return False
        if iso_f > 0 and dd["dnn"] < iso_f * HI:
            return False
        if dd["z"] < zmin:
            return False
        return True
    return pred


# add dnn to comps
import l4f
_orig = l4f.comps


def comps2(ti, closing=3, k=3.0, sm=1.0):
    dets, info = _orig(ti, closing, k, sm)
    pts = info["pts"]
    if dets and "dnn" not in dets[0]:
        for dd in dets:
            dpt = np.hypot(pts[:, 0] - dd["row"], pts[:, 1] - dd["col"]) * px
            dd["dnn"] = float(np.sort(dpt)[1]) if len(dpt) > 1 else 1e9
    return dets, info


l4f.comps = comps2
t0 = time.time()
rows = []
for closing in (2, 3):
    for wl, wh in ((0.8, 1.1), (0.9, 1.1), (0.9, 1.2), (1.0, 1.1), (0.85, 1.0), (0.9, 1.0), (1.0, 1.0)):
        for iso_f in (0.0, 1.0, 1.5, 2.0):
            g = grade(l4f.select(mk(wl, wh, iso_f), closing=closing))
            rows.append((g["f1"], closing, wl, wh, iso_f, g))
rows.sort(key=lambda r: -r[0])
for r in rows[:10]:
    print(r[:5], {k: v for k, v in r[5].items() if k != "cats"}, r[5]["cats"])
for r in rows:
    if r[1] == 2 and r[2] == 0.9 and r[3] == 1.1 and r[4] == 1.5:
        print("nominal", r[5])
print("time", time.time() - t0)
