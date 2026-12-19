import sys, math
sys.path.insert(0, "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles")
from l4h import *
from factory.twin import bench
MS = bench()
cfg_ps = MS._particles("MgO_Au_ZnO_powder", -3000, -3000, 3000, 3000)
print(len(cfg_ps), cfg_ps[0])
kinds = {}
for p in cfg_ps[:400]:
    k = tuple(sorted(p["size_nm"].keys())) if isinstance(p["size_nm"], dict) else "?"
    kinds.setdefault((p.get("kind", p.get("type", p.get("material", "?"))), k), []).append(p)
for k, v in kinds.items():
    print(k, len(v), v[0])


def dets_of(a, lo=LO, hi=HI, closing=3, iso=60.0, win=(0.7, 1.3), k=3.0):
    dets, info = S._detect(a, px, lo, k_thr=k, closing=closing)
    pts = info["pts"]
    out = []
    for dd in dets:
        if dd["cut"]:
            continue
        d_eq, asp, kind = S._measure(dd, px)
        if not (lo * win[0] <= d_eq <= hi * win[1]):
            continue
        if dd["area"] >= 30 and dd["solidity"] < 0.7:
            continue
        if not (0.75 <= asp <= 1.84):
            continue
        if iso > 0 and kind == "round" and len(pts) > 1:
            dpt = np.hypot(pts[:, 0] - dd["row"], pts[:, 1] - dd["col"]) * px
            if int((dpt < iso).sum()) > 1:
                continue
        out.append((dd["col"], dd["row"], d_eq))
    return out, len(dets)


for key in ("U5000", "U6500", "U8000", "U10000", "U13000"):
    a = Z[key]
    for iso in (60.0, 0.0):
        o, nd = dets_of(a, iso=iso)
        print(key, "iso", iso, nd, score(o))
