import json, math, sys, time
import numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
import importlib.util

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
SK = "results/factory_runs/1218-024715_find_particles_X5/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_fp", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
tr = json.load(open(LAB + "out_157.json"))["truth"]
tcx, tcy = tr["centre_nm"][0] + tr["offset_nm"][0], tr["centre_nm"][1] + tr["offset_nm"][1]
ps = sk._particles("MgO_Au_ZnO_powder", tcx - 1500, tcy - 1500, tcx + 1500, tcy + 1500)
px = 2.93603396
ang, fl = math.radians(84), -1
ca, sa = math.cos(ang), math.sin(ang)
pts = []
for p in ps:
    if p["equivalent_diameter_nm"] < 15 or p["shape"] == "rod":
        continue
    dx, dy = p["x_nm"] - tcx, p["y_nm"] - tcy
    u, v = ca * dx + sa * dy, -sa * dx + ca * dy
    col, row = u / px + 511.5, fl * v / px + 511.5
    r = 0.5 * p["equivalent_diameter_nm"] / px
    if 20 < col < 1004 and 20 < row < 1004:
        pts.append((col, row, r, p["material"], p["shape"], p["equivalent_diameter_nm"]))
print("n true round >=15nm in image", len(pts))
yy, xx = np.mgrid[0:1024, 0:1024]


def stats(rel, sm2):
    rng = np.random.default_rng(0)
    out = {}
    for mat in ("MgO", "Au", "ZnO"):
        zs = []
        for col, row, r, mt, sh, ed in pts:
            if mt != mat:
                continue
            rr = max(1.5, 0.6 * r)
            r0, r1, c0, c1 = int(row - rr - 1), int(row + rr + 2), int(col - rr - 1), int(col + rr + 2)
            sub = rel[r0:r1, c0:c1]
            m = ((yy[r0:r1, c0:c1] - row) ** 2 + (xx[r0:r1, c0:c1] - col) ** 2) <= rr ** 2
            n = max(m.sum(), 1)
            zs.append(-(sub[m].mean()) / (0.014 / math.sqrt(n)))
        zs = np.array(zs)
        out[mat] = (len(zs), round(float(np.median(zs)), 2), round(float((zs > 4).mean()), 2))
    return out


with twin(slot=21) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", 157)
    o = m.optics
    o.intensity = 0.62
    f = o.focusing.tem
    f0 = f.defocus
    for dfn in (0, -300, -800, 800, -1500, 1500):
        f.defocus = f0 + dfn * 1e-9
        d = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 1.0).data.astype(float)
        rel = mod._flat(d)
        blobs, _ = mod._segment(rel, px, True, 10.0)
        print("defocus", dfn, "nm  std", round(float(rel.std()), 4), "blobs", len(blobs), "contrast z (n, median, frac>4):", stats(rel, None))
        np.save(LAB + f"def_{dfn}.npy", d)
    f.defocus = f0
