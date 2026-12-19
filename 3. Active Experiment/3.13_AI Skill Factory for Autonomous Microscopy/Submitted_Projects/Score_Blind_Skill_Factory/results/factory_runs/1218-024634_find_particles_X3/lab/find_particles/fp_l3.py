import sys, os, pickle, math, importlib.util
sys.path.insert(0, os.getcwd())
import numpy as np
from scipy import ndimage as ndi
R = "results/factory_runs/1218-024634_find_particles_X3/"
spec = importlib.util.spec_from_file_location("t0", R + "loop3/find_particles/try0/skill.py")
t0 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t0)
K = 2.5; RC = 3; SG = 1.0; MINA = 600.0
f = sys.argv[1]
d = pickle.load(open(R + "lab/find_particles/" + f, "rb"))
tiles = [dict(ij=ij, x=x.astype(np.float64)) for ij, x in d["tiles"]]
x0, y0 = d["x0y0"]; allp = d["allp"]; ox, oy = d["ox"], d["oy"]
size, aspect = d["params"]["size_nm"], d["params"]["aspect"]


def edge_detect(x, px, **kw):
    pxn = px * 1e9
    s = ndi.gaussian_filter(x, SG)
    sig = 1.4826 * float(np.median(np.abs(s - np.median(s))))
    a = np.abs(s) > K * sig
    yy, xx = np.mgrid[-RC:RC + 1, -RC:RC + 1]
    disk = (yy * yy + xx * xx) <= RC * RC
    pad = RC + 1
    c = ndi.binary_closing(np.pad(a, pad), structure=disk)[pad:-pad, pad:-pad]
    c = ndi.binary_fill_holes(c)
    c = ndi.binary_opening(c, structure=ndi.generate_binary_structure(2, 1), iterations=2)
    lab, nl = ndi.label(c)
    out = []
    minpx = MINA / (pxn * pxn)
    for kk, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        sub = lab[sl] == kk
        if sub.sum() < minpx:
            continue
        rr, cc = np.nonzero(sub)
        rr = rr + sl[0].start; cc = cc + sl[1].start
        l, w, fill = t0._rect(rr, cc)
        depth = float(np.percentile(s[rr, cc], 10))
        out.append((rr.mean(), cc.mean(), len(rr) * pxn * pxn, l * pxn, w * pxn, fill, depth / sig))
    return out


def asp(p):
    s = p["size_nm"]
    return s["L"] / max(s.get("d", 1.0), 1e-6) if "L" in s else 1.0


t0._detect = edge_detect
r = t0._analyse(tiles, d["px"], tiles[0]["x"].shape[0], x0, y0, size, aspect, debug=True)
dd = np.array(r["detections"])      # x,y,eqd,a,de,area,l,w,fill,depth
print("detections", len(dd), "returned", len(r["positions_nm"]))
P = np.array([[p["x_nm"] - ox, p["y_nm"] - oy] for p in allp])
wanted = np.array([size[0] <= p["equivalent_diameter_nm"] <= size[1] and aspect[0] <= asp(p) <= aspect[1] for p in allp])
import collections
cat = collections.Counter()
rows = []
for q in r["positions_nm"]:
    dist = np.hypot(P[:, 0] - q[0], P[:, 1] - q[1])
    tol = np.array([0.5 * p["equivalent_diameter_nm"] + 5 for p in allp])
    near = np.nonzero(dist <= tol)[0]
    if len(near) == 0:
        cat["nothing near"] += 1
        continue
    k = near[np.argmin(dist[near])]
    p = allp[k]
    if wanted[k]:
        cat["wanted"] += 1
    else:
        cat["other:%s aspect%s D%s" % (p["shape"], "<=1.6" if asp(p) <= 1.6 else ">1.6",
                                      "<lo" if p["equivalent_diameter_nm"] < size[0] else (">hi" if p["equivalent_diameter_nm"] > size[1] else "in"))] += 1
for k_, v in sorted(cat.items()):
    print(k_, v)
# unmatched wanted: is there a detection within tol and what is its (D, aspect)?
miss_det = collections.Counter()
Dd = dd
for k in np.nonzero(wanted)[0]:
    p = allp[k]
    dist = np.hypot(dd[:, 0] - (p["x_nm"] - ox), dd[:, 1] - (p["y_nm"] - oy))
    j = int(np.argmin(dist))
    if dist[j] > 0.5 * p["equivalent_diameter_nm"] + 5:
        miss_det["no detection nearby"] += 1
        continue
    ret = any(math.hypot(q[0] - (p["x_nm"] - ox), q[1] - (p["y_nm"] - oy)) <= 0.5 * p["equivalent_diameter_nm"] + 5 for q in r["positions_nm"])
    if ret:
        miss_det["matched"] += 1
    else:
        miss_det["detected but rejected: D %.0f(true %.0f) a %.2f l %.0f w %.0f fill %.2f" % (dd[j, 2], p["equivalent_diameter_nm"], dd[j, 3], dd[j, 6], dd[j, 7], dd[j, 8])] += 1
print("no-detection / matched:", miss_det["no detection nearby"], miss_det["matched"])
rej = [k_ for k_ in miss_det if k_.startswith("detected")]
print("rejected-detected:", sum(miss_det[k_] for k_ in rej))
for k_ in rej[:25]:
    print("  ", k_)
