import sys, os, pickle, math, importlib.util
sys.path.insert(0, os.getcwd())
import numpy as np
from scipy import ndimage as ndi
R = "results/factory_runs/1218-024634_find_particles_X3/"
spec = importlib.util.spec_from_file_location("t0", R + "loop3/find_particles/try0/skill.py")
t0 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t0)
K = float(sys.argv[1]); RC = int(sys.argv[2]); SG = float(sys.argv[3]); MINA = float(sys.argv[4]); MODE = sys.argv[5]
files = sys.argv[6:]
old = t0._detect


def edge_detect(x, px, **kw):
    pxn = px * 1e9
    s = ndi.gaussian_filter(x, SG)
    sig = 1.4826 * float(np.median(np.abs(s - np.median(s))))
    a = (np.abs(s) if MODE in ("only", "union") else -s) > K * sig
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
    if MODE == "union":
        out = out + old(x, px)
    return out


def asp(p):
    s = p["size_nm"]
    return s["L"] / max(s.get("d", 1.0), 1e-6) if "L" in s else 1.0


tot = []
for f in files:
    d = pickle.load(open(R + "lab/find_particles/" + f, "rb"))
    tiles = [dict(ij=ij, x=x.astype(np.float64)) for ij, x in d["tiles"]]
    x0, y0 = d["x0y0"]; allp = d["allp"]; ox, oy = d["ox"], d["oy"]
    size, aspect = d["params"]["size_nm"], d["params"]["aspect"]
    t0._detect = edge_detect if aspect[1] <= 1.6 else old
    r = t0._analyse(tiles, d["px"], tiles[0]["x"].shape[0], x0, y0, size, aspect)
    ps = [p for p in allp if size[0] <= p["equivalent_diameter_nm"] <= size[1] and aspect[0] <= asp(p) <= aspect[1]]
    used, tp = set(), 0
    for x, y in r["positions_nm"]:
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p["x_nm"] - ox - x, p["y_nm"] - oy - y) <= 0.5 * p["equivalent_diameter_nm"] + 5:
                used.add(i); tp += 1
                break
    nf = len(r["positions_nm"])
    prec = tp / nf if nf else 0.0; rec = tp / len(ps) if ps else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    tot.append(f1)
    print("%s %s %s true %d found %d matched %d F1 %.3f" % (f, size, aspect, len(ps), nf, tp, f1), flush=True)
print("K %.1f RC %d SG %.1f MINA %.0f %s mean F1 %.3f" % (K, RC, SG, MINA, MODE, np.mean(tot)))
