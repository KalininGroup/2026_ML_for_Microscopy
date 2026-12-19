import sys, math, pickle, types, itertools
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import apply_hysteresis_threshold
L = "<repo>/results/factory_runs/1218-022446_find_particles_C/"
mod = types.ModuleType("sk"); exec(compile(open(L + "loop2/find_particles/try2/skill.py").read(), "sk", "exec"), mod.__dict__)


def asp_t(p):
    s = p["size_nm"]
    return s["L"] / max(s["d"], 1e-6) if "L" in s else 1.0


def detect(rel, valid, px, lo, sm_nm, lo_k, hi_k, close_nm, min_nm2):
    n = rel.shape[0]
    rs = ndi.gaussian_filter(rel, sm_nm / px)
    v = rs[valid]
    sig = max(1.4826 * float(np.median(np.abs(v - np.median(v)))), 1e-6)
    mask = apply_hysteresis_threshold(-rs, lo_k * sig, hi_k * sig) & valid
    r = int(round(close_nm / px))
    if r > 0:
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        disk = (yy * yy + xx * xx) <= r * r
        mask = ndi.binary_closing(np.pad(mask, r + 1), structure=disk)[r + 1:-r - 1, r + 1:-r - 1]
    mask = ndi.binary_fill_holes(mask) & valid
    near_bad = ndi.binary_dilation(~valid, iterations=2)
    lab, nl = ndi.label(mask, structure=np.ones((3, 3)))
    out = []
    for i, sl in enumerate(ndi.find_objects(lab)):
        comp = lab[sl] == (i + 1)
        area_px = comp.sum()
        if area_px * px * px < min_nm2:
            continue
        co = np.argwhere(comp) + np.array([sl[0].start, sl[1].start])
        area = float(len(co)) * px * px
        length, width = mod._rect(co.astype(float))
        length, width = length * px, width * px
        dd, asp = mod._diameter(area, length, width)
        cr, cc = co.mean(axis=0)
        out.append({"x": (cc - (n - 1) / 2.0) * px, "y": (cr - (n - 1) / 2.0) * px, "D": dd, "asp": asp, "L": length,
                    "W": width, "area": area, "fill": area / max(length * width, 1), "edge": bool(near_bad[co[:, 0], co[:, 1]].any())})
    return out


def run(d, cfg, verbose=False):
    px = d["px"]; A = d["A"]; tiles = [t for t in d["tiles"] if t["ok"]]
    lo, hi = d["params"]["size_nm"]; a_lo, a_hi = d["params"]["aspect"]
    cx, cy = d["centre"]
    cands = []
    for ki, ti in enumerate(tiles):
        for dd in detect(ti["rel"], ti["valid"], px, lo, **cfg["det"]):
            if dd["edge"]:
                continue
            u = np.array([dd["x"], dd["y"]]) + ti["o"]
            own = min(range(len(tiles)), key=lambda kk: float(np.abs(u - tiles[kk]["o"]).max()))
            if own != ki:
                continue
            g = A @ u
            if abs(g[0]) > 3000 or abs(g[1]) > 3000:
                continue
            dd["g"] = g
            cands.append(dd)
    return cands


def score(d, cands, sel):
    lo, hi = d["params"]["size_nm"]; a_lo, a_hi = d["params"]["aspect"]
    cx, cy = d["centre"]
    ps = [p for p in d["truth"] if lo <= p["equivalent_diameter_nm"] <= hi and a_lo <= asp_t(p) <= a_hi]
    found = [(c["g"][0] + cx, c["g"][1] + cy) for c in cands if sel(c, lo, hi, a_lo, a_hi)]
    used, tp = set(), 0
    for x, y in found:
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p["x_nm"] - x, p["y_nm"] - y) <= 0.5 * p["equivalent_diameter_nm"] + 5:
                used.add(i); tp += 1
                break
    prec = tp / len(found) if found else 0
    rec = tp / len(ps)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    return len(ps), len(found), tp, f1


if __name__ == "__main__":
    ds = {s: pickle.load(open(L + "lab/find_particles/tiles%d.pkl" % s, "rb")) for s in (162, 447, 206)}
    for sm, lk, hk, cl, mn in itertools.product((float(sys.argv[1]),), (float(sys.argv[2]),), (float(sys.argv[3]),), (float(sys.argv[4]),), (60.0,)):
        cfg = {"det": dict(sm_nm=sm, lo_k=lk, hi_k=hk, close_nm=cl, min_nm2=mn)}
        line = []
        for s, d in ds.items():
            c = run(d, cfg)
            if d["params"]["aspect"][0] >= 3:
                sel = lambda c, lo, hi, a_lo, a_hi: c["asp"] >= 2.5 and lo / 1.2 <= c["D"] <= hi * 1.2
            else:
                sel = lambda c, lo, hi, a_lo, a_hi: c["asp"] <= 1.8 and lo / 1.2 <= c["D"] <= hi * 1.2
            line.append((s,) + score(d, c, sel))
        print(cfg["det"], " | ".join("%d: %d/%d/%d f1 %.2f" % t for t in line), flush=True)
