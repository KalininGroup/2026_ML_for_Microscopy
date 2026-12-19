"""Offline: outline-region features (solidity, ring-profile diameter) -> F1 variants on the stored seed tiles."""
import importlib.util, pickle, sys, math, collections, time
import numpy as np
from scipy import ndimage as ndi
from skimage import measure
import warnings
warnings.filterwarnings("ignore")
LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
SK = "results/factory_runs/1218-030747_find_particles_X9/loop2/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("sk2", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = int(sys.argv[1])
r = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
z = np.load(LAB + "exp1_tiles_seed%d.npz" % seed)
imgs, px = z["imgs"], float(z["px"])
lo, hi = r["params"]["size_nm"]
asp = r["params"]["aspect"]
A = np.array(r["out"]["log"]["axis_matrix_A"])
x0, y0 = r["centre"]
cent = [np.array([x0 + c[0], y0 + c[1]]) for c in r["out"]["log"]["tile_centres_rel_nm"]]
n = imgs.shape[1]
allp = [p for p in r["parts"] if abs(p["sx"] - x0) <= 3300 and abs(p["sy"] - y0) <= 3300]
P = np.array([[p["sx"], p["sy"]] for p in allp])
D = np.array([p["equivalent_diameter_nm"] for p in allp])
isw = np.array([(lo <= p["equivalent_diameter_nm"] <= hi and asp[0] <= p["asp"] <= asp[1]) for p in allp])
wanted_idx = [i for i, p in enumerate(allp) if isw[i] and abs(p["sx"] - x0) <= 3000 and abs(p["sy"] - y0) <= 3000]
t0 = time.time()
dark_t, edge_t = [], []
for ti in range(len(imgs)):
    d = imgs[ti].astype(float)
    fl = mod._flat(d, px)
    rr, valid = fl
    dark_t.append(mod._detect(d, px, lo, hi, asp, {}, flat=fl))
    # outline regions with features
    hp = ndi.gaussian_filter(rr, mod.EDGE_BAND_NM[0] / px) - ndi.gaussian_filter(rr, mod.EDGE_BAND_NM[1] / px)
    inval = ndi.binary_dilation(~valid, iterations=4)
    se = max(1.5, 0.12 * lo / px)
    es = ndi.gaussian_filter(hp * hp, se)
    med = float(np.median(es[valid])); mad = 1.4826 * float(np.median(np.abs(es[valid] - med))) + 1e-12
    zs = (es - med) / mad
    raw = hp * hp
    rawz = (raw - np.median(raw[valid])) / (1.4826 * np.median(np.abs(raw[valid] - np.median(raw[valid]))) + 1e-12)
    mask = (zs > mod.EDGE_Z) & valid
    mask = ndi.binary_fill_holes(ndi.binary_closing(mask, iterations=2))
    lab = measure.label(mask, connectivity=2)
    out = []
    for p in measure.regionprops(lab):
        r0, c0, r1_, c1 = p.bbox
        if r0 <= 0 or c0 <= 0 or r1_ >= n or c1 >= n:
            continue
        if inval[p.slice][p.image].any():
            continue
        el = p.axis_major_length / max(p.axis_minor_length, 1e-6)
        if el > 2.0:
            continue
        cy, cx = p.centroid
        # ring-profile diameter around the region centroid: argmax of the smoothed radial mean of the raw energy
        w = int(min(0.7 * hi / px + 6, 60))
        iy, ix = int(round(cy)), int(round(cx))
        if iy - w < 0 or ix - w < 0 or iy + w >= n or ix + w >= n:
            continue
        sub = rawz[iy - w:iy + w + 1, ix - w:ix + w + 1]
        yy, xx = np.mgrid[-w:w + 1, -w:w + 1]
        dist = np.hypot(yy - (cy - iy), xx - (cx - ix))
        ib = dist.astype(int)
        prof = np.bincount(ib.ravel(), weights=sub.ravel())[:w] / np.maximum(np.bincount(ib.ravel())[:w], 1)
        sm = ndi.uniform_filter1d(prof, 3)
        k0 = max(2, int(0.2 * lo / px))
        k = int(np.argmax(sm[k0:])) + k0
        dring = 2 * (k + 0.5) * px
        out.append(dict(cx=cx, cy=cy, d=2.0 * math.sqrt(p.area * px * px / math.pi), el=el, sol=float(p.solidity), dring=dring,
                        e=min(cx, cy, n - 1 - cx, n - 1 - cy), pk=float(sm[k]), zmean=float(zs[p.slice][p.image].mean())))
    edge_t.append(out)
print("features time", round(time.time() - t0))
pickle.dump({"dark": dark_t, "edge": edge_t}, open(LAB + "l3_e_seed%d.pkl" % seed, "wb"))


def f1_of(dets):
    keep = []
    for (x, y, dd, e) in sorted(dets, key=lambda t: -t[3]):
        if abs(x - x0) > 3000 or abs(y - y0) > 3000:
            continue
        if any(math.hypot(x - xk, y - yk) < 0.5 * max(dd, dk) + 4.0 for (xk, yk, dk, _) in keep):
            continue
        keep.append((x, y, dd, e))
    used, tp = set(), 0
    for (x, y, dd, e) in keep:
        for i in wanted_idx:
            if i not in used and math.hypot(P[i, 0] - x, P[i, 1] - y) <= 0.5 * D[i] + 5:
                used.add(i); tp += 1
                break
    prec = tp / max(len(keep), 1); rec = tp / len(wanted_idx)
    return len(keep), tp, round(prec, 3), round(rec, 3), round(2 * prec * rec / max(prec + rec, 1e-9), 3)


def skill_pt(ti, cx, cy):
    dv = np.array([(cx - (n - 1) / 2.0) * px, (cy - (n - 1) / 2.0) * px])
    Pw = cent[ti] + A.T @ dv
    return Pw[0], Pw[1]


def build(sol_min=0.0, mode="area", c_override=None, ring_k=None, el_max=2.0, ring_lo=1.0, ring_hi=1.0, zmean_min=0.0):
    pairs_a, pairs_r = [], []
    for ti in range(len(imgs)):
        for (cx, cy, dd, _) in [(a, b, c, e) for (a, b, c, e, _) in [(t[0], t[1], t[2], t[3], 0) for t in []]]:
            pass
    for ti in range(len(imgs)):
        for (cx, cy, dd, _, _) in dark_t[ti]:
            for ed in edge_t[ti]:
                if math.hypot(cx - ed["cx"], cy - ed["cy"]) * px < 0.35 * dd:
                    pairs_a.append(ed["d"] - dd)
                    pairs_r.append(dd / max(ed["dring"], 1e-6))
    c = float(np.median(pairs_a)) if c_override is None else c_override
    kr = float(np.median(pairs_r)) if ring_k is None else ring_k
    dets = []
    for ti in range(len(imgs)):
        found = [(cx, cy, dd, e) for (cx, cy, dd, _, e) in dark_t[ti]]
        for ed in edge_t[ti]:
            if ed["sol"] < sol_min or ed["el"] > el_max or ed["zmean"] < zmean_min:
                continue
            de = ed["d"] - c if mode == "area" else ed["dring"] * kr
            if de < lo * ring_lo or de > hi * ring_hi:
                continue
            if any(math.hypot(ed["cx"] - cx, ed["cy"] - cy) * px < 0.5 * max(de, dd) + 4.0 for (cx, cy, dd, _) in found[:len(dark_t[ti])]):
                continue
            found.append((ed["cx"], ed["cy"], de, ed["e"]))
        for (cx, cy, dd, e) in found:
            x, y = skill_pt(ti, cx, cy)
            dets.append((x, y, dd, e))
    return dets, c, kr, len(pairs_a)


for name, kw in [("V0 try2 replicate", {}),
                 ("sol>=0.85", dict(sol_min=0.85)),
                 ("sol>=0.9", dict(sol_min=0.9)),
                 ("el<=1.5", dict(el_max=1.5)),
                 ("sol.85 el1.5", dict(sol_min=0.85, el_max=1.5)),
                 ("c=16", dict(c_override=16.0)),
                 ("c=20", dict(c_override=20.0)),
                 ("c=28", dict(c_override=28.0)),
                 ("ring mode", dict(mode="ring")),
                 ("ring mode sol.85", dict(mode="ring", sol_min=0.85)),
                 ("ring k=1.1", dict(mode="ring", ring_k=1.1)),
                 ("ring k=1.24", dict(mode="ring", ring_k=1.24)),
                 ("ring k=1.24 sol.85", dict(mode="ring", ring_k=1.24, sol_min=0.85)),
                 ]:
    dets, c, kr, npairs = build(**kw)
    print("%-22s c=%.1f kring=%.2f pairs=%d -> n,tp,P,R,F1 = %s" % (name, c, kr, npairs, f1_of(dets)))
