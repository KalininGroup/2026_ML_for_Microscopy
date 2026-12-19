"""Offline: scale-space (LoG) blobs of the fringe-energy map, seed 28 (and others): detection composition, size scatter, F1."""
import importlib.util, pickle, sys, math, collections, time
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import blob_log
import warnings
warnings.filterwarnings("ignore")
LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
SK = "results/factory_runs/1218-030747_find_particles_X9/loop2/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("sk2", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = int(sys.argv[1])
THR = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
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
b = 2
pxb = px * b
ring = []   # (x, y, diam, strength, edgepx, tile)
dark = []
for ti in range(len(imgs)):
    d = imgs[ti].astype(float)
    fl = mod._flat(d, px)
    rr, valid = fl
    hp = ndi.gaussian_filter(rr, 2.4 / px) - ndi.gaussian_filter(rr, 9.0 / px)
    es = hp * hp
    med = np.median(es[valid]); mad = 1.4826 * np.median(np.abs(es[valid] - med))
    zs = np.clip((es - med) / mad, 0, 30) * valid
    zb = zs[:n // b * b, :n // b * b].reshape(n // b, b, n // b, b).mean(axis=(1, 3))
    s_lo = (0.5 * lo / math.sqrt(2)) / pxb
    s_hi = (0.5 * hi / math.sqrt(2)) / pxb
    sig = np.geomspace(max(s_lo * 0.8, 1.5), s_hi * 1.1, 8)
    bl = blob_log(zb / 30.0, min_sigma=sig[0], max_sigma=sig[-1], num_sigma=8, threshold=THR, overlap=0.5, log_scale=True)
    inval = ndi.binary_dilation(~valid, iterations=4)
    for (yb, xb, sg) in bl:
        cx, cy = (xb + 0.5) * b - 0.5, (yb + 0.5) * b - 0.5
        e = min(cx, cy, n - 1 - cx, n - 1 - cy)
        if e < 20 or inval[int(cy), int(cx)]:
            continue
        diam = 2 * math.sqrt(2) * sg * pxb
        ring.append((cx, cy, diam, ti, e))
    for (cx, cy, dd, el, e) in mod._detect(d, px, lo, hi, asp, {}, flat=fl):
        dark.append((cx, cy, dd, ti, e))
print("time", round(time.time() - t0), "ring blobs", len(ring), "dark", len(dark))


def to_skill(lst):
    out = []
    for (cx, cy, dd, ti, e) in lst:
        dv = np.array([(cx - (n - 1) / 2.0) * px, (cy - (n - 1) / 2.0) * px])
        Pw = cent[ti] + A.T @ dv
        out.append((Pw[0], Pw[1], dd, e))
    return out


R = to_skill(ring)
Dk = to_skill(dark)
# composition of ring blobs by size bin of the blob diameter
for a, bnd in ((0, lo * 0.7), (lo * 0.7, lo), (lo, lo * 1.5), (lo * 1.5, hi), (hi, 400)):
    comp = collections.Counter()
    for (x, y, dd, e) in R:
        if not (a <= dd < bnd) or e < 40:
            continue
        dist = np.hypot(P[:, 0] - x, P[:, 1] - y)
        j = int(np.argmin(dist))
        comp["none" if dist[j] > 0.5 * D[j] + 5 else (allp[j]["population"][:5] + ("W" if isw[j] else "o"))] += 1
    print("ring d in [%.0f,%.0f): %s" % (a, bnd, dict(comp)))
# size relation for matched wanted/other cubes
sel = []
for (x, y, dd, e) in R:
    if e < 40:
        continue
    dist = np.hypot(P[:, 0] - x, P[:, 1] - y)
    j = int(np.argmin(dist))
    if dist[j] <= 0.5 * D[j] + 5:
        sel.append((dd, D[j], 1 if allp[j]["shape"] == "cube" else 0))
sel = np.array(sel)
for a, bnd in ((15, 25), (25, 35), (35, 45), (45, 60), (60, 90), (90, 130)):
    s = sel[(sel[:, 1] >= a) & (sel[:, 1] < bnd)]
    if len(s):
        print("true deq %d-%d n %d: blob d median %.1f p10 %.1f p90 %.1f" % (a, bnd, len(s), np.median(s[:, 0]), np.percentile(s[:, 0], 10), np.percentile(s[:, 0], 90)))
for cand_lo in (0.8, 0.9, 1.0):
    for cand_hi in (1.0, 1.2):
        keep = []
        for (x, y, dd, e) in sorted(Dk + [(x_, y_, dd_ * 1.0, e_) for (x_, y_, dd_, e_) in R if cand_lo * lo <= dd_ <= cand_hi * hi], key=lambda t: -t[3]):
            pass
# F1 for: dark only; dark + ring (size gate g_lo*lo..g_hi*hi)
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
    return len(keep), tp, prec, rec, 2 * prec * rec / max(prec + rec, 1e-9)


print("dark only (size-passed):", f1_of(Dk))
for g_lo in (0.7, 0.8, 0.9, 1.0, 1.1):
    for g_hi in (0.9, 1.1):
        rr_ = [(x, y, dd, e) for (x, y, dd, e) in R if g_lo * lo <= dd <= g_hi * hi]
        # drop ring blobs coinciding with a dark detection (dark size kept)
        rr2 = [t for t in rr_ if not any(math.hypot(t[0] - u[0], t[1] - u[1]) < 0.5 * max(t[2], u[2]) for u in Dk)]
        print("gate %.1f-%.1f: ring only %s | dark+ring %s" % (g_lo, g_hi, tuple(round(v, 3) for v in f1_of(rr_)), tuple(round(v, 3) for v in f1_of(Dk + rr2))))
