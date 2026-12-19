"""Offline: size from the extent of the disturbance with a threshold relative to the object's own amplitude.
usage: off22.py seed"""
import sys, math, json, pickle, importlib.util
import numpy as np
from scipy import ndimage as ndi
from skimage import measure
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
seed = int(sys.argv[1])
pre = "exp70" if seed == 7 else "exp110"
J = json.load(open(LAB + "%s_s%d.json" % (pre, seed)))
tiles = np.load(LAB + "%s_s%d_tiles.npy" % (pre, seed))
C = pickle.load(open(LAB + "off20_s%d.pkl" % seed, "rb"))["cands"]
truth = np.array(J["truth"]); wanted = np.array(J["wanted"]); px = J["info"]["px_nm"]
lo, hi = J["params"]["size_nm"]; alo, ahi = J["params"]["aspect"]
spec = importlib.util.spec_from_file_location("sk_t", "results/factory_runs/1218-025215_find_particles_X7/loop5/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
p0 = np.array([0.5 * (truth[:, 0].min() + truth[:, 0].max()), 0.5 * (truth[:, 1].min() + truth[:, 1].max())])
CS, SIG = [], []
for t in range(len(tiles)):
    cs = ndi.gaussian_filter(mod._flat(tiles[t]), 1.0)
    CS.append(cs)
    SIG.append(1.4826 * float(np.median(np.abs(cs - np.median(cs)))) + 1e-9)
wmax = int(min(1.6 * hi / px, 70))


def ext_rel(t, d, f, ksig, close=1):
    cs = CS[t]; sig = SIG[t]; n = cs.shape[0]
    r0, c0 = int(round(d["row"])), int(round(d["col"]))
    r_k = max(0.5 * d["d_mf"] / px, 1.5)
    w = int(max(wmax, 3 * r_k))
    a0, a1 = max(r0 - w, 0), min(r0 + w + 1, n)
    b0, b1 = max(c0 - w, 0), min(c0 + w + 1, n)
    win = cs[a0:a1, b0:b1]
    rr, cc = np.ogrid[a0:a1, b0:b1]
    near = (rr - r0) ** 2 + (cc - c0) ** 2 <= (r_k + 2.0) ** 2
    amp = float(np.abs(win[near]).max())
    thr = max(ksig * sig, f * amp)
    msk = np.abs(win) > thr
    if close:
        msk = ndi.binary_closing(msk, structure=np.ones((3, 3), dtype=bool))
    msk = ndi.binary_fill_holes(msk)
    lab, _ = ndi.label(msk)
    pr, pc = r0 - a0, c0 - b0
    l0 = int(lab[pr, pc])
    if l0 == 0:
        sub = lab[max(pr - 3, 0):pr + 4, max(pc - 3, 0):pc + 4]
        vals = sub[sub > 0]
        if vals.size == 0:
            return None
        l0 = int(np.bincount(vals).argmax())
    reg = lab == l0
    rp = measure.regionprops(reg.astype(int))[0]
    if rp.area < 4:
        return None
    major = max(float(rp.axis_major_length), 1.0); minor = max(float(rp.axis_minor_length), 1.0)
    return 2.0 * math.sqrt(rp.area / math.pi) * px, major / minor, amp / sig


def score(sel):
    ps = [(truth[i, 0], truth[i, 1], truth[i, 2]) for i in range(len(truth)) if wanted[i]]
    used = set(); tp = 0
    for d in sel:
        for i, (x, y, e) in enumerate(ps):
            if i not in used and math.hypot(x - d["x"], y - d["y"]) <= 0.5 * e + 5:
                used.add(i); tp += 1
                break
    nf = len(sel)
    prec = tp / nf if nf else 0.0
    rec = tp / len(ps)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return tp, nf, len(ps), round(prec, 3), round(rec, 3), round(f1, 3)


def variant(name, f, ksig, factor=1.0, amp_min=0.0):
    cs_ = []
    for d in C:
        e = dict(d)
        r = ext_rel(d["tile"], d, f, ksig)
        if r is None:
            e["weak"] = True
        else:
            e["eq"] = float(mod.VOL_FACTOR * factor * r[0]); e["aspect"] = float(r[1]); e["weak"] = False
            e["amp"] = r[2]
        cs_.append(e)
    # ratio stats
    rat = []
    for e in cs_:
        if e["weak"]:
            continue
        dist = np.hypot(truth[:, 0] - e["x"], truth[:, 1] - e["y"])
        i = int(np.argmin(dist))
        if dist[i] <= 0.5 * truth[i, 2] + 5 and wanted[i]:
            rat.append(e["eq"] / truth[i, 2])
    rat = np.array(rat)
    kept = mod._merge_views(cs_, px, False)
    sel = []
    for d in kept:
        if abs(d["x"] - p0[0]) > 3000 or abs(d["y"] - p0[1]) > 3000:
            continue
        if not (lo <= d["eq"] <= hi) or d["weak"] or d["aspect"] > 1.25 * ahi:
            continue
        sel.append(d)
    print(name, score(sel), "ratio q10/25/50/75/90 " + " ".join("%.2f" % v for v in np.percentile(rat, [10, 25, 50, 75, 90])))


for f, k in [(0.5, 2.5), (0.35, 2.5), (0.25, 2.5), (0.5, 4.0), (0.35, 4.0), (0.25, 4.0)]:
    variant("f%.2f k%.1f" % (f, k), f, k)
