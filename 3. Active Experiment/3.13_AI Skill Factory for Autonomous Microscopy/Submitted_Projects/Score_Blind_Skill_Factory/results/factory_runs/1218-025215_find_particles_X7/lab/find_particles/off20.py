"""Offline replay of detection + merge + selection on saved tiles with alternative round-particle size estimators.
usage: off20.py seed   (seed 7 uses exp70 files, 487 uses exp110 files)"""
import sys, math, importlib.util, json, pickle
import numpy as np
from scipy import ndimage as ndi
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop5/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("sk_t", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = int(sys.argv[1])
pre = "exp70" if seed == 7 else "exp110"
J = json.load(open(LAB + "%s_s%d.json" % (pre, seed)))
tiles = np.load(LAB + "%s_s%d_tiles.npy" % (pre, seed))
keys = J["keys"]
dets0 = np.array(J["dets"])
kc, kr, kx, ky, kt = [keys.index(k) for k in ("col", "row", "x", "y", "tile")]
px = J["info"]["px_nm"]
lo, hi = J["params"]["size_nm"]
alo, ahi = J["params"]["aspect"]
truth = np.array(J["truth"])
wanted = np.array(J["wanted"])
p0 = np.array([0.5 * (truth[:, 0].min() + truth[:, 0].max()), 0.5 * (truth[:, 1].min() + truth[:, 1].max())])
# affine per tile
aff = {}
for t in range(len(tiles)):
    s = dets0[dets0[:, kt] == t]
    A = np.c_[s[:, kc], s[:, kr], np.ones(len(s))]
    cx, *_ = np.linalg.lstsq(A, s[:, kx], rcond=None)
    cy, *_ = np.linalg.lstsq(A, s[:, ky], rcond=None)
    res = np.hypot(A @ cx - s[:, kx], A @ cy - s[:, ky])
    aff[t] = (cx, cy)
    print("tile", t, "n", len(s), "affine resid max nm", float(res.max()))

ALT = {}
CUR = [0]
orig_edge = mod._edge_radius


def prof_polar(cimg, col0, row0, r_max, step=0.5, nth=24):
    rs = np.arange(0.0, r_max + 1e-6, step)
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    rr = row0 + rs[:, None] * np.sin(th)[None, :]
    cc = col0 + rs[:, None] * np.cos(th)[None, :]
    v = ndi.map_coordinates(cimg, [rr, cc], order=1, mode="nearest")
    return rs, v.mean(axis=1)


def alts(cimg, col0, row0, r_max):
    out = {}
    rs, pr = prof_polar(cimg, col0, row0, r_max)
    prs = ndi.gaussian_filter1d(pr, 1.0, mode="nearest")
    sl = np.gradient(prs, rs)
    ok = (rs >= 1.0)
    # (a) steepest outward rise
    j = int(np.argmax(np.where(ok, sl, -1e9)))
    out["grad"] = float(rs[j]) if sl[j] > 0 else None
    # (b) profile minimum
    j = int(np.argmin(np.where(rs >= 0.5, prs, 1e9)))
    m = prs[j]
    out["min"] = float(rs[j]) if m < 0 else None
    # (c) outer half-max crossing of the deepest part
    if m < 0:
        half = 0.5 * m
        k = None
        for q in range(j, len(rs) - 1):
            if prs[q] <= half < prs[q + 1] or (prs[q] <= half and prs[q + 1] > half):
                k = q
                break
        if k is not None:
            t = (half - prs[k]) / (prs[k + 1] - prs[k]) if prs[k + 1] != prs[k] else 0.0
            out["ohm"] = float(rs[k] + t * (rs[k + 1] - rs[k]))
        else:
            out["ohm"] = None
    else:
        out["ohm"] = None
    return out


def patched(cimg, col0, row0, r_max_px, r_init_px, frac=None):
    base = orig_edge(cimg, col0, row0, r_max_px, r_init_px, frac)
    try:
        ALT[(CUR[0], round(col0, 3), round(row0, 3))] = alts(cimg, col0, row0, r_max_px)
    except Exception as ex:
        ALT[(CUR[0], round(col0, 3), round(row0, 3))] = {}
    return base


mod._edge_radius = patched
allc = []
for t in range(len(tiles)):
    CUR[0] = t
    dets, sig, npk = mod._detect(tiles[t], px, lo, hi, False)
    cx, cy = aff[t]
    n = tiles.shape[1]
    for d in dets:
        if d["edge"]:
            continue
        d["x"] = float(cx[0] * d["col"] + cx[1] * d["row"] + cx[2])
        d["y"] = float(cy[0] * d["col"] + cy[1] * d["row"] + cy[2])
        d["centrality"] = float(max(abs(d["col"] - 0.5 * (n - 1)), abs(d["row"] - 0.5 * (n - 1))))
        d["alt"] = ALT.get((t, round(d["col"], 3), round(d["row"], 3)), {})
        d["tile"] = t
        allc.append(d)
print("candidates before merge", len(allc))
pickle.dump({"cands": allc}, open(LAB + "off20_s%d.pkl" % seed, "wb"))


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


def run_variant(name, fn):
    cs = []
    for d in allc:
        e = dict(d)
        fn(e)
        cs.append(e)
    kept = mod._merge_views(cs, px, False)
    sel = []
    for d in kept:
        if abs(d["x"] - p0[0]) > 3000 or abs(d["y"] - p0[1]) > 3000:
            continue
        if not (lo <= d["eq"] <= hi):
            continue
        if d["weak"] or d["aspect"] > 1.25 * ahi:
            continue
        sel.append(d)
    print(name, score(sel))
    return kept, sel


def ratio_stats(name, fn):
    rat = []
    for d in allc:
        e = dict(d)
        fn(e)
        if e["weak"]:
            continue
        dist = np.hypot(truth[:, 0] - e["x"], truth[:, 1] - e["y"])
        i = int(np.argmin(dist))
        if dist[i] <= 0.5 * truth[i, 2] + 5 and wanted[i]:
            rat.append(e["eq"] / truth[i, 2])
    rat = np.array(rat)
    if len(rat):
        print("  ratio est/true for matched wanted (%s): n=%d  q10 %.2f q25 %.2f med %.2f q75 %.2f q90 %.2f" % (
            name, len(rat), *np.percentile(rat, [10, 25, 50, 75, 90])))


def mk(kind, mult=1.0):
    def f(e):
        if kind == "base":
            return
        r = e["alt"].get(kind)
        if r is None:
            e["weak"] = True
            return
        e["eq"] = float(mod.VOL_FACTOR * 2.0 * r * mult * px)
        e["weak"] = False
    return f


for kind in ["base", "grad", "min", "ohm"]:
    ratio_stats(kind, mk(kind))
    run_variant(kind, mk(kind))
for mult in (1.1, 1.25):
    for kind in ["grad", "ohm"]:
        run_variant("%s x%.2f" % (kind, mult), mk(kind, mult))
        ratio_stats("%s x%.2f" % (kind, mult), mk(kind, mult))
