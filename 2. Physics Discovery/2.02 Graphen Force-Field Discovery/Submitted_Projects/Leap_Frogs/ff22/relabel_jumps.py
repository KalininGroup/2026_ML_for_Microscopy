"""Si jump probability per frame with coordination labels from the image fit instead of the finder coordinates.
Same events as si_refine.py / dynamics.py (refined Si blob, local registration, displacement to the nearest Si in the
next frame); labels: finder CN (si_refine: atoms within 2.0 Å), fitted CN (multipeak.json), and fitted CN with the
finder-2 Si that pass the missing-C test (cn_confusion.json) moved to 3-fold. -> relabel_jumps.json"""
import json, numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from si_refine_lib import fit_blob, local_shift
from common import load, PX
S, F = load(); d = np.load("track.npz", allow_pickle=True); R, cls, to0 = d["R"], d["cls"], d["to0"]
trees = [cKDTree(r) for r in R]
mp = {(r["t"], r["k"]): r for r in json.load(open("multipeak.json"))}
cc = json.load(open("cn_confusion.json")); thr = cc["synth"]["missing_c"]["threshold"]
lost = {(r["t"], r["k"]): r["dchi2"] > thr for r in cc["data"]["rows"]}
SI = []
for t in range(len(F)):
    img = gaussian_filter(S[t], 0.7); pos = []
    for i in np.where(cls[t] == 1)[0]:
        res = fit_blob(img, F[t][i, :2])
        if res is None or res[0] is None: continue
        x = np.r_[res[0] * PX, 1] @ to0[t]
        cn = len(trees[t].query_ball_point(R[t][i], 2.0)) - 1; ctx = len(trees[t].query_ball_point(R[t][i], 3.2))
        pos.append((x[0], x[1], cn, ctx, i))
    SI.append(pos)
ev = []  # (t, finder label, fit label, fit+lostC label, displacement)
lab = lambda cn: "edge" if cn <= 2 else ("3f" if cn == 3 else "4f+")
for t in range(len(F) - 1):
    if not SI[t + 1]: continue
    tb = cKDTree(np.array([p[:2] for p in SI[t + 1]]))
    for x, y, cn, ctx, i in SI[t]:
        sh = local_shift(R, cls, trees, t, np.array([x, y]), 8.0)
        if sh is None or len(trees[t + 1].query_ball_point(np.array([x, y]) + sh, 3.2)) < 6: continue
        lf = lab(cn) if not (cn == 3 and ctx < 10) else "3f_open"
        r = mp.get((t, int(i)))
        lfit = lab(r["cn_fit"]) if r else None
        lfl = "3f" if (r and r["cn_finder"] == 2 and lost.get((t, int(i)), False)) else lfit
        ev.append((t, lf, lfit, lfl, float(tb.query(np.array([x, y]) + sh)[0])))
rng = np.random.default_rng(0); out = {}
defs = {"clear jump 1.1-2.9 Å": (1.1, 2.9), "jump or loss >1.1 Å": (1.1, 99)}
for col, cname in ((1, "finder"), (2, "fit"), (3, "fit + lost C")):
    for k in ("3f", "edge", "4f+"):
        sel = [e for e in ev if e[col] == k and e[2] is not None]  # only Si that have a fit, for a like-for-like comparison
        if len(sel) < 10: continue
        t = np.array([e[0] for e in sel]); dd = np.array([e[4] for e in sel]); blocks = np.unique(t // 5)
        for dn, (lo, hi) in defs.items():
            st = lambda idx: np.mean((dd[idx] > lo) & (dd[idx] <= hi)); p0 = st(np.arange(len(dd)))
            bs = [st(np.concatenate([np.where(t // 5 == b)[0] for b in rng.choice(blocks, len(blocks))])) for _ in range(1000)]
            out[f"{cname} | {k} | {dn}"] = dict(n=len(dd), p=float(p0), p68=np.percentile(bs, [16, 84]).tolist())
            print(f"{cname:13s} {k:5s} {dn:22s} n {len(dd):4d}  p {p0:.3f} [{np.percentile(bs, 16):.3f}, {np.percentile(bs, 84):.3f}]")
# reference: the finder-labelled numbers used in the Bayes fit (all Si, embedded 3-fold), from dynamics.json
dyn = json.load(open("dynamics.json"))["results"]
for k in ("3f: jump or loss >1.1 Å", "3f: clear jump 1.1-2.9 Å"):
    print(f"dynamics.json {k:28s} n {dyn[k]['n']}  p {dyn[k]['p']:.3f}"); out["dynamics.json | " + k] = dict(n=dyn[k]["n"], p=dyn[k]["p"])
json.dump(out, open("relabel_jumps.json", "w"), indent=1)
