"""Post-hoc diagnostics for p3b3_curve.py, run AFTER its result was seen. Nothing here is a gate result.

Prints: what each rule rejects, the in-sample upper bound, and leave-one-image-out without the texture rule.
"""
import numpy as np, pandas as pd, itertools
import p3b3_curve as P
T = pd.read_csv(P.OUT / "curve.csv"); G = pd.read_csv(P.OUT / "segments.csv")
print(T[["image","f1_before","f1_after","fast_score_heldout","precision_before","precision_after","n_paths","n_kept","n_on_annotation","D_auc_on_vs_off","auc_d_mean","auc_d_std","auc_d_grad","D_median_on","D_median_off"]].round(3).to_string(index=False))
print("on-annotation paths rejected by each rule alone (share of on-annotation path length)")
for r in T.itertuples():
    g = G[(G.image == r.image) & G.on_annotation]; w = g.length_nm / g.length_nm.sum()
    print(r.image, {"len": round(float(w[g.length_nm < r.min_len_nm].sum()), 2), "curv": round(float(w[g.curv > r.max_curv].sum()), 2),
                    "D": round(float(w[g.D < r.min_D].sum()), 2), "curv_median_on": round(float(g.curv.median()), 2), "D_median": round(float(g.D.median()), 2)})
print("post-hoc upper bound: best setting chosen on the image itself (NOT a result)")
configs = [(e, t, g, a) for (e, t), (g, a) in itertools.product(P.EXTRACT, P.JOINS)]
S = []
for n in P.C.TRAIN:
    d = P.load(n); sc = []
    for e, t in P.EXTRACT:
        segs = P.segments_of(d, e, t)
        for g, a in P.JOINS:
            sc.append(P.score_grid(d, P.describe(d, P.join(segs, d["p5"], g, a))))
    sc = np.array(sc); S.append(sc); c, f = np.unravel_index(np.argmax(sc), sc.shape)
    print(n, round(float(sc.max()), 3), configs[c], P.FILTERS[f])
S = np.array(S); m = S.mean(0); c, f = np.unravel_index(np.argmax(m), m.shape)
print("one setting for all five, chosen on all five:", round(float(m.max()), 3), "per image", S[:, c, f].round(3).tolist(), configs[c], P.FILTERS[f])
print("post-hoc ablation: leave-one-image-out again with the texture test switched off (NOT a gate result)")
keep = np.array([f[3] == 0 for f in P.FILTERS]); res = []
for i, n in enumerate(P.C.TRAIN):
    tr = [k for k in range(5) if k != i]; mm = np.where(keep, S[tr].mean(0), -1)
    c, f = np.unravel_index(np.argmax(mm), mm.shape)
    d = P.load(n); e, t, g, a = configs[c]; lmin, kmax, pmin, dmin = P.FILTERS[f]
    cand = P.describe(d, P.join(P.segments_of(d, e, t), d["p5"], g, a))
    after = P.render(d["prob"].shape, [p for p in cand if p["length"] >= lmin and p["curv"] <= kmax and p["prob"] >= pmin])
    f0, r0, _ = P.exact(d, d["before"]); f1, r1, pr = P.exact(d, after)
    res.append(f1); print(n, "F1 %.3f -> %.3f recall %.3f -> %.3f" % (f0, f1, r0, r1), configs[c], P.FILTERS[f])
print("mean", round(float(np.mean(res)), 3))
