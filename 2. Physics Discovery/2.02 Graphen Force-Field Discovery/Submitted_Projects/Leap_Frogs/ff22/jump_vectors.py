"""Direction of the Si jumps (a dose-free dynamics observable). Same events as dynamics_heldout.py (3-fold embedded Si,
refined blob, local registration). For every move the displacement vector is compared with the three Si-C bond
directions of the Si in frame t: folded angle a in [0, 60 deg], 0 = along a bond (towards a C neighbour), 60 = straight
away from a C neighbour. Lattice prediction: Si-C exchange (Susi 2014; the mechanism of the kick MD) puts the Si on
the neighbour's site: length = projected Si-C (1.4-1.6 A), a = 0. Second-neighbour site: 2.46 A, a = 30; third: 2.84 A,
a = 60. No mechanism (noise, mismatches): a uniform, mean 30, fraction a < 15 = 0.25. -> jump_vectors.json/.png"""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.stats import binomtest
from si_refine_lib import fit_blob, local_shift
from common import load, PX
S, F = load(); d = np.load("track.npz", allow_pickle=True); R, cls, to0 = d["R"], d["cls"], d["to0"]
trees = [cKDTree(r) for r in R]; NT = len(F)
SI = []
for t in range(NT):
    img = gaussian_filter(S[t], 0.7); pos = []
    for i in np.where(cls[t] == 1)[0]:
        res = fit_blob(img, F[t][i, :2])
        if res is None or res[0] is None: continue
        x = np.r_[res[0] * PX, 1] @ to0[t]
        nb = [j for j in trees[t].query_ball_point(R[t][i], 2.0) if j != i]
        pos.append((x[:2], nb, len(trees[t].query_ball_point(R[t][i], 3.2)), i))
    SI.append(pos)
rows = []  # t, length, folded angle, distance of the landing point to the nearest former C-neighbour site, Si row index
for t in range(NT - 1):
    if not SI[t + 1]: continue
    nxt = np.array([p[0] for p in SI[t + 1]]); tb = cKDTree(nxt)
    for xy, nb, ctx, i in SI[t]:
        if len(nb) != 3 or ctx < 10: continue  # 3-fold embedded only
        sh = local_shift(R, cls, trees, t, xy, 8.0)
        if sh is None or len(trees[t + 1].query_ball_point(xy + sh, 3.2)) < 6: continue
        dd, j = tb.query(xy + sh)
        if dd > 2.9: continue
        v = nxt[j] - (xy + sh); b = R[t][nb] - xy  # bonds from the refined Si position
        ang = np.degrees(np.arctan2(v[1], v[0]) - np.arctan2(b[:, 1], b[:, 0])); ang = np.abs((ang + 180) % 360 - 180)
        land = np.linalg.norm(b - v, axis=1).min()
        rows.append((t, float(dd), float(ang.min()), float(land), int(i)))  # i = row of the Si in frame t's coordinate list
A = np.array(rows); out = {}
for lab, lo, hi in (("small 0.5-1.1 A (ambiguous)", .5, 1.1), ("jump 1.1-1.9 A", 1.1, 1.9), ("jump 1.9-2.9 A", 1.9, 2.9)):
    m = (A[:, 1] > lo) & (A[:, 1] <= hi); a = A[m, 2]; n = int(m.sum()); k = int((a < 15).sum())
    k30 = int(((a > 15) & (a < 45)).sum()); k60 = int((a > 45).sum())
    if n == 0: out[lab] = dict(n=0); print(lab, out[lab]); continue
    out[lab] = dict(n=n, mean_angle=float(a.mean()), n_lt15=k, n_15_45=k30, n_gt45=k60, frac_lt15=k / n,
                    p_uniform_lt15=float(binomtest(k, n, 0.25, alternative="greater").pvalue),
                    median_len=float(np.median(A[m, 1])), frac_land_on_C_site=float((A[m, 3] < 0.6).mean()))
    print(lab, {q: (round(w, 4) if isinstance(w, float) else w) for q, w in out[lab].items()})
json.dump(dict(bins=out, rows=rows), open("jump_vectors.json", "w"))
fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.4))
m = A[:, 1] > 0.5; ax[0].scatter(A[m, 2], A[m, 1], s=14, c="C0", alpha=.7, lw=0, label="3-fold Si moves > 0.5 Å")
for (x, y, s) in ((0, 1.5, "exchange with a C neighbour\n(kick MD)"), (30, 2.46, "2nd-neighbour site"), (60, 2.84, "3rd-neighbour site")):
    ax[0].plot(x, y, "*", c="C3", ms=15, mec="k", clip_on=False, zorder=5); ax[0].annotate(s, (x, y), (x + (4 if x < 50 else -4), y + .12), fontsize=7, ha="left" if x < 50 else "right")
ax[0].axhline(1.1, c="gray", ls=":", lw=.8); ax[0].set(xlabel="angle to the nearest Si–C bond (°)", ylabel="Si displacement (Å)", xlim=(-2, 62), ylim=(0.4, 3.1))
ax[0].legend(fontsize=7, loc="lower right")
bins = np.arange(0, 61, 10)
for (lab, lo, hi), c in zip((("0.5–1.1 Å", .5, 1.1), ("1.1–1.9 Å", 1.1, 1.9), ("1.9–2.9 Å", 1.9, 2.9)), ("gray", "C0", "C1")):
    m = (A[:, 1] > lo) & (A[:, 1] <= hi); ax[1].hist(A[m, 2], bins, histtype="step", lw=1.6, color=c, label=f"{lab} (n={m.sum()})")
ax[1].set(xlabel="angle to the nearest Si–C bond (°)", ylabel="count"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig("jump_vectors.png", dpi=150)
