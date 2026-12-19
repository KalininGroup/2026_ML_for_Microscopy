"""What is the 0.2-0.3 A frame-to-frame scatter of Si that stay? Two tests on 3-fold embedded Si (moves <= 0.5 A):
(1) blob-fit position (as used) vs the given finder coordinate: which one scatters less;
(2) correlation of successive displacement vectors of the same Si (t -> t+1 and t+1 -> t+2). Independent position
    noise in each frame gives -0.5 (the middle position enters both with opposite sign); a random walk of the atom or
    an independent registration error per frame pair gives 0. Also the split along the slow (row) and fast (col)
    scan axes. -> si_scatter_check.json"""
import json, numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from si_refine_lib import fit_blob, local_shift
from common import load, PX
S, F = load(); d = np.load("track.npz", allow_pickle=True); R, cls, to0 = d["R"], d["cls"], d["to0"]
trees = [cKDTree(r) for r in R]; NT = len(F); SI = []
for t in range(NT):
    img = gaussian_filter(S[t], 0.7); pos = []
    for i in np.where(cls[t] == 1)[0]:
        res = fit_blob(img, F[t][i, :2])
        if res is None or res[0] is None: continue
        emb = len(trees[t].query_ball_point(R[t][i], 2.0)) - 1 == 3 and len(trees[t].query_ball_point(R[t][i], 3.2)) >= 10
        pos.append(((np.r_[res[0] * PX, 1] @ to0[t])[:2], R[t][i][:2], emb, float(res[1][4] * PX), float(res[1][1])))
    SI.append(pos)
step = {}  # (t, k) -> (k_next, v_blob, v_finder)
for t in range(NT - 1):
    if not SI[t + 1]: continue
    nb = np.array([p[0] for p in SI[t + 1]]); nf = np.array([p[1] for p in SI[t + 1]]); tb = cKDTree(nb)
    for k, (xb, xf, emb, sg, amp) in enumerate(SI[t]):
        if not emb: continue
        sh = local_shift(R, cls, trees, t, xb, 8.0)
        if sh is None: continue
        dd, j = tb.query(xb + sh)
        if dd <= 0.5: step[(t, k)] = (j, nb[j] - (xb + sh), nf[j] - (xf + sh))
vb = np.array([v[1] for v in step.values()]); vf = np.array([v[2] for v in step.values()])
pairs = [(v[1], step[(t + 1, v[0])][1]) for (t, k), v in step.items() if (t + 1, v[0]) in step]
a = np.array([p[0] for p in pairs]); b = np.array([p[1] for p in pairs])
corr = [float(np.corrcoef(a[:, i], b[:, i])[0, 1]) for i in (0, 1)]
sig = np.array([p[3] for pos in SI for p in pos if p[2]]); amp = np.array([p[4] for pos in SI for p in pos if p[2]])
out = dict(n_stays=len(vb), blob_median=float(np.median(np.hypot(*vb.T))), finder_median=float(np.median(np.hypot(*vf.T))),
           blob_sd_row_col=vb.std(0).tolist(), finder_sd_row_col=vf.std(0).tolist(), n_pairs=len(pairs), corr_row_col=corr,
           si_blob_sigma_A_median_p10_p90=[float(np.median(sig)), *np.percentile(sig, [10, 90]).tolist()],
           si_blob_amp_median_p10_p90=[float(np.median(amp)), *np.percentile(amp, [10, 90]).tolist()])
print(json.dumps(out, indent=1)); json.dump(out, open("si_scatter_check.json", "w"), indent=1)
