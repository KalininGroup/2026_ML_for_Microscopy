"""Does a second Si close by inflate the jump rate? (synth_movie.py seed 1: two adjacent Si give false 1.9-2.9 A
'jumps' of Si that did not move.) Same events as dynamics_heldout.py (3-fold embedded Si, jump = 1.1-2.9 A, lost > 2.9 A),
split by the distance to the nearest other Si in frame t. -> si_pair_check.json"""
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
        x = np.r_[res[0] * PX, 1] @ to0[t]
        cn = len(trees[t].query_ball_point(R[t][i], 2.0)) - 1; ctx = len(trees[t].query_ball_point(R[t][i], 3.2))
        pos.append((x[0], x[1], cn == 3 and ctx >= 10))
    SI.append(pos)
ev = []  # distance to nearest other Si at t, displacement to nearest Si at t+1
for t in range(NT - 1):
    if not SI[t + 1] or len(SI[t]) < 2: continue
    cur = np.array([p[:2] for p in SI[t]]); nxt = np.array([p[:2] for p in SI[t + 1]]); tb = cKDTree(nxt); tc = cKDTree(cur)
    for k, (x, y, emb) in enumerate(SI[t]):
        if not emb: continue
        sh = local_shift(R, cls, trees, t, np.array([x, y]), 8.0)
        if sh is None or len(trees[t + 1].query_ball_point(np.array([x, y]) + sh, 3.2)) < 6: continue
        ev.append((tc.query([x, y], k=2)[0][1], tb.query(np.array([x, y]) + sh)[0]))
ev = np.array(ev); out = {}
for lab, m in (("all", ev[:, 0] > 0), ("other Si within 3.5 A", ev[:, 0] <= 3.5), ("other Si 3.5-6 A", (ev[:, 0] > 3.5) & (ev[:, 0] <= 6)), ("no Si within 6 A", ev[:, 0] > 6)):
    dd = ev[m, 1]; n = int(m.sum())
    out[lab] = dict(n=n, jump_1p1_1p9=int(((dd > 1.1) & (dd <= 1.9)).sum()), jump_1p9_2p9=int(((dd > 1.9) & (dd <= 2.9)).sum()), lost=int((dd > 2.9).sum()),
                    p_jump_or_loss=float((dd > 1.1).mean()) if n else None, p_small_0p5_1p1=float(((dd > .5) & (dd <= 1.1)).mean()) if n else None)
    print(lab, out[lab])
json.dump(out, open("si_pair_check.json", "w"), indent=1)
