"""Does the measured Si jump rate depend on how well-defined the lattice around the Si is? Same events as
dynamics_heldout.py / jump_vectors.py (3-fold embedded Si; jump or loss = move > 1.1 A or no Si within 2.9 A).
Local match m(t) = fraction of the C atoms within 8 A of the Si that have a partner within 0.4 A in the next frame
after the local shift (a rigid, well-located lattice gives > 0.95; the synthetic movie gives 0.97).
m_cur: frame pair of the event (t -> t+1). m_prev: the pair before (t-1 -> t), at the same place: it cannot be
lowered by the event itself, so it measures the surroundings, not the consequence of a jump. -> si_env_check.json"""
import json, numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.stats import binomtest
from si_refine_lib import fit_blob, local_shift
from common import load, PX
S, F = load(); d = np.load("track.npz", allow_pickle=True); R, cls, to0 = d["R"], d["cls"], d["to0"]
trees = [cKDTree(r) for r in R]; NT = len(F)
def match(t, p):  # local lattice match of frame pair t -> t+1 around registered point p
    if t < 0 or t >= NT - 1: return np.nan
    sh = local_shift(R, cls, trees, t, p, 8.0)
    if sh is None: return np.nan
    idx = [i for i in trees[t].query_ball_point(p, 8.0) if cls[t][i] == 0]
    return float((trees[t + 1].query(R[t][idx] + sh)[0] < 0.4).mean()) if idx else np.nan
SI = []
for t in range(NT):
    img = gaussian_filter(S[t], 0.7); pos = []
    for i in np.where(cls[t] == 1)[0]:
        res = fit_blob(img, F[t][i, :2])
        if res is None or res[0] is None: continue
        nb = [j for j in trees[t].query_ball_point(R[t][i], 2.0) if j != i]
        pos.append(((np.r_[res[0] * PX, 1] @ to0[t])[:2], nb, len(trees[t].query_ball_point(R[t][i], 3.2))))
    SI.append(pos)
rows = []  # t, displacement, m_cur, m_prev, folded angle to the nearest bond (nan if lost)
for t in range(NT - 1):
    nxt = np.array([p[0] for p in SI[t + 1]]); tb = cKDTree(nxt)
    for xy, nb, ctx in SI[t]:
        if len(nb) != 3 or ctx < 10: continue
        sh = local_shift(R, cls, trees, t, xy, 8.0)
        if sh is None or len(trees[t + 1].query_ball_point(xy + sh, 3.2)) < 6: continue
        dd, j = tb.query(xy + sh); v = nxt[j] - (xy + sh); b = R[t][nb] - xy
        ang = np.degrees(np.arctan2(v[1], v[0]) - np.arctan2(b[:, 1], b[:, 0])); ang = np.abs((ang + 180) % 360 - 180).min()
        # m_prev: map the point back into frame t-1 with the inverse local shift of that pair
        shp = local_shift(R, cls, trees, t - 1, xy, 8.0) if t > 0 else None
        rows.append((t, dd, match(t, xy), match(t - 1, xy - shp) if shp is not None else np.nan, ang if dd <= 2.9 else np.nan))
A = np.array(rows, float); dd = A[:, 1]; jump = dd > 1.1; out = dict(n=len(A), p_all=float(jump.mean()))
print(f"n = {len(A)}, p(jump or loss) = {jump.mean():.3f}; median m_cur {np.nanmedian(A[:, 2]):.2f}, m_prev {np.nanmedian(A[:, 3]):.2f}")
for key, col in (("m_cur", 2), ("m_prev", 3)):
    out[key] = []
    for lo, hi in ((0, .5), (.5, .7), (.7, .85), (.85, 1.01)):
        s = (A[:, col] >= lo) & (A[:, col] < hi); n = int(s.sum()); k = int(jump[s].sum()); ci = binomtest(k, n).proportion_ci(0.68) if n else None
        st = s & (dd <= .5); sm = s & (dd > .5) & (dd <= 1.1)
        r = dict(range=[lo, min(hi, 1.0)], n=n, jumps=k, p=k / n if n else None, p68=[ci.low, ci.high] if n else None,
                 stay_median=float(np.median(dd[st])) if st.any() else None, p_small=float(sm.sum() / n) if n else None)
        out[key].append(r); print(f"{key} {lo:.2f}-{min(hi,1):.2f}: n={n:3d} jumps={k:2d} p={r['p']:.3f} [{ci.low:.2f}, {ci.high:.2f}]  stay median {r['stay_median']:.2f}  p(0.5-1.1)={r['p_small']:.2f}")
for key, col in (("m_cur", 2), ("m_prev", 3)):
    for thr in (0.7, 0.8):
        s = A[:, col] >= thr; n = int(s.sum()); k = int(jump[s].sum()); ci = binomtest(k, n).proportion_ci(0.68)
        j1 = s & (dd > 1.1) & (dd <= 1.9); a = A[j1, 4]
        out[f"{key}>={thr}"] = dict(n=n, jumps=k, p=k / n, p68=[ci.low, ci.high], one_step_jumps=int(j1.sum()), angle_lt15=int((a < 15).sum()), angle_15_45=int(((a >= 15) & (a < 45)).sum()), angle_gt45=int((a >= 45).sum()))
        print(f"{key} >= {thr}: n={n} p={k/n:.3f} [{ci.low:.3f}, {ci.high:.3f}]; jumps 1.1-1.9 A: {int(j1.sum())}, angle <15/15-45/>45: {int((a<15).sum())}/{int(((a>=15)&(a<45)).sum())}/{int((a>=45).sum())}")
json.dump(dict(summary=out, rows=A.tolist()), open("si_env_check.json", "w"))
