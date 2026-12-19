"""Classify what each Si does between consecutive frames (registered to frame 0).
Only transitions where both frames have atoms detected around the site count (finder masks change a lot)."""
import numpy as np, collections, json
from scipy.spatial import cKDTree
d = np.load("track.npz", allow_pickle=True); R, cls = d["R"], d["cls"]
T = len(R); RC = 2.0  # projected bond cutoff
trees = [cKDTree(r) for r in R]
def cn(t, p): return len(trees[t].query_ball_point(p, RC)) - 1  # p is an atom of frame t
def ctx(t, p): return len(trees[t].query_ball_point(p, 3.2))     # atoms around a point
def local(t, p, r=8.0):
    """Local shift t -> t+1 at point p: median displacement of matched C atoms within r (excluding the Si's own shell)."""
    a = R[t]; idx = [i for i in trees[t].query_ball_point(p, r) if cls[t][i] == 0 and np.hypot(*(a[i] - p)) > 2.2]
    if len(idx) < 8: return None
    dd, j = trees[t + 1].query(a[idx]); ok = dd < 1.0
    if ok.sum() < 8: return None
    return np.median(R[t + 1][j[ok]] - a[idx][ok], 0)
def kind(c): return "edge" if c <= 2 else ("3f" if c == 3 else "4f+")
ev = collections.Counter(); rows = []; stay_d = []
for t in range(T - 1):
    a, b = R[t], R[t + 1]; sa = np.where(cls[t] == 1)[0]; sb = np.where(cls[t + 1] == 1)[0]
    tsb = cKDTree(b[sb]) if len(sb) else None
    for i in sa:
        k0 = kind(cn(t, a[i])); sh = local(t, a[i])
        if sh is None or ctx(t + 1, a[i] + sh) < 6: ev[(k0, "unobserved")] += 1; continue
        p = a[i] + sh
        dist, j = tsb.query(p) if tsb else (np.inf, None)
        stay_d.append(dist)
        if dist < 0.6:
            k1 = kind(cn(t + 1, b[sb[j]])); ev[(k0, "stay" if k1 == k0 else "stay, CN->" + k1)] += 1; lab = "stay"
        else:
            dn, jn = trees[t + 1].query(p); old_site = "C" if (dn < 0.6 and cls[t + 1][jn] == 0) else "empty"
            if dist < 2.2:
                lab = "jump %.2f Å, old site %s" % (dist, old_site); ev[(k0, "jump, old site " + old_site)] += 1
            else:
                lab = "vanish, site " + old_site; ev[(k0, "vanish, site now " + old_site)] += 1
            rows.append(dict(t=t, x=a[i].tolist(), to=p.tolist(), from_kind=k0, event=lab))
    # appearances
    ta = cKDTree(a[sa]) if len(sa) else None
    for j in sb:
        sh = local(t, b[j])  # approximate: shift evaluated at the frame-t+1 position
        if sh is None: continue
        p = b[j] - sh
        if ctx(t, p) < 6: continue
        if ta is None or ta.query(p)[0] > 2.2:
            dn, jn = trees[t].query(p); p = b[j]; prev = "C" if (dn < 0.6 and cls[t][jn] == 0) else "empty"
            ev[(kind(cn(t + 1, p)), "appear, site was " + prev)] += 1
            rows.append(dict(t=t, x=b[j].tolist(), from_kind=kind(cn(t + 1, p)), event="appear, site was " + prev))
for k, v in sorted(ev.items()): print(f"{k[0]:5s} {k[1]:30s} {v}")
json.dump(rows, open("si_events.json", "w"), indent=0)
sd = np.array(stay_d); print("Si nearest-Si distance after local registration, quantiles 50/75/90:", np.percentile(sd[sd < 2.2], [50, 75, 90]).round(2))
js = [float(r["event"].split()[1]) for r in rows if r["event"].startswith("jump")]
print("jump distance histogram [0.6,0.9,1.2,1.5,1.8,2.2]:", np.histogram(js, bins=[0.6, 0.9, 1.2, 1.5, 1.8, 2.2])[0])
