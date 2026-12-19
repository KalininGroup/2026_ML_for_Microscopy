import json, sys
import numpy as np
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
d = json.load(open(LAB + "%s_s%s.json" % (sys.argv[1], sys.argv[2])))
lo, hi = d["params"]["size_nm"]
alo, ahi = d["params"]["aspect"]
T = np.array(d["truth"])
K = d["keys"]
C = np.array(d["cands"])
ix = {k: i for i, k in enumerate(K)}
W = T[(T[:, 2] >= lo) & (T[:, 2] <= hi) & (T[:, 3] >= alo) & (T[:, 3] <= ahi)]
print("truth", len(T), "wanted", len(W), "cands", len(C), "returned", len(d["positions"]), d["check"])
tol = lambda eq: 0.5 * eq + 5.0
P = np.array(d["positions"])
# per wanted: nearest candidate within tol, matched by returned?
rows = []
for w in W:
    dist = np.hypot(C[:, ix["x"]] - w[0], C[:, ix["y"]] - w[1])
    near = np.where(dist <= tol(w[2]))[0]
    dp = np.hypot(P[:, 0] - w[0], P[:, 1] - w[1]).min() if len(P) else 1e9
    if len(near):
        # best candidate: non-weak with highest |z|
        j = near[np.argmax(-C[near, ix["z"]])]
        rows.append((w[2], w[3], 1, C[j, ix["eq"]], C[j, ix["aspect"]], C[j, ix["z"]], C[j, ix["weak"]], dp <= tol(w[2]), len(near)))
    else:
        rows.append((w[2], w[3], 0, np.nan, np.nan, np.nan, 0, False, 0))
R = np.array(rows, dtype=float)
has = R[:, 2] > 0
print("wanted with a candidate in tol: %d / %d; returned-matched among them %d" % (has.sum(), len(R), int(R[has, 7].sum())))
print("wanted with NO candidate:", (~has).sum(), "their true eq quantiles", np.percentile(R[~has, 0], [10, 50, 90]).round(1) if (~has).any() else "")
print("wanted with candidate but not returned: ", int((has & (R[:, 7] == 0)).sum()))
# size bias: est eq vs true eq for those with candidate
h = R[has]
for a, b in [(lo, lo * 1.3), (lo * 1.3, lo * 1.7), (lo * 1.7, hi)]:
    s = h[(h[:, 0] >= a) & (h[:, 0] < b)]
    if len(s):
        print("true eq %.0f-%.0f: n %d est eq median %.1f IQR %.1f..%.1f  frac returned %.2f  weak %.2f  |z| median %.1f" % (
            a, b, len(s), np.nanmedian(s[:, 3]), np.nanpercentile(s[:, 3], 25), np.nanpercentile(s[:, 3], 75), s[:, 7].mean(), s[:, 6].mean(), np.nanmedian(-s[:, 5])))
# why not returned: eq outside window, aspect outside, weak
nr = h[h[:, 7] == 0]
print("not returned: est eq < lo: %d, > hi: %d, in window %d; weak %d; aspect>1.25*ahi %d" % (
    (nr[:, 3] < lo).sum(), (nr[:, 3] > hi).sum(), ((nr[:, 3] >= lo) & (nr[:, 3] <= hi)).sum(), nr[:, 6].sum(), (nr[:, 4] > 1.25 * ahi).sum()))
# returned but not matched: what are they?
fp = []
for p in P:
    dist = np.hypot(T[:, 0] - p[0], T[:, 1] - p[1])
    j = int(np.argmin(dist))
    t = T[j]
    good = np.any((np.hypot(W[:, 0] - p[0], W[:, 1] - p[1]) <= tol(W[:, 2])))
    if not good:
        fp.append((t[2], t[3], dist[j], dist[j] <= tol(t[2])))
fp = np.array(fp)
print("false positives:", len(fp), " nearest true particle within its tol: %d; of those true eq<lo %d, eq>hi %d, aspect>ahi %d, in range %d" % (
    fp[:, 3].sum(), ((fp[:, 3] > 0) & (fp[:, 0] < lo)).sum(), ((fp[:, 3] > 0) & (fp[:, 0] > hi)).sum(),
    ((fp[:, 3] > 0) & (fp[:, 1] > ahi)).sum(), ((fp[:, 3] > 0) & (fp[:, 0] >= lo) & (fp[:, 0] <= hi) & (fp[:, 1] <= ahi)).sum()))
print("   no true particle at all within 0.5*eq+5: %d" % ((fp[:, 3] == 0).sum()))
print("   FP true-eq quantiles (those near a particle):", np.percentile(fp[fp[:, 3] > 0][:, 0], [10, 25, 50, 75, 90]).round(1))
# duplicates: returned pairs closer than tol to the same wanted particle
cnt = {}
for p in P:
    dd = np.hypot(W[:, 0] - p[0], W[:, 1] - p[1])
    j = int(np.argmin(dd))
    if dd[j] <= tol(W[j, 2]):
        cnt[j] = cnt.get(j, 0) + 1
print("returned positions hitting an already hit wanted particle:", sum(v - 1 for v in cnt.values()))
# est eq vs true eq overall for returned
sel_eq = []
for p in P:
    dist = np.hypot(C[:, ix["x"]] - p[0], C[:, ix["y"]] - p[1])
    j = int(np.argmin(dist))
    sel_eq.append((C[j, ix["eq"]], C[j, ix["n_good_views"]], C[j, ix["z"]]))
sel_eq = np.array(sel_eq)
print("returned n_good_views dist", np.bincount(sel_eq[:, 1].astype(int)))
