"""Offline detection study on recorded tiles (true tile centres used ONLY to isolate detection from stitching)."""
import importlib.util, math, sys, time
import numpy as np
from factory.twin import bench

LAB = "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles/"
SK = "results/factory_runs/1218-031134_find_particles_X10/loop2/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_try3", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
A = np.array([[0.1086, 0.9941], [0.9941, -0.1086]])
mod.SMOOTH_FRAC = float(sys.argv[6]); mod.ROD_FRAC = 0.3; mod.SEED_K = float(sys.argv[7]); mod.S_CAP = float(sys.argv[8])
seed = int(sys.argv[1])
size = (float(sys.argv[2]), float(sys.argv[3]))
asp = (float(sys.argv[4]), float(sys.argv[5]))
z = np.load(LAB + "t3rec_seed%d.npz" % seed)
imgs, pix, cen_t, off, c0 = z["imgs"], z["pix"], z["centres"], z["offset"], z["centre"]
cx0, cy0 = c0 + off
allp = sk._particles("MgO_Au_ZnO_powder", cx0 - 3000, cy0 - 3000, cx0 + 3000, cy0 + 3000)
want = [p for p in allp if size[0] <= p["equivalent_diameter_nm"] <= size[1] and asp[0] <= sk._aspect(p) <= asp[1]]
print("seed", seed, "all", len(allp), "wanted", len(want), "pix", pix[0])
T = np.array([[p["x_nm"], p["y_nm"]] for p in allp])
TE = np.array([p["equivalent_diameter_nm"] for p in allp])
dets = []
t0 = time.time()
n = imgs.shape[1]
cc = (n - 1) / 2
for k in range(len(imgs)):
    ds, s_px = mod._detect(imgs[k].astype(float), float(pix[k]), max(size[0] * 0.8, 3.0))
    for o in ds:
        q = np.array([o["x"] - cc, o["y"] - cc])
        o["pos"] = cen_t[k] + pix[k] * (A @ q)
        o["s_px"] = s_px
        o["eqd"], o["asp"] = mod._size(o, float(pix[k]), s_px)
        o["tile"] = k
        dets.append(o)
print("detect time", round(time.time() - t0, 1), "n dets", len(dets))
# nearest truth for each det
D = np.array([o["pos"] for o in dets])
dist = np.array([np.min(np.hypot(T[:, 0] - d[0], T[:, 1] - d[1])) for d in D])
j = np.array([np.argmin(np.hypot(T[:, 0] - d[0], T[:, 1] - d[1])) for d in D])
print("det->nearest true dist pct10/50/90", np.percentile(dist, [10, 50, 90]).round(1))
ok = dist <= 0.5 * TE[j] + 5
print("dets matching any true particle:", ok.sum(), "of", len(dets))
# recall of wanted by any det (position only)
W = np.array([[p["x_nm"], p["y_nm"]] for p in want])
WE = np.array([p["equivalent_diameter_nm"] for p in want])
hit = np.array([np.min(np.hypot(D[:, 0] - w[0], D[:, 1] - w[1])) <= 0.5 * e + 5 for w, e in zip(W, WE)])
print("wanted detected (any size filter):", hit.sum(), "of", len(W))
# sizes of matched dets vs truth
for lo_f, hi_f in ((0.9, 1.1), (0.75, 1.1), (0.65, 1.1)):
    sel = [o for o in dets if lo_f * size[0] <= o["eqd"] <= hi_f * size[1] and asp[0] * 0.7 <= o["asp"] <= asp[1] * 1.3 and o["edge"] > 1]
    P = np.array([o["pos"] for o in sel]) if sel else np.zeros((0, 2))
    used = set(); tp = 0
    for p in P:
        for i, w in enumerate(want):
            if i not in used and math.hypot(w["x_nm"] - p[0], w["y_nm"] - p[1]) <= 0.5 * w["equivalent_diameter_nm"] + 5:
                used.add(i); tp += 1; break
    print("filter", lo_f, hi_f, "returned (no dedupe)", len(sel), "tp", tp)
# size bias: matched dets, eqd measured / true
rat, asr = [], []
for o, d, jj, okk in zip(dets, dist, j, ok):
    if okk and o["edge"] > 1:
        rat.append(o["eqd"] / TE[jj])
        p = allp[jj]
        asr.append((o["asp"], sk._aspect(p), p["population"], o["eqd"], TE[jj], o["area"], o["depth"]))
rat = np.array(rat)
print("matched eqd ratio pct10/50/90", np.percentile(rat, [10, 50, 90]).round(2), "n", len(rat))
import collections
pops = collections.Counter(a[2] for a in asr)
print(pops)
for pop in pops:
    r = np.array([a[3] / a[4] for a in asr if a[2] == pop]); a_ = np.array([a[0] for a in asr if a[2] == pop])
    print(pop, "eqd ratio pct10/50/90", np.percentile(r, [10, 50, 90]).round(2), "meas aspect pct10/50/90", np.percentile(a_, [10, 50, 90]).round(2))
# false-positive characterisation
fp = [(o["eqd"], o["asp"], o["depth"], o["area"]) for o, okk in zip(dets, ok) if not okk and o["edge"] > 1]
fp = np.array(fp)
print("unmatched dets", len(fp), "eqd pct", np.percentile(fp[:, 0], [10, 50, 90]).round(1), "asp pct", np.percentile(fp[:, 1], [10, 50, 90]).round(2),
      "depth pct", np.percentile(fp[:, 2], [10, 50, 90]).round(1), "area pct", np.percentile(fp[:, 3], [10, 50, 90]).round(1))
tpd = np.array([(o["eqd"], o["asp"], o["depth"], o["area"]) for o, okk in zip(dets, ok) if okk and o["edge"] > 1])
print("matched dets", len(tpd), "depth pct", np.percentile(tpd[:, 2], [10, 50, 90]).round(1), "area pct", np.percentile(tpd[:, 3], [10, 50, 90]).round(1))
