"""Offline: re-run the detection part of a skill module on the stored tiles of a seed (l4_seed<seed>.pkl, tiles made by
the loop3/try1 skill) and classify every return by the truth (analysis only).
usage: l5_off.py <seed> [skill path]"""
import pickle, math, sys, collections, importlib.util
import numpy as np
LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
seed = int(sys.argv[1])
SK = sys.argv[2] if len(sys.argv) > 2 else "results/factory_runs/1218-030747_find_particles_X9/loop3/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("cand", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
D = pickle.load(open(LAB + "l4_seed%d.pkl" % seed, "rb"))
P = D["P"]; out = D["out"]; prm = D["params"]; lg = out["log"]
lo, hi = prm["size_nm"]; a0, a1 = prm["aspect"]
asp = (a0, a1)
ntile = lg["tiles"]
imgs = D["imgs"][-ntile:]
cen = np.array(lg["tile_centres_rel_nm"], float)
x0, y0 = D["truth"]["centre_nm"]
A = np.array(lg["axis_matrix_A"], float)
T = np.array([[p["x"], p["y"], p["d"], p["asp"]] for p in P])
want = (T[:, 2] >= lo) & (T[:, 2] <= hi) & (T[:, 3] >= a0) & (T[:, 3] <= a1)
print("seed", seed, "params", prm, "tiles", ntile, "wanted", int(want.sum()), "A", A.tolist())


def pipeline(drop=True, **kw):
    dets = []
    st = {}
    for ti, (img, px) in enumerate(imgs):
        fl = mod._flat(img.astype(float), px)
        stats = {}
        dk = mod._detect(img.astype(float), px, lo, hi, asp, stats, flat=fl)
        if drop and asp[0] >= 2.0 and dk:
            dk, nd = mod._drop_needles_in_big_objects(dk, fl, px, hi)
        n_ = img.shape[0]
        c = np.array([x0, y0]) + cen[ti]
        for (cx, cy, deq, ae, edge) in dk:
            dvec = np.array([(cx - (n_ - 1) / 2.0) * px, (cy - (n_ - 1) / 2.0) * px])
            Pp = c + A.T @ dvec
            dets.append((Pp[0], Pp[1], deq, ae, edge))
    dets.sort(key=lambda t_: -t_[4])
    keep = []
    for (x, y, deq, ae, edge) in dets:
        if abs(x - x0) > 3000 or abs(y - y0) > 3000:
            continue
        if any(math.hypot(x - xk, y - yk) < 0.5 * max(deq, dk_) + 4.0 for (xk, yk, dk_, _, _) in keep):
            continue
        keep.append((x, y, deq, ae, edge))
    return keep


def classify(keep):
    used = set(); cls = []
    for (x, y, deq, ae, edge) in keep:
        dd = np.hypot(T[:, 0] - x, T[:, 1] - y)
        tol = 0.5 * T[:, 2] + 5
        ok = [j for j in np.where((dd <= tol) & want)[0] if j not in used]
        if ok:
            j = min(ok, key=lambda j: dd[j]); used.add(j); cls.append(("match", j)); continue
        near = np.where(dd <= tol)[0]
        if len(near):
            cls.append(("other", min(near, key=lambda j: dd[j])))
        else:
            cls.append(("none", int(np.argmin(dd))))
    return cls


def f1(keep, cls):
    m = sum(1 for c, _ in cls if c == "match")
    pr = m / max(len(keep), 1); rc = m / max(int(want.sum()), 1)
    return m, pr, rc, 2 * pr * rc / max(pr + rc, 1e-9)


if __name__ == "__main__":
    keep = pipeline()
    cls = classify(keep)
    m, pr, rc, f = f1(keep, cls)
    print("returned", len(keep), "matched", m, "P %.3f R %.3f F1 %.3f" % (pr, rc, f))
    cnt = collections.Counter(c for c, _ in cls); print(cnt)
    oth = collections.Counter()
    for c, j in cls:
        if c == "other":
            p = P[j]
            dbin = "d<%d" % lo if T[j, 2] < lo else ("d>%d" % hi if T[j, 2] > hi else "d in")
            abin = "asp<%.1f" % a0 if T[j, 3] < a0 else ("asp>%.1f" % a1 if T[j, 3] > a1 else "asp in")
            oth[(p["shape"], dbin, abin)] += 1
    for k, v in sorted(oth.items(), key=lambda kv: -kv[1]):
        print("  other:", k, v)
    # 'none' : distance to the nearest true particle
    dn = [np.hypot(T[j, 0] - k[0], T[j, 1] - k[1]) for (c, j), k in zip(cls, keep) if c == "none"]
    if dn:
        print("none: n", len(dn), "dist to nearest particle pctl 10/25/50/75/90", np.percentile(dn, [10, 25, 50, 75, 90]).round(0))
    # properties of returns by class
    for name in ("match", "other", "none"):
        sel = [k for (c, _), k in zip(cls, keep) if c == name]
        if sel:
            a = np.array([[k[2], k[3]] for k in sel])
            print(name, "deq pctl 10/50/90", np.percentile(a[:, 0], [10, 50, 90]).round(1), "asp pctl 10/50/90", np.percentile(a[:, 1], [10, 50, 90]).round(1))
    # wanted particles missed: their true d and asp
    mm = set(j for c, j in cls if c == "match")
    miss = [i for i in np.where(want)[0] if i not in mm]
    print("missed", len(miss), "d pctl", np.percentile(T[miss, 2], [10, 50, 90]).round(1), "asp pctl", np.percentile(T[miss, 3], [10, 50, 90]).round(1))
