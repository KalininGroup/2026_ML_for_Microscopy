import pickle, sys, importlib.util
import numpy as np
ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", ROOT + "loop1/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def align(d, r, ds):
    tr = np.array([[p["x"], p["y"]] for p in d["particles"]])
    cen = np.array(r["stage"])
    v = np.array([[(o["x"] - 511.5) * r["pix"], (o["y"] - 511.5) * r["pix"]] for o in ds])
    big = np.argsort([-o["area"] for o in ds])[:60]
    best = (0, None)
    sel = np.all(np.abs(tr - cen) < 2600, axis=1)
    T = tr[sel]
    for mir in (-1,):
        for th in np.arange(80, 90, 0.5):
            t = np.deg2rad(th)
            M = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ np.diag([1, mir])
            w = v[big] @ M.T
            diffs = (T[None, :, :] - w[:, None, :]).reshape(-1, 2) - cen
            m = np.all(np.abs(diffs) < 500, axis=1)
            H, xe, ye = np.histogram2d(diffs[m, 0], diffs[m, 1], bins=[100, 100], range=[[-500, 500], [-500, 500]])
            k = H.max()
            if k > best[0]:
                a, b = np.unravel_index(H.argmax(), H.shape)
                best = (k, (M, cen + np.array([(xe[a] + xe[a + 1]) / 2, (ye[b] + ye[b + 1]) / 2])))
    M, c = best[1]
    for _ in range(4):                       # refine translation
        w = v @ M.T + c
        dd = tr[None, :, :] - w[:, None, :]
        dist = np.hypot(dd[..., 0], dd[..., 1])
        j = dist.argmin(axis=1)
        ok = dist[np.arange(len(v)), j] < 20
        if ok.sum() > 3:
            c = c + dd[np.arange(len(v)), j][ok].mean(axis=0)
    return M, c, best[0]


if __name__ == "__main__":
    seed = int(sys.argv[1])
    ti = int(sys.argv[2])
    d = pickle.load(open(LAB + "exp3_seed%d.pkl" % seed, "rb"))
    r = d["rec"][ti]
    ds, sig = mod._detect(r["data"].astype(float), r["pix"], 20.0)
    ds = [o for o in ds]
    M, c, votes = align(d, r, ds)
    print("votes", votes, "centre", np.round(c, 1), "stage", np.round(r["stage"], 1), "M", np.round(M, 3).tolist())
    tr = d["particles"]
    T = np.array([[p["x"], p["y"]] for p in tr])
    half = 511.5 * r["pix"] * 0.95
    inside = np.all(np.abs((T - c) @ M) < half, axis=1)       # M orthogonal: inverse = transpose, rows -> use (T-c)@M
    print("truth in tile", inside.sum(), "all detections", len(ds))
    used = set()
    rows = []
    for o in ds:
        w = np.array([(o["x"] - 511.5) * r["pix"], (o["y"] - 511.5) * r["pix"]]) @ M.T + c
        dist = np.hypot(*(T - w).T)
        j = int(dist.argmin())
        ok = dist[j] < 0.5 * tr[j]["eqd"] + 5
        eqd, asp = mod._eqd_aspect(o, r["pix"])
        rows.append((ok, o["depth"], o["area"], eqd, asp, tr[j]["eqd"] if ok else 0, tr[j]["asp"] if ok else 0, tr[j]["shape"] if ok else "-"))
        if ok:
            used.add(j)
    rows = np.array([(a, b, c_, d_, e_, f_, g_) for a, b, c_, d_, e_, f_, g_, h_ in rows], dtype=float)
    ok = rows[:, 0] > 0
    print("matched dets", ok.sum(), "false dets", (~ok).sum(), "truth in tile found", len(used))
    for name, col in (("depth", 1), ("area", 2), ("eqd", 3)):
        print(name, "true pct", np.percentile(rows[ok, col], [5, 25, 50, 75, 95]).round(3), "false pct", np.percentile(rows[~ok, col], [5, 25, 50, 75, 95, 99]).round(3))
    # truth particles in tile not found: sizes
    miss = [j for j in np.where(inside)[0] if j not in used]
    print("missed truth eqd", np.round(sorted([tr[j]["eqd"] for j in miss]), 0)[:40], [tr[j]["shape"] for j in miss][:10])
    found = sorted([tr[j]["eqd"] for j in used])
    print("found truth eqd", np.round(found, 0)[:40])
    # eqd / aspect accuracy for matched
    mm = rows[ok]
    print("eqd est/true median ratio", np.median(mm[:, 3] / mm[:, 5]).round(3), "aspect est pct for true rods", np.percentile(mm[mm[:, 6] > 2, 4], [10, 50, 90]).round(2) if (mm[:, 6] > 2).any() else None,
          "aspect est for round", np.percentile(mm[mm[:, 6] < 2, 4], [10, 50, 90]).round(2))
    pickle.dump(rows, open(LAB + "an3_rows_s%d_t%d.pkl" % (seed, ti), "wb"))
