"""g1: offline diagnosis on the saved single tiles (f1_<seed>.pkl): try0 detector + classifier vs truth, per defocus."""
import pickle, sys, math, importlib.util
import numpy as np

LAB = "results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
spec = importlib.util.spec_from_file_location("s0", "results/factory_runs/1218-024554_find_particles_X1/loop3/find_particles/try0/skill.py")
s0 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s0)

seed = int(sys.argv[1])
size_q = (10, 30) if seed != 141 else (40, 120)
D = pickle.load(open(LAB + "f1_%d.pkl" % seed, "rb"))
cx, cy = D["centre"]; ox, oy = D["off"]; X0, Y0 = cx + ox, cy + oy
px = D["px"] * 1e9; n = 1024; c = (n - 1) / 2
A = np.array([[0.99410, 0.10848], [-0.10848, 0.99410]]) * px
P = []
for p in D["ps"]:
    pr, pc = np.linalg.solve(A, np.array([p["x_nm"] - X0, p["y_nm"] - Y0])); pr += c; pc += c
    if 12 < pr < n - 12 and 12 < pc < n - 12:
        s = p["size_nm"]; asp = (s["L"] / s["d"]) if "L" in s else 1.0
        P.append((pr, pc, p["equivalent_diameter_nm"], asp, p["shape"], p["material"]))
print("seed", seed, "true in tile", len(P))
wanted = [q for q in P if size_q[0] <= q[2] <= size_q[1] and 1.0 <= q[3] <= 1.6]
print("wanted in tile", len(wanted))
for df in (-4.0, -3.0, -2.0, -1.5, -1.0, 0.0, 1.0, 2.0, 3.0):
    x = s0._prep(D["imgs"][df])
    dets = s0._detect(x, D["px"])
    out = []
    for d in dets:
        ca = s0._classify(*d[2:])
        if ca is None: continue
        if min(d[0], d[1], n - 1 - d[0], n - 1 - d[1]) < 10: continue
        out.append((d[0], d[1], ca[0], ca[1]))
    sel = [o for o in out if size_q[0] <= o[2] <= size_q[1] and 1.0 <= o[3] <= 1.6]
    # match
    used = set(); m = 0
    for q in wanted:
        best = None
        for k, o in enumerate(sel):
            if k in used: continue
            dd = math.hypot(o[0] - q[0], o[1] - q[1]) * px
            if dd <= 0.5 * q[2] + 5 and (best is None or dd < best[0]):
                best = (dd, k)
        if best: used.add(best[1]); m += 1
    # detections that match ANY true particle (position only)
    anym = 0
    for o in out:
        if any(math.hypot(o[0] - q[0], o[1] - q[1]) * px <= 0.5 * q[2] + 5 for q in P):
            anym += 1
    f = len(sel); t = len(wanted)
    P_ = m / max(f, 1); R_ = m / max(t, 1)
    print("df %+.1f true %+7.0f: det %4d classified %4d (any-true %3d) sel %3d matched %3d  P %.2f R %.2f F1 %.2f" % (
        df, D["true_df"][df], len(dets), len(out), anym, f, m, P_, R_, 2 * P_ * R_ / max(P_ + R_, 1e-9)))
