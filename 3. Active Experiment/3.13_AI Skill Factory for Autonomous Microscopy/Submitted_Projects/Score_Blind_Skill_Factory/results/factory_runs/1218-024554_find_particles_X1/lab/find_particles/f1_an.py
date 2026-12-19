"""f1 analysis: apparent size (area-equivalent diameter of the fringe-closed blob) vs true diameter, per defocus."""
import pickle, sys, math, importlib.util
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = "results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
spec = importlib.util.spec_from_file_location("s0", "results/factory_runs/1218-024554_find_particles_X1/loop3/find_particles/try0/skill.py")
s0 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s0)

seed = int(sys.argv[1])
D = pickle.load(open(LAB + "f1_%d.pkl" % seed, "rb"))
cx, cy = D["centre"]; ox, oy = D["off"]; X0, Y0 = cx + ox, cy + oy
px = D["px"] * 1e9; n = 1024; c = (n - 1) / 2
A = np.array([[0.99410, 0.10848], [-0.10848, 0.99410]]) * px
P = []
for p in D["ps"]:
    pr, pc = np.linalg.solve(A, np.array([p["x_nm"] - X0, p["y_nm"] - Y0])); pr += c; pc += c
    if 20 < pr < n - 20 and 20 < pc < n - 20:
        s = p["size_nm"]; asp = s["L"] / s["d"] if "L" in s else 1.0
        P.append((pr, pc, p["equivalent_diameter_nm"], asp, str(p.get("shape", p.get("kind", "?")))))
print("seed", seed, "particles in tile", len(P), "px", px)
print(D["ps"][0])
dfs = sorted(D["imgs"])
fig, axs = plt.subplots(2, 4, figsize=(20, 10))
for k, df in enumerate((-3.0, -1.5, -1.0, 0.0, 1.0, 2.0, 3.0)):
    ax = axs.flat[k]
    ax.imshow(D["imgs"][df][300:560, 300:560], cmap="gray"); ax.set_title("rel %.1f true %.0f" % (df, D["true_df"][df]))
    for p in P:
        if 300 <= p[0] < 560 and 300 <= p[1] < 560:
            ax.add_patch(plt.Circle((p[1] - 300, p[0] - 300), 0.5 * p[2] / px, fill=False, color="lime", lw=0.7))
plt.savefig(LAB + "f1_%d_crops.png" % seed, dpi=70)
Pa = np.array([[p[0], p[1], p[2], p[3]] for p in P])
for df in dfs:
    x = s0._prep(D["imgs"][df])
    dets = s0._detect(x, D["px"])
    dd = np.array([[d[0], d[1], d[2], d[3], d[4], d[5]] for d in dets]) if dets else np.zeros((0, 6))
    rat = []; rat_round = []
    for q in Pa:
        if len(dd) == 0:
            break
        dist = np.hypot(dd[:, 0] - q[0], dd[:, 1] - q[1]) * px
        j = np.argmin(dist)
        if dist[j] <= 0.5 * q[2] + 5 and q[3] < 1.6:
            rat.append((q[2], dd[j, 2]))
    rat = np.array(rat)
    if len(rat):
        r = rat[:, 1] / rat[:, 0]
        # regress apparent dA vs true D
        co = np.polyfit(rat[:, 0], rat[:, 1], 1)
        print("rel %+.1f true %+7.1f ndet %4d matched round %3d  median dA/D %.2f  p10 %.2f p90 %.2f  fit dA = %.2f D + %.1f" % (
            df, D["true_df"][df], len(dd), len(rat), np.median(r), np.percentile(r, 10), np.percentile(r, 90), co[0], co[1]))
    else:
        print("rel %+.1f ndet %d none matched" % (df, len(dd)))
