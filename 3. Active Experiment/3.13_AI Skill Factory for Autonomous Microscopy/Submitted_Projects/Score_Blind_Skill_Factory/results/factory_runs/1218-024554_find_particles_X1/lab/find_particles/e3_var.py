import pickle, sys, math
import numpy as np
sys.path.insert(0, "results/factory_runs/1218-024554_find_particles_X1/lab/find_particles")
from e2_rods import detect

LAB = "results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"


def run(seed, df, k, half, tol_rel, lcorr, min_proj_asp, a_slack):
    D = pickle.load(open(LAB + "e1_%d.pkl" % seed, "rb"))
    cx, cy = D["centre"]; ox, oy = D["off"]; X0, Y0 = cx + ox, cy + oy
    px = D["px"] * 1e9; n = 1024; c = (n - 1) / 2
    A = np.array([[0.99410, 0.10848], [-0.10848, 0.99410]]) * px
    dets = detect(D["imgs"][df], px, k=k, half=half)
    lo, hi = D["params"]["size_nm"]; a0, a1 = D["params"]["aspect"]
    want = []
    for p in D["ps"]:
        pr, pc = np.linalg.solve(A, np.array([p["x_nm"] - X0, p["y_nm"] - Y0])); pr += c; pc += c
        if 20 < pr < n - 20 and 20 < pc < n - 20:
            s = p["size_nm"]; asp = s["L"] / s["d"] if "L" in s else 1.0
            if lo <= p["equivalent_diameter_nm"] <= hi and a0 <= asp <= a1:
                want.append((pr, pc, p["equivalent_diameter_nm"]))
    sel = []
    for q in dets:
        Lp, W = q[2], q[3]
        if Lp / max(W, 1e-6) < min_proj_asp:
            continue
        d = W / 0.866
        L = max(Lp * lcorr, Lp)
        eqd = (1.5 * d * d * L) ** (1 / 3)
        asp = L / d
        if lo * (1 - tol_rel) <= eqd <= hi * (1 + tol_rel) and a0 / a_slack <= asp <= a1 * a_slack:
            sel.append(q)
    used = set(); tp = 0
    for q in sel:
        for i, t in enumerate(want):
            if i not in used and math.hypot(t[0] - q[0], t[1] - q[1]) * px <= 0.5 * t[2] + 5:
                used.add(i); tp += 1; break
    P = tp / len(sel) if sel else 0; R = tp / len(want) if want else 1
    return len(want), len(sel), tp, 2 * P * R / (P + R + 1e-9)


if __name__ == "__main__":
    for df in (0.0, -3.0):
        for (k, half) in ((4.0, 0.15), (3.0, 0.15)):
            for (tol, lc, mpa, asl) in ((0.0, 1.0, 2.0, 1.0), (0.0, 4 / math.pi, 2.0, 1.0), (0.15, 4 / math.pi, 2.0, 1.0),
                                        (0.15, 4 / math.pi, 1.5, 1.0), (0.15, 4 / math.pi, 2.0, 1.25), (0.15, 1.3, 2.0, 1.25)):
                r = [run(s, df, k, half, tol, lc, mpa, asl) for s in (269, 411)]
                print("df %+.1f k %.1f half %.2f tol %.2f lcorr %.2f minasp %.1f aslack %.2f :" % (df, k, half, tol, lc, mpa, asl),
                      " | ".join("want %d sel %d tp %d F1 %.2f" % x for x in r))
