"""j3: offline F1 of the rod window with an edge-localisation tolerance t (px) on d and L, from the j2 pickles."""
import sys, math, pickle
import numpy as np

LAB = "results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
PXN = 2.936


def f1(pos, T, size, asp):
    ps = [p for p in T if size[0] <= p["eqd"] <= size[1] and asp[0] <= (p["size"]["L"] / p["size"]["d"] if "L" in p["size"] else 1.0) <= asp[1]]
    used = set(); tp = 0
    for X, Y in pos:
        for i, p in enumerate(ps):
            if i in used:
                continue
            if math.hypot(p["x"] - X, p["y"] - Y) <= 0.5 * p["eqd"] + 5:
                used.add(i); tp += 1; break
    P = tp / len(pos) if pos else 0.0; R = tp / len(ps) if ps else 1.0
    return len(ps), len(pos), tp, (2 * P * R / (P + R) if P + R else 0.0)


for seed in [int(a) for a in sys.argv[1:]]:
    D = pickle.load(open(LAB + "j2_%d.pkl" % seed, "rb"))
    size = D["params"]["size_nm"]; asp = D["params"]["aspect"]
    det = np.array(D["det"])
    print("seed", seed, size, asp, "candidates", len(det))
    for t_px in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
        for mode in ("both", "lower_only"):
            pos = []
            for row in det:
                X, Y, eqd, a = row[:4]
                d = eqd / (1.5 * a) ** (1 / 3); L = a * d
                t = t_px * PXN
                d_lo, d_hi = max(d - t, 1.0), d + t
                L_lo, L_hi = max(L - t, d_lo), L + t
                if mode == "lower_only":
                    # a projected rod is never longer than it is: only the lower bound is relaxed for L; d keeps +-t
                    L_hi = L
                eq_lo = (1.5 * d_lo ** 2 * L_lo) ** (1 / 3); eq_hi = (1.5 * d_hi ** 2 * L_hi) ** (1 / 3)
                a_lo, a_hi = L_lo / d_hi, L_hi / d_lo
                if eq_hi < size[0] or eq_lo > size[1] or a_hi < asp[0] or a_lo > asp[1]:
                    continue
                pos.append((X, Y))
            nt, nf, tp, f = f1(pos, D["T"], size, asp)
            print("  t=%.2f px %-10s true %d found %d matched %d F1 %.3f" % (t_px, mode, nt, nf, tp, f))
