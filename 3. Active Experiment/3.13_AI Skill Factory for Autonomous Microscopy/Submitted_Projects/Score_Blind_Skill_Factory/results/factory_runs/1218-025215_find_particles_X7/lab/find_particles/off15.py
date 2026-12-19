import json, sys
import numpy as np
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
seed = int(sys.argv[1])
d = json.load(open(LAB + "exp8_s%d.json" % seed))
T = np.array(d["T"]); C = np.array(d["C"]); F = np.array(d["F"])
lo = float(sys.argv[2]); hi = float(sys.argv[3])
dist = np.hypot(C[:, None, 0] - T[None, :, 0], C[:, None, 1] - T[None, :, 1])
tol = 0.5 * T[None, :, 2] + 5
hit = (dist <= tol).any(1)
print("candidates", len(C), "hit wanted", int(hit.sum()))
print("by z bin (candidate z, eq, aspect): n, hit")
for a, b in ((-1e9, -12), (-12, -8), (-8, -6), (-6, -5), (-5, -4.2)):
    mk = (C[:, 4] >= a) & (C[:, 4] < b)
    print("  z", a, b, "n", int(mk.sum()), "hit", int(hit[mk].sum()))
print("by eq bin")
for a, b in ((0, 30), (30, 36), (36, 44), (44, 60), (60, 90), (90, 130), (130, 1e9)):
    mk = (C[:, 2] >= a) & (C[:, 2] < b)
    print("  eq", a, b, "n", int(mk.sum()), "hit", int(hit[mk].sum()))
print("by aspect bin")
for a, b in ((0, 1.2), (1.2, 1.6), (1.6, 2.0), (2.0, 3), (3, 99)):
    mk = (C[:, 3] >= a) & (C[:, 3] < b)
    print("  asp", a, b, "n", int(mk.sum()), "hit", int(hit[mk].sum()))
# true particles: distribution of sizes of those found vs not
found_t = (dist <= tol).any(0)
print("true found", int(found_t.sum()), "of", len(T))
for a, b in ((40, 50), (50, 60), (60, 80), (80, 120)):
    mk = (T[:, 2] >= a) & (T[:, 2] < b)
    print("  true d", a, b, "n", int(mk.sum()), "found", int(found_t[mk].sum()))
