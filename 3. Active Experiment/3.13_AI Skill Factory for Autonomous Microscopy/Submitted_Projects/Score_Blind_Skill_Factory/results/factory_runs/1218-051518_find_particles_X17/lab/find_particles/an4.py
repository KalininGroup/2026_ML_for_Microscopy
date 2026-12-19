import pickle, math
import numpy as np
LAB = "results/factory_runs/1218-051518_find_particles_X17/lab/find_particles/"
out = pickle.load(open(LAB + "exp1_430_440_226_407.pkl", "rb"))
PX = 2.936
o = out[226]
P = o["params"]; lo, hi = P["size_nm"]; a_lo, a_hi = P["aspect"]
ps = o["particles"]; det = o["det"]; ox, oy = o["ox"], o["oy"]
x, y, eqd, a, de, area, l, w, fill, depth = det.T
dx = x + ox; dy = y + oy
tx = np.array([p["x"] for p in ps]); ty = np.array([p["y"] for p in ps])
rod = np.array(["L" in p["size"] for p in ps]); D = np.array([p["D"] for p in ps])
FS = math.sqrt(3) / 2
elong = (a >= 1.8) & (fill >= 0.55) & (w / PX >= 2.0)
Dm = np.where(elong, (1.5 * w ** 2 * (l / FS)) ** (1 / 3), eqd)
Am = np.where(elong, l / FS / w, a)
cand = elong & (Dm >= lo) & (Dm <= hi) & (Am >= a_lo / 1.2)
print("candidates", cand.sum())
cls = []
for i in np.nonzero(cand)[0]:
    r = np.hypot(tx - dx[i], ty - dy[i]); j = int(np.argmin(r))
    if r[j] > 0.5 * D[j] + 5:
        cls.append("none")
    elif rod[j] and lo <= D[j] <= hi:
        cls.append("wantedrod")
    elif rod[j]:
        cls.append("otherrod")
    else:
        cls.append("compact")
cls = np.array(cls)
idx = np.nonzero(cand)[0]
for c in ("wantedrod", "otherrod", "compact", "none"):
    s = idx[cls == c]
    if len(s) == 0: continue
    print("%-9s n=%3d" % (c, len(s)))
    for name, v in (("depth(sig)", depth), ("w nm", w), ("l nm", l), ("fill", fill), ("Dm", Dm), ("Am", Am), ("area nm2", area), ("w px", w / PX)):
        print("     %-10s q10 %.2f q50 %.2f q90 %.2f" % (name, *np.percentile(v[s], [10, 50, 90])))
