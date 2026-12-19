import numpy as np, importlib.util
spec = importlib.util.spec_from_file_location("s", "<repo>/results/factory_runs/1218-022232_find_particles_A/loop3/find_particles/try1/skill.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
LAB = "<repo>/results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
d = np.load(LAB + "e10_d.npy"); T = np.load(LAB + "e10_T.npy"); c = np.load(LAB + "e10_c.npy")
px = 3.4904
g = S._prep(d)
th = np.radians(-6)
A = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
q = ((T[:, :2] - c)[:, ::-1] / px) @ A.T + 1024
size = [20.0, 60.0]
inr = (T[:, 2] >= 20) & (T[:, 2] <= 60) & (np.abs(q - 1024).max(1) < 3000 / px)
Tin = q[inr]; ted = T[inr, 2]
print("true in range", inr.sum())
S.DET_SIGMA = 3.5
bl, raw = S._detect(g, px, size, [1, 1.6])
B = np.array(bl)
inbox = np.abs(B[:, :2] - 1024).max(1) < 3000 / px
B = B[inbox]
def f1(sel):
    used = set(); tp = 0
    for b in B[sel]:
        dd = np.hypot(Tin[:, 0] - b[0], Tin[:, 1] - b[1])
        for j in np.argsort(dd)[:3]:
            if j not in used and dd[j] <= (0.5 * ted[j] + 5) / px:
                used.add(j); tp += 1; break
    n = sel.sum(); p = tp / max(n, 1); r = tp / len(ted)
    return n, tp, round(p, 2), round(r, 2), round(2 * p * r / max(p + r, 1e-9), 2)
print("all", f1(np.ones(len(B), bool)))
for lo_f in (0.3, 0.4, 0.5, 0.7, 1.0):
    for hi_f in (0.7, 1.0, 1.5):
        for aspmax in (1.9, 3.0, 99):
            sel = (B[:, 2] >= lo_f * 20) & (B[:, 2] <= hi_f * 60) & (B[:, 3] <= aspmax)
            print(lo_f, hi_f, aspmax, f1(sel))
