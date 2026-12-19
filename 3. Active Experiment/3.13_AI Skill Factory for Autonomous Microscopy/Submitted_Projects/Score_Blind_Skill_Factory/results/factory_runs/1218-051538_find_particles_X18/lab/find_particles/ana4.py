import importlib.util
import pickle
import numpy as np

LAB = "<repo>/results/factory_runs/1218-051538_find_particles_X18/lab/find_particles/"
SK = "<repo>/results/factory_runs/1218-051538_find_particles_X18/loop1/find_particles/try0/skill.py"
spec = importlib.util.spec_from_file_location("skill0", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

o = pickle.load(open(LAB + "exp2.pkl", "rb"))[311]
T = np.load(LAB + "tiles2_311.npy")
ij = o["tiles"]
print(ij)
idx = {t: k for k, t in enumerate(ij)}
eqs = []
for k, t in enumerate(ij):
    i, j = t
    for nb in ((i + 1, j), (i, j + 1), (i + 1, j + 1), (i + 1, j - 1)):
        if nb in idx:
            s, pk, ncc = mod._shift(T[k], T[idx[nb][0]] if False else T[idx[nb]])
            eqs.append((k, idx[nb], -s, ncc, pk))
            print(t, nb, "shift(row,col)=%.2f,%.2f" % (s[0], s[1]), "pk %.1f ncc %.2f" % (pk, ncc))
N = len(ij)
A = np.zeros((len(eqs) * 2 + 2, N * 2)); b = np.zeros(len(eqs) * 2 + 2)
for e, (k, l, s, wt, pk) in enumerate(eqs):
    for c in range(2):
        A[2 * e + c, 2 * l + c] = wt; A[2 * e + c, 2 * k + c] = -wt; b[2 * e + c] = wt * s[c]
A[-2, 0] = 1; A[-1, 1] = 1
off, *_ = np.linalg.lstsq(A, b, rcond=None)
r = A @ off - b
print("LS residual per eq (px, row/col):")
for e, (k, l, s, wt, pk) in enumerate(eqs):
    print(ij[k], ij[l], "res %.2f %.2f" % (r[2 * e] / wt, r[2 * e + 1] / wt), "ncc %.2f" % wt)
