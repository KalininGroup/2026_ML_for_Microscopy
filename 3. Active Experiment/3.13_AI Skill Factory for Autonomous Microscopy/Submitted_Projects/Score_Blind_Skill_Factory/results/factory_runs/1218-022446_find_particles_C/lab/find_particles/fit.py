import numpy as np
R = np.load("<repo>/results/factory_runs/1218-022446_find_particles_C/lab/find_particles/rows.npy")
rod = R[(R[:, 1] == 2) & (R[:, 3] >= 2.5) & (R[:, 8] < 300)]
print(len(rod), "rods")
L, W, dA, te, ta = rod[:, 8], rod[:, 9], rod[:, 7], rod[:, 2], rod[:, 3]
cur = rod[:, 4]
print("current eqd/true: mean %.3f std %.3f" % ((cur/te).mean(), (cur/te).std()))
for name, X in [("logL,logW", np.c_[np.log(L), np.log(W)]), ("logL,logW,logdA", np.c_[np.log(L), np.log(W), np.log(dA)]),
                ("logW,logdA", np.c_[np.log(W), np.log(dA)])]:
    A = np.c_[X, np.ones(len(X))]
    c, *_ = np.linalg.lstsq(A, np.log(te), rcond=None)
    res = np.log(te) - A @ c
    print(name, c, "rms log err", res.std())
print("rms log err current", np.log(te/cur).std(), "with offset", np.log(te/cur).std())
# true width d = eqd/(1.5*asp)^(1/3) ; true L = d*asp
d = te / (1.5 * ta) ** (1/3); Lt = d * ta
for nm, X, y in [("W->d", W, d), ("L->Lt", L, Lt)]:
    A = np.c_[X, np.ones(len(X))]; c, *_ = np.linalg.lstsq(A, y, rcond=None)
    print(nm, c, "rms", (y - A @ c).std(), "y std", y.std())
# aspect info
print("true asp range", ta.min(), ta.max())
