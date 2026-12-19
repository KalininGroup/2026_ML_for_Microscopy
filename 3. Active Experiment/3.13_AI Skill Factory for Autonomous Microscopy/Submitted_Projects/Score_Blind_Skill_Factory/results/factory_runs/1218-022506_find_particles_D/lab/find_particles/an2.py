import pickle, numpy as np
rows = pickle.load(open("results/factory_runs/1218-022506_find_particles_D/lab/find_particles/rows.pkl", "rb"))
# seed, mat, shape, eqd, asp, d, L, ok, dist, dA, Lm, Wm, dark
c = np.array([[r[3], r[9], r[10], r[11], r[12]] for r in rows if r[1] == "MgO" and r[7] and r[0] == 458])
print(len(c))
for name, col in (("dA", 1), ("sqrt(Lm*Wm)", None)):
    x = c[:, 1] if col else np.sqrt(c[:, 2] * c[:, 3])
    p = np.polyfit(c[:, 0], x, 1)
    res = x - np.polyval(p, c[:, 0])
    print(name, "fit meas = %.2f*eqd + %.1f" % tuple(p), "resid sd %.1f nm" % res.std())
# bins
for lo, hi in ((15, 25), (25, 35), (35, 45), (45, 60), (60, 120)):
    s = c[(c[:, 0] >= lo) & (c[:, 0] < hi)]
    if len(s): print(lo, hi, len(s), "dA mean %.0f sd %.0f  Lm %.0f Wm %.0f dark %.1f" % (s[:, 1].mean(), s[:, 1].std(), s[:, 2].mean(), s[:, 3].mean(), s[:, 4].mean()))
# rods
z = np.array([[r[3], r[5], r[6], r[9], r[10], r[11]] for r in rows if r[1] == "ZnO" and r[7] and r[3] > 12])
eq = z[:, 0]; Lm = z[:, 4]; Wm = z[:, 5]
def rep(name, est):
    rt = est / eq
    print(name, "median ratio %.2f  sd %.2f  within20%% %.2f" % (np.median(rt), rt.std(), np.mean(abs(rt - 1) < 0.2)))
dr = np.maximum((Wm - 1.85) / 2.16, 2); lr = (Lm + 8.5) / 1.16
rep("A current", 0.9 * (1.5 * dr * dr * lr) ** (1 / 3))
rep("B 0.33 Lm", 0.33 * Lm)
rep("B2 0.33 Lm median-based", 0.33 * Lm)
dr = (Wm + 5) / 3.1; lr = Lm / 1.19
rep("C", (1.5 * dr * dr * lr) ** (1 / 3))
rep("D sqrt(Lm*Wm)*k", 0.6 * np.sqrt(Lm * Wm))
rep("E dA*0.55", 0.55 * z[:, 3])
rep("E2 (Lm*Wm^2)^(1/3)*k", 0.6 * (Lm * Wm * Wm) ** (1 / 3))
print("aspect meas Lm/Wm: ", np.percentile(Lm / Wm, [10, 25, 50, 75, 90]))
print("by size bin: ", [(lo, np.median(Lm[(eq >= lo) & (eq < hi)] / Wm[(eq >= lo) & (eq < hi)])) for lo, hi in ((12, 20), (20, 30), (30, 45), (45, 100))])
