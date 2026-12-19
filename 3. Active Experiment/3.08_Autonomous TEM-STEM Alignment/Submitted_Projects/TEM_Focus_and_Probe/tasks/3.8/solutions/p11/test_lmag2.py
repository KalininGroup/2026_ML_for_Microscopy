import sys, json, time, numpy as np
sys.path.insert(0, "p11"); import sim_loop as sl, lmag
rng = np.random.default_rng(1); p_true = sl.draw(rng)
I0 = sl.img(p_true); meas = []
for k in (0, 1, 2):
    dp = np.zeros(10); dp[k] = 2.0; I1 = sl.img(p_true + dp)
    meas.append((lmag.shifts(I0, I1), dp, lmag.shifts_fast(I0, I1)))
np.set_printoptions(precision=2, suppress=True)
print("true    ", p_true)
for nm, solver, j in [("lin slow", lmag.solve, 0), ("lin fast", lmag.solve, 2), ("exact slow", lmag.solve_exact, 0), ("exact fast", lmag.solve_exact, 2)]:
    p = solver([(m[j], m[1]) for m in meas])[0]
    print(f"{nm:10s}", p - p_true, sl.score(p_true - p))
