import sys, json, time, numpy as np
sys.path.insert(0, "p11"); import sim_loop as sl, lmag
rng = np.random.default_rng(1); p_true = sl.draw(rng)
# start from a partially corrected state like after 1 iteration
p_true = np.array([3.7, 2.7, 2.0, -41.6, 26.4, 117.5, -46.7, 0.17, 0.45, -1.4])
I0 = sl.img(p_true)
np.set_printoptions(precision=2, suppress=True)
for d in [1, 3, 6, 12]:
    meas = []
    for k in (0, 1, 2):
        for sgn in (1, -1):
            dp = np.zeros(10); dp[k] = d * sgn; I1 = sl.img(p_true + dp)
            meas.append((lmag.shifts_fast(I0, I1), dp))
    for q in (0.15, 0.4):
        mm = [(t[t[:, 4] >= q], dp) for t, dp in meas]
        p = lmag.solve_exact(mm)[0]
        print(d, q, sum(len(t) for t, _ in mm), p - p_true, sl.score(p_true - p), flush=True)
