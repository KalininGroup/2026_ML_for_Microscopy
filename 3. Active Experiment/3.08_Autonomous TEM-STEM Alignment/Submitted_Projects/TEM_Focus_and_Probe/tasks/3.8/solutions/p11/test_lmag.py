import sys, json, time, numpy as np
sys.path.insert(0, "p11"); import ronch_model as rm, lmag
rev = json.load(open("p11/ronch_seed3_reveal.json")); mis = rev["hidden"]["mis"]
phi = rm.film()
import ronch_torch as rt
p_true = rt.mis_vec(mis)
def img(dp):
    p = p_true + dp
    c = {"C1": p[0]*10, "A1": p[1:3]*10, "B2": p[3:5]*10, "A2": p[5:7]*10, "C3": p[7]*1e4, "A3": p[8:10]*1e4}
    return rm.ronch(c, phi)
I0 = img(np.zeros(10))
meas = []
for k, d in [(0, float(sys.argv[1]) if len(sys.argv) > 1 else 2.0), (1, 2.0), (2, 2.0)]:
    dp = np.zeros(10); dp[k] = d
    t = time.time(); tab = lmag.shifts(I0, img(dp)); print(k, len(tab), "t", round(time.time() - t, 1))
    meas.append((tab, dp))
p, A, b, w = lmag.solve(meas)
np.set_printoptions(precision=2, suppress=True)
print("true", p_true); print("est ", p); print("inliers", (w == 1).mean())
