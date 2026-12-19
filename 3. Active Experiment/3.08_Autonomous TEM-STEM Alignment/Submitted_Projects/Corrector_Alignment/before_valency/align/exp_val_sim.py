import sys, json, time
import numpy as np
sys.path.insert(0, "vendor/TEM-view-hackathon-2026/kit"); sys.path.insert(0, "align")
import temview_kit as tk
import ronchsim as R

def truth(mis):
    def pol(v, n):
        return float(np.hypot(*v)), float(np.degrees(np.arctan2(v[1], v[0])) / n % (360 / n))
    ab = {"C1": mis["df"], "C3": mis["C3"]}
    for k, n in (("A1", 2), ("B2", 1), ("A2", 3), ("A3", 4)):
        ab[k], ab[k + "a"] = pol(mis[k], n)
    return ab

tem = tk.connect()
for seed in (1, 2):
    tem.set(kV=200)
    tem.challenge("corrector-ronch", seed=seed)
    img = tem.acquire().image
    rv = tem.reveal()
    if seed == 1: print(json.dumps(rv, default=str)[:800])
    ab = truth(rv["hidden"]["mis"] if "hidden" in rv else rv["mis"])
    t = time.time(); mine = R.ronch(ab); dt = time.time() - t
    r = np.corrcoef(img.ravel(), mine.ravel())[0, 1]
    print(seed, ab, "corr", round(r, 5), "ratio", float(img.sum() / mine.sum()), "sim s", round(dt, 2))
    tem.end_challenge()
