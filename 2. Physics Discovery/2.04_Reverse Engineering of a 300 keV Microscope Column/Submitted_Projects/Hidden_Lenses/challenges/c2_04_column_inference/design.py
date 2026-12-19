"""Choose the acquisitions by expected information (greedy D-optimal on the public nominal design)."""
import json
import sys
import time

import numpy as np

from colfit import ParallelModel, candidate_pool, greedy_d_optimal, sigma

if __name__ == "__main__":
    n_pick = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    pm = ParallelModel(4)
    pool = candidate_pool()
    t = time.time()
    y0 = pm.predict(pm.x0, pool)
    J = pm.jacobian(pm.x0, pool)
    print("pool of %d settings, Jacobian in %.0f s" % (len(pool), time.time() - t))
    r = np.exp(y0[:, 2])
    usable = np.isfinite(y0).all(1) & (r > 0.1e-3) & (np.abs(y0[:, :2]).max(1) + 3 * r < 14e-3)
    sg = sigma(y0[:, 2])
    chosen, C = greedy_d_optimal(J, sg, n_pick, usable)
    np.savez("pool_jacobian.npz", J=J, y0=y0, usable=usable)
    json.dump(dict(design=[pool[i] for i in chosen], index=chosen,
                   predicted_ratio={"%s.%s" % k: float(s) for k, s in zip(pm.keys, np.sqrt(np.diag(C)))}),
              open("design.json", "w"), indent=1)
    for n in (20, 40, 80, n_pick):
        _, Cn = greedy_d_optimal(J, sg, n, usable)
        print("first %3d acquisitions: predicted sigma / prior sigma, max %.4f median %.4f" % (
            n, np.sqrt(np.diag(Cn)).max(), np.median(np.sqrt(np.diag(Cn)))))
    for k, s in zip(pm.keys, np.sqrt(np.diag(C))):
        print("%-40s %.5f" % ("%s.%s" % k, s))
    pm.close()
