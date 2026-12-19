"""Local page: error vectors of particle-find (answer minus truth) to look for a systematic offset."""
import sys, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np

def work(seeds):
    sys.path.insert(0, "scripts")
    from plab import PAGE
    from semhunt.pagesim.page import PageSim
    from semhunt.harness import local_run
    rows = []
    with PageSim(PAGE) as sim:
        for seed in seeds:
            r = local_run(sim, "particle-find", seed, dust=1.0)
            a = r.get("answer"); d = r["truth"]["defects"][0]["at"]
            if a:
                rows.append((seed, r["specimen"], a["x"] - d[0], a["z"] - d[2], r["truth"]["params"]["particle_d"] * 1e6, r.get("d"), r["prepare"]["wd"] * 1e3))
    return rows

if __name__ == "__main__":
    lo, hi = (int(v) for v in sys.argv[1].split("-")); seeds = list(range(lo, hi + 1))
    with ProcessPoolExecutor(4) as ex:
        rows = sorted(sum(ex.map(work, [seeds[i::4] for i in range(4)]), []))
    for r in rows:
        print("seed %3d %-9s dx %+.3f dz %+.3f  d %.1f fit_d %.2f wd %.2f" % r)
    a = np.array([[r[2], r[3], r[4]] for r in rows])
    print("mean dx %.4f dz %.4f | std %.4f %.4f | dz/d mean %.5f std %.5f | dx/d %.5f" % (a[:, 0].mean(), a[:, 1].mean(), a[:, 0].std(), a[:, 1].std(), (a[:, 1] / a[:, 2]).mean(), (a[:, 1] / a[:, 2]).std(), (a[:, 0] / a[:, 2]).mean()))
