"""Local page: which statistic of the rim radii of the final frame estimates the ball's diameter best?"""
import sys, json, glob, os, shutil
from concurrent.futures import ProcessPoolExecutor
import numpy as np

def work(args):
    seeds, n_sec = args
    sys.path.insert(0, "scripts")
    from plab import PAGE
    from semhunt.pagesim.page import PageSim
    from semhunt.harness import local_run
    rows = []
    with PageSim(PAGE) as sim:
        for seed in seeds:
            out = f"scratch/rim/{seed}"
            shutil.rmtree(out, ignore_errors=True)
            r = local_run(sim, "particle-size", seed, root=out, dust=1.0, astig=[0.0, 0.7])
            d = glob.glob(out + "/*")[0]
            for e in (json.loads(l) for l in open(d + "/trace.jsonl")):
                if e["type"] == "decision" and e["message"] == "final fit":
                    rows.append((seed, r["truth"]["params"]["particle_d"] * 1e6, e["data"]["radii"], e["data"]["d_um"], e["data"]["angles"], e["data"]["pix"]))
    return rows

if __name__ == "__main__":
    lo, hi = (int(v) for v in sys.argv[1].split("-")); seeds = list(range(lo, hi + 1))
    with ProcessPoolExecutor(4) as ex:
        rows = sorted(sum(ex.map(work, [(seeds[i::4], 48) for i in range(4)]), []))
    json.dump(rows, open("scratch/rim/rows.json", "w"))
    R = [(np.array(r[2]) / (r[1] / 2)) for r in rows]
    for name, fn in (("mean", np.mean), ("median", np.median), ("p75", lambda a: np.percentile(a, 75)), ("p90", lambda a: np.percentile(a, 90)),
                     ("p95", lambda a: np.percentile(a, 95)), ("max", np.max), ("rms", lambda a: np.sqrt(np.mean(a * a)))):
        v = np.array([fn(a) for a in R]); print(f"{name:7s} ratio mean {v.mean():.4f} rel std {v.std() / v.mean() * 100:.3f} %  max dev {np.abs(v / v.mean() - 1).max() * 100:.3f} %")
