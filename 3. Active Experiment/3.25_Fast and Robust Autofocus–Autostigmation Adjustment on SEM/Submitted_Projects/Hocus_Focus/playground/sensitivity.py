"""How much do the two methods that expect a nearby answer depend on it? Same 400 starts as report.py -> reports/data/sensitivity.json"""
import argparse
import json
import multiprocessing as mp
import os
import random

JOBS = [("Bayesian search with maps", "Any distance up to 6 steps counts as equally likely", "bayes80", {"risk": 1.0}, {"risk": 1.0, "tail": 0.0}),
        ("Fourier Focus", "Expected range doubled: 6 focus steps, 4 stigmator steps", "dfd2", {}, {"sz": 6.0, "sx": 4.0})]


def one(job):
    import cv2
    cv2.setNumThreads(1)
    import methods as M
    m, v, k, p = job
    if m == "dfd2":
        M.RUN["sens"] = lambda v, s: M.run_dfd2(v, s, **p)
    else:
        M.RUN["sens"] = lambda v, s: M.run_bayes80(v, s, p)
    steps, final, outcome, _ = M.RUN["sens"](v, k)
    return outcome == "stopped" and tuple(final) == tuple(M.volume(v).opt), len(steps) + (outcome == "stopped" and steps[-1]["at"] != final)


def main():
    from serve import find_data
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    os.environ["SEM_DATA"] = str(find_data(ap.parse_args().data))
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    import methods as M
    P = [(v, k) for v in sorted(M.info()) for k in sorted(M.volume(v).files)]
    random.seed(3)
    P = [P[i] for i in sorted(random.sample(range(len(P)), 400))]
    out = []
    with mp.get_context("spawn").Pool(10) as pool:
        for name, change, m, a, b in JOBS:
            s = []
            for p in (a, b):
                R = pool.map(one, [(m, v, k, p) for v, k in P], chunksize=10)
                s.append({"exact": round(100 * sum(r[0] for r in R) / len(R), 1), "images": round(sum(r[1] for r in R) / len(R), 1)})
            out.append({"name": name, "change": change, "before": s[0], "after": s[1]})
            print(out[-1], flush=True)
    from benchmark import OUT
    (OUT / "sensitivity.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
