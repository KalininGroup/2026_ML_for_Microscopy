import sys, pickle, collections, numpy as np
from multiprocessing import Pool
from cascade_hunters.baseline import Baseline
from cascade_hunters.score import score, report
B = None
def init():
    global B; B = Baseline()
def f(it): return it["id"], B.predict(it["didv"].astype(float), it["gate"])
if __name__ == "__main__":
    S = pickle.load(open(sys.argv[1], "rb"))
    with Pool(18, init) as p: R = dict(p.map(f, S, chunksize=8))
    A = {s["id"]: s for s in S}; print(report(score(R, A)))
    for lv in ("medium", "hard"):
        for pr in ("noisy-tip", "warm-broad", "miscalibrated", "mixed"):
            ids = [s["id"] for s in S if s["level"] == lv and s["profile"] == pr]
            m = score({i: R[i] for i in ids}, {i: A[i] for i in ids})[lv]
            bad = [i for i in ids if not (abs(R[i]["theta"]-A[i]["theta"])<=.021 and abs(R[i]["eps"]-A[i]["eps"])<=1.0001 and abs(R[i]["w0w1"]-A[i]["w0w1"])<1e-6)]
            why = collections.Counter("+".join(k for k, t in (("theta", .021), ("eps", 1.0001), ("w0w1", 1e-6)) if abs(R[i][k]-A[i][k]) > t) for i in bad)
            print(lv, pr, f"n={m['n']} exact={m['exact']:.3f} near={m['near']:.3f}", dict(why))
