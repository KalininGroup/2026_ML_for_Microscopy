import sys, pickle, numpy as np
from matcher import IDX, TH, EP, WW
from cascade_hunters.score import score, report
NEAR = (np.abs(TH[:, None]-TH) <= .021) & (np.abs(EP[:, None]-EP) <= 1.0001) & (np.abs(WW[:, None]-WW) < 1e-6)
def decide(L, T, mode="map"):
    p = np.exp(-(L-L.min())/T); p = np.where(np.isfinite(p), p, 0); p /= p.sum()
    i = int(np.argmax(p)) if mode == "map" else int(np.argmax(NEAR@p+1e-3*p))
    sd = lambda x: float(np.sqrt((p*(x-x[i])**2).sum()))
    return dict(theta=TH[i], eps=EP[i], w0w1=WW[i], theta_sigma=max(sd(TH), .002), eps_sigma=max(sd(EP), .1), w0w1_sigma=max(sd(WW), .01)), p
if __name__ == "__main__":
    S = {s["id"]: s for s in pickle.load(open(sys.argv[1], "rb"))}; R = pickle.load(open(sys.argv[2], "rb")); A = {i: S[i] for i in R}
    for mode, T in (("map", .01), ("near", .003), ("near", .01), ("near", .03)):
        print(mode, T); print(report(score({i: decide(R[i][0], T, mode)[0] for i in R}, A)))
    for lv in ("medium", "hard"):
        for pr in ("noisy-tip", "warm-broad", "miscalibrated", "mixed"):
            ids = [i for i in R if A[i]["level"] == lv and A[i]["profile"] == pr]
            m = score({i: decide(R[i][0], .01)[0] for i in ids}, {i: A[i] for i in ids})[lv]; print(lv, pr, m["n"], round(m["exact"], 3), round(m["near"], 3))
