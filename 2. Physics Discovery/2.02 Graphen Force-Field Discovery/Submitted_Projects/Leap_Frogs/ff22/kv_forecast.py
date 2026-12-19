"""Forecast of the Si-jump cross-section vs beam voltage (45-120 kV) from fine-tune v2, nothing fitted: v2 threshold
map + thermal threshold spread (md_spread_ft2.json, sd +-25 %) + MACE phonon velocities (410 K), as kv_nofit.py.
sigma(V, offset) is tabulated once (kv_forecast_tab.json) and the spread is a Gauss-Hermite average over the offset.
Data: this movie (100 kV), Susi 2014 (60 kV, absolute), Tripathi 2018 (55/60 kV, ratio only: drawn scaled to the
model at 60 kV). Dashed: all thresholds + 1 eV (size of v2's softness in two held-out DFT directions).
-> kv_forecast.json/.png"""
import os, json, sys, numpy as np
os.environ["VIB"] = ""; os.environ["MAP"] = "ft2_"
V = np.array([45, 50, 55, 60, 65, 70, 80, 90, 100, 110, 120]) * 1e3; DG = np.arange(-4.0, 5.01, 0.5)
def one(a):
    import kv60_check as K
    v, d = a; vr = K.vrms_of(K.PH); return 3 * float(np.mean([K.sig(v, f, d, vr) for f in K.fns]))
if __name__ == "__main__":
    if not os.path.exists("kv_forecast_tab.json"):
        from multiprocessing import Pool
        jobs = [(v, d) for v in V for d in DG]
        with Pool(int(os.environ.get("NP", 4))) as p: r = p.map(one, jobs, chunksize=4)
        json.dump(dict(V=V.tolist(), d=DG.tolist(), sigma_Si_b=np.array(r).reshape(len(V), len(DG)).tolist()), open("kv_forecast_tab.json", "w"))
    T = np.array(json.load(open("kv_forecast_tab.json"))["sigma_Si_b"])
    sE = json.load(open("md_spread_ft2.json"))["pooled_sd"]; x, w = np.polynomial.hermite_e.hermegauss(5); w = w / w.sum()
    def itp(d, row):  # log-linear in the offset where sigma > 0 (sigma falls roughly exponentially in the tail)
        pos = row > 0
        return float(np.exp(np.interp(d, DG[pos], np.log(row[pos])))) if pos.sum() > 1 and d <= DG[pos][-1] else 0.0
    def curve(s, off=0.0): return np.array([sum(wi * itp(off + s * xi, T[i]) for xi, wi in zip(x, w)) for i in range(len(V))])
    c0, c1, lo, hi, soft = curve(0), curve(sE), curve(.75 * sE), curve(1.25 * sE), curve(sE, 1.0)
    D = 6.33e5 * 1e-8; mov = [-np.log(1 - p) / D for p in (0.192, 0.162, 0.223)]
    out = dict(kV=(V / 1e3).tolist(), s_E=sE, no_spread=c0.tolist(), spread=c1.tolist(), spread_lo=lo.tolist(), spread_hi=hi.tolist(),
               spread_plus1eV=soft.tolist(), movie_100kV_b=mov, susi2014_60kV_b=[0.389, 0.244, 0.629])
    json.dump(out, open("kv_forecast.json", "w"), indent=1)
    for i, v in enumerate(V): print(f"{v/1e3:5.0f} kV  no spread {c0[i]:9.3g}  spread {c1[i]:9.3g} [{lo[i]:.3g}, {hi[i]:.3g}]  +1 eV {soft[i]:9.3g} b per Si")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    k = V / 1e3; fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.fill_between(k, lo, hi, color="C0", alpha=.25, lw=0); ax.plot(k, c1, c="C0", lw=2, label="fine-tuned MACE v2 + thermal threshold spread")
    ax.plot(k, np.where(c0 > 0, c0, np.nan), c="gray", lw=1.2, ls=":", label="v2, one fixed threshold per direction")
    ax.plot(k, soft, c="C0", lw=1, ls="--", label="v2 + spread, all thresholds +1 eV")
    eb = lambda x0, m, **kw: ax.errorbar([x0], [m[0]], yerr=[[m[0] - m[1]], [m[2] - m[0]]], capsize=3, zorder=5, **kw)
    eb(100, mov, fmt="o", c="C3", label="this movie (100 kV)"); eb(60, [0.389, 0.244, 0.629], fmt="s", c="k", label="Susi 2014 (60 kV)")
    i60, i55 = list(k).index(60), list(k).index(55); r, dr = 9.9, 1.5
    ax.errorbar([55], [c1[i60] / r], yerr=[[c1[i60] / r - c1[i60] / (r + dr)], [c1[i60] / (r - dr) - c1[i60] / r]], fmt="^", c="C2", mfc="w", capsize=3, zorder=5,
                label="Tripathi 2018, 55 kV (ratio to 60 kV only)")
    ax.set(yscale="log", xlabel="beam voltage (kV)", ylabel="Si jump cross-section (barn per Si)", ylim=(1e-4, 200), xlim=(44, 121))
    ax.legend(fontsize=6.5, loc="lower right"); plt.tight_layout(); plt.savefig("kv_forecast.png", dpi=160); plt.savefig("kv_forecast_paper.pdf")
