"""Full C1 pipeline.  python c1_twin/fit_all.py synth SEED...   (validation on self-generated mysteries)
                     python c1_twin/fit_all.py mystery        (writes c1_twin/mystery-A.profile.json)"""
import numpy as np, sys, json, time
sys.path.insert(0, "c1_twin")
import synth, stem_fit, diff_fit, tem_fit

E0 = 200e3
def delta(p):  # focal spread (profile.js focalSpread) up to the common relativistic factor
    sE = p["dE"] / 2.355 / E0
    return p["Cc"] * np.sqrt(sE ** 2 + p["dVV"] ** 2 + 4 * p["dII"] ** 2)

def split_cc_de(cc, de, base, tolfrac=0.02, n=400000, seed=0):
    """Only Delta(Cc,dE) is observable in TEM data. Pick (Cc,dE) on the Delta=const curve that maximises expected score
    under a uniform prior over the allowed box (the prior is all the information there is)."""
    r = np.random.default_rng(seed); target = delta({**base, "Cc": cc, "dE": de})
    C = r.uniform(1.0, 3.0, n); D = r.uniform(0.3, 1.2, n)
    d = C * np.sqrt((D / 2.355 / E0) ** 2 + base["dVV"] ** 2 + 4 * base["dII"] ** 2)
    m = np.abs(d - target) / target < tolfrac
    if m.sum() < 50:
        m = np.abs(d - target) <= np.sort(np.abs(d - target))[200]
    C, D = C[m], D[m]; idx = r.choice(len(C), min(300, len(C)), replace=False)
    best = None
    for i in idx:
        s = np.mean(np.exp(-np.abs(C - C[i]) / 0.15) + np.exp(-np.abs(D - D[i]) / 0.08)) / 2
        if best is None or s > best[0]: best = (s, C[i], D[i])
    return float(best[1]), float(best[2]), float(best[0])

def run(data, base, verbose=True):
    t0 = time.time()
    s, fs = stem_fit.fit_stem(data["stem"], base)
    d, fd = diff_fit.fit_diff(data["diff"], base)
    t, ft = tem_fit.fit_tem(data["tem"], base, magCal=s["magCal"], verbose=verbose)
    cc, de, exp_s = split_cc_de(t["Cc"], t["dE"], base)
    est = dict(base); est.update({k: float(v) for k, v in {**s, **d}.items()})
    est.update(CsUnc=float(t["CsUnc"]), convTEM=float(t["convTEM"]), Cc=cc, dE=de)
    info = dict(delta_est=delta({**base, "Cc": t["Cc"], "dE": t["dE"]}), cc_de_expected_score=exp_s, sse=ft, stem_cost=fs, diff_cost=fd, secs=time.time() - t0)
    return est, info

if __name__ == "__main__":
    base = synth.base_profile()
    if sys.argv[1] == "synth":
        allsc = []
        for seed in [int(x) for x in sys.argv[2:]]:
            truth = synth.random_profile(seed)
            data = synth.render(truth, noise_seed=100 + seed)
            est, info = run(data, base, verbose=False)
            sc, per = synth.score(est, truth); allsc.append(sc)
            print(seed, "SCORE", round(sc, 1), {k: round(v) for k, v in per.items()}, "delta_true", delta(truth), "delta_est", info["delta_est"], flush=True)
        print("mean", round(np.mean(allsc), 1))
    else:
        data = synth.load_mystery()
        est, info = run(data, base)
        est["name"] = "mystery-A fitted twin"
        json.dump(est, open("c1_twin/mystery-A.profile.json", "w"), indent=1)
        print({k: round(est[k], 4) for k in synth.FIT}, info)
