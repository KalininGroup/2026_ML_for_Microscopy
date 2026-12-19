"""Table of the server's metrics for the submitted fills (mean over the five sets)."""
import json, os
import numpy as np
OUT = os.path.join(os.environ.get("ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))), "outputs/1.27")
Q = ["nrmse", "ssim", "pearson", "crps", "calib_error", "coverage_90", "unc_err_corr"]
R = {n: json.load(open(f"{OUT}/server_{n}.json")) for n in ("const", "biharm", "tv", "tvgp", "gp", "net") if os.path.exists(f"{OUT}/server_{n}.json")}
print("mean over sets", Q)
for n, r in R.items(): print(f"{n:8s}", " ".join(f"{np.mean([r[d]['overall'][q] for d in r]):.4f}" for q in Q))
for what, key in (("crps by set", None), ("crps by hole", "crps"), ("nrmse by hole", "nrmse"), ("cov90 by hole", "coverage_90")):
    for n, r in R.items():
        v = {d: r[d]["overall"]["crps"] for d in r} if key is None else {k: np.mean([r[d]["by_group"][k][key] for d in r]) for k in r["stem"]["by_group"]}
        print(f"{what:14s}{n:8s}", {k: round(float(x), 4) for k, x in v.items()})
