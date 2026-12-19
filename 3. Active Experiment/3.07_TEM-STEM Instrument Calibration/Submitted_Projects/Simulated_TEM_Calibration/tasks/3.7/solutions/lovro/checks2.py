import numpy as np, json
from pipeline import Fitter, corr, focal_spread
f = Fitter()
d = "synthetic/s2"; s = np.load(f"{d}/tem_focal_series.npz"); imgs, dfs = s["images"], s["defocus_nm_nominal"]
T = json.load(open(f"{d}/ANSWER.json"))["profile"]
def c(m, cs, cc, cv, dE=0.7):
    sims = f.tem_series({**f.base, "corrector": False, "magCal": m, "CsUnc": cs, "Cc": cc, "dE": dE, "convTEM": cv}, dfs)
    return np.mean([corr(a, b) for a, b in zip(sims, imgs)])
print("truth", c(T["magCal"], T["CsUnc"], T["Cc"], T["convTEM"], T["dE"]))
print("fit  ", c(1.0296059786210132, 1.119868767487748, 65.73348891755319/focal_spread(1,0.7), 0.1242795948686415))
for cv in [0.04,0.06,0.0657,0.08,0.1,0.12,0.14]:
    print(cv, c(T["magCal"], T["CsUnc"], 65.73348891755319/focal_spread(1,0.7), cv))
