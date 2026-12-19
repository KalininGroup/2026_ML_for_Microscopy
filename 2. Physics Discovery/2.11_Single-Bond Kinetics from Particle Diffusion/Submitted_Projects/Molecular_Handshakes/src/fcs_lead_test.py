import sys, numpy as np, pandas as pd
from scipy.optimize import curve_fit
import os; P = os.environ.get("BONDKIN_DATA", "data/public") + "/"
L = 300
def acf(d, col):
    num = np.zeros(L+1); cnt = np.zeros(L+1); arrs = []
    for _, g in d.groupby("track_id"):
        g = g.sort_values("frame")
        if g.frame.iloc[-1]-g.frame.iloc[0] < 100: continue
        f0 = g.frame.iloc[0]; n = g.frame.iloc[-1]-f0+1
        x = np.full(n, np.nan); X = np.full(n, np.nan); Y = np.full(n, np.nan); V = np.full(n, np.nan)
        i = g.frame.values-f0; X[i] = g.x_um.values; Y[i] = g.y_um.values
        if col == "s": x[1:] = (X[1:]-X[:-1])**2 + (Y[1:]-Y[:-1])**2
        else: V[i] = g[col].values; x[1:] = np.where(np.isnan(X[1:]-X[:-1]), np.nan, V[1:])
        arrs.append(x)
    mu = np.nanmean(np.concatenate(arrs))
    for x in arrs:
        y = x - mu; m = ~np.isnan(y); y = np.where(m, y, 0.0)
        for k in range(min(L, len(y)-1)+1):
            num[k] += np.dot(y[:len(y)-k], y[k:]); cnt[k] += np.dot(m[:len(m)-k], m[k:])
    c = num/np.maximum(cnt,1); return c/c[0], len(arrs)
f = lambda t, A, lam, B: A*np.exp(-lam*t) + B
def fit(c, lo=3, hi=L):
    t = np.arange(lo, hi+1); p, cov = curve_fit(f, t, c[lo:hi+1], p0=(c[lo], 0.03, 0), maxfev=20000)
    return p[1], np.sqrt(cov[1,1])
kin = pd.read_csv(P+"examples_kinetics/kinetics.csv")
print("movie   true_sum(kon+koff+kdig)  fitted_lambda(from motion only)  ntracks")
for _, r in kin.iterrows():
    d = pd.read_parquet(P+f"examples_kinetics/tracks/{r.movie_id}.parquet")
    c, n = acf(d, "s"); lam, e = fit(c)
    print(f"{r.movie_id}  {r.kon+r.koff+r.kdig:.4f}   {lam:.4f} ± {e:.4f}   {n}")
print("\nbond examples: lambda from true bonds vs from motion")
for m in ["8PXAOX", "BWPU3Z", "9HV39E"]:
    d = pd.read_parquet(P+f"examples_bonds/tracks/{m}.parquet")
    d["inv"] = 1.0/d.bonds
    cb, n = acf(d, "inv"); cs, _ = acf(d, "s")
    print(m, "1/n-ACF: %.4f±%.4f" % fit(cb, 1), " motion-ACF: %.4f±%.4f" % fit(cs), n)
