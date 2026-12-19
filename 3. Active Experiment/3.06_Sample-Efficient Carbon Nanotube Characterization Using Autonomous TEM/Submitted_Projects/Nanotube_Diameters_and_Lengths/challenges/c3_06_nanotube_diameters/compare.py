"""Our estimate against simpler ones, from saved runs: python compare.py FOLDER PREFIX
prior = reactor log only; histogram = the zoomed objects found so far, each counted by its estimated number of tubes, nothing else;
flat histogram = each object counted once. Score: the kit's 1-Wasserstein distance (nm)."""
import glob, pathlib, sys
import numpy as np
KIT = pathlib.Path("../../ext/tem_cnt_data"); folder, pre = sys.argv[1:3]
argv, sys.argv = sys.argv, ["score.py", "/dev/null", "/nonexistent"]; ns = {}
exec((KIT / "score.py").read_text().split("\nw = {")[0].replace("np.load(sys.argv[1])", "{}"), ns)
q, T, R, N = ns["q"], (30, 60, 120, 300), {}, []
for f in sorted((KIT / folder).glob("*.toml"), key=lambda f: int(f.stem[1:])):
    tr = ns["truth"](f); m = np.load(f"{pre}{f.stem}_meas.npy"); d = lambda e: float(np.abs(np.quantile(e, q) - tr).mean()); E = {}
    for g in glob.glob(f"{pre}{f.stem}_*s.npz"): E[float(g.split("_")[-1][:-5])] = np.load(g)[f.stem]
    R.setdefault("prior", []).append([d(E[0.])] * 4); R.setdefault("ours", []).append([d(E[t]) for t in T]); h, o = [], []; N.append([(m[:, 0] <= t).sum() for t in T])
    for t in T:
        k = m[m[:, 0] <= t]; x = np.exp(k[:, 7]) if len(k) else E[0.]; n = np.maximum(1, k[:, 9].round()).astype(int) if len(k) else 1
        h.append(d(np.repeat(x, n))); o.append(d(x))
    R.setdefault("histogram", []).append(h); R.setdefault("flat histogram", []).append(o)
print(folder, len(N), "samples; objects measured at 30, 60, 120, 300 s (median)", np.median(N, 0))
for k, v in R.items(): v = np.array(v); print(f"{k:15s} mean", v.mean(0).round(3), "median", np.median(v, 0).round(3), "worst", v.max(0).round(2))
w = np.array(R["ours"])[:, -1]; print("ours better than the histogram at 300 s in", (w < np.array(R["histogram"])[:, -1]).sum(), "samples, than the prior in", (w < np.array(R["prior"])[:, -1]).sum())
