"""Truly faint faults on Nanosurf's 40 real scans: 0.01 and 0.02 nm rms (the image spread is ~0.18 nm)."""
import json, numpy as np, afmq
from scipy.ndimage import gaussian_filter
d = np.load("data/silicon.npz"); M = json.loads(str(d["meta"])); P = [m["name"].split("_")[0] for m in M]
base = [afmq.score(f, b, 1000)["Q"] for f, b in zip(d["topo_for"], d["topo_bac"])]
sd = {p: np.std([q for q, pp in zip(base, P) if pp == p]) for p in set(P)}
y, x = np.mgrid[:500, :500] * 2.0; out = {}
for name, amp in (("noise", .01), ("noise", .02), ("stripes", .01), ("stripes", .02)):
    hit, drop, vis = 0, [], []
    for i in range(40):
        f, b = d["topo_for"][i].astype(float), d["topo_bac"][i].astype(float); r = np.random.default_rng(i)
        if name == "noise": df, db = r.normal(0, amp, f.shape), r.normal(0, amp, f.shape)
        else: w = amp * np.sqrt(2) * np.sin(2 * np.pi * (x * np.cos(.3) + y * np.sin(.3)) / 30); df = db = w
        q = afmq.score(f + df, b + db, 1000)["Q"]; drop.append(base[i] - q); hit += base[i] - q > 2 * sd[P[i]]
        vis.append(np.std(df) / np.std(afmq.flatten(f)))
    out[f"{name} {amp} nm"] = dict(noticed=int(hit), median_drop=float(np.median(drop)), size_vs_image=float(np.median(vis)))
    print(name, amp, "noticed", hit, "of 40, median Q drop", round(np.median(drop), 3), "size vs image rms", round(np.median(vis) * 100), "%")
json.dump(out, open("results/faint_check.json", "w"), indent=1)
