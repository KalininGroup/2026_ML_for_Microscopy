"""Where is the sharpest real image of each volume, by band and by rule? Share of volumes where it is the expert's point."""
import numpy as np
from spectra import COUNT, NR, NA, EDGES
vols = [f"vol_{k:02d}" for k in range(1, 41)]
acc = {}
for v in vols:
    z = np.load(f"../../outputs/3.25/tables/{v}.npz"); P, real, half = z["P"], z["real"], z["half"]
    d = np.argwhere(real) - half - 2; p = P[real].reshape(-1, NR, NA); c = COUNT.reshape(NR, NA)
    for lo in range(5, 16, 1):
        for w in (2, 4):
            b = (p[:, lo:lo + w] * c[lo:lo + w]).sum(1) / c[lo:lo + w].sum(0)
            b = (b + np.roll(b, 1, 1) + np.roll(b, -1, 1)) / 3
            for name, s in (("mean", b.mean(1)), ("min", b.min(1)), ("geo", np.log(b).mean(1))):
                acc.setdefault((name, lo, w), []).append(d[s.argmax()])
r = sorted(((np.mean([(q == 0).all() for q in a]), np.mean([np.abs(q).sum() for q in a]), k, np.mean(a, 0).round(2)) for k, a in acc.items()), key=lambda r: -r[0])
for q in r[:10]: print(q)
