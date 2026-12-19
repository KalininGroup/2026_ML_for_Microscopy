"""The same place of a sample is in more than one image of the challenge, with different holes. A network trained on one of them
could know the holes of the other. This finds the pairs (correlation of the fine detail over all shifts with at least a quarter of
the frame in common) and writes groups.json: images linked by r > 0.5 always go into the same fold.
After `evaluate.py practice` it also compares the gain of the network on images with and without a similar image in its training set."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter as blur
from common import *


def ncc(a, ma, b, mb):
    F = lambda q: np.fft.rfft2(q, (512, 512)); c = lambda p, q: np.fft.irfft2(np.conj(F(p)) * F(q), (512, 512))
    n = np.maximum(c(ma, mb), 1); sa, sb, aa, bb, ab = c(a, mb), c(ma, b), c(a * a, mb), c(ma, b * b), c(a, b)
    v = (aa - sa ** 2 / n) * (bb - sb ** 2 / n)
    r = (ab - sa * sb / n) / np.sqrt(np.maximum(v, (.1 * n) ** 2))
    r[n <= .25 * min(ma.sum(), mb.sum())] = -1; y, x = np.unravel_index(r.argmax(), r.shape)
    return float(r[y, x]), int((y + 256) % 512 - 256), int((x + 256) % 512 - 256)


def detail(i):
    m = (~i["miss"]).astype(float); lo, hi = np.nanpercentile(i["x"], [1, 99]); x = np.clip(np.nan_to_num(i["x"]), lo, hi) * m
    z = (x - blur(x, 10) / np.maximum(blur(m, 10), .05)) * m
    return z / z[m > 0].std(), m


ims = load(); Z = {i["id"]: detail(i) for i in ims}; R, S = {}, {}
for a in ims:
    for b in ims:
        if a["dataset"] == b["dataset"] and a["id"] < b["id"]: R[a["id"], b["id"]], *S[a["id"], b["id"]] = ncc(*Z[a["id"]], *Z[b["id"]])


def seen(a, b):
    """Share of the missing pixels of a that are known in b, after the shift."""
    dy, dx = S[a, b] if (a, b) in S else [-s for s in S[b, a]]; y, x = np.nonzero(Z[a][1] == 0); y, x = y + dy, x + dx
    ok = (y >= 0) & (y < 256) & (x >= 0) & (x < 256); return Z[b][1][y[ok], x[ok]].sum() / len(y)


group = {i["id"]: i["id"] for i in ims}
for (a, b), r in sorted(R.items(), key=lambda t: -t[1]):
    if r > .5:
        print(a, b, "correlation", round(r, 2), "shift", S[a, b], "holes visible in the other: %.0f %%, %.0f %%" % (100 * seen(a, b), 100 * seen(b, a))); old, new = group[b], group[a]
        group = {k: new if v == old else v for k, v in group.items()}
json.dump(group, open(f"{OUT}/groups.json", "w"))
print("images in a group of two or more:", sum(list(group.values()).count(v) > 1 for v in group.values()))
best = {i["id"]: (max(r for (a, b), r in R.items() if i["id"] in (a, b) and group[a] != group[b]), ) for i in ims}
f = f"{OUT}/practice_rows.json"
if os.path.exists(f):
    rows = json.load(open(f))["rows"]; g = {}
    for n, k, d, i, m in rows: g.setdefault((i, k), {}).setdefault(n, []).append(m["crps"])
    per = {}; med = np.median([b[0] for b in best.values()])
    for (i, k), v in g.items(): per.setdefault(i, []).append(np.log(np.mean(v["network"]) / np.mean(v["gp"])))
    for name, sel in (("most similar half", lambda r: r > med), ("least similar half", lambda r: r <= med)):
        a = np.array([np.mean(v) for i, v in per.items() if sel(best[i][0])])
        if len(a) > 1: print(f"{name}: {len(a)} images, CRPS network / gp = {np.exp(a.mean()):.3f} x/ {np.exp(a.std(ddof=1) / len(a) ** .5):.3f}")
