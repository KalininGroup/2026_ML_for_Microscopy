"""Signed piezoresponse PR = A cos(phi - phi0) in pm from the raw .ibw frames; per-pixel branch crossings; normal vs inverted loop."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter
M = pd.read_csv("2_1/output/pfm_series_metadata.csv")
fig, axs = plt.subplots(2, 3, figsize=(18, 10))
res = {}
for ci, s in enumerate(("CC", "DD")):
    d = np.load(f"cache/pfm_raw_{s}.npz"); A = d["amp"] * 1e12; P = np.deg2rad(d["phase"])
    V = M[M.series == s].sort_values("frame").TipVoltage.values.astype(float)
    p0 = 0.5 * np.angle((A ** 2 * np.exp(2j * P)).mean()); PR = A * np.cos(P - p0)
    PRs = np.stack([uniform_filter(x, 5) for x in PR])            # 5x5 box: suppress single-pixel noise (axis strength 0.96)
    top, bot = V.argmax(), V.argmin()
    br = {"up": slice(0, top + 1), "down": slice(top, bot + 1), "return": slice(bot, len(V))}
    print("==", s, "phi0 %.1f deg ; V range %.1f..%.1f ; mean PR range %.1f..%.1f pm" % (np.rad2deg(p0), V.min(), V.max(), PR.mean((1, 2)).min(), PR.mean((1, 2)).max()))
    m = PR.mean((1, 2)); axs[ci, 0].plot(V, m, "o-", ms=3); axs[ci, 0].axhline(0, c="gray", lw=.5); axs[ci, 0].set_title(f"{s} <PR> (pm) vs V"); axs[ci, 0].set_xlabel("tip bias (V)")
    cross = {}
    for nm, sl in br.items():
        v = V[sl]; x = PRs[sl]; nfr = len(v)
        # first sign change relative to the sign at the start of the branch, linear interpolation
        s0 = np.sign(x[0]); s0[s0 == 0] = 1
        ch = (np.sign(x) != s0[None]) & (np.abs(x) > 1.0)       # ignore |PR| < 1 pm (noise floor)
        first = np.where(ch.any(0), ch.argmax(0), -1)
        vc = np.full(first.shape, np.nan)
        ok = first > 0
        k = first[ok]; yy, xx = np.nonzero(ok)
        x1 = x[k - 1, yy, xx]; x2 = x[k, yy, xx]; v1 = v[k - 1]; v2 = v[k]
        vc[ok] = v1 + (0 - x1) * (v2 - v1) / (x2 - x1 + 1e-12)
        cross[nm] = vc
        fin = vc[np.isfinite(vc)]
        print("  %-6s: start-sign positive %.2f ; pixels crossing %.2f ; Vc median %.1f V, IQR %.1f..%.1f, std %.2f" % (nm, (s0 > 0).mean(), np.isfinite(vc).mean(), np.median(fin) if len(fin) else np.nan, *(np.percentile(fin, [25, 75]) if len(fin) else (np.nan, np.nan)), fin.std() if len(fin) else np.nan))
    res[s] = cross
    im = axs[ci, 1].imshow(cross["up"], cmap="turbo"); axs[ci, 1].set_title(f"{s} Vc on up branch"); plt.colorbar(im, ax=axs[ci, 1])
    im = axs[ci, 2].imshow(cross["down"], cmap="turbo"); axs[ci, 2].set_title(f"{s} Vc on down branch"); plt.colorbar(im, ax=axs[ci, 2])
    # normal vs inverted: for a ferroelectric loop the branch that rises (neg->pos) crosses at larger V than the falling branch
    a, b = cross["up"], cross["down"]; ok = np.isfinite(a) & np.isfinite(b)
    if ok.any(): print("  pixel-wise Vc(up) - Vc(down): median %.1f V (IQR %.1f..%.1f), fraction >0 (normal ferroelectric ordering) %.2f ; mean (Vc_up+Vc_down)/2 (imprint) %.1f V" % (np.median(a[ok] - b[ok]), *np.percentile(a[ok] - b[ok], [25, 75]), (a[ok] > b[ok]).mean(), np.mean((a[ok] + b[ok]) / 2)))
plt.tight_layout(); plt.savefig("c2p1/raw_loops.png", dpi=40)
np.savez("cache/pfm_raw_cross.npz", **{f"{s}_{k}": v for s, d in res.items() for k, v in d.items()})
