"""Hysteresis loops and per-pixel switching-bias maps from the recovered phase panels."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import median_filter, gaussian_filter
M = pd.read_csv("2_1/output/pfm_series_metadata.csv")
out = {}
fig, axs = plt.subplots(3, 4, figsize=(20, 14))
for row, s in enumerate(("CC", "DD", "HH")):
    d = np.load(f"cache/pfm_{s}.npz"); ph, am = d["phase"], d["amp"]
    g = M[M.series == s].sort_values("frame"); V = g.TipVoltage.values.astype(float); n = len(V)
    pol = (ph > 90)                                     # True = "180 deg" (tan / maroon), False = "0 deg" (purple / blue)
    # reject noise-dominated frames: a frame whose phase is white noise has pol fraction ~0.5 AND high local pol variance
    f = pol.mean((1, 2)); amean = am.mean((1, 2))
    loc = np.array([np.mean(pol[i] != median_filter(pol[i].astype(np.uint8), 5).astype(bool)) for i in range(n)])  # speckle: fraction of pixels differing from their 5x5 median
    out[s] = dict(f=f, V=V, speckle=loc, amp=amean)
    print(s, "frames", n, "speckle (noise) fraction median %.3f max %.3f" % (np.median(loc), loc.max()))
    top = V.argmax(); bot = V.argmin()
    ax = axs[row]
    ax[0].plot(V, f, "o-"); ax[0].set_xlabel("tip bias (V)"); ax[0].set_ylabel("fraction phase>90"); ax[0].set_title(s + " polarity vs bias")
    ax[1].plot(V, amean, "o-"); ax[1].set_title("mean amplitude (pm)")
    # switching-bias map: first frame (in time) where a pixel adopts and then keeps the opposite polarity to its initial state, with 3-frame temporal median
    pm = median_filter(pol.astype(np.uint8), size=(3, 3, 3)).astype(bool)
    init = pm[0]; kept = np.zeros(pm.shape[1:], bool); t_sw = np.full(pm.shape[1:], np.nan)
    for t in range(1, n):
        flipped = (pm[t] != init) & np.isnan(t_sw)
        # persist for >= 2 more frames
        if t + 2 < n: flipped &= (pm[t + 1] != init) & (pm[t + 2] != init)
        t_sw[flipped] = t
    Vsw = np.where(np.isnan(t_sw), np.nan, V[np.nan_to_num(t_sw).astype(int)])
    out[s]["t_sw"] = t_sw; out[s]["Vsw"] = Vsw
    im = ax[2].imshow(Vsw, cmap="turbo"); ax[2].set_title("bias at first persistent flip"); plt.colorbar(im, ax=ax[2])
    ax[3].imshow(pm[top] if s != "HH" else pm[-1], cmap="gray"); ax[3].set_title("polarity at max bias frame")
    vsw = Vsw[np.isfinite(Vsw)]
    print("  initially '180' fraction %.2f ; pixels that ever flip %.2f ; flip bias median %.1f V (IQR %.1f..%.1f), min %.1f max %.1f" % (init.mean(), np.isfinite(Vsw).mean(), np.median(vsw), *np.percentile(vsw, [25, 75]), vsw.min(), vsw.max()))
    # coercive biases from f(V): linear interpolation of the 0.5 crossings on each branch (only meaningful for loop series)
    if s != "HH":
        for nm, sl in (("up (0->max)", slice(0, top + 1)), ("down (max->min)", slice(top, bot + 1)), ("return (min->0)", slice(bot, n))):
            v, ff = V[sl], f[sl]; c = np.nonzero(np.diff(np.sign(ff - 0.5)))[0]
            print("   %-16s f(0.5) crossings at V = %s ; f range %.2f-%.2f" % (nm, [round(float(v[k] + (0.5 - ff[k]) * (v[k + 1] - v[k]) / (ff[k + 1] - ff[k] + 1e-9)), 2) for k in c], ff.min(), ff.max()))
plt.tight_layout(); plt.savefig("c2p1/loops.png", dpi=40)
np.savez("cache/pfm_derived.npz", **{f"{s}_{k}": v for s, d in out.items() for k, v in d.items()})
