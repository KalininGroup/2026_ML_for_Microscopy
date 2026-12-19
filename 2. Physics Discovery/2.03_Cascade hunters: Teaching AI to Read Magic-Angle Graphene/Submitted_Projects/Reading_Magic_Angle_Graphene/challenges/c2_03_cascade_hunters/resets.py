"""Where do the levels cross zero energy? Conductance near zero bias against filling, real maps and theory. A check that needs no fit of the spectrum.
python resets.py -> printed positions and results/real.png"""
import json
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
import fit, real

def curve(D, V, w=4): return D[abs(V) <= w].mean(0) / D[abs(V) <= 35].mean(0)
def tops(nu, c, prom=.12):
    c = gaussian_filter1d(c, 1.); k, _ = find_peaks(c, prominence=prom * np.ptp(c)); return nu[k], np.ptp(c) / c.mean()

if __name__ == "__main__":
    R = json.load(open(fit.OUT / "real.json")); P = [p for p in real.PANELS if p[1] != "fig1c_high_res"]; f, ax = plt.subplots(len(P), 3, figsize=(13, 3.1 * len(P)))
    for a, (ds, pan, site, bm) in zip(ax, P):
        D, V, G = real.panel(ds, pan, bm, "all"); nu = G / 9.5; b = next(r for r in R if (r["ds"], r["panel"], r["part"]) == (ds, pan, "inner"))["fits"][0]; c = fit.load_theory(b["name"]); fit.TH[b["name"]] = (c, None)
        k = abs(V) <= 40; m = fit.Fit(b["name"], D[k], V[k], G).model(np.array(b["e"]), np.array(b["g"])); z = curve(D, V); t = curve(fit.broaden(c.Af + .1 * c.Ac, c.w, 6, 1, 2).T, c.w)
        p, s = tops(nu, z); q, u = tops(c.nu, t); print(f"{ds} {pan} {site}: real maxima near zero bias at filling {p.round(2)}, contrast {s:.2f} | theory {b['name']} {q.round(2)}, contrast {u:.2f}")
        n = lambda M: M / M.mean(0); e = (nu[0], nu[-1], V[k][0], V[k][-1]); kw = dict(origin="lower", aspect="auto", extent=e, vmin=0, vmax=3.5, cmap="magma")
        a[0].imshow(n(D[k]), **kw); a[0].set_title(f"measured: {ds}, {site} site"); a[1].imshow(n(m), **kw); a[1].set_title(f"closest theory {b['name']}, residual {b['cost']:.2f}"); a[2].plot(nu, z, label="measured"); a[2].plot(c.nu, t, label="theory, 6 K blur"); a[2].set_title("conductance within 4 mV of zero, relative"); a[2].legend()
        for x in a[:2]: x.set_ylabel("bias (mV)")
        for x in a: x.set_xlabel("electrons per moire cell")
    plt.tight_layout(); plt.savefig(fit.OUT / "real.png", dpi=70)
