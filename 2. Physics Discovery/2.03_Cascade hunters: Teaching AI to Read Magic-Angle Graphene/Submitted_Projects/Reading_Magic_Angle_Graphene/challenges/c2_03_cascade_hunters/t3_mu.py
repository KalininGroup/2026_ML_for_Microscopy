"""Task 3, the samples of the kit whose data are not tunnelling: is there a reset at filling 1 in the compressibility, which needs no tunnelling tip?
Where the peak leaves zero energy the electron system becomes less compressible: dmu/dnu has a peak. Height of that peak above the troughs beside it, in meV per electron and moire cell.
Any term of mu that is linear in filling (gate capacitance, mean-field charging) drops out. Zhang 2026 and Xiao 2026 (curves of Zondiner 2020): mu given. Yu 2022: dmu/dn. Hu 2025: energy of
an exciton in a neighbouring WSe2 layer, which follows the compressibility but has no scale in meV per electron. This test was chosen after seeing that the zero-bias analysis does not apply.
python t3_mu.py -> results/t3_mu.json, printed table"""
import json
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
import cascade_hunters as ch
import t3

G = np.round(np.arange(-3.9, 3.91, .1), 2)


def swing(nu, y, side=1, smooth=1., reach=.45):
    """Height of the peak of y (on a 0.1 filling grid) within reach of filling 1, 2, 3 above the mean of the lowest points on its two sides; 0 if there is no interior peak, nan if not measured."""
    ok = np.isfinite(y); nu, y = side * nu[ok], gaussian_filter1d(y[ok], smooth); o = np.argsort(nu); nu, y = nu[o], y[o]; out = []
    for k in (1, 2, 3):
        if nu.max() < k + .8 or nu.min() > k - .9: out.append(np.nan); continue
        top = [i for i in range(1, len(y) - 1) if abs(nu[i] - k) <= reach and y[i] >= y[i - 1] and y[i] >= y[i + 1]]; h = [y[i] - (y[(nu >= k - .9) & (nu <= nu[i])].min() + y[(nu >= nu[i]) & (nu <= k + .9)].min()) / 2 for i in top]; out.append(float(max(h, default=0.)))
    return out


def binned(nu, v): return np.array([np.mean(v[abs(nu - g) <= .055]) if (abs(nu - g) <= .055).any() else np.nan for g in G])
def slope(nu, mu): return np.gradient(binned(nu, mu), .1)


def exciton():
    """Hu 2025: energy (meV) of the 2s line against filling = steepest descent of the reflectance in energy, followed continuously (least-cost path), as the paper reads it."""
    x = ch.load_experiment("hu2025", "fig1c"); E = x["photon_energy_eV"] * 1e3; d = np.gradient(gaussian_filter(x["dR_over_R0"], (12, 1.5)), axis=0); d = d - np.median(d, 1, keepdims=True)
    k = (E > 1758) & (E < 1786) ; c = (d[k] / -d[k].min(0))[::6]; e = E[k][::6]; n = len(e); step = .15 * abs(np.arange(n)[:, None] - np.arange(n)[None]); cost = c[:, 0]; back = []
    for j in range(1, c.shape[1]): q = cost[:, None] + step; b = q.argmin(0); back.append(b); cost = q[b, np.arange(n)] + c[:, j]
    i = [int(cost.argmin())]
    for b in back[::-1]: i.append(int(b[i[-1]]))
    return x["nu"], e[i[::-1]]


if __name__ == "__main__":
    rows = []
    def show(name, angle, T, unit, f):
        for s, t in ((1, "electrons"), (-1, "holes")): v = np.array([swing(*f, s, q) for q in (.7, 1., 1.4)]); wide = swing(*f, s, 1., .65); rows.append(dict(wide=wide, name=name, angle=angle, T=T, unit=unit, side=t, swing=v[1].tolist(), err=(np.ptp(v, 0) / 2).tolist())); print(f"{name:30s} {angle} {T:>5} K {t:9s}", " ".join(f"{a:6.1f}+-{b:.1f}" for a, b in zip(v[1], np.ptp(v, 0) / 2)), unit, "| peak allowed 0.65 away:", np.round(wide, 1))
    H = []
    for r in t3.theory_index(): c = t3.load_theory(r["name"], mirror=False); g = np.arange(0, 4.01, .1); H.append(swing(g, np.gradient(np.interp(g, c.nu, np.array(c.meta["mu"])), .1)))
    H = np.array(H); print("IPT, 86 cascades, 11.6 K: swing at 1, 2, 3 from", np.nanmin(H, 0).round(1), "to", np.nanmax(H, 0).round(1))
    z = ch.load_experiment("zhang2026", "fig2c_mu")
    for T in (4.6, 11.46): i = abs(z["T_K"] - T).argmin(); k = np.isfinite(z["mu_meV"][i]); show("Zhang 2026, whole device", 1.06, T, "meV", (G, slope(z["nu"][k], z["mu_meV"][i][k])))
    for p, a in (("mu_0p98deg", .98), ("mu_1p13deg", 1.13)): q = ch.load_experiment("xiao2026", p); show("Zondiner 2020 (in Xiao 2026)", a, "n/a", "meV", (G, slope(q["nu"], q["mu_meV"])))
    y = ch.load_experiment("yu2022", "fig1c"); k = y["source_row"] <= 1570; n1 = 2 * np.deg2rad(1.09) ** 2 / (3 ** .5 * .246e-7 ** 2)      # density of one electron per cell; 1.09 deg is our reading of the gate calibration (1.40 V per electron)
    show("Yu 2022, scanning SET", 1.09, 1.7, "meV", (G, binned(y["nu"][k], y["dmu_dn"][k] * n1)))
    nu, e = exciton(); show("Hu 2025, exciton line", 1.09, 1.7, "meV of photon energy", (G, binned(nu, e)))
    json.dump(dict(ipt=dict(low=np.nanmin(H, 0).tolist(), high=np.nanmax(H, 0).tolist()), rows=rows, exciton=dict(nu=G.tolist(), e=binned(nu, e).tolist())), open(t3.OUT / "t3_mu.json", "w"))
