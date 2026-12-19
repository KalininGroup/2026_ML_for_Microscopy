"""Image-space fit of the averaged experimental 3-fold Si template against the VFF geometry family.
sigma from a full nonlinear fit to the mean template; then amplitudes + background are linear -> fast bootstrap over instances."""
import numpy as np, json, sys
TAG = sys.argv[1] if len(sys.argv) > 1 else ""; RF = float(sys.argv[2]) if len(sys.argv) > 2 else 4.5
from imgmodel import Patch, fit, family, render, psf_profile
d = np.load(f"exp_patches{TAG}.npz"); si, U = d["si"], d["U"]
UU, VV = np.meshgrid(U, U, indexing="ij"); m = np.hypot(UU, VV) < RF
fam = family(np.arange(1.50, 2.21, 0.05)); famflat = family(np.arange(1.55, 2.31, 0.05), flat=True)
def hrel(a):
    P = Patch(a); s = a.get_chemical_symbols().index("Si"); L = a.cell.diagonal()[:2]
    dd = (a.positions[:, :2] - a.positions[s, :2] + L / 2) % L - L / 2; nn = np.argsort(np.hypot(*dd.T))[1:4]
    return a.positions[s, 2] - a.positions[nn, 2].mean(), np.linalg.norm(a.positions[nn] - a.positions[s], axis=1).mean()
mean = si.mean(0)
# sigma: nonlinear fit with the mid family member
q, chi, n = fit(Patch(fam[len(fam) // 2]), mean, U, rfit=RF, two_sigma=True); sigma, sigc = q[0], q[4]; print("sigma Si %.3f, sigma C %.3f Å, ASi/AC %.2f, b %.3f" % (sigma, sigc, q[1] / q[2], q[3]))
def basis(a):
    P = Patch(a); bs = render(P, U, sigma, 1, 0, 0, sigma_c=sigc), render(P, U, sigma, 0, 1, 0, sigma_c=sigc)
    return P.dproj, np.c_[bs[0][m], bs[1][m], np.ones(m.sum())]
B = [basis(a) for a in fam]; Bf = [basis(a) for a in famflat]
def chi2(img, BB):
    y = img[m]; return np.array([np.sum((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2) for _, X in BB])
def best(c, ds):
    i = int(np.clip(np.argmin(c), 1, len(c) - 2)); x = ds[i - 1:i + 2]; y = c[i - 1:i + 2]; p = np.polyfit(x, y, 2)
    return -p[1] / (2 * p[0]) if p[0] > 0 else ds[np.argmin(c)]
ds = np.array([b[0] for b in B]); dsf = np.array([b[0] for b in Bf])
c0 = chi2(mean, B); cf = chi2(mean, Bf); d0 = best(c0, ds)
rng = np.random.default_rng(1); boots = []; pref_flat = []
for _ in range(300):
    mb = si[rng.integers(0, len(si), len(si))].mean(0); cb = chi2(mb, B); boots.append(best(cb, ds)); pref_flat.append(chi2(mb, Bf).min() < cb.min())
print("bootstrap: flat family preferred in %.0f %% of resamples" % (100 * np.mean(pref_flat)))
H = np.array([hrel(a) for a in fam])
h0 = np.interp(d0, ds, H[:, 0]); b3 = np.interp(d0, ds, H[:, 1])
print("buckled family: d_proj grid", ds.round(3)); print("   chi2", (c0 / c0.min()).round(4))
print("flat family:    d_proj grid", dsf.round(3)); print("   chi2", (cf / c0.min()).round(4))
lo, hi = np.percentile(boots, [16, 84])
dflat = best(cf, dsf); print(f"flat family best d_proj {dflat:.3f}, chi2 min/buckled min {cf.min()/c0.min():.4f}")
print(f"best d_proj = {d0:.3f} Å  (bootstrap 68%: {lo:.3f}-{hi:.3f}, sd {np.std(boots):.3f})  -> h = {h0:.2f} Å, 3D Si-C = {b3:.3f} Å (VFF family)")
print("MACE: d_proj 1.582, h 0.86, Si-C 1.803")
json.dump(dict(sigma=sigma, d_proj=d0, d_lo=lo, d_hi=hi, d_sd=float(np.std(boots)), h=h0, SiC3D=b3, ds=ds.tolist(), chi2=c0.tolist(),
               ds_flat=dsf.tolist(), chi2_flat=cf.tolist(), H=H.tolist(), n=len(si)), open(f"fit_exp{TAG}_r{RF:g}.json", "w"), indent=1)
