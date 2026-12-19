"""P16: physical models for the bulk-tip background separated in P9.

All models are written for the measured quantity B(z) − B(30 Å) (the SJ target is zero
at the far cut), with gap d = z + z0 and z0 > 0 the unknown offset of the Z origin.
  sphere       −A [1/d − 1/d30]                       A = H·R/6   (d ≪ R)
  hamaker      full sphere–plane:  −H/6 [R/d + R/(d+2R) + ln(d/(d+2R))] − (same at d30)
  sphere+cone  sphere + K·ln(d/d30)                    K = H·tan²α/6
  exponential  −A [exp(−z/λ) − exp(−30/λ)]
  power        −A [d^−n − d30^−n]
Each model is fitted on 0–30 Å and, as an extrapolation test, on 4–30 Å only and then
evaluated on 0–4 Å. Parameter spread is taken over the P9 background-quantile ensemble.
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares

import apex_bulk as ab
from full_reference import build
from layered import reconstruct
from prescan import jobs as prescan_jobs
from active_eval import invert, MEV
from scipy.interpolate import PchipInterpolator
from run_experiment import ROOT

OUT = ROOT / "reports" / "bulk_model"
ZC = 30.0


def models():
    def sphere(p, z):
        A, z0 = p
        return -A * (1 / (z + z0) - 1 / (ZC + z0))

    def hamaker(p, z):
        H, R, z0 = p
        f = lambda d: -H / 6 * (R / d + R / (d + 2 * R) + np.log(d / (d + 2 * R)))
        return f(z + z0) - f(ZC + z0)

    def sphere_cone(p, z):
        A, K, z0 = p
        return sphere((A, z0), z) + K * np.log((z + z0) / (ZC + z0))

    def expo(p, z):
        A, lam = p
        return -A * (np.exp(-z / lam) - np.exp(-ZC / lam))

    def power(p, z):
        A, n, z0 = p
        return -A * ((z + z0) ** -n - (ZC + z0) ** -n)

    return {  # name: (function, start, lower, upper)
        "sphere": (sphere, [5e3, 5.0], [0, 0.1], [1e9, 100]),
        "hamaker sphere": (hamaker, [1e3, 50.0, 5.0], [0, 1.0, 0.1], [1e9, 1e5, 100]),
        "sphere + cone": (sphere_cone, [5e3, 10.0, 5.0], [0, 0, 0.1], [1e9, 1e6, 100]),
        "exponential": (expo, [900.0, 6.0], [0, 0.1], [1e6, 100]),
        "power law": (power, [5e3, 1.0, 5.0], [0, 0.1, 0.1], [1e12, 8, 100]),
    }


def fit(fn, start, lo, hi, z, b):
    r = least_squares(lambda p: fn(p, z) - b, start, bounds=(lo, hi), x_scale="jac", max_nfev=20000)
    return r.x


def bulk_curves():
    """Lateral-mean bulk curve per P9 ensemble member, from the 25.6 s reconstruction."""
    cache, native, params = build()
    y, x, z = native
    n = 40
    ids = np.linspace(0, 199, n).round().astype(int)
    yy, xx = np.meshgrid(y[ids], x[ids], indexing="ij")
    q = np.column_stack([yy.ravel(), xx.ravel()])
    path = [p for p, ny, nx, b in prescan_jobs(cache) if (ny, nx, b) == (16, 32, 25.6)][0]
    with np.load(path) as d:
        rows, cur, gy, gx = d["rows"], d["current"], d["gy"], d["gx"]
    logi = np.log(np.abs(RegularGridInterpolator((gy, gx), cur)(q)) + 1e-6).reshape(n, n)
    h, m = reconstruct(rows, q, variant="wide")
    u = (invert(z * 1e-10, PchipInterpolator(h, m, axis=1)(z), *params)[1] / MEV).reshape(n, n, -1)
    curves = []
    for qn in (0.05, 0.1, 0.15, 0.2, 0.3):
        mask = ab.background_mask(logi, qn)
        bulk = ab.separate(u, yy, xx, mask, ab.choose_order(u, yy, xx, mask))[1]
        curves.append(bulk.mean(axis=(0, 1)))
    return z, np.array(curves)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z, curves = bulk_curves()
    zs = z[::5]
    rows, fits_all = [], {}
    for name, (fn, start, lo, hi) in models().items():
        params, full_rms, extrap_rms = [], [], []
        for b in curves:
            bs = b[::5]
            p = fit(fn, start, lo, hi, zs, bs)
            params.append(p)
            full_rms.append(np.sqrt(np.mean((fn(p, zs) - bs) ** 2)))
            far = zs >= 4
            p4 = fit(fn, start, lo, hi, zs[far], bs[far])
            extrap_rms.append(np.sqrt(np.mean((fn(p4, zs[~far]) - bs[~far]) ** 2)))
        params = np.array(params)
        fits_all[name] = (fn, params[2])
        rows.append(dict(model=name, n_params=len(start),
                         fit_rms_meV=round(float(np.mean(full_rms)), 3),
                         extrapolation_rms_0_4A_meV=round(float(np.mean(extrap_rms)), 3),
                         params_mean=" ".join(f"{v:.4g}" for v in params.mean(0)),
                         params_sd=" ".join(f"{v:.2g}" for v in params.std(0))))
        print(rows[-1], flush=True)
    with (OUT / "models.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    b = curves[2]
    ax[0].plot(z, b, "k", lw=3, alpha=.4, label="bulk (P9, q=0.15)")
    for name, (fn, p) in fits_all.items():
        ax[0].plot(z, fn(p, z), label=name)
        ax[1].plot(z, fn(p, z) - b, label=name)
    ax[0].set(xlabel="Z (Å)", ylabel="meV", title="bulk-tip contribution and model fits")
    ax[0].legend(fontsize=8)
    ax[1].set(xlabel="Z (Å)", ylabel="fit − bulk (meV)", title="residuals")
    ax[1].legend(fontsize=8)
    fig.savefig(OUT / "bulk_models.png", dpi=140)


if __name__ == "__main__":
    main()


def tail_invert(z, df, params, zfit=15.0, zmax=80.0, refine=0):
    """SJ inversion with an exponential Δf tail beyond the last height (absolute U, meV).

    The standard target assumes zero signal past z[-1] (30 Å). The lateral-mean Δf for
    z ≥ zfit is fitted with A·exp(−z/λ) (the P16 bulk form), each column's tail is joined
    continuously at z[-1], the inversion runs to zmax and U is re-referenced to zero at
    z[-1] so it stays comparable with the usual target. On the synthetic sample this cuts
    the error against analytic truth from 10.8 to 4.4 meV.
    """
    from scipy.optimize import curve_fit
    step = z[1] - z[0]
    zext = np.arange(int(round((zmax - z[0]) / step)) + 1) * step + z[0]
    m = df.mean(axis=0)
    sel = z >= zfit
    f = lambda zz, A, lam: A * np.exp(-zz / lam)
    p, _ = curve_fit(f, z[sel], m[sel], p0=(m[sel][0] * np.exp(zfit / 5), 5.0), maxfev=20000)
    tail = np.broadcast_to(f(zext[len(z):], *p), (len(df), len(zext) - len(z))).copy()
    tail += (df[:, -1] - f(z[-1], *p))[:, None] * np.exp(-(zext[len(z):] - z[-1]) / p[1])
    full = np.concatenate([df, tail], axis=1)
    if refine:
        from inversion import invert_refined
        u = invert_refined(zext * 1e-10, full, *params, iterations=refine)[1] / MEV
    else:
        u = invert(zext * 1e-10, full, *params)[1] / MEV
    return u[:, :len(z)] - u[:, [len(z) - 1]], p
