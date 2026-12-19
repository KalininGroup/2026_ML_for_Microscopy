import numpy as np

# Allowed h² + k² + l² for each structure.
ALLOWED = {
    "au": [3, 4, 8, 11, 12, 16, 19, 20],            # fcc
    "si": [3, 8, 11, 16, 19, 24],                   # diamond
    "sto": [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12],    # primitive cubic
}
A0 = {"au": 4.078, "si": 5.431, "sto": 3.905}       # Å


def fit_cubic(g, sigma_g, tol=0.03):
    """Fit a cubic lattice parameter for each candidate material.

    g        peak radii as 1/d in 1/Å. Use half the distance between
             Friedel pairs so that centre error cancels.
    sigma_g  uncertainty of each radius, same units.
    tol      accepted fractional deviation from the nominal lattice.

    Returns {material: {a, a_err, n_used, frac_indexed, chi2}}.
    """
    g = np.asarray(g, dtype=float)
    sigma_g = np.asarray(sigma_g, dtype=float)

    out = {}
    for name, Ns in ALLOWED.items():
        n = np.sqrt(Ns)
        ni = n[np.abs(g[:, None] * A0[name] - n[None, :]).argmin(axis=1)]
        ok = np.abs(g * A0[name] / ni - 1) < tol
        if ok.sum() < 2:
            continue

        wt = 1 / sigma_g[ok] ** 2
        s = np.sum(wt * ni[ok] * g[ok]) / np.sum(wt * ni[ok] ** 2)   # s = 1/a
        chi2 = np.sum(wt * (g[ok] - s * ni[ok]) ** 2) / max(ok.sum() - 1, 1)
        s_err = np.sqrt(max(chi2, 1) / np.sum(wt * ni[ok] ** 2))

        out[name] = {
            "a": 1 / s,
            "a_err": s_err / s ** 2,
            "n_used": int(ok.sum()),
            "frac_indexed": float(ok.mean()),
            "chi2": float(chi2),
        }
    return out