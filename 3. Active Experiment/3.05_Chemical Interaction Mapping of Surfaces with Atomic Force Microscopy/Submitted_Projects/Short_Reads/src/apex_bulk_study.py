"""P9 study: synthetic validation, then apex/bulk split of the CoPc reconstruction.

Inputs for CoPc are only what the scan produced: the P7 prescan current map and the
P5/P6 16×32 scan (25.6 s budget incl. prescan). The same split applied to the
smoothed dense data serves as the comparison target.
"""
import csv
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator

import apex_bulk as ab
import separation_study as ss
from full_reference import build
from layered import reconstruct, potential, smooth_columns
from active_eval import invert, MEV, rms
from prescan import jobs as prescan_jobs
from run_experiment import ROOT

OUT = ROOT / "reports" / "apex_bulk"
CASES = ["centred", "centred+tilt", "corner+tilt", "edge+tilt", "corner+tilt+noise",
         "centred+tilt+curved", "corner+tilt+curved"]


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def synthetic_table():
    rows = []
    for case in CASES:
        u, A, B, L, yy, xx, z = ab.synthetic(case)
        near = z <= 3
        m = ab.background_mask(L, 0.15)
        methods = {"corner median (old default)": ss.separate(u, "corner")[0],
                   "perimeter plane (P-A)": ss.separate(u, "perimeter")[0],
                   "current sites + plane": ab.separate(u, yy, xx, m, 1)[0],
                   "current sites + CV order (P9)": ab.separate(u, yy, xx, m, ab.choose_order(u, yy, xx, m))[0]}
        for name, a in methods.items():
            rows.append(dict(case=case, method=name, apex_rms_near_meV=round(rms(A[..., near]), 3),
                             apex_err_meV=round(rms(a - A), 3), apex_err_near_meV=round(rms((a - A)[..., near]), 3)))
    write("synthetic.csv", rows)
    return rows


def copc():
    cache, native, params = build()
    y, x, z = native
    n = 40
    ids = np.linspace(0, 199, n).round().astype(int)
    ij = np.array(np.meshgrid(ids, ids, indexing="ij")).reshape(2, -1).T
    yy, xx = y[ids][:, None] * np.ones(n), np.ones(n)[:, None] * x[ids]
    query = np.column_stack([yy.ravel(), xx.ravel()])
    path = [p for p, ny, nx, b in prescan_jobs(cache) if (ny, nx, b) == (16, 32, 25.6)][0]
    with np.load(path) as d:
        scan, cur, gy, gx = d["rows"], d["current"], d["gy"], d["gx"]
    logi = np.log(np.abs(RegularGridInterpolator((gy, gx), cur)(query)) + 1e-6).reshape(n, n)
    heights, mean = reconstruct(scan, query, variant="wide")
    u_rec = potential(heights, mean, native, params)[1].reshape(n, n, -1)
    u_den = (invert(z * 1e-10, smooth_columns(cache, native, ij), *params)[1] / MEV).reshape(n, n, -1)

    results = {}
    for label, u in (("reconstruction (25.6 s scan)", u_rec), ("dense smoothed data", u_den)):
        apex, bulk, spread = ab.ensemble(u, yy, xx, logi)
        corner = ss.separate(u, "corner")[0]
        lam, prof = ab.decay_length(z, apex)
        results[label] = dict(apex=apex, bulk=bulk, spread=spread, corner=corner, lam=lam, prof=prof)
    rec, den = results["reconstruction (25.6 s scan)"], results["dense smoothed data"]
    near = z <= 3
    k0 = 0
    order = ab.choose_order(u_rec, yy, xx, ab.background_mask(logi, 0.15))
    summary = [dict(
        quantity=q, value=round(float(v), 4)) for q, v in [
        ("bulk mean at z=0 (meV), reconstruction", rec["bulk"][..., k0].mean()),
        ("apex lateral rms at z=0 (meV), reconstruction", rms(rec["apex"][..., k0])),
        ("apex share of |U| at z=0 (rms apex / |mean U|)", rms(rec["apex"][..., k0]) / abs(u_rec[..., k0].mean())),
        ("apex decay length 0-4 A (A), reconstruction", rec["lam"]),
        ("apex decay length 0-4 A (A), dense", den["lam"]),
        ("apex rmse reconstruction vs dense, z<=3 A (meV)", rms((rec["apex"] - den["apex"])[..., near])),
        ("apex rmse reconstruction vs dense, all z (meV)", rms(rec["apex"] - den["apex"])),
        ("bulk rmse reconstruction vs dense, all z (meV)", rms(rec["bulk"] - den["bulk"])),
        ("background-choice spread (rms over voxels, meV), reconstruction", rms(rec["spread"])),
        ("background-choice spread z<=3 A (meV), reconstruction", rms(rec["spread"][..., near])),
        ("corner method minus P9 apex, z<=3 A (meV), dense", rms((den["corner"] - den["apex"])[..., near])),
        ("corr(apex z=0, log I), reconstruction", np.corrcoef(rec["apex"][..., k0].ravel(), logi.ravel())[0, 1]),
        ("corr(bulk-variation z=0, log I), reconstruction",
         np.corrcoef((rec["bulk"][..., k0] - rec["bulk"][..., k0].mean()).ravel(), logi.ravel())[0, 1]
         if rec["bulk"][..., k0].std() > 0 else 0.0),
        ("lateral polynomial order chosen by CV (q=0.15)", order)]]
    write("copc_summary.csv", summary)
    for r in summary:
        print(r)

    fig, ax = plt.subplots(2, 4, figsize=(16, 7.5), layout="constrained")
    ext = (x[0], x[-1], y[-1], y[0])
    im = ax[0, 0].imshow(logi, extent=ext, cmap="magma")
    ax[0, 0].contour(xx, yy, ab.background_mask(logi, 0.15), [0.5], colors="cyan", linewidths=1)
    ax[0, 0].set_title("prescan log|I| (z=0), cyan: background sites")
    fig.colorbar(im, ax=ax[0, 0], shrink=.8)
    for j, zz in enumerate((0.0, 1.0, 2.5)):
        k = int(np.argmin(abs(z - zz)))
        im = ax[0, j + 1].imshow(rec["apex"][..., k], extent=ext, cmap="RdBu_r",
                                 vmin=-np.abs(rec["apex"][..., k]).max(), vmax=np.abs(rec["apex"][..., k]).max())
        ax[0, j + 1].set_title(f"apex U, z={zz} Å (meV), 25.6 s scan")
        fig.colorbar(im, ax=ax[0, j + 1], shrink=.8)
    zb = z
    ax[1, 0].plot(zb, rec["bulk"].mean((0, 1)), label="bulk (laterally smooth)")
    ax[1, 0].plot(zb, u_rec.mean((0, 1)), "--", label="total, lateral mean")
    ax[1, 0].set(xlabel="Z (Å)", ylabel="meV", title="bulk tip contribution")
    ax[1, 0].legend()
    ax[1, 1].semilogy(zb, rec["prof"], label="reconstruction")
    ax[1, 1].semilogy(zb, den["prof"], "--", label="dense smoothed")
    ax[1, 1].set(xlabel="Z (Å)", ylabel="apex lateral rms (meV)", xlim=(0, 12), ylim=(0.1, 100),
                 title=f"apex decay, λ≈{rec['lam']:.2f} Å (0–4 Å)")
    ax[1, 1].legend()
    k = 0
    im = ax[1, 2].imshow(den["apex"][..., k], extent=ext, cmap="RdBu_r",
                         vmin=-np.abs(den["apex"][..., k]).max(), vmax=np.abs(den["apex"][..., k]).max())
    ax[1, 2].set_title("apex U, z=0, dense smoothed data (target)")
    fig.colorbar(im, ax=ax[1, 2], shrink=.8)
    im = ax[1, 3].imshow(rec["spread"][..., k], extent=ext, cmap="viridis")
    ax[1, 3].set_title("apex 1σ over background choices, z=0 (meV)")
    fig.colorbar(im, ax=ax[1, 3], shrink=.8)
    fig.savefig(OUT / "copc_apex_bulk.png", dpi=130)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for r in synthetic_table():
        print(r)
    copc()
