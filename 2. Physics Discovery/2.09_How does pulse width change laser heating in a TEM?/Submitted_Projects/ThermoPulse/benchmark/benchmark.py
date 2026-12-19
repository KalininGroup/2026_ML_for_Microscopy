"""
benchmark.py -- transfer benchmark of the thermal kernel (laserheat.radial_response) against published,
independently measured nanosecond temperature transients:

  Castioni et al., Nano Lett. 25, 1601 (2025); arXiv:2411.07764 (open access).
  Fig. 1c: 20 nm Al film, pump-probe plasmon thermometry, ~25-35 ns pulse.  SI: their own 2D model used
           k = 237 W/m/K, rho = 2700, cp = 897, Gaussian FWHM ~2 um, 35 ns source, amplitude fitted.
  Fig. 2b: holey SiNx membrane, phonon detailed-balance thermometry, 4 us of cooling. No model given.

Digitized points are in castioni2025_*_digitized.csv (pixel extraction from the arXiv PDF at 300 dpi;
digitization error about +/-3 K for Al dots and +/-10 K for the SiNx trace).

What this is and is not:
  * It tests the SAME solver used for the challenge, with the SAME SiNx property range declared in V1
    (k = 2.5-3.5 W/m/K, rho*cp = 2.1e6 J/m^3/K), on a different specimen and time scale.
  * Only the peak amplitude is normalized out (as in the paper). The challenge's fitted factor f is not used.
  * It does NOT validate the WSe2 temperatures of the challenge; it tests whether 2D sheet conduction with
    literature SiNx properties reproduces measured cooling of a SiNx membrane.
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import laserheat as L

FWHM_TO_W = 1 / np.sqrt(2 * np.log(2))       # 1/e^2 radius = FWHM / 1.1774


def load(name):
    with open(os.path.join(HERE, name)) as fh:
        rows = list(csv.reader(fh))[1:]
    return np.array([[float(v) for v in r[:2]] for r in rows])


def sheet_response(k, rho_c, w, pulse_s, t_end, h=20e-9, window=0.4e-3):
    s = L.Sample("sheet", absorptance=1.0, k_t=k * h, c_area=rho_c * h)
    g = L.Geometry(spot_a=w, spot_b=w, window_w=window, hole_r=0.05e-6)
    r = L.radial_response(s, 1.0, pulse_s, geom=g, support=False, t_end=t_end, dt0=1e-10, growth=1.02,
                          n_in=60, n_out=300)
    return r["t"], r["T_center"]


def compare(t_data_ns, dT_data, t_mod, T_mod, t0_ns, window_ns):
    """Shift model so its turn-on is at t0 (ns), normalize both to their peak, compare in window."""
    model = np.interp(t_data_ns, (t_mod * 1e9) + t0_ns, T_mod / T_mod.max(), left=0)
    data = dT_data / dT_data.max()
    m = (t_data_ns >= window_ns[0]) & (t_data_ns <= window_ns[1])
    err = model[m] - data[m]
    return dict(rmse_norm=float(np.sqrt(np.mean(err ** 2))), max_abs_norm=float(np.max(np.abs(err))),
                mean_bias_norm=float(np.mean(err)), n=int(m.sum())), model


def run():
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    # ---------------- Al (cross-check against the paper's own model inputs) ----------------
    al = load("castioni2025_fig1c_Al_digitized.csv")
    t, T = sheet_response(237.0, 2700 * 897, 2.0e-6 * FWHM_TO_W, 35e-9, 600e-9)
    t0 = -4.0  # ns; model turn-on aligned to the first data point above baseline
    res, model = compare(al[:, 0], al[:, 1], t, T, t0, (60, 500))
    out["Al_paper_parameters"] = res
    ax = axes[0]
    ax.plot(al[:, 0], al[:, 1] / al[:, 1].max(), "k.", label="Castioni Fig. 1c, measured (digitized)")
    ax.plot(t * 1e9 + t0, T / T.max(), "r-", label="our solver, paper's Al inputs (k=237, FWHM 2 µm, 35 ns)")
    ax.set_xlim(-200, 500); ax.set_xlabel("time delay (ns)"); ax.set_ylabel("ΔT / peak ΔT")
    ax.set_title(f"Al film: published SI inputs do NOT reproduce the published fit\n"
                 f"(tail RMSE {res['rmse_norm']*100:.0f} % of peak; cause unresolved: possible model, input or digitization discrepancy)",
                 fontsize=9)
    ax.legend(fontsize=7.5, frameon=False)

    # ---------------- SiNx (blind with V1 property range; spot assumed = paper's 2 um FWHM) ----------------
    si = load("castioni2025_fig2b_SiNx_digitized.csv")
    si = si[si[:, 0] > -30]
    dT = si[:, 1] - 300.0
    ax = axes[1]
    ax.plot(si[:, 0], dT / dT.max(), color="#8b0000", lw=1, label="Castioni Fig. 2b, measured SiNx (digitized)")
    blind = {}
    for k, ls in ((2.5, ":"), (3.0, "-"), (3.5, "--")):
        t, T = sheet_response(k, 2.1e6, 2.0e-6 * FWHM_TO_W, 35e-9, 4.2e-6)
        r, _ = compare(si[:, 0], dT, t, T, 0.0, (200, 3800))
        blind[f"k={k}"] = r
        ax.plot(t * 1e9, T / T.max(), ls, color="#2a7ab9", lw=1.3,
                label=f"blind: SiNx k={k}, FWHM 2 µm (RMSE {r['rmse_norm']*100:.0f} %)")
    out["SiNx_blind_FWHM2um"] = blind
    # spot as the single free parameter, fitted on 0.2-1.0 us only, tested on 1.5-3.8 us (held out in time)
    fits = []
    for fwhm in np.linspace(1.0, 12.0, 45):
        t, T = sheet_response(3.0, 2.1e6, fwhm * 1e-6 * FWHM_TO_W, 35e-9, 4.2e-6)
        r_fit, _ = compare(si[:, 0], dT, t, T, 0.0, (200, 1000))
        fits.append((r_fit["rmse_norm"], fwhm, t, T))
    best = min(fits, key=lambda x: x[0])
    r_hold, _ = compare(si[:, 0], dT, best[2], best[3], 0.0, (1500, 3800))
    out["SiNx_spot_fit"] = dict(fwhm_um=best[1], fit_rmse_norm=best[0], heldout=r_hold)
    ax.plot(best[2] * 1e9, best[3] / best[3].max(), "-", color="#d0632a", lw=1.6,
            label=f"spot fitted on 0.2–1 µs (FWHM {best[1]:.1f} µm); held-out 1.5–3.8 µs RMSE {r_hold['rmse_norm']*100:.0f} %")
    # one-temperature (single exponential) alternative, fitted on the same early window
    tt = si[:, 0]; y = dT / dT.max(); tpk = tt[np.argmax(y)]
    best_e = None
    for tau in np.geomspace(50, 20000, 400):
        mod = np.where(tt >= tpk, np.exp(-(tt - tpk) / tau), np.nan)
        m = (tt >= 200) & (tt <= 1000); e = np.sqrt(np.nanmean((mod[m] - y[m]) ** 2))
        if best_e is None or e < best_e[0]:
            best_e = (e, tau, mod)
    m = (tt >= 1500) & (tt <= 3800)
    err = best_e[2][m] - y[m]
    out["SiNx_single_exponential"] = dict(tau_ns=float(best_e[1]), fit_rmse_norm=float(best_e[0]),
                                          heldout=dict(rmse_norm=float(np.sqrt(np.mean(err ** 2))),
                                                       max_abs_norm=float(np.max(np.abs(err))),
                                                       mean_bias_norm=float(np.mean(err))))
    ax.plot(tt, best_e[2], "-.", color="#555", lw=1.2,
            label=f"one-T (single exp.) fitted on 0.2–1 µs, τ={best_e[1]:.0f} ns; held-out RMSE "
                  f"{out['SiNx_single_exponential']['heldout']['rmse_norm']*100:.0f} %")
    ax.axvspan(1500, 3800, color="#eee", zorder=0)
    ax.set_xlim(-100, 3900); ax.set_ylim(-0.1, 1.15); ax.set_xlabel("time (ns)"); ax.set_ylabel("ΔT / peak ΔT")
    ax.set_title("Holey SiNx membrane: measured cooling vs 2D sheet conduction", fontsize=9.5)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle("Transfer benchmark against independent ns thermometry (Castioni et al. 2025). "
                 "Amplitude normalized; no challenge-specific calibration used.", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(os.path.dirname(HERE), "figures", "benchmark_castioni2025.png"), dpi=150)
    plt.close(fig)
    with open(os.path.join(HERE, "benchmark_results.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
