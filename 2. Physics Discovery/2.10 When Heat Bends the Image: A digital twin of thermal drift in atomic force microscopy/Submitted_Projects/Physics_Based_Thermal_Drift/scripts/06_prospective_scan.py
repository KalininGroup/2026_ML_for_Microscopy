"""Prospective (live) scan correction: the scanner follows the twin's real-time drift estimate.

Commanded tip position = nominal + d_hat(t) (lateral) and the Z channel is offset by dz_hat(t),
so the recorded image is already corrected and stays locked on the same sample region.
d_hat uses only holder-sensor readings available at each pixel time (causal nowcast).
Compared on held-out programme D (fast 10 K/min ramp), over the whole run:
  * no compensation (field of view drifts away, features distorted)
  * prospective twin compensation
"""
import json
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afmtwin import plotstyle as ps  # noqa: E402
from afmtwin.programme import standard_programmes  # noqa: E402
from afmtwin.scan import ScanConfig, acquire, line_level, make_reference, reference_view  # noqa: E402
from afmtwin.truth import run_truth  # noqa: E402

FIG = ROOT / "figures"; RES = ROOT / "results"; DATA = ROOT / "data"
ps.apply()
FITS = pickle.load(open(DATA / "twin_fits.pkl", "rb"))


def main():
    cfg = ScanConfig()
    ref, origin = make_reference(cfg, 7)
    prog = standard_programmes()["D"]
    tr = run_truth(prog, seed=4)
    fs = FITS["sensor"]
    t = tr.sensors["t"]
    D_hat = fs.predict(t, tr.sensors[fs.input_name]); D_hat = D_hat - D_hat[0]

    def residual(tq):  # what the tip sees when the scanner follows the twin
        dt = tr.drift_at(tq)
        dh = np.stack([np.interp(tq, t, D_hat[:, k]) for k in range(3)], -1)
        return dt - dh

    ideal = reference_view(ref, origin, cfg)
    rng = np.random.default_rng(5)
    rows = []
    starts = np.arange(0, prog.duration - cfg.frame_time, cfg.frame_time)
    shown = {}
    pick = {"ramp": prog.t_knots[1] + 60, "hold start": prog.hold_windows[0][0], "cooling": prog.hold_windows[0][1] + 120}
    for t0 in starts:
        z0, _, d0 = acquire(ref, origin, cfg, tr.drift_at, t0, rng)
        z1, _, d1 = acquire(ref, origin, cfg, residual, t0, rng)
        e0 = d0.reshape(-1, 3); e1 = d1.reshape(-1, 3)
        rows.append(dict(t=float(t0),
                         none_lat_rms=float(np.sqrt((e0[:, :2] ** 2).sum(1).mean())),
                         pro_lat_rms=float(np.sqrt((e1[:, :2] ** 2).sum(1).mean())),
                         none_shape=float(np.sqrt(((e0[:, :2] - e0[:, :2].mean(0)) ** 2).sum(1).mean())),
                         pro_shape=float(np.sqrt(((e1[:, :2] - e1[:, :2].mean(0)) ** 2).sum(1).mean())),
                         none_img=float(np.sqrt(np.mean((line_level(z0) - line_level(ideal)) ** 2))),
                         pro_img=float(np.sqrt(np.mean((z1 - z1.mean() - (ideal - ideal.mean())) ** 2)))))
        for k, tp in pick.items():
            if t0 <= tp < t0 + cfg.frame_time:
                shown[k] = (z0, z1, t0)
    summ = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "t"}
    summ["max_none_lat_nm"] = float(max(r["none_lat_rms"] for r in rows))
    summ["max_pro_lat_nm"] = float(max(r["pro_lat_rms"] for r in rows))
    json.dump(dict(summary=summ, frames=rows), open(RES / "06_prospective.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))

    fig, axs = plt.subplots(2, len(shown) + 1, figsize=(2.3 * (len(shown) + 1), 4.9))
    vmin, vmax = np.percentile(ideal, [1, 99.7])
    axs[0, 0].imshow(ideal, vmin=vmin, vmax=vmax); axs[0, 0].set_title("reference field", fontsize=8.5)
    axs[1, 0].axis("off")
    axs[1, 0].text(0, 0.5, "both rows line-levelled\n\ntop: no compensation\n\nbottom: scanner follows\nthe twin's live drift\nestimate (no resampling)\n\nprogramme D, held out",
                   fontsize=8, transform=axs[1, 0].transAxes, va="center")
    for c, (k, (z0, z1, t0)) in enumerate(shown.items(), start=1):
        axs[0, c].imshow(line_level(z0), vmin=vmin - np.median(ideal), vmax=vmax - np.median(ideal))
        axs[0, c].set_title(f"{k}, t={t0/60:.0f} min", fontsize=8.5)
        axs[1, c].imshow(line_level(z1), vmin=vmin - np.median(ideal), vmax=vmax - np.median(ideal))
    for a in axs.ravel():
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
    fig.suptitle("Prospective scan correction: the image stays locked on the same region", y=1.0)
    fig.tight_layout(); fig.savefig(FIG / "fig17_prospective_scan.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    tt = np.array([r["t"] for r in rows]) / 60
    ax.plot(tt, [r["none_lat_rms"] for r in rows], "o-", ms=3, color=ps.NEUTRAL, label="no compensation: field offset")
    ax.plot(tt, [r["pro_lat_rms"] for r in rows], "o-", ms=3, color=ps.SERIES[0], label="prospective twin: residual offset")
    ps.shade_programme(ax, prog)
    ax.set_yscale("log"); ax.set_xlabel("time (min)"); ax.set_ylabel("lateral tip–sample error (nm)")
    ax.legend(fontsize=7.5); ax.set_title("Programme D: how far the probed region is from the intended one")
    fig.tight_layout(); fig.savefig(FIG / "fig18_prospective_error.png"); plt.close(fig)


if __name__ == "__main__":
    main()
