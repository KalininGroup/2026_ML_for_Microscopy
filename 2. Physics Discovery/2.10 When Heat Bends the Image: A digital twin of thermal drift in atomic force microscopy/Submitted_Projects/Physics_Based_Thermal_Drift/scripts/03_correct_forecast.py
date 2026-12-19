"""Image correction and drift forecasting on held-out programmes (B, C, D).

Correction methods (per frame, per pixel):
  none            no correction
  classical       frame registration + constant velocity per frame (needs the NEXT frame: offline)
  twin            reduced twin driven by holder-sensor readings at each pixel time (causal, real time)
  twin+KF         twin + Kalman bias updated with registered offsets of PREVIOUS frames (causal)

Forecasting (from origin t0, horizon h, predicting drift change d(t0+h) - d(t0)):
  persistence     zero change
  linear          velocity from the last two registered frames, extrapolated
  twin-programme  setpoint-driven twin (programme known in advance)
  twin-hybrid     sensor-driven twin, future sensor reading predicted from the programme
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
from afmtwin.experiment import run_session  # noqa: E402
from afmtwin.programme import standard_programmes  # noqa: E402
from afmtwin.reduced import BiasKalman, fit_input_model, hybrid_input  # noqa: E402
from afmtwin.markers import frame_pair_matches  # noqa: E402
from afmtwin.registration import linear_within_frame  # noqa: E402
from afmtwin.scan import correct_fast, line_level, reference_view  # noqa: E402

FIG = ROOT / "figures"; RES = ROOT / "results"; DATA = ROOT / "data"
ps.apply()
P = standard_programmes()
SEEDS = {"A": 1, "B": 2, "C": 3, "D": 4}
FITS = pickle.load(open(DATA / "twin_fits.pkl", "rb"))
METHODS = ["none", "classical", "twin", "twin+KF", "twin+markers"]
MCOL = {"none": ps.NEUTRAL, "classical": ps.SERIES[1], "twin": ps.SERIES[0], "twin+KF": ps.SERIES[2], "twin+markers": ps.SERIES[6]}


def phase_of(prog, t):
    (h0, h1) = prog.hold_windows[0] if len(prog.hold_windows) == 1 else (None, None)
    sp = prog.setpoint(t)
    dsp = prog.setpoint(t + 60) - prog.setpoint(t - 60)
    if np.any([a <= t <= b for a, b in prog.hold_windows]):
        return "hold"
    if dsp > 0.05:
        return "heating"
    if dsp < -0.05:
        return "cooling"
    return "idle" if sp < 0.5 else "other"


def twin_grid(fit, s):
    t = s.truth.sensors["t"]
    return t, fit.predict(t, s.input_signal(fit.input_name))


def per_pixel(t, D, tp):
    return np.stack([np.interp(tp, t, D[:, k]) for k in range(3)], -1)


def estimates(s, fit):
    """Per-frame per-pixel drift estimates for every method (absolute, t=0 reference)."""
    t, D = twin_grid(fit, s)
    D = D - D[0]
    est = {m: [] for m in METHODS}
    lin = linear_within_frame(s.offsets, s.t_mid, s.pixel_times)
    kf = BiasKalman(q=0.05, r=4.0, p0=25.0)
    # twin+markers: bias increments from particles matched between consecutive frames
    b_mk = np.zeros(3)
    for i, tp in enumerate(s.pixel_times):
        dtw = per_pixel(t, D, tp)
        est["none"].append(np.zeros_like(dtw))
        est["classical"].append(lin[i])
        est["twin"].append(dtw)
        b, _ = kf.predict(s.t_mid[i])
        est["twin+KF"].append(dtw + b[None, None, :])
        # after acquiring frame i its registered offset becomes available
        resid = s.offsets[i] - dtw.reshape(-1, 3).mean(0)
        kf.update(s.t_mid[i], resid)
        est["twin+markers"].append(dtw + b_mk[None, None, :])   # uses only frames < i
        if i + 1 < len(s.frames):
            # once frame i+1 exists, compare measured particle steps with the twin's
            step = per_pixel(t, D, s.pixel_times[i + 1]).reshape(-1, 3).mean(0) - dtw.reshape(-1, 3).mean(0)
            tp_, tc_, dxy = frame_pair_matches(s.frames[i], s.frames[i + 1], s.t_start[i], s.t_start[i + 1],
                                               s.cfg, step[:2])
            if len(dxy) >= 3:
                pred = np.stack([np.interp(tc_, t, D[:, k]) - np.interp(tp_, t, D[:, k]) for k in range(2)], -1)
                b_mk[:2] += np.median(dxy - pred, axis=0)
            # z: registered frame-mean increment vs twin increment
            b_mk[2] += (s.offsets[i + 1, 2] - s.offsets[i, 2]) - step[2]
    return est


def metrics(s, est):
    rows = []
    for i, (fr, dtrue) in enumerate(zip(s.frames, s.true_pixel_drift)):
        dtrue = dtrue.astype(float)
        ideal = reference_view(s.ref, s.origin, s.cfg, dtrue.reshape(-1, 3).mean(0)[:2])
        row = dict(frame=i, t_mid=float(s.t_mid[i]), phase=phase_of(s.truth.programme, s.t_mid[i]))
        for m in METHODS:
            e = dtrue - est[m][i]
            lat = e[..., :2]
            shape = lat - lat.reshape(-1, 2).mean(0)
            row[f"{m}_shape_nm"] = float(np.sqrt((shape**2).sum(-1).mean()))
            row[f"{m}_abs_lat_nm"] = float(np.sqrt((lat**2).sum(-1).mean()))
            row[f"{m}_z_shape_nm"] = float(np.std(e[..., 2]))
            # image error vs the ideal undistorted view (mean heights removed)
            anchor = dtrue.reshape(-1, 3).mean(0)[:2]
            c = correct_fast(fr, s.cfg, est[m][i], anchor=anchor) if m != "none" else fr - 0.0
            ok = np.isfinite(c)
            row[f"{m}_img_rmse_nm"] = float(np.sqrt(np.mean(((c - np.nanmean(c)) - (ideal - ideal[ok].mean()))[ok] ** 2)))
        ll = line_level(fr)
        idl = line_level(ideal)
        row["linelevel_img_rmse_nm"] = float(np.sqrt(np.mean((ll - idl) ** 2)))
        rows.append(row)
    return rows


def example_figure(s, est, i, tag):
    fr = s.frames[i]; dtrue = s.true_pixel_drift[i].astype(float)
    anchor = dtrue.reshape(-1, 3).mean(0)[:2]
    ideal = reference_view(s.ref, s.origin, s.cfg, anchor)
    imgs = [("ideal (no drift)", ideal - ideal.mean())]
    for m in METHODS:
        c = correct_fast(fr, s.cfg, est[m][i], anchor=anchor) if m != "none" else fr.astype(float)
        imgs.append((m, c - np.nanmean(c)))
    vmin, vmax = np.percentile(ideal - ideal.mean(), [1, 99.7])
    fig, axs = plt.subplots(2, len(imgs), figsize=(2.1 * len(imgs), 4.4))
    for c, (lab, im) in enumerate(imgs):
        axs[0, c].imshow(im, vmin=vmin, vmax=vmax, cmap="afmhot")
        axs[0, c].set_title(lab, fontsize=8.5)
        if c > 0:
            err = im - (ideal - ideal.mean())
            axs[1, c].imshow(err, vmin=-8, vmax=8, cmap="RdBu_r")
            ok = np.isfinite(err)
            axs[1, c].set_title(f"error, RMS {np.sqrt(np.mean(err[ok]**2)):.1f} nm", fontsize=8)
        else:
            axs[1, c].axis("off")
            axs[1, c].text(0, 0.5, f"{s.truth.programme.name}\nframe at t={s.t_start[i]/60:.1f} min\n"
                           f"phase: {phase_of(s.truth.programme, s.t_mid[i])}\nerror colour scale ±8 nm",
                           fontsize=8, transform=axs[1, c].transAxes, va="center")
    for a in axs.ravel():
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
    fig.suptitle("Correcting a distorted frame (held-out programme): classical vs twin", y=1.0)
    fig.tight_layout(); fig.savefig(FIG / f"fig12_correction_example_{tag}.png"); plt.close(fig)


def forecast_eval(s, fits, origins_every=300, horizons=(120, 300, 600, 1200)):
    """Forecast drift change over horizons from causal information at t0."""
    t = s.truth.sensors["t"]
    fs, fp = fits["sensor"], fits["setpoint"]
    Dp = fp.predict(t, s.input_signal("setpoint"))
    # hybrid: sensor-driven twin with future input predicted from the programme by a first-order
    # lag + gain identified on programme A (stored in fits['input_model'])
    g, tau_g, tau_c = fits["input_model"]
    u_meas = s.input_signal(fs.input_name)
    sp = s.input_signal("setpoint")
    true = s.truth.drift
    out = {h: {m: [] for m in ["persistence", "linear", "twin-programme", "twin-hybrid-relax", "twin-hybrid"]} for h in horizons}
    kf_p = BiasKalman(q=0.05, r=4.0, p0=25.0)
    for t0 in np.arange(origins_every, t[-1] - max(horizons), origins_every):
        i0 = int(t0)
        done = np.where(s.t_start + s.cfg.frame_time <= t0)[0]
        if len(done) < 2:
            continue
        o = s.offsets[done]; tm = s.t_mid[done]
        vel = (o[-1] - o[-2]) / (tm[-1] - tm[-2])
        # hybrid input forecast: known sensor history up to t0, then programme-driven lag model
        Dr = fs.predict(t, hybrid_input(u_meas, sp, i0, g, tau_g, tau_c, mode="relax"))
        Dh = fs.predict(t, hybrid_input(u_meas, sp, i0, g, tau_g, tau_c, mode="offset"))
        for h in horizons:
            j = min(i0 + h, len(t) - 1)
            truth_inc = true[j] - true[i0]
            preds = {"persistence": np.zeros(3), "linear": vel * (t[j] - t[i0]),
                     "twin-programme": Dp[j] - Dp[i0],
                     "twin-hybrid-relax": Dr[j] - Dr[i0], "twin-hybrid": Dh[j] - Dh[i0]}
            for m, p in preds.items():
                out[h][m].append(truth_inc - p)
    summary = {}
    for h in horizons:
        summary[h] = {m: np.sqrt(np.mean(np.array(v) ** 2, 0)).tolist() for m, v in out[h].items()}
    return summary


def main():
    sA = run_session(P["A"], seed=SEEDS["A"], keep_frames=False)
    fs = FITS["sensor"]
    FITS["input_model"] = fit_input_model(sA.input_signal(fs.input_name), sA.input_signal("setpoint"))
    print("input model (gain, tau, tau_cool):", FITS["input_model"])
    allrows, fc = {}, {}
    for k in "BCD":
        s = run_session(P[k], seed=SEEDS[k])
        est = estimates(s, fs)
        rows = metrics(s, est)
        allrows[k] = rows
        fc[k] = forecast_eval(s, FITS)
        # example: first frame inside a heating ramp and first hold frame
        for ph in ["heating", "hold"]:
            idx = [r["frame"] for r in rows if r["phase"] == ph]
            if idx:
                example_figure(s, est, idx[min(1, len(idx) - 1)], f"{k}_{ph}")
        # time series of shape error
        fig, axs = plt.subplots(1, 2, figsize=(9.6, 2.8))
        tm = np.array([r["t_mid"] for r in rows]) / 60
        for m in METHODS:
            axs[0].plot(tm, [r[f"{m}_shape_nm"] for r in rows], "o-", ms=3, color=MCOL[m], label=m)
            axs[1].plot(tm, [r[f"{m}_abs_lat_nm"] for r in rows], "o-", ms=3, color=MCOL[m], label=m)
        for a in axs:
            ps.shade_programme(a, s.truth.programme); a.set_yscale("log"); a.set_xlabel("time (min)")
        axs[0].set_ylabel("nm"); axs[0].set_title("within-frame lateral distortion left after correction")
        axs[1].set_title("absolute lateral position error (feature tracking)")
        axs[0].legend(fontsize=7, ncol=2)
        fig.suptitle(f"Held-out programme {s.truth.programme.name}", y=1.02)
        fig.tight_layout(); fig.savefig(FIG / f"fig13_correction_timeseries_{k}.png"); plt.close(fig)

    # aggregate by phase
    agg = {}
    for k, rows in allrows.items():
        agg[k] = {}
        for ph in ["heating", "hold", "cooling", "idle", "all"]:
            sel = [r for r in rows if ph == "all" or r["phase"] == ph]
            if not sel:
                continue
            agg[k][ph] = {key: float(np.mean([r[key] for r in sel])) for key in sel[0] if key.endswith("_nm")}
            agg[k][ph]["n_frames"] = len(sel)
    # forecast figure
    fig, axs = plt.subplots(1, 3, figsize=(10, 2.9), sharey=False)
    hs = list(next(iter(fc.values())).keys())
    fcol = {"persistence": ps.NEUTRAL, "linear": ps.SERIES[1], "twin-programme": ps.SERIES[3],
            "twin-hybrid-relax": ps.SERIES[4], "twin-hybrid": ps.SERIES[0]}
    for a, ax in enumerate(axs):
        for m in fcol:
            vals = [np.mean([fc[k][h][m][a] for k in fc]) for h in hs]
            ax.plot(np.array(hs) / 60, vals, "o-", color=fcol[m], label=m)
        ax.set_yscale("log"); ax.set_xlabel("forecast horizon (min)"); ax.set_title(f"{'XYZ'[a]}: RMSE of drift change")
    axs[0].set_ylabel("nm (mean over B, C, D)"); axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "fig14_forecast_horizons.png"); plt.close(fig)
    json.dump(dict(correction_by_phase=agg, forecast=fc, input_model=FITS["input_model"]),
              open(RES / "03_correct_forecast.json", "w"), indent=1)
    pickle.dump(FITS, open(DATA / "twin_fits.pkl", "wb"))
    for k in agg:
        print(k, json.dumps({ph: {kk: round(v, 2) for kk, v in d.items() if "shape" in kk or "img" in kk or "abs" in kk}
                              for ph, d in agg[k].items()}, indent=0))
    print(json.dumps(fc, indent=0))


if __name__ == "__main__":
    main()
