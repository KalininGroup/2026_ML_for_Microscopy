"""Identify the reduced twin on programme A only, then validate on held-out programmes B, C, D.

1. Calibration observations from programme A: time-stamped marker tracking (X, Y) + frame
   registration (Z); classical frame-only registration kept for comparison.
2. Model selection on A only: input signal x number of modes, BIC restricted to identifiable
   models (no time constant at a prior bound, no duplicated time constants).
3. Bayesian calibration (emcee) of the selected model -> parameters with 90% credible intervals.
4. Validation on B, C, D (never used for fitting): RMSE vs true drift, predictive-band coverage.
5. Sensor placement: held-out error of the same model structure driven by each candidate sensor.
"""
import json
import pickle
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afmtwin import plotstyle as ps  # noqa: E402
from afmtwin.experiment import SENSOR_KEYS, build_obs, run_session  # noqa: E402
from afmtwin.programme import standard_programmes  # noqa: E402
from afmtwin.reduced import TAU_MAX, TAU_MIN, block_bootstrap, design, fit_lsq, fit_mcmc  # noqa: E402

FIG = ROOT / "figures"; RES = ROOT / "results"; DATA = ROOT / "data"
for d in (FIG, RES, DATA):
    d.mkdir(exist_ok=True)
ps.apply()
P = standard_programmes()
SEEDS = {"A": 1, "B": 2, "C": 3, "D": 4}
INPUTS = SENSOR_KEYS + ["cantilever_df_Hz", "setpoint"]


def identifiable(f):
    lt = np.log(f.taus)
    at_bound = np.any(lt < np.log(TAU_MIN) + 0.05) or np.any(lt > np.log(TAU_MAX) - 0.05)
    dup = f.M > 1 and np.any(np.diff(np.sort(lt)) < 0.15)
    return not (at_bound or dup)


def rmse(pred, true):
    return np.sqrt(((pred - pred[0] - (true - true[0])) ** 2).mean(0))


def main():
    t_start = time.time()
    sA = run_session(P["A"], seed=SEEDS["A"])
    tests = {k: run_session(P[k], seed=SEEDS[k]) for k in "BCD"}
    t = sA.truth.sensors["t"]
    obs = {"markers": build_obs(sA, "markers"), "frames": build_obs(sA, "frames")}
    T, T0, DX, DY = sA.markers
    tr = sA.truth.drift_at(T) - sA.truth.drift_at(T0)
    obs_err = {"marker_obs_rms_nm": np.sqrt(((np.c_[DX, DY] - tr[:, :2]) ** 2).mean(0)).tolist(),
               "n_marker_obs": int(len(T)), "n_frames": len(sA.frames)}
    tm = np.array([d.reshape(-1, 3).mean(0) for d in sA.true_pixel_drift])
    obs_err["frame_registration_rms_nm"] = np.sqrt(((sA.offsets - (tm - tm[0])) ** 2).mean(0)).tolist()
    print(obs_err, flush=True)

    # ---- model selection (programme A only) ----
    rows = []
    fits = {}
    for mode in ["markers", "frames"]:
        for name in INPUTS:
            u = sA.input_signal(name)
            for M in [1, 2, 3, 4]:
                f = fit_lsq(t, u, obs[mode], M=M, input_name=name)
                fits[(mode, name, M)] = f
                test = {k: rmse(f.predict(s.truth.sensors["t"], s.input_signal(name)), s.truth.drift).tolist()
                        for k, s in tests.items()}
                rows.append(dict(obs=mode, input=name, M=M, taus=f.taus.round(1).tolist(), bic=float(f.bic()),
                                 identifiable=bool(identifiable(f)), sigma=f.sigma.round(2).tolist(), test_rmse=test))
                print(mode, name, M, round(f.bic()), identifiable(f), f.taus.round(0), flush=True)
    json.dump(rows, open(RES / "02_model_selection.json", "w"), indent=1)

    def select(mode, inputs):
        cand = [r for r in rows if r["obs"] == mode and r["input"] in inputs and r["identifiable"]]
        return min(cand, key=lambda r: r["bic"])

    best = select("markers", INPUTS[:-1])          # sensor-driven nowcast twin
    best_sp = select("markers", ["setpoint"])       # programme-driven forecast twin
    best_fr = select("frames", INPUTS[:-1])         # same, calibrated with classical registration
    print("selected:", best["input"], best["M"], "| setpoint M", best_sp["M"], "| frames:", best_fr["input"], best_fr["M"])

    # ---- Bayesian calibration ----
    out = {}
    for tag, sel in [("sensor", best), ("setpoint", best_sp)]:
        lsq = fits[("markers", sel["input"], sel["M"])]
        t0 = time.time()
        fb = fit_mcmc(t, sA.input_signal(sel["input"]), lsq, n_walkers=24, n_steps=3000, burn=800, thin=10)
        print(tag, "mcmc", round(time.time() - t0), "s acc", fb.samples["acceptance"], "tau_ac", fb.samples["autocorr"])
        out[tag] = fb
    fit_fr = fits[("frames", best_fr["input"], best_fr["M"])]
    pickle.dump(dict(sensor=out["sensor"], setpoint=out["setpoint"], frames=fit_fr),
                open(DATA / "twin_fits.pkl", "wb"))

    # ---- parameter table ----
    fb = out["sensor"]
    summ = {k: (list(v) if isinstance(v, tuple) else float(v)) for k, v in fb.summary().items()}
    json.dump(dict(selected=best, selected_setpoint=best_sp, selected_frames=best_fr, obs_quality=obs_err,
                   posterior_sensor=summ,
                   posterior_setpoint={k: (list(v) if isinstance(v, tuple) else float(v))
                                       for k, v in out["setpoint"].summary().items()},
                   acceptance=fb.samples["acceptance"]),
              open(RES / "02_calibration.json", "w"), indent=1)

    # ---- extrapolation error estimated on A only (fit up to hold end, predict the rest) ----
    t_split = P["A"].hold_windows[0][1]
    sel_in = fits[("markers", best["input"], best["M"])].clean_obs
    tr_obs, te_obs = [], []
    for op, y in sel_in:
        # an observation belongs to the late part if any of its time support is after t_split
        late = np.asarray((op[:, int(t_split):] != 0).sum(1)).ravel() > 0
        tr_obs.append((op[~late], y[~late])); te_obs.append((op[late], y[late]))
    f_early = fit_lsq(t, sA.input_signal(best["input"]), tr_obs, M=best["M"], input_name=best["input"])
    from afmtwin.reduced import design as _design
    F = _design(t, sA.input_signal(best["input"]), f_early.taus)
    sig_ext = np.array([np.sqrt(np.mean((y - op @ (F @ f_early.beta[k])) ** 2)) for k, (op, y) in enumerate(te_obs)])
    print("extrapolation sigma (A: fit heat+hold, predict cooling):", sig_ext.round(2))

    # ---- block bootstrap over frames (correlated residuals) ----
    lsq_best = fits[("markers", best["input"], best["M"])]
    t0b = time.time()
    boot = block_bootstrap(t, sA.input_signal(best["input"]), lsq_best, sA.t_start[0], sA.cfg.frame_time,
                           block=5, n_boot=200)
    print("bootstrap", round(time.time() - t0b), "s; tau spread:",
          np.percentile([b[0] for b in boot], [5, 95], axis=0).round(1).tolist(), flush=True)
    pickle.dump(boot, open(DATA / "twin_bootstrap.pkl", "wb"))

    # ---- validation on held-out programmes ----
    val = {}
    fig, axs = plt.subplots(3, 3, figsize=(10, 7.6), sharex="col")
    for c, (k, s) in enumerate(tests.items()):
        tt = s.truth.sensors["t"]; true = s.truth.drift
        res_k = {}
        for tag, f in [("twin_sensor", out["sensor"]), ("twin_setpoint", out["setpoint"]), ("twin_sensor_frames_calib", fit_fr)]:
            u = s.input_signal(f.input_name)
            pred = f.predict(tt, u)
            r = dict(rmse_nm=rmse(pred, true).tolist())
            if f.samples is not None:
                draws = f.predict_samples(tt, u, n=200)
                draws = draws - draws[:, :1]
                lo, hi = np.percentile(draws, [5, 95], axis=0)
                tr0 = true - true[0]
                r["coverage90_param"] = ((tr0 >= lo) & (tr0 <= hi)).mean(0).tolist()
                sig = np.median(f.samples["sigma"], 0)
                r["coverage90_param_plus_sigma"] = ((tr0 >= lo - 1.645 * sig) & (tr0 <= hi + 1.645 * sig)).mean(0).tolist()
                r["band_halfwidth_nm"] = ((hi - lo) / 2).mean(0).tolist()
                if tag == "twin_sensor":
                    r["coverage90_extrapolation_band"] = ((tr0 >= lo - 1.645 * sig_ext) & (tr0 <= hi + 1.645 * sig_ext)).mean(0).tolist()
                    bd = np.array([design(tt, u, tb) @ bb.T for tb, bb in boot])
                    bd = bd - bd[:, :1]
                    blo, bhi = np.percentile(bd, [5, 95], axis=0)
                    sgb = f.sigma
                    blo_s = blo - 1.645 * sgb; bhi_s = bhi + 1.645 * sgb
                    r["coverage90_bootstrap_plus_sigma"] = ((tr0 >= blo_s) & (tr0 <= bhi_s)).mean(0).tolist()
                    r["bootstrap_band_halfwidth_nm"] = ((bhi_s - blo_s) / 2).mean(0).tolist()
                if tag == "twin_sensor":
                    for a in range(3):
                        ax = axs[a, c]
                        ps.shade_programme(ax, s.truth.programme)
                        ax.fill_between(tt / 60, blo_s[:, a], bhi_s[:, a],
                                        color=ps.AXIS_COLORS["xyz"[a]], alpha=0.25, lw=0, label="90% band (block bootstrap + σ)")
                        ax.plot(tt / 60, tr0[:, a], color=ps.TEXT, lw=1.0, label="true drift")
                        ax.plot(tt / 60, np.median(draws, 0)[:, a], color=ps.AXIS_COLORS["xyz"[a]], lw=1.3,
                                ls="--", label="twin (sensor-driven)")
                        if a == 0:
                            ax.set_title(f"{s.truth.programme.name} (held out)\nRMSE X/Y/Z = "
                                         + "/".join(f"{v:.1f}" for v in r["rmse_nm"]) + " nm", fontsize=8.5)
                        if c == 0:
                            ax.set_ylabel(f"{'XYZ'[a]} drift (nm)")
            res_k[tag] = r
        val[k] = res_k
        axs[2, c].set_xlabel("time (min)")
    axs[0, 0].legend(fontsize=7, loc="lower center")
    fig.suptitle("Twin calibrated on programme A only, predicting held-out programmes from holder-sensor readings", y=1.0)
    fig.tight_layout(); fig.savefig(FIG / "fig08_validation_heldout.png"); plt.close(fig)

    # zoom on residuals for C (repeated cycles; hysteresis is not in the reduced model)
    s = tests["C"]; tt = s.truth.sensors["t"]
    pred = out["sensor"].predict(tt, s.input_signal(out["sensor"].input_name))
    resid = (s.truth.drift - s.truth.drift[0]) - (pred - pred[0])
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ps.shade_programme(ax, s.truth.programme)
    for a in range(3):
        ax.plot(tt / 60, resid[:, a], color=ps.AXIS_COLORS["xyz"[a]], lw=1.0, label=f"{'XYZ'[a]} residual")
    ax.plot(tt / 60, s.truth.parts["clamp"][:, 0] - s.truth.parts["clamp"][0, 0]
            - np.interp(tt, tt, s.truth.parts["clamp"][:, 0]).mean() * 0, color=ps.NEUTRAL, ls=":",
            label="true clamp backlash (X, not modelled)")
    ax.set_xlabel("time (min)"); ax.set_ylabel("true − twin (nm)")
    ax.set_title("Held-out programme C: residuals. Structure left = hysteresis + stochastic drift")
    ax.legend(fontsize=7, ncol=4)
    fig.tight_layout(); fig.savefig(FIG / "fig09_residuals_C.png"); plt.close(fig)

    # ---- posterior of time constants ----
    S = out["sensor"].samples
    M = out["sensor"].M
    fig, axs = plt.subplots(1, M, figsize=(2.6 * M, 2.4))
    axs = np.atleast_1d(axs)
    for m in range(M):
        axs[m].hist(S["taus"][:, m], bins=40, color=ps.SERIES[m], alpha=0.85)
        axs[m].set_xlabel(f"τ{m+1} (s)"); axs[m].set_yticks([])
        lo, hi = np.percentile(S["taus"][:, m], [5, 95])
        axs[m].set_title(f"90% CI {lo:.0f}–{hi:.0f} s", fontsize=8)
    fig.suptitle(f"Posterior of thermal-mode time constants (input {out['sensor'].input_name})", y=1.03)
    fig.tight_layout(); fig.savefig(FIG / "fig10_posterior_taus.png"); plt.close(fig)

    # ---- sensor placement ----
    place = {}
    for name in INPUTS:
        # same structure for every input (M=3, the order selected for the main model)
        r = [r for r in rows if r["obs"] == "markers" and r["input"] == name and r["M"] == 3][0]
        place[name] = dict(M=3, bic=r["bic"], identifiable=r["identifiable"], taus=r["taus"],
                           test_rmse_mean=np.mean([r["test_rmse"][k] for k in "BCD"], 0).tolist())
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    names = list(place)
    w = 0.26
    for a in range(3):
        ax.bar(np.arange(len(names)) + (a - 1) * w, [place[n]["test_rmse_mean"][a] for n in names], w * 0.92,
               color=ps.AXIS_COLORS["xyz"[a]], label="XYZ"[a])
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels([n.replace("_", "\n", 1) for n in names], fontsize=7.5)
    ax.set_ylabel("held-out RMSE (nm), mean of B,C,D"); ax.legend(ncol=3)
    ax.set_title("Which single observable best drives the twin? (3-mode model, calibrated on A)")
    fig.tight_layout(); fig.savefig(FIG / "fig11_sensor_placement.png"); plt.close(fig)

    json.dump(dict(validation=val, sensor_placement=place, extrapolation_sigma_nm=sig_ext.tolist()), open(RES / "02_validation.json", "w"), indent=1)
    print(json.dumps(val, indent=1))
    print(json.dumps(place, indent=1))
    print("total", round(time.time() - t_start), "s")


if __name__ == "__main__":
    main()
