"""Protocol (v2, after an external audit of v1).

Each instrument is calibrated on programme A only, then tested on held-out programmes B-E (the
pre-declared set) and F-G (two extra programmes added after the audit). Instruments: nominal + 11
randomly perturbed instruments of the same design, each calibrated on its own A run.

Calibration uses only what a user could record (no simulated truth): sensors, the height channel and a
reference re-scan every 32 s during run A. Filter settings and the forecast-uncertainty scale are chosen
by giving the filter every 8th fix (one per 256 s frame, as at test time) and scoring it on the 7 withheld
fixes in between.

Methods (same observations at test time: heater + 3 holder sensors, cantilever f0, height channel, one
reference-strip position fix at the end of each 256 s frame):
  none, offset (re-centre on last fix), linear (constant velocity from last two fixes),
  sensreg / lagreg (sensor regression, static / with 2-10-40 min low-pass copies, re-zeroed at fixes),
  heathist (heater-history regression: heater + 9 low-pass copies 5 s-80 min, ridge, re-anchored at fixes;
            the comparator proposed by the audit),
  twin (7-state RC network as a Kalman filter).
Baselines take z from the height channel.

Frame metrics (lateral error e_i of each line i of a 256-line frame; one pixel = 5000/256 nm):
  shape      max_i |e_i - mean(e)|   (in-frame distortion after allowing a rigid shift)
  offset     |mean(e)|               (is the frame centred on the intended site?)
  on_target  max_i |e_i|             (did every line stay within tolerance of the intended site?)
"""
from __future__ import annotations

import dataclasses
import itertools
from dataclasses import dataclass

import numpy as np

from . import correct as C
from . import strips as ST
from .instrument import load_config, perturb_config, simulate
from .observe import observe
from .programme import Programme
from .twin import identify

PX_NM = 5000.0 / 256          # one pixel of the default 5 um, 256 px scan (19.53125 nm)
FRAME = 256                   # s (256 lines at 1 s)
TESTS = ["B_fast_short", "C_slow_long", "D_repeat_cycles", "E_staircase"]
EXTRA = ["F_fast_slowcool", "G_partial_reheat"]
SENSORS = ("H", "B1", "B3", "G2")
REF_EVERY = (0, 8, 4, 2, 1)   # test-time position fix every n frames (0 = none after calibration)
FIX_SIGMAS = (3.0, 10.0)      # nm per lateral axis


@dataclass
class Calibration:
    twin: object
    sensreg: object
    lagreg: object
    heathist: object
    kf: dict
    sensors: tuple
    calib_score: float
    sd_scale: np.ndarray = None   # per-axis factor for 95% forecast bands, set on withheld calibration fixes
    hh_q: np.ndarray = None       # random-walk rate of the heater-history residual (nm^2/s)
    sample_T: object = None       # sample-temperature map (heater history -> sample rise), calibrated on A


def _at_line(run):
    """True displacement at a quarter of each line (middle of the recorded trace)."""
    return np.stack([np.interp(run.t + 0.25, run.t, run.d[a]) for a in range(3)])


def lateral_rms(e, mask=None):
    m = slice(None) if mask is None else mask
    return float(np.sqrt((e[0][m] ** 2 + e[1][m] ** 2).mean()))


def _subset_fixes(obs, keep):
    return dataclasses.replace(obs, fix_idx=obs.fix_idx[keep], fix=obs.fix[:, keep])


def calibrate(cfg, seed=1, sensors=SENSORS, grid=True):
    prog = Programme.load("A_calibration")
    run = simulate(prog, cfg, seed=seed)
    oc = observe(run, sensors=sensors, fix_every_s=32, seed=seed)
    tw = identify(oc)
    sr = C.SensorRegression().fit(oc)
    lr = C.SensorRegression(lags_min=(2, 10, 40)).fit(oc)
    hh = C.HeaterHistory().fit(oc)
    hh_q = C.estimate_q(hh, oc)
    sT = C.SampleTemperature().fit(run.sensors["H"], run.sensors["S"], oc.fix_idx)
    # filter settings: feed every 8th fix (256 s cadence), score on the withheld fixes (truth-free)
    n = len(oc.fix_idx); used = np.zeros(n, bool); used[7::8] = True
    ocs = _subset_fixes(oc, used)
    held = oc.fix_idx[~used]; yh = oc.fix[:, ~used]
    best = None
    combos = itertools.product([0.05, 0.2, 0.5], [1e-3, 3e-3, 1e-2], [1e-3, 3e-3, 1e-2], [True, False]) \
        if grid else [(0.5, 3e-3, 1e-3, False)]
    for ss, qT, qv, f0 in combos:
        kw = dict(sensor_sigma=ss, q_T=qT, q_v=(qv, qv, qv), use_f0=f0)
        c = C.kalman(ocs, tw, **kw)
        v = float(np.sqrt(((c[:2, held] - yh[:2]) ** 2).sum(0).mean()))
        if best is None or v < best[0]:
            best = (v, kw)
    # forecast-uncertainty scale from frame-ahead plans, scored on withheld fixes:
    # need |e| <= 1.96 sqrt((s*sd)^2 + sigma_fix^2) for 95% of withheld fixes
    kf = C.kalman(ocs, tw, plan_every=FRAME, plan_len=FRAME, **best[1])
    m = held >= FRAME
    e = yh[:, m] - kf["plan"][:, held[m]]; sd = np.maximum(kf["plan_sd"][:, held[m]], 1e-9)
    need = ((e / 1.96) ** 2 - oc.fix_sigma[:, None] ** 2) / sd ** 2
    sd_scale = np.sqrt(np.clip(np.quantile(need, 0.95, axis=1), 1e-6, None))
    return Calibration(twin=tw, sensreg=sr, lagreg=lr, heathist=hh, kf=best[1], sensors=tuple(sensors),
                       calib_score=best[0], sd_scale=sd_scale, hh_q=hh_q, sample_T=sT)


def phase_masks(prog, t, hold_early_min=15.0):
    ph = prog.phase(t)
    kt, _, labels = prog.knots()
    early = np.zeros(len(t), bool)
    for i, lab in enumerate(labels):
        if lab == "hold":
            early |= (t >= kt[i]) & (t < kt[i] + hold_early_min * 60)
    return {"heat": ph == "heat", "hold_early": early, "hold_late": (ph == "hold") & ~early,
            "cool": ph == "cool", "rest": ph == "rest"}


def realtime(run, obs, cal):
    """Line-by-line corrections for all methods. Returns dict name -> residual (3, N)."""
    d = _at_line(run)
    out = {"none": d - C.none(obs),
           "offset": d - C.with_ztrack(C.offset_tracking(obs), obs),
           "linear": d - C.with_ztrack(C.linear_extrapolation(obs), obs),
           "sensreg": d - C.with_ztrack(cal.sensreg.forecast(obs), obs),
           "lagreg": d - C.with_ztrack(cal.lagreg.forecast(obs), obs),
           "heathist": d - C.with_ztrack(cal.heathist.forecast(obs), obs),
           "heathist_w": d - C.heathist_weighted(cal.heathist, obs, cal.hh_q)}
    kf = C.kalman(obs, cal.twin, plan_every=FRAME, plan_len=FRAME, plan_offset=0, return_states=True, **cal.kf)
    out["twin"] = d - kf["c"]
    out["twin_open"] = d - C.kalman(obs, cal.twin, use_fix=False, use_zline=False, **cal.kf)
    return out, kf


def frame_plans(run, obs, cal, kf):
    """Frame-ahead correction: the whole frame is planned at its start. Residual (3, N) per method."""
    d = _at_line(run); N = len(run.t)
    starts = np.arange(0, N, FRAME)
    off = C.offset_tracking(obs); sr = cal.sensreg.forecast(obs); lr = cal.lagreg.forecast(obs)
    plans = {k: np.zeros((3, N)) for k in ["offset", "linear", "sensreg", "lagreg"]}
    tf = obs.t[obs.fix_idx]
    for k0 in starts:
        k1 = min(k0 + FRAME, N)
        plans["offset"][:, k0:k1] = off[:, [k0]]
        plans["sensreg"][:, k0:k1] = sr[:, [k0]]
        plans["lagreg"][:, k0:k1] = lr[:, [k0]]
        j = np.searchsorted(obs.fix_idx, k0, side="right") - 1
        if j >= 1:
            v = (obs.fix[:, j] - obs.fix[:, j - 1]) / (tf[j] - tf[j - 1])
            plans["linear"][:, k0:k1] = obs.fix[:, [j]] + v[:, None] * (run.t[k0:k1] + 0.25 - tf[j])[None]
        elif j == 0:
            plans["linear"][:, k0:k1] = obs.fix[:, [0]]
    plans["heathist"] = cal.heathist.plan(obs, cal.twin, FRAME)
    plans["heathist_w"] = C.heathist_weighted_plan(cal.heathist, obs, cal.twin, cal.hh_q, FRAME)
    res = {k: d - v for k, v in plans.items()}
    res["twin"] = d - kf["plan"]
    z = np.abs(res["twin"]) / np.maximum(kf["plan_sd"] * cal.sd_scale[:, None], 1e-9)
    cover = {a: float(np.mean(z[i] < 1.96)) for i, a in enumerate("xyz")}
    return res, cover


def frame_metrics(e):
    """Shape, offset and on-target (all nm) for one frame's (>=2, L) residual."""
    e = e[:2]; m = e.mean(1, keepdims=True)
    return (float(np.max(np.hypot(*(e - m)))), float(np.hypot(*m[:, 0])), float(np.max(np.hypot(*e))))


def frame_quality(res, prog, t, tol_nm=PX_NM):
    """Per frame (256 s, back to back from t=0)."""
    N = len(t); rows = []
    ph = prog.phase(t)
    for k0 in range(0, N - FRAME + 1, FRAME):
        shape, off, on = frame_metrics(res[:, k0:k0 + FRAME])
        vals, cnt = np.unique(ph[k0:k0 + FRAME], return_counts=True)
        rows.append(dict(frame_start=float(t[k0]), phase=str(vals[np.argmax(cnt)]),
                         ramp_contact=bool(np.isin(ph[k0:k0 + FRAME], ["heat", "cool"]).any()),
                         shape_nm=shape, offset_nm=off, on_target_nm=on,
                         shape_ok=shape < tol_nm, on_target_ok=on < tol_nm))
    return rows


def readiness(run, obs, cal, threshold_nm=PX_NM, sensor="B1", plateau_K_per_min=0.05):
    """When may an ordinary (uncorrected) frame start after the setpoint? Candidate starts every minute
    while a whole frame fits in the hold. For each rule's first 'go', report both the frame's shape
    (mean-centred, the same definition as frame_quality) and its travel from the start position."""
    prog = run.programme
    kt, _, labels = prog.knots()
    d = _at_line(run)[:2]
    holds = [(kt[i], kt[i + 1]) for i, lab in enumerate(labels) if lab == "hold"]
    cand = {int(t0): FRAME for a, b in holds for t0 in np.arange(a, b - FRAME + 1, 60.0)}
    fc = C.kalman(obs, cal.twin, forecast_at=cand, **cal.kf)["forecasts"]
    sens = obs.sensors.get(sensor)
    rows = []
    for a, b in holds:
        ts = np.arange(a, b - FRAME + 1, 60.0).astype(int)
        if len(ts) == 0:
            continue
        shape = np.array([frame_metrics(d[:, t0:t0 + FRAME])[0] for t0 in ts])
        travel = np.array([np.max(np.hypot(*(d[:, t0:t0 + FRAME] - d[:, [t0]]))) for t0 in ts])
        pred = np.array([np.max(np.hypot(*(fc[t0][0][:2] - fc[t0][0][:2, :1]))
                                + 1.64 * np.hypot(cal.sd_scale[0] * fc[t0][2][0], cal.sd_scale[1] * fc[t0][2][1]))
                         for t0 in ts])
        rules = {"twin": ts[np.argmax(pred < threshold_nm)] if np.any(pred < threshold_nm) else None}
        if sens is not None:
            ok = np.array([abs(sens[t0] - sens[max(t0 - 60, 0)]) < plateau_K_per_min for t0 in ts])
            rules["plateau"] = ts[np.argmax(ok)] if np.any(ok) else None
        for wmin in (10, 30):
            mm = ts >= a + wmin * 60
            rules[f"wait{wmin}"] = ts[np.argmax(mm)] if np.any(mm) else None
        good = shape < threshold_nm
        t_true = ts[np.argmax(good)] if np.any(good) else None
        for name, tg in rules.items():
            r = dict(hold_start=a, rule=name, triggered=tg is not None,
                     true_min=None if t_true is None else (t_true - a) / 60.0)
            if tg is not None:
                i = int(np.where(ts == tg)[0][0])
                r.update(t_go_min=(tg - a) / 60.0, shape_nm=float(shape[i]), travel_nm=float(travel[i]),
                         shape_fail=bool(shape[i] >= threshold_nm), travel_fail=bool(travel[i] >= threshold_nm))
            rows.append(r)
    return rows


def temperature_check(run, obs, cal, kf):
    """Hidden-temperature accuracy (rise above start, K): the twin's filter states vs the generator, and the
    sample-temperature map calibrated on A with a temporary sample thermometer (heater only at test)."""
    st = kf["states"]; out = {}
    true = {n: run.T[run.nodes.index(n)] - run.T[run.nodes.index(n), 0] for n in ("S", "P", "K")}
    for n, i in (("S", 0), ("P", 5), ("K", 6)):
        out[f"twin_{n}_rmse_K"] = float(np.sqrt(np.mean((st[i] - true[n]) ** 2)))
    out["map_S_rmse_K"] = float(np.sqrt(np.mean((cal.sample_T.predict(obs.H) - true["S"]) ** 2)))
    dH = obs.H - obs.H[0]
    out["heater_as_S_rmse_K"] = float(np.sqrt(np.mean((dH - true["S"]) ** 2)))
    out["S_peak_rise_K"] = float(true["S"].max()); out["twin_S_peak_rise_K"] = float(st[0].max())
    return out


def ref_frequency(run, cal, seed):
    """Reference-frequency study: test-time fixes every n frames (n=0: none after calibration), at two
    fix noise levels, for the twin and the heater-history model (line updates). Frame metrics per run."""
    d = _at_line(run); rows = []
    for sig, n in itertools.product(FIX_SIGMAS, REF_EVERY):
        # one common noise stream: every schedule is a subset of the same per-frame fixes
        full = observe(run, sensors=cal.sensors, fix_every_s=FRAME, seed=seed, fix_sigma=(sig, sig, 1.0))
        keep = np.zeros(len(full.fix_idx), bool)
        if n:
            keep[n - 1::n] = True
        obs = _subset_fixes(full, keep)
        res = {"twin": d - C.kalman(obs, cal.twin, use_fix=bool(n), **cal.kf),
               "heathist": d - C.with_ztrack(cal.heathist.forecast(obs, fixes=bool(n)), obs),
               "heathist_w": d - C.heathist_weighted(cal.heathist, obs, cal.hh_q)}
        for m, e in res.items():
            fq = frame_quality(e, run.programme, run.t)
            rows.append(dict(fix_sigma=sig, ref_every=n, method=m, lat_rms=lateral_rms(e),
                             n_frames=len(fq), shape_ok=sum(f["shape_ok"] for f in fq),
                             on_target_ok=sum(f["on_target_ok"] for f in fq),
                             on_target_10=sum(f["on_target_nm"] < 10 for f in fq),
                             on_target_5=sum(f["on_target_nm"] < 5 for f in fq),
                             ramp_frames=sum(f["phase"] in ("heat", "cool") for f in fq),
                             ramp_on_target_ok=sum(f["on_target_ok"] for f in fq if f["phase"] in ("heat", "cool"))))
    return rows


def evaluate_instrument(inst_seed, tests=TESTS + EXTRA, cal_seed=1, quick=False):
    cfg = load_config() if inst_seed < 0 else perturb_config(load_config(), inst_seed)
    cal = calibrate(cfg, seed=cal_seed + max(inst_seed, 0) * 10, grid=not quick)
    rows, ready, cov, frames, refs, temps, sframes, svisits = [], [], [], [], [], [], [], []
    for ti, name in enumerate(tests):
        prog = Programme.load(name)
        s = 100 + 7 * ti + 1000 * max(inst_seed, 0)
        run = simulate(prog, cfg, seed=s)
        obs = observe(run, sensors=cal.sensors, fix_every_s=FRAME, seed=s)
        rt, kf = realtime(run, obs, cal)
        fp, cover = frame_plans(run, obs, cal, kf)
        masks = phase_masks(prog, run.t)
        tag = dict(instrument=inst_seed, programme=name, set="pre-declared" if name in TESTS else "extra")
        for regime, res in [("realtime", rt), ("frame_ahead", fp)]:
            for m, e in res.items():
                r = dict(**tag, regime=regime, method=m, lat_rms=lateral_rms(e), z_rms=float(np.sqrt((e[2] ** 2).mean())))
                for ph, mk in masks.items():
                    r[f"lat_{ph}"] = lateral_rms(e, mk) if mk.any() else np.nan
                rows.append(r)
                for fq in frame_quality(e, prog, run.t):
                    frames.append(dict(**tag, regime=regime, method=m, **fq))
        cov.append(dict(**tag, **cover))
        for r in readiness(run, obs, cal):
            ready.append(dict(**tag, **r))
        temps.append(dict(**tag, **temperature_check(run, obs, cal, kf)))
        sf, sv = ST.evaluate_strips(run, cal, inst_seed, s)
        sframes += [dict(**tag, **r) for r in sf]; svisits += [dict(**tag, **r) for r in sv]
        for r in ref_frequency(run, cal, s):
            refs.append(dict(**tag, **r))
    from .models import to_dict
    info = to_dict(cal, inst_seed)
    info.update(calib_score_nm=cal.calib_score, tau_min=[float(x) for x in cal.twin.time_constants_min()])
    return rows, ready, cov, frames, refs, temps, sframes, svisits, info
