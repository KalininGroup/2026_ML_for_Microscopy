"""Run everything: python -m drifttwin.pipeline [--quick]

Writes outputs/*.csv, outputs/summary.json and figures/*.png.
--quick: nominal instrument + 2 perturbed instruments, smaller placement study, written to outputs_quick/
         so the released full results in outputs/ are never overwritten (~6 min on 4 cores).
Full: nominal + 11 perturbed instruments, 6 programmes each (~20 min on 4 cores).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # one BLAS thread per worker process

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import studies
from .evaluate import evaluate_instrument

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
ORIG_BASELINES = ["offset", "linear", "sensreg", "lagreg"]   # the v1 comparison set
from .evaluate import PX_NM  # noqa: E402


def _eval(i):
    return evaluate_instrument(i)


def bootstrap_ci(values, groups, stat=np.median, n=2000, seed=0):
    """Percentile CI, resampling whole instruments (groups)."""
    rng = np.random.default_rng(seed)
    g = np.unique(groups)
    by = {k: values[groups == k] for k in g}
    bs = [stat(np.concatenate([by[k] for k in rng.choice(g, len(g))])) for _ in range(n)]
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def _paired(tab, a, b, inst):
    """Paired comparison of method a against b over runs: median of (b - a), instrument-bootstrap CI,
    and how many runs a has the lower error."""
    diff = (tab[b] - tab[a]).values
    return {"median_" + a: float(tab[a].median()), "median_" + b: float(tab[b].median()),
            f"{a}_lower_in": f"{int((diff > 0).sum())}/{len(diff)}",
            f"median_paired_{b}_minus_{a}_nm": float(np.median(diff)),
            "ci95_by_instrument": bootstrap_ci(diff, inst, n=10000)}


def _frames_tab(f, by):
    g = f.groupby(by).agg(n=("on_target_nm", "size"), on_target_ok=("on_target_nm", lambda v: int((v < PX_NM).sum())),
                          on_target_10=("on_target_nm", lambda v: int((v < 10).sum())),
                          shape_ok=("shape_nm", lambda v: int((v < PX_NM).sum())))
    return g.reset_index()


def summarise_v3(df, refs, temps, sframes, svisits, ready):
    """Results added after the second external audit (v3)."""
    s = {}
    for setname in ["pre-declared", "extra"]:
        sub = df[df.set == setname]; o = {}
        for regime in ["realtime", "frame_ahead"]:
            t = sub[sub.regime == regime].pivot_table(index=["instrument", "programme"], columns="method", values="lat_rms")
            inst = t.index.get_level_values(0).values
            o[regime] = {"heathist_w_vs_heathist": _paired(t, "heathist_w", "heathist", inst),
                         "heathist_w_vs_twin": _paired(t, "heathist_w", "twin", inst)}
        zt = sub[sub.regime == "realtime"].pivot_table(index=["instrument", "programme"], columns="method", values="z_rms")
        o["z_rms_median_nm"] = {m: float(zt[m].median()) for m in zt.columns}
        o["z_heathist_w_lower_than_twin_in"] = f"{int((zt.heathist_w < zt.twin).sum())}/{len(zt)}"
        tp = temps[temps.set == setname]
        o["hidden_temperature_rmse_K"] = {c: {"median": float(tp[c].median()), "max": float(tp[c].max())}
                                          for c in tp.columns if c.endswith("rmse_K")}
        sf = sframes[sframes.set == setname]
        tab = _frames_tab(sf, "policy")
        tab["verified"] = sf.groupby("policy").verified.sum().reindex(tab.policy).values
        tab["verified_but_off_target"] = sf[sf.verified & (sf.on_target_nm >= PX_NM)].groupby("policy").size().reindex(tab.policy).fillna(0).astype(int).values
        o["strips"] = tab.to_dict(orient="records")
        sv = svisits[svisits.set == setname]
        o["strip_visits"] = {p: {"visits": int(len(g)), "accepted": int(g.accepted.sum()),
                                 "median_err_nm": float(g.err_nm.median()), "p95_err_nm": float(g.err_nm.quantile(0.95))}
                             for p, g in sv.groupby("policy")}
        gp = sf[sf.policy == "guarded_random_every_frame"].groupby("instrument").strip_r0.first()
        o["guarded_random_instruments_without_usable_strip"] = int(gp.isna().sum())
        rp = ready[(ready.set == setname) & (ready.rule == "twin") & ready.triggered]
        n = int(len(rp)); fails = int(rp.shape_fail.sum()) if n else 0
        o["twin_readiness"] = {"triggered": n, "shape_failures": fails, "programmes": sorted(rp.programme.unique().tolist()),
                               "one_sided_95_upper_bound_failure_rate": (1 - 0.05 ** (1 / n)) if n and fails == 0 else None}
        s[setname] = o
    rf = refs.pivot_table(index=["set", "fix_sigma", "ref_every", "instrument", "programme"], columns="method", values="lat_rms")
    s["reference_frequency_weighted_lower_rms_than_reset"] = {f"{k[0]}/sigma{k[1]:g}/every{k[2]}": f"{int((g_.heathist_w < g_.heathist).sum())}/{len(g_)}"
                                                              for k, g_ in rf.groupby(level=[0, 1, 2])}
    return s


def summarise(df, frames, cov, ready, refs, infos):
    s = {"definitions": {
        "pixel_nm": PX_NM, "lat_rms": "RMS over the whole run of the lateral (XY) error left after correction",
        "shape": "max over the 256 lines of a frame of |e_i - mean(e)| < 1 px",
        "on_target": "max over the 256 lines of |e_i| < 1 px (every line within one pixel of the intended site)",
        "ramp_frames": "frames whose predominant phase is heating or cooling"}}
    for setname in ["pre-declared", "extra"]:
        sub = df[df.set == setname]
        out = {}
        for regime in ["realtime", "frame_ahead"]:
            t = sub[sub.regime == regime].pivot_table(index=["instrument", "programme"], columns="method", values="lat_rms")
            inst = t.index.get_level_values(0).values
            r = {"n_runs": int(len(t)), "median_lat_rms_nm": {m: float(t[m].median()) for m in t.columns},
                 "twin_vs_heathist": _paired(t, "twin", "heathist", inst)}
            v1 = [m for m in ORIG_BASELINES if m in t.columns]
            ratio = (t[v1].min(axis=1) / t["twin"]).values
            r["twin_vs_best_v1_baseline_ratio_median"] = float(np.median(ratio))
            r["twin_vs_best_v1_baseline_ci95"] = bootstrap_ci(ratio, inst)
            r["twin_better_than_best_v1_baseline_in"] = f"{int((ratio > 1).sum())}/{len(ratio)}"
            out[regime] = r
        f = frames[frames.set == setname]
        g = f.groupby(["regime", "method"])[["shape_ok", "on_target_ok"]].agg(["sum", "count"])
        out["frames"] = {f"{a}/{b}": {"shape_ok": int(v[("shape_ok", "sum")]), "on_target_ok": int(v[("on_target_ok", "sum")]),
                                      "n": int(v[("shape_ok", "count")])} for (a, b), v in g.iterrows()}
        fr = f[(f.regime == "realtime") & f.phase.isin(["heat", "cool"])].groupby("method")[["shape_ok", "on_target_ok"]].agg(["sum", "count"])
        out["frames_ramp_realtime"] = {m: {"shape_ok": int(v[("shape_ok", "sum")]), "on_target_ok": int(v[("on_target_ok", "sum")]),
                                           "n": int(v[("shape_ok", "count")])} for m, v in fr.iterrows()}
        s[setname] = out
    rf = refs.groupby(["set", "fix_sigma", "ref_every", "method"]).agg(
        lat_rms_median=("lat_rms", "median"), n_frames=("n_frames", "sum"), shape_ok=("shape_ok", "sum"),
        on_target_ok=("on_target_ok", "sum"), on_target_10=("on_target_10", "sum"), on_target_5=("on_target_5", "sum"),
        ramp_frames=("ramp_frames", "sum"), ramp_on_target_ok=("ramp_on_target_ok", "sum")).reset_index()
    rf.to_csv(OUT / "reference_frequency_summary.csv", index=False)
    s["reference_frequency"] = rf.round(3).to_dict(orient="records")
    pv = refs.pivot_table(index=["set", "fix_sigma", "ref_every", "instrument", "programme"], columns="method", values="lat_rms")
    s["reference_frequency_twin_lower_rms"] = {f"{k[0]}/sigma{k[1]:g}/every{k[2]}": f"{int((g_.twin < g_.heathist).sum())}/{len(g_)}"
                                               for k, g_ in pv.groupby(level=[0, 1, 2])}
    pre = cov[cov.set == "pre-declared"]
    s["forecast_interval_coverage_95"] = {a: float(pre[a].median()) for a in "xyz"}
    s["forecast_interval_coverage_95_range"] = {a: [float(pre[a].min()), float(pre[a].max())] for a in "xyz"}
    rp = ready[ready.set == "pre-declared"]
    s["readiness_rules"] = {}
    for rule, g_ in rp.groupby("rule"):
        tr = g_[g_.triggered]
        s["readiness_rules"][rule] = {"holds": int(len(g_)), "triggered": int(len(tr)),
                                      "shape_fail": int(tr.shape_fail.sum()), "travel_fail": int(tr.travel_fail.sum()),
                                      "median_minutes_after_setpoint": float(tr.t_go_min.median()) if len(tr) else None}
    s["true_first_good_start_min_median"] = float(rp[rp.rule == "wait10"].true_min.median())
    s["phases_realtime_median_nm"] = json.loads(df[(df.regime == "realtime") & (df.set == "pre-declared")].groupby("method")[
        ["lat_heat", "lat_hold_early", "lat_hold_late", "lat_cool", "lat_rest", "z_rms"]].median().round(2).to_json())
    s["instruments"] = [{k: v for k, v in i.items() if k in ("instrument", "kf", "calib_score_nm", "sd_scale", "tau_min")} for i in infos]
    return s


def _environment():
    import platform
    import matplotlib
    import scipy
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "pandas": pd.__version__, "matplotlib": matplotlib.__version__, "platform": platform.platform()}


def main(argv=None):
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="3 instruments, written to outputs_quick/")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)
    if a.quick:
        OUT = ROOT / "outputs_quick"
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    insts = [-1, 1, 2] if a.quick else [-1] + list(range(1, 12))
    # strip-uniqueness threshold: set once on the nominal instrument's calibration run A
    from . import strips as ST
    from .evaluate import calibrate
    from .instrument import load_config
    thr, grows = ST.calibrate_guard(calibrate(load_config(), seed=1), load_config())
    ST.MARGIN_MIN = thr
    guard = {"margin_min": thr, "rows": grows}
    (OUT / "strip_guard.json").write_text(json.dumps(guard, indent=1))
    print(f"strip guard {thr:.2f} ({time.time() - t0:.0f} s)", flush=True)
    with Pool(a.workers) as pool:
        res = pool.map(_eval, insts)
    cat = lambda i: [r for x in res for r in x[i]]
    df, ready, cov, frames, refs, temps, sframes, svisits = (pd.DataFrame(cat(i)) for i in range(8))
    infos = [x[8] for x in res]
    temps.to_csv(OUT / "hidden_temperature.csv", index=False)
    sframes.to_csv(OUT / "strip_frames.csv", index=False)
    svisits.to_csv(OUT / "strip_visits.csv", index=False)
    df.to_csv(OUT / "correction_results.csv", index=False)
    frames.to_csv(OUT / "frame_quality.csv", index=False)
    cov.to_csv(OUT / "forecast_coverage.csv", index=False)
    ready.to_csv(OUT / "readiness.csv", index=False)
    refs.to_csv(OUT / "reference_frequency.csv", index=False)
    (OUT / "fitted_models.json").write_text(json.dumps({"environment": _environment(), "instruments": infos}, indent=1, default=float))
    summary = summarise(df, frames, cov, ready, refs, infos)
    summary["v3"] = summarise_v3(df, refs, temps, sframes, svisits, ready)
    summary["v3"]["strip_guard"] = {"margin_min": guard["margin_min"]}
    summary["v3"]["period_demo"] = ST.period_demo()
    summary["environment"] = _environment()
    print(f"main evaluation {time.time() - t0:.0f} s", flush=True)

    jobs = studies.placement_jobs((-1, 1) if a.quick else (-1, 1, 2, 3))
    with Pool(a.workers) as pool:
        pl = pool.map(studies.placement_one, jobs)
    pl = pd.DataFrame([r for x in pl for r in x])
    pl.to_csv(OUT / "sensor_placement.csv", index=False)
    agg = pl.groupby(["sensors", "n_extra"])[["twin", "twin_f0", "sensreg"]].median().reset_index()
    summary["placement_best_by_count"] = agg.sort_values("twin").groupby("n_extra").head(1).round(2).to_dict(orient="records")
    print(f"placement {time.time() - t0:.0f} s", flush=True)

    grid = [(r, h) for r in (1, 2, 5, 10, 20) for h in (10, 20, 40, 80)]
    with Pool(a.workers) as pool:
        sw = pd.DataFrame(pool.map(studies.sweep_one, grid))
    sw.to_csv(OUT / "rate_hold_sweep.csv", index=False)
    summary["anchors"] = studies.anchors()
    pd.DataFrame(summary["anchors"]).to_csv(OUT / "anchors.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"done {time.time() - t0:.0f} s", flush=True)
    if not a.no_figures and not a.quick:
        from . import figures
        figures.make_all()
    print(json.dumps({k: summary[k] for k in ["pre-declared"]}, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
