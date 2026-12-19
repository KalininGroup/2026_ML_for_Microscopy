"""LithoGuard v2 benchmark: reproducible multi-scenario comparison against v1.

Simulation only. Every method receives the same simulated diagnostic
observations (seeded per family / truth / time step / coupon). Ground truth is
used only by the evaluator to score developed patterns.

Usage:  python run_v2_benchmark.py [--quick] [--workers N]
Outputs: results_v2/benchmark_v2.csv, summary_v2.json, uq_v2.csv,
         policy_logs.jsonl, examples_v2.npz, environment.json
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse, csv, json, platform, sys, zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
from twinlitho import TwinLitho, geometry, metrics
from calibration import calibrate, coupon, uncertainty_map
from calibration_v2 import (calibrate_subpixel, posterior_subpixel, make_twin, ensemble_from_samples,
                            risk_map_twins, expected_iou_twins)
from lithoguard import optimize
from autonomy import run_policy
import scenarios_v2 as S

OUT = Path(__file__).parent / "results_v2"
N_TRUTHS = 12
WRITE_TIME = 2


def tasks(quick=False):
    n = 3 if quick else N_TRUTHS
    out = []
    for i, (name, truth) in enumerate(S.V1_CONDITIONS):
        cases = [(f, s) for f in ("lines", "dots", "rings") for s in range(100, 104)]
        out.append(("v1 conditions", name, i, truth, cases[:3] if quick else cases))
    for fam in S.FAMILIES:
        for i, truth in enumerate(S.family_truths(fam, n)):
            out.append((fam, f"{fam} #{i}", i, truth, S.geometry_cases(i)))
    for i, truth in enumerate(S.drifting_truths(n)):
        out.append((S.DRIFT_FAMILY, f"drift #{i}", i, truth, S.geometry_cases(i)))
    return out


def edge_band(target, width=3):
    from scipy.ndimage import binary_dilation, binary_erosion
    t = target.astype(bool)
    return binary_dilation(t, iterations=width) & ~binary_erosion(t, iterations=width)


def uq_metrics(risk, developed, target, predicted_nominal):
    """risk: predicted probability of development; developed: truth outcome."""
    band = edge_band(target) | developed | (risk > 0)
    y = developed.astype(float)
    err = predicted_nominal != developed       # pixels the point-estimate twin gets wrong
    flagged = (risk > 0) & (risk < 1)
    return dict(brier_band=float(np.mean((risk[band] - y[band]) ** 2)),
                errors=int(err.sum()),
                error_recall=float(flagged[err].mean()) if err.any() else np.nan,
                flagged_fraction=float(flagged.mean()))


def run_task(task):
    family, label, idx, truth, cases = task
    seed_base = zlib.crc32(f"{family}|{idx}".encode())  # deterministic, independent of order
    drifting = isinstance(truth, S.DriftingTruth)
    at = (lambda t: truth.at(t)) if drifting else (lambda t: truth)
    write_truth = at(WRITE_TIME) if drifting else truth
    cache = {}

    def acquire(t, dose):
        key = (t, zlib.crc32(np.ascontiguousarray(dose).tobytes()))
        if key not in cache:
            rng = np.random.default_rng([seed_base, t, key[1]])
            cache[key] = at(t).observe(dose, rng)
        return cache[key]

    prior = S.PRIOR
    d0 = coupon()
    o0 = acquire(0, d0)
    t0 = perf_counter(); e_v1, _ = calibrate(d0, o0, prior); ms_v1 = (perf_counter() - t0) * 1e3
    t0 = perf_counter(); e_v2, info = calibrate_subpixel(d0, o0, prior); ms_v2 = (perf_counter() - t0) * 1e3
    samples, summ = posterior_subpixel(d0, o0, prior, n=6, seed=seed_base % 10000, estimate=e_v2, info=info)
    ens = ensemble_from_samples(e_v2, samples)
    nominal_twin = TwinLitho(prior)
    rows, uq, logs, examples = [], [], [], {}
    truth_desc = (truth.base.describe() | dict(vx=truth.vx, vy=truth.vy)) if drifting else truth.describe()
    for f, s in cases:
        m = geometry(f, s)
        doses, ms = {}, {}

        def timed(name, fn):
            t = perf_counter(); doses[name] = fn(); ms[name] = (perf_counter() - t) * 1e3
        timed("Open-loop physics", lambda: nominal_twin.inverse(m)[0])
        timed("Open-loop robust (v1)", lambda: optimize(m, nominal_twin, True))
        timed("Calibrated physics (v1 calib)", lambda: TwinLitho(e_v1).inverse(m)[0])
        timed("LithoGuard v1 adaptive", lambda: optimize(m, TwinLitho(e_v1), False))
        timed("v2 calibrated (1 diag)", lambda: optimize(m, make_twin(e_v2), False))
        timed("v2 posterior-robust (1 diag)", lambda: optimize(m, make_twin(e_v2), models=ens))
        t = perf_counter()
        dose_auto, log, extra = run_policy(m, acquire, prior, write_time=WRITE_TIME, seed=seed_base % 10000)
        ms["v2 autonomous (2 diag)"] = (perf_counter() - t) * 1e3
        doses["v2 autonomous (2 diag)"] = dose_auto
        doses["ablation: autonomous, nominal only"] = extra["candidates"]["nominal"]
        doses["ablation: autonomous, robust only"] = extra["candidates"]["robust"]
        if drifting:
            # Control: re-diagnose at t=1 and plan with the latest static estimate (same 2 diagnostics budget).
            d1 = coupon()
            e_last, _ = calibrate_subpixel(d1, acquire(1, d1), prior)
            timed("control: v2 re-diagnose t=1 (2 diag)", lambda: optimize(m, make_twin(e_last), False))
        n_diag = {"v2 autonomous (2 diag)": 2, "ablation: autonomous, nominal only": 2,
                  "ablation: autonomous, robust only": 2, "control: v2 re-diagnose t=1 (2 diag)": 2,
                  "Open-loop physics": 0, "Open-loop robust (v1)": 0}
        for name, d in doses.items():
            assert np.isfinite(d).all() and d.min() >= 0 and d.max() <= prior.cap + 1e-8, name
            mask = write_truth.forward(d) >= 1
            rows.append(dict(family=family, truth=label, geometry=f, seed=s, method=name,
                             diagnostics=n_diag.get(name, 1), ms=ms.get(name, np.nan),
                             mean_dose=float(d.mean()), **metrics(mask, m, prior.pitch)))
        # Uncertainty quality: v1 scenario-disagreement map vs v2 predictive map
        dv1 = doses["LithoGuard v1 adaptive"]
        dev_v1 = write_truth.forward(dv1) >= 1
        r_v1 = uncertainty_map(dv1, e_v1)
        u1 = uq_metrics(r_v1, dev_v1, m, TwinLitho(e_v1).forward(dv1) >= 1)
        dev_a = write_truth.forward(dose_auto) >= 1
        r_v2 = risk_map_twins(dose_auto, extra["eval_twins"])
        u2 = uq_metrics(r_v2, dev_a, m, make_twin(extra["center"]).forward(dose_auto) >= 1)
        actual = metrics(dev_a, m, prior.pitch)["IoU"]
        pred = log["candidates"][log["choice"]]["expected_iou"]
        pred_v1 = metrics(TwinLitho(e_v1).forward(dv1) >= 1, m, prior.pitch)["IoU"]
        uq.append(dict(family=family, truth=label, geometry=f, seed=s,
                       **{f"v1_{k}": v for k, v in u1.items()}, **{f"v2_{k}": v for k, v in u2.items()},
                       v1_predicted_iou=pred_v1, v1_actual_iou=metrics(dev_v1, m, prior.pitch)["IoU"],
                       v2_predicted_iou=pred, v2_actual_iou=actual))
        logs.append(dict(family=family, truth=label, geometry=f, seed=s, truth_params=truth_desc,
                         v1_estimate=dict(dx=e_v1.dx, dy=e_v1.dy, gain=e_v1.gain, core=e_v1.core),
                         v2_single=dict(dx=e_v2[0].dx + e_v2[1], dy=e_v2[0].dy + e_v2[2], gain=e_v2[0].gain,
                                        core=e_v2[0].core, fraction=e_v2[0].fraction,
                                        misfit_ratio=info["misfit_ratio"], noise_sigma=info["noise_sigma"],
                                        noise_sigma_modelfree=info["noise_sigma_modelfree"],
                                        posterior=summ),
                         calib_ms=dict(v1=ms_v1, v2=ms_v2), policy=log))
        if (family == S.DRIFT_FAMILY and idx == 0 and f == cases[0][0]) or \
           (family == "v1 conditions" and idx == 0 and (f, s) == ("dots", 101)):
            examples[family] = dict(target=m, observed=o0, coupon=d0,
                                    fit=make_twin(e_v2).forward(d0),
                                    v1_mask=dev_v1, auto_mask=dev_a, auto_dose=dose_auto,
                                    v1_risk=r_v1, v2_risk=r_v2)
    return rows, uq, logs, examples


def cluster_bootstrap(values_by_truth, n=2000, seed=0):
    """95% CI of the mean, resampling hidden processes (clusters) with replacement."""
    rng = np.random.default_rng(seed)
    keys = list(values_by_truth)
    arr = [np.asarray(values_by_truth[k]) for k in keys]
    stats = []
    for _ in range(n):
        pick = rng.integers(0, len(arr), len(arr))
        stats.append(np.mean(np.concatenate([arr[i] for i in pick])))
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def summarize(rows, uq):
    from scipy.stats import wilcoxon
    out = {"methods": [], "paired_vs_v1": [], "uq": []}
    fams = list(dict.fromkeys(r["family"] for r in rows))
    methods = list(dict.fromkeys(r["method"] for r in rows))
    for fam in fams:
        for meth in methods:
            rs = [r for r in rows if r["family"] == fam and r["method"] == meth]
            if not rs:
                continue
            by = {}
            for r in rs:
                by.setdefault(r["truth"], []).append(r["IoU"])
            lo, hi = cluster_bootstrap(by)
            edge = [r["edge_nm"] for r in rs if np.isfinite(r["edge_nm"])]
            out["methods"].append(dict(family=fam, method=meth, n_cases=len(rs), n_truths=len(by),
                                       IoU=float(np.mean([r["IoU"] for r in rs])), IoU_ci95=[lo, hi],
                                       Dice=float(np.mean([r["Dice"] for r in rs])),
                                       edge_nm=float(np.mean(edge)) if edge else None,
                                       missing_contours=len(rs) - len(edge),
                                       mean_dose=float(np.mean([r["mean_dose"] for r in rs])),
                                       ms=float(np.nanmean([r["ms"] for r in rs])),
                                       diagnostics=rs[0]["diagnostics"]))
        base = {(r["truth"], r["geometry"], r["seed"]): r["IoU"] for r in rows
                if r["family"] == fam and r["method"] == "LithoGuard v1 adaptive"}
        for meth in methods:
            if meth == "LithoGuard v1 adaptive":
                continue
            pairs = [(r["truth"], r["IoU"] - base[(r["truth"], r["geometry"], r["seed"])]) for r in rows
                     if r["family"] == fam and r["method"] == meth]
            if not pairs:
                continue
            diffs = np.array([p[1] for p in pairs])
            by = {}
            for t, dlt in pairs:
                by.setdefault(t, []).append(dlt)
            lo, hi = cluster_bootstrap(by, seed=1)
            nz = diffs[np.abs(diffs) > 1e-12]
            p = float(wilcoxon(nz).pvalue) if len(nz) >= 6 else None
            out["paired_vs_v1"].append(dict(family=fam, method=meth, mean_delta_IoU=float(diffs.mean()),
                                            ci95=[lo, hi], wins=int((diffs > 1e-9).sum()),
                                            losses=int((diffs < -1e-9).sum()), ties=int((np.abs(diffs) <= 1e-9).sum()),
                                            wilcoxon_p=p))
    for fam in fams:
        us = [u for u in uq if u["family"] == fam]
        def m(k):
            v = np.array([u[k] for u in us], float)
            return float(np.nanmean(v)) if np.isfinite(v).any() else None
        pv2 = np.array([u["v2_predicted_iou"] for u in us]); av2 = np.array([u["v2_actual_iou"] for u in us])
        pv1 = np.array([u["v1_predicted_iou"] for u in us]); av1 = np.array([u["v1_actual_iou"] for u in us])
        out["uq"].append(dict(family=fam, n=len(us),
                              v1_brier_band=m("v1_brier_band"), v2_brier_band=m("v2_brier_band"),
                              v1_error_recall=m("v1_error_recall"), v2_error_recall=m("v2_error_recall"),
                              v1_flagged_fraction=m("v1_flagged_fraction"), v2_flagged_fraction=m("v2_flagged_fraction"),
                              v1_iou_prediction_mae=float(np.mean(np.abs(pv1 - av1))),
                              v2_iou_prediction_mae=float(np.mean(np.abs(pv2 - av2))),
                              v1_iou_overconfidence=float(np.mean(pv1 - av1)),
                              v2_iou_overconfidence=float(np.mean(pv2 - av2))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="3 truths per family, 3 cases for v1 conditions")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ts = tasks(args.quick)
    start = perf_counter()
    rows, uq, logs, examples = [], [], [], {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, (r, u, l, e) in enumerate(ex.map(run_task, ts)):
            rows += r; uq += u; logs += l; examples.update(e)
            print(f"[{k + 1}/{len(ts)}] {ts[k][1]} done", flush=True)
    wall = perf_counter() - start
    with (out / "benchmark_v2.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (out / "uq_v2.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(uq[0])); w.writeheader(); w.writerows(uq)
    with (out / "policy_logs.jsonl").open("w") as fh:
        for l in logs:
            fh.write(json.dumps(l, default=float) + "\n")
    summary = summarize(rows, uq)
    summary["wall_seconds"] = wall
    summary["quick"] = args.quick
    (out / "summary_v2.json").write_text(json.dumps(summary, indent=2))
    flat = {f"{fam}|{k}": v for fam, d in examples.items() for k, v in d.items()}
    np.savez_compressed(out / "examples_v2.npz", **flat)
    import scipy, matplotlib
    (out / "environment.json").write_text(json.dumps(dict(
        python=sys.version, platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__,
        matplotlib=matplotlib.__version__, workers=args.workers, n_truths=N_TRUTHS, write_time=WRITE_TIME,
        note="L-BFGS-B results can differ in the last digits across BLAS builds/machines; "
             "see results_v2/v1_reproduction for the measured size of this effect."), indent=2))
    for r in summary["methods"]:
        print(f"{r['family'][:28]:28s} {r['method'][:40]:40s} IoU {r['IoU']:.3f} [{r['IoU_ci95'][0]:.3f},{r['IoU_ci95'][1]:.3f}] n={r['n_cases']}")
    for r in summary["paired_vs_v1"]:
        print("PAIRED", r)
    for r in summary["uq"]:
        print("UQ", r)
    print(f"wall {wall:.1f}s")


if __name__ == "__main__":
    main()
