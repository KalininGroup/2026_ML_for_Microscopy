"""Intervals and registered primary endpoints of the mismatch ladder (results/ladder/PREREG_LADDER.md).

Why this file exists. The registered script `scripts/ladder_analyze.py` gives every point estimate in under a
second, but its tie-aware AUC loop makes the registered 5000-resample family bootstrap take about half an hour on
the 2924 confirmation maps (it was stopped after 280 s). This script computes the same statistics with rank-based
AUCs (`scipy.stats.rankdata`, average ranks, i.e. the same mid-rank definition), draws the 5000 family resamples
once (seed 1) and reuses them for every statistic, and adds what the registration names but the registered script
did not print: the paired P1 contrast and P2 on the 74 templates that were not in the dev pilot. Every point value
shared with the registered script is asserted to be identical (`--check`). The registered script is unchanged and
is used with `--n-boot 0` only: besides being slow, its per-rung coverage interval intersected the resampled index
with the rung mask (`np.intersect1d`), which silently drops repeated family draws (found in Codex's code review).
Here every interval uses the family multiplicities as weights, which is the literal cluster bootstrap. Intervals
from independent implementations differ in the third decimal because the random draws are consumed differently.

Unit of resampling: the 15 (eps, w0/w1) families; all arms and noise levels of a template stay together.

    python scripts/ladder_intervals.py --phase confirm --fov 0 --check results/ladder/analysis_confirm_fov0.json
"""
import argparse, glob, json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

DEV_TEMPLATES = tuple(range(0, 84, 7))            # the 12 templates of the dev pilot (seed 20261701)
DIAG = {"in-sample misfit": lambda r: r["misfit"], "held-out misfit": lambda r: r["heldout"],
        "held-out gap": lambda r: r["gap"],
        "fold disagreement |dtheta|": lambda r: abs(r["fold_best"][0][0] - r["fold_best"][1][0]),
        "nuisances on bound": lambda r: r["on_bound"], "bootstrap sd(theta)": lambda r: r["sd_boot"][0]}
MISFIT_BINS = (0.0, 0.1, 0.2, 0.3, 0.4, 1.0)      # exploratory calibration table (not registered)


def auc(score, y):
    """P(score of a failure > score of a non-failure), ties count one half. NaN if one class is empty."""
    y = np.asarray(y, bool)
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return float((rankdata(score)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ci(v):
    v = np.asarray(v, float)
    return [float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975))] if np.isfinite(v).any() else [None, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="confirm"); ap.add_argument("--fov", type=int, default=0)
    ap.add_argument("--dir", default="results/ladder"); ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--thr", type=float, default=0.03); ap.add_argument("--check", default="")
    ap.add_argument("--real", default="")
    a = ap.parse_args()
    files = sorted(glob.glob(f"{a.dir}/{a.phase}_fov{a.fov}_part*.json"))
    parts = [json.loads(Path(f).read_text()) for f in files]
    G = [r for p in parts for r in p["records"] if r["kind"] == "grid"]
    keys = {(r["template"], r["family"], r["dose"], r["noise"]) for r in G}
    assert len(keys) == len(G), "every template x rung x noise combination must appear exactly once"
    floor = np.array(parts[0]["loco_floor"])
    truth = np.array([r["truth"] for r in G]); est = np.array([r["est"] for r in G])
    err = est - truth
    sig = np.sqrt(np.array([r["sd_boot"] for r in G]) ** 2 + floor ** 2)
    base_err = np.array([r["baseline"] for r in G]) - truth
    fix_err = np.array([r["fixed_best"] for r in G]) - truth
    tmpl = np.array([r["template"] for r in G]); fam_id = np.array([f"{t[1]}_{t[2]}" for t in truth])
    fams = np.unique(fam_id); fam_code = np.searchsorted(fams, fam_id)
    family = np.array([r["family"] for r in G]); dose = np.array([r["dose"] for r in G]); noise = np.array([r["noise"] for r in G])
    D = {k: np.array([f(r) for r in G], float) for k, f in DIAG.items()}
    fail = np.abs(err[:, 0]) > a.thr
    fail_b = np.abs(base_err[:, 0]) > a.thr; fail_f = np.abs(fix_err[:, 0]) > a.thr
    cover = np.abs(err[:, 0]) <= 2 * sig[:, 0]
    mis = family != "in-library"; new74 = ~np.isin(tmpl, DEV_TEMPLATES)
    rng = np.random.default_rng(1)
    draws = rng.integers(0, len(fams), (a.n_boot, len(fams)))                 # family resamples, shared by all stats
    W = np.stack([np.bincount(d, minlength=len(fams)) for d in draws]).astype(float) if a.n_boot else np.zeros((0, len(fams)))

    def ratio(x, mask):
        """Point value and family-bootstrap interval of mean(x[mask]) (weights = family multiplicities)."""
        s = np.bincount(fam_code[mask], weights=np.asarray(x, float)[mask], minlength=len(fams))
        n = np.bincount(fam_code[mask], minlength=len(fams)).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            b = (W @ s) / (W @ n)
        return dict(value=float(s.sum() / n.sum()) if n.sum() else None, ci95=ci(b), n=int(n.sum()))

    # ---- registered primary endpoint P1 and its companions (paired per map; mismatch arms only) -------------
    def contrast(x, y, mask):
        return ratio(np.asarray(x, float) - np.asarray(y, float), mask)

    p1 = dict(contrast="failure rate (registered estimator) - failure rate (official Baseline), 16 mismatch arms pooled",
              ours=ratio(fail, mis), baseline=ratio(fail_b, mis), fixed_calibration=ratio(fail_f, mis),
              ours_minus_baseline=contrast(fail, fail_b, mis), ours_minus_fixed=contrast(fail, fail_f, mis),
              by_noise={str(n): contrast(fail, fail_b, mis & (noise == n)) for n in np.unique(noise)},
              new74=contrast(fail, fail_b, mis & new74),
              mae_theta=dict(ours=ratio(np.abs(err[:, 0]), mis), baseline=ratio(np.abs(base_err[:, 0]), mis),
                             fixed_calibration=ratio(np.abs(fix_err[:, 0]), mis),
                             ours_minus_baseline=contrast(np.abs(err[:, 0]), np.abs(base_err[:, 0]), mis)),
              in_library=dict(ours=ratio(fail, ~mis), baseline=ratio(fail_b, ~mis), fixed_calibration=ratio(fail_f, ~mis)))
    rungs = {}
    for f in sorted(set(family)):
        for d in sorted(set(dose[family == f])):
            m = (family == f) & (dose == d)
            rungs[f"{f}|{d}"] = dict(
                n=int(m.sum()), fail=ratio(fail, m), baseline_fail=ratio(fail_b, m), fixed_fail=ratio(fail_f, m),
                ours_minus_baseline=contrast(fail, fail_b, m), ours_minus_fixed=contrast(fail, fail_f, m),
                mae_theta=ratio(np.abs(err[:, 0]), m), baseline_mae_theta=ratio(np.abs(base_err[:, 0]), m),
                fixed_mae_theta=ratio(np.abs(fix_err[:, 0]), m), bias_theta=ratio(err[:, 0], m),
                fixed_bias_theta=ratio(fix_err[:, 0], m), baseline_bias_theta=ratio(base_err[:, 0], m),
                mae_eps=ratio(np.abs(err[:, 1]), m), same_w=ratio(np.abs(np.array([r["best"][2] for r in G]) - truth[:, 2]) < 1e-6, m),
                cover2s=ratio(cover, m), cover1s=ratio(np.abs(err[:, 0]) <= sig[:, 0], m),
                z_rms=float(np.sqrt(np.mean((err[m, 0] / sig[m, 0]) ** 2))),
                **{f"mean {k}": ratio(D[k], m) for k in D})
    # ---- AUCs with shared resamples ---------------------------------------------------------------------------
    members = [np.where(fam_code == k)[0] for k in range(len(fams))]
    thr_list = (a.thr, 0.02, 0.04)
    subsets = {"all": np.ones(len(G), bool), "new74": new74, "noise1": noise == 1.0, "noise2": noise == 2.0}
    point = {s: {t: {d: auc(D[d][m], (np.abs(err[m, 0]) > t)) for d in D} for t in thr_list} for s, m in subsets.items()}
    B = {s: {t: {d: np.full(a.n_boot, np.nan) for d in D} for t in thr_list} for s in subsets}
    for b in range(a.n_boot):
        idx = np.concatenate([members[k] for k in draws[b]])
        for s, m in subsets.items():
            ii = idx[m[idx]]
            if not len(ii):
                continue
            ae = np.abs(err[ii, 0])
            for d in D:
                rk = rankdata(D[d][ii])
                for t in thr_list:
                    y = ae > t
                    n1 = int(y.sum()); n0 = len(y) - n1
                    if n1 and n0:
                        B[s][t][d][b] = (rk[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    aucs = {s: {d: dict(auc=point[s][a.thr][d], ci95=ci(B[s][a.thr][d])) for d in D} for s in subsets}

    def diff(s, t, d1, d2):
        return dict(value=point[s][t][d1] - point[s][t][d2], ci95=ci(B[s][t][d1] - B[s][t][d2]))

    p2 = dict(contrast="AUC(held-out gap) - AUC(bootstrap sd(theta))",
              **{s: diff(s, a.thr, "held-out gap", "bootstrap sd(theta)") for s in subsets},
              threshold_sensitivity={str(t): diff("all", t, "held-out gap", "bootstrap sd(theta)") for t in thr_list[1:]})
    secondary = {f"AUC({d}) - AUC(in-sample misfit)": diff("all", a.thr, d, "in-sample misfit")
                 for d in D if d != "in-sample misfit"}
    secondary["AUC(bootstrap sd(theta)) - AUC(held-out misfit)"] = diff("all", a.thr, "bootstrap sd(theta)", "held-out misfit")
    # ---- exploratory: does the uncertainty survive as the misfit grows? ---------------------------------------
    calib = {}
    for lo, hi in zip(MISFIT_BINS[:-1], MISFIT_BINS[1:]):
        m = (D["in-sample misfit"] >= lo) & (D["in-sample misfit"] < hi)
        if m.any():
            calib[f"{lo}-{hi}"] = dict(n=int(m.sum()), fail=ratio(fail, m), cover2s=ratio(cover, m),
                                       mae_theta=ratio(np.abs(err[:, 0]), m), mean_sigma_theta=ratio(sig[:, 0], m),
                                       baseline_fail=ratio(fail_b, m), fixed_fail=ratio(fail_f, m))
    out = dict(panel=parts[0]["panel"], phase=a.phase, fov=a.fov, files=files, n_boot=a.n_boot, seed=1,
               resampling_unit="(eps, w0/w1) family", n_families=int(len(fams)), n_templates=int(len(set(tmpl))),
               n_grid_maps=len(G), failure_threshold=a.thr, dev_templates=list(DEV_TEMPLATES),
               n_new74_templates=int(len(set(tmpl[new74]))), failure_rate=ratio(fail, np.ones(len(G), bool)),
               P1=p1, P2=p2, auc=aucs, secondary=secondary, rungs=rungs, calibration_by_misfit_exploratory=calib,
               synthetic_range={d: dict(min=float(D[d].min()), median=float(np.median(D[d])), q95=float(np.quantile(D[d], 0.95)),
                                        max=float(D[d].max())) for d in D},
               utc=parts[-1].get("utc"))
    if a.real:
        rr = json.loads(Path(a.real).read_text())["records"]
        out["real"] = [dict(panel=r["family"], est=r["est"], sd_boot=r["sd_boot"],
                            **{d: float(f(r)) for d, f in DIAG.items()},
                            fraction_of_synthetic_maps_below={d: float(np.mean(D[d] < f(r))) for d, f in DIAG.items()},
                            beyond_every_synthetic_map={d: bool(f(r) > D[d].max()) for d, f in DIAG.items()}) for r in rr]
    if a.check:
        ref = json.loads(Path(a.check).read_text())
        assert ref["n_grid_maps"] == len(G) and abs(ref["failure_rate"] - fail.mean()) < 1e-12
        for d in D:
            assert abs(ref["auc"][d]["auc"] - aucs["all"][d]["auc"]) < 1e-12, d
            for t in ("0.02", "0.04"):
                assert abs(ref["threshold_sensitivity"][t][d] - point["all"][float(t)][d]) < 1e-12, (d, t)
        assert abs(ref["primary"]["value"] - p2["all"]["value"]) < 1e-12
        for k, v in ref["arms"].items():
            f, d, n = k.split("|"); m = (family == f) & (dose == float(d)) & (noise == float(n))
            assert v["n"] == m.sum() and abs(v["fail"] - fail[m].mean()) < 1e-12 and abs(v["cover2s"] - cover[m].mean()) < 1e-12
            assert abs(v["baseline_fail"] - fail_b[m].mean()) < 1e-12 and abs(v["fixed_fail"] - fail_f[m].mean()) < 1e-12
        out["parity_with_registered_script"] = dict(file=a.check, identical_point_values=True)
        print("parity with the registered script: identical point values")
    dst = Path(a.dir) / f"intervals_{a.phase}_fov{a.fov}.json"
    dst.write_text(json.dumps(out, indent=1))
    f3 = lambda v: "n/a" if v is None else f"{v:+.3f}"
    show = lambda x: f"{f3(x.get('value', x.get('auc')))} [{f3(x['ci95'][0])}, {f3(x['ci95'][1])}]"
    print("maps", len(G), "templates", out["n_templates"], "families", len(fams), "failure rate", show(out["failure_rate"]))
    print("P1 ours", show(p1["ours"]), "baseline", show(p1["baseline"]), "fixed", show(p1["fixed_calibration"]))
    print("P1 ours - baseline", show(p1["ours_minus_baseline"]), "| ours - fixed", show(p1["ours_minus_fixed"]),
          "| new74", show(p1["new74"]), "| by noise", {k: show(v) for k, v in p1["by_noise"].items()})
    print("MAE theta ours", show(p1["mae_theta"]["ours"]), "baseline", show(p1["mae_theta"]["baseline"]),
          "fixed", show(p1["mae_theta"]["fixed_calibration"]))
    print("P2", {s: show(p2[s]) for s in subsets}, "thr", {k: show(v) for k, v in p2["threshold_sensitivity"].items()})
    for d in D:
        print(f"AUC {d:28s}", show(aucs["all"][d]), "| new74", show(aucs["new74"][d]))
    for k, v in secondary.items():
        print(k, show(v))
    for k, v in rungs.items():
        print(f"{k:18s} fail {show(v['fail'])} base {f3(v['baseline_fail']['value'])} fixed {f3(v['fixed_fail']['value'])} "
              f"d(base) {show(v['ours_minus_baseline'])} d(fixed) {show(v['ours_minus_fixed'])} cov2s {show(v['cover2s'])} "
              f"bias {f3(v['bias_theta']['value'])} zrms {v['z_rms']:.2f}")
    for k, v in calib.items():
        print(f"misfit {k:8s} n={v['n']:4d} fail {show(v['fail'])} cover2s {show(v['cover2s'])} MAE {show(v['mae_theta'])}")
    print("synthetic range", {d: (round(v["median"], 3), round(v["max"], 3)) for d, v in out["synthetic_range"].items()})
    if a.real:
        print("real", json.dumps(out["real"]))


if __name__ == "__main__":
    main()
