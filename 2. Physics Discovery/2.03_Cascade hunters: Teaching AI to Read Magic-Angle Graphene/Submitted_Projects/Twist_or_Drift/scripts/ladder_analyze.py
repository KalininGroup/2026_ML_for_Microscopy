"""Analysis of the mismatch ladder (see scripts/mismatch_ladder.py and results/ladder/PREREG_LADDER.md).

Unit of analysis: the generating template (paired across arms); intervals: bootstrap over the 15 (eps, w0/w1)
families, 5000 resamples, seed 1. Failure: |theta_hat - theta_true| > 0.03 deg (sensitivity: 0.02, 0.04).

    python scripts/ladder_analyze.py --phase confirm --fov 0 [--real results/ladder/real_fov0.json]
"""
import argparse, glob, json
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--phase", default="confirm"); ap.add_argument("--fov", type=int, default=0)
ap.add_argument("--dir", default="results/ladder"); ap.add_argument("--real", default="")
ap.add_argument("--n-boot", type=int, default=5000); ap.add_argument("--thr", type=float, default=0.03)
a = ap.parse_args()
files = sorted(glob.glob(f"{a.dir}/{a.phase}_fov{a.fov}_part*.json"))
parts = [json.loads(Path(f).read_text()) for f in files]
recs = [r for p in parts for r in p["records"]]
floor = np.array(parts[0]["loco_floor"])
G = [r for r in recs if r["kind"] == "grid"]
R = [r for r in recs if r["kind"] == "ref"]
DIAG = {"in-sample misfit": lambda r: r["misfit"], "held-out misfit": lambda r: r["heldout"],
        "held-out gap": lambda r: r["gap"], "fold disagreement |dtheta|": lambda r: abs(r["fold_best"][0][0] - r["fold_best"][1][0]),
        "nuisances on bound": lambda r: r["on_bound"], "bootstrap sd(theta)": lambda r: r["sd_boot"][0]}


def auc(score, y):
    """Probability that a failure has a larger score than a non-failure (ties count one half)."""
    score, y = np.asarray(score, float), np.asarray(y, bool)
    if y.all() or (~y).all():
        return np.nan
    from scipy.stats import rankdata
    rank = rankdata(score, method="average")
    return float((rank[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


err = np.array([np.array(r["est"]) - np.array(r["truth"]) for r in G])
sig = np.sqrt(np.array([r["sd_boot"] for r in G]) ** 2 + floor ** 2)
fam_id = np.array([f"{r['truth'][1]}_{r['truth'][2]}" for r in G])
fams = np.unique(fam_id)
fail = np.abs(err[:, 0]) > a.thr
cover = np.abs(err[:, 0]) <= 2 * sig[:, 0]
arm = np.array([f"{r['family']}|{r['dose']}|{r['noise']}" for r in G])
base_err = np.array([np.array(r["baseline"]) - np.array(r["truth"]) for r in G])
fix_err = np.array([np.array(r["fixed_best"]) - np.array(r["truth"]) for r in G])
D = {k: np.array([f(r) for r in G], float) for k, f in DIAG.items()}
rng = np.random.default_rng(1)
members = {f: np.where(fam_id == f)[0] for f in fams}


# Codex correction, 2026-12-17. Preserve multiplicity of repeated families
# in *all* bootstrap statistics. Draw a new set of replicates for each
# interval, with the original generator and draw order. A paired contrast
# always uses the same draw for both terms. This is equivalent to explicitly
# concatenating all sampled families, including duplicates, then ranking.
gid = np.searchsorted(fams, fam_id)
n_fam = len(fams)
n_pos = np.bincount(gid[fail], minlength=n_fam)
n_neg = np.bincount(gid[~fail], minlength=n_fam)


def draw_weights():
    ij = rng.choice(n_fam, size=(a.n_boot, n_fam))
    indices = ij + (n_fam * np.arange(len(ij)))[:, None]
    return np.bincount(indices.ravel(), minlength=n_fam * len(ij)).reshape(len(ij), n_fam).astype(float)


def interval(v):
    assert np.isfinite(v).any(), "No bootstrap sample with both classes"
    return np.nanquantile(v, [0.025, 0.975]).tolist()


def ratio(x, z):
    return np.divide(x, z, out=np.full_like(x, np.nan, dtype=float), where=z > 0)


def coverage_interval(m):
    # Repeated families contribute repeated copies. Set intersections would
    # incorrectly strip this multiplicity.
    W = draw_weights()
    total = np.bincount(gid[m], minlength=n_fam)
    covered = np.bincount(gid[m][cover[m]], minlength=n_fam)
    return interval(ratio(W @ covered, W @ total))


def wins(score):
    # Entry (i, j) counts comparisons of positive cases in family i with
    # negative cases in j. A tie receives exactly one half.
    assert np.isfinite(score).all()
    z = np.zeros((n_fam, n_fam))
    for j in range(n_fam):
        ref = np.sort(score[(gid == j) & ~fail])
        n = np.searchsorted(ref, score[fail], side="left") + np.searchsorted(ref, score[fail], side="right")
        z[:, j] = np.bincount(gid[fail], weights=n * 0.5, minlength=n_fam)
    return z


U = {d: wins(z) for d, z in D.items()}


def bootstrap_auc(d, other=None):
    W = draw_weights()
    M = U[d] if other is None else U[d] - U[other]
    num = np.sum((W @ M) * W, axis=1)
    return interval(ratio(num, (W @ n_pos) * (W @ n_neg)))


for d, score in D.items():
    # Direct, independent rank statistic for unweighted measurements.
    assert np.isclose(U[d].sum() / (n_pos.sum() * n_neg.sum()), auc(score, fail), rtol=0, atol=1e-12)


arms = {}
for k in sorted(set(arm), key=lambda s: (s.split("|")[0] != "in-library", s.split("|")[0], float(s.split("|")[1]), float(s.split("|")[2]))):
    m = np.where(arm == k)[0]
    arms[k] = dict(n=int(len(m)), mae_theta=float(np.abs(err[m, 0]).mean()), mae_eps=float(np.abs(err[m, 1]).mean()),
                   bias_theta=float(err[m, 0].mean()), bias_eps=float(err[m, 1].mean()),
                   same_w=float(np.mean(np.abs(np.array([G[i]["best"][2] - G[i]["truth"][2] for i in m])) < 1e-6)),
                   fail=float(fail[m].mean()), cover2s=float(cover[m].mean()),
                   cover2s_ci=coverage_interval(m)
                   if a.n_boot else None,
                   baseline_mae_theta=float(np.abs(base_err[m, 0]).mean()), baseline_fail=float((np.abs(base_err[m, 0]) > a.thr).mean()),
                   fixed_mae_theta=float(np.abs(fix_err[m, 0]).mean()), fixed_fail=float((np.abs(fix_err[m, 0]) > a.thr).mean()),
                   **{f"mean {d}": float(D[d][m].mean()) for d in D})
loco = np.array([np.array(r["loco"]) - np.array(r["truth"]) for r in G if "loco" in r])
aucs = {d: dict(auc=auc(D[d], fail), ci95=bootstrap_auc(d)) for d in D}
primary = dict(contrast="AUC(held-out gap) - AUC(bootstrap sd(theta))",
               value=aucs["held-out gap"]["auc"] - aucs["bootstrap sd(theta)"]["auc"],
               ci95=bootstrap_auc("held-out gap", "bootstrap sd(theta)"))
secondary = {f"AUC({d}) - AUC(in-sample misfit)": dict(
    value=aucs[d]["auc"] - aucs["in-sample misfit"]["auc"],
    ci95=bootstrap_auc(d, "in-sample misfit"))
    for d in ("held-out gap", "held-out misfit", "fold disagreement |dtheta|")}
# cross-fitted alarm: threshold = 95th percentile of non-failures in the other families
alarm = {}
for d in D:
    tp = fp = 0
    for f in fams:
        tr, te = fam_id != f, fam_id == f
        thr = np.quantile(D[d][tr & ~fail], 0.95)
        tp += int((D[d][te & fail] > thr).sum()); fp += int((D[d][te & ~fail] > thr).sum())
    alarm[d] = dict(sensitivity=tp / max(int(fail.sum()), 1), false_alarm=fp / max(int((~fail).sum()), 1),
                    global_threshold=float(np.quantile(D[d][~fail], 0.95)))
noise_ctrl = {d: dict(noise1=float(D[d][(arm == "in-library|0.0|1.0")].mean()) if (arm == "in-library|0.0|1.0").any() else None,
                      noise2=float(D[d][(arm == "in-library|0.0|2.0")].mean()) if (arm == "in-library|0.0|2.0").any() else None) for d in D}
refs = {}
for name in sorted({r["family"] for r in R}):
    rr = [r for r in R if r["family"] == name]
    e = np.array([r["est"] for r in rr])
    refs[name] = dict(n=len(rr), kind=rr[0]["ref_kind"], truth=rr[0]["truth"], est_mean=e.mean(0).tolist(), est_sd=e.std(0).tolist(),
                      theta_error=None if rr[0]["truth"] is None else float(e[:, 0].mean() - rr[0]["truth"][0]),
                      **{d: float(np.mean([f(r) for r in rr])) for d, f in DIAG.items()},
                      alarm_rate={d: float(np.mean([f(r) > alarm[d]["global_threshold"] for r in rr])) for d, f in DIAG.items()})
out = dict(panel=parts[0]["panel"], phase=a.phase, files=files, n_grid_maps=len(G), n_templates=len({r["template"] for r in G}),
           n_families=len(fams), failure_threshold=a.thr, failure_rate=float(fail.mean()), loco_floor=floor.tolist(),
           loco=dict(n=len(loco), rms=np.sqrt((loco ** 2).mean(0)).tolist() if len(loco) else None,
                     fail=float((np.abs(loco[:, 0]) > a.thr).mean()) if len(loco) else None),
           arms=arms, auc=aucs, primary=primary, secondary=secondary, alarm_crossfit=alarm, noise_control=noise_ctrl, references=refs,
           threshold_sensitivity={str(t): {d: auc(D[d], np.abs(err[:, 0]) > t) for d in D} for t in (0.02, 0.04)},
           maps_per_min=[p["timing"]["maps_per_min"] for p in parts])
if a.real:
    rr = json.loads(Path(a.real).read_text())["records"]
    out["real"] = [dict(panel=r["family"], est=r["est"], **{d: float(f(r)) for d, f in DIAG.items()},
                        alarm={d: bool(f(r) > alarm[d]["global_threshold"]) for d, f in DIAG.items()},
                        percentile_among_synthetic={d: float(np.mean(D[d] <= f(r))) for d, f in DIAG.items()}) for r in rr]
dst = Path(a.dir) / f"analysis_{a.phase}_fov{a.fov}.json"
dst.write_text(json.dumps(out, indent=1))
print("panel", out["panel"], "maps", len(G), "templates", out["n_templates"], "failure rate", round(out["failure_rate"], 3))
for k, v in arms.items():
    print(f"{k:26s} n={v['n']:3d} MAE th {v['mae_theta']:.4f} eps {v['mae_eps']:.2f} fail {v['fail']:.2f} cov {v['cover2s']:.2f} | "
          f"base fail {v['baseline_fail']:.2f} fixed fail {v['fixed_fail']:.2f} | misfit {v['mean in-sample misfit']:.3f} "
          f"gap {v['mean held-out gap']:.3f} sd {v['mean bootstrap sd(theta)']:.4f} bound {v['mean nuisances on bound']:.1f}")
print("AUC", {d: (round(v["auc"], 3), [round(x, 3) for x in v["ci95"]]) for d, v in aucs.items()})
print("primary", primary)
print("alarm", {d: (round(v["sensitivity"], 2), round(v["false_alarm"], 2)) for d, v in alarm.items()})
print("refs", {k: (v["truth"], [round(x, 3) for x in v["est_mean"]], round(v["in-sample misfit"], 3), round(v["held-out gap"], 3)) for k, v in refs.items()})
if a.real:
    print("real", json.dumps(out["real"]))
