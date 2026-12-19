"""Sensitivity, retained-signal, degeneracy and discrimination audit (theory + labeled training draws only).

Usage: .venv/bin/python approaches/a3/audit.py REFS.npz DIAG.npz FIT.json OUT.json

- Matched changes: adjacent available grid points along one axis with the other two fixed, slope per step
  (theta 0.02 deg, eps 1, w0w1 0.1); full grid and balanced common support (theta 1.00-1.08, eps {4,6,8,10}, all r).
- Retained signal B_ja = median_pairs |dmu|/h / max(median_i |f - b - mu_true|, s_min) on diagnostic draws, overall,
  by level and by profile, with availability.
- Joint ambiguity: local Jacobian in step units scaled by fitted s_j, singular values; most confusable template
  pairs outside near tolerance in scaled feature space per family.
- Discrimination: truth vs immediate same-slice neighbours on each draw (Huber distance on a feature set, common
  coordinates, half credit for ties or unresolved, equal weight per draw within an axis); per feature and for
  relative vs absolute sets; paired relative-minus-absolute differences on miscalibrated and mixed draws with
  whole-draw resampling within levels (10,000 replicates, seed 3103).
- Mirror diagnostic (separate, symmetry dependent): (R1+ + R1-)/(R2+ + R2-) in outward coordinates versus the
  reference R1/R2 ratio; pairing error rate; one-sided rr control.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from fit import template_index  # noqa: E402
from matcher import Matcher, huber  # noqa: E402
from variants import ABS_ENERGY, ABS_GEOMETRY, ASYM, CORE_ENERGY, CORE_GEOMETRY, VARIANTS, WEIGHT  # noqa: E402

AXES = ("theta", "eps", "w0w1")
STEP = {"theta": 0.02, "eps": 1.0, "w0w1": 0.1}
LEVELS = ("easy", "medium", "hard")
PROFILES = ("noisy-tip", "warm-broad", "miscalibrated", "mixed")
REPS, SEED = 10000, 3103
SETS = {
    "geometry_relative": {"g": CORE_GEOMETRY}, "geometry_absolute": {"g": ABS_GEOMETRY},
    "energy_relative": {"e": CORE_ENERGY}, "energy_absolute": {"e": ABS_ENERGY},
    "weight": {"w": WEIGHT}, "asym": {"a": ASYM},
    "core": VARIANTS["core"]["families"], "absolute": VARIANTS["absolute"]["families"],
}


def neighbours(P, balanced=False):
    """{axis: [(p, q, h)]} adjacent pairs along axis with the other two coordinates equal (p < q in value)."""
    keep = np.ones(len(P), bool)
    if balanced:
        keep = (P[:, 0] <= 1.0801) & np.isin(P[:, 1], (4, 6, 8, 10))
    out = {}
    for a, ax in enumerate(AXES):
        others = [b for b in range(3) if b != a]
        pairs = []
        groups = {}
        for i in np.flatnonzero(keep):
            groups.setdefault(tuple(np.round(P[i, others], 4)), []).append(i)
        for idx in groups.values():
            idx = sorted(idx, key=lambda i: P[i, a])
            for p, q in zip(idx[:-1], idx[1:]):
                pairs.append((p, q, (P[q, a] - P[p, a]) / STEP[ax]))
        out[ax] = pairs
    return out


def matched_changes(mu, names, P):
    res = {}
    for label, bal in (("full", False), ("balanced", True)):
        nb = neighbours(P, bal)
        res[label] = {}
        for j, k in enumerate(names):
            res[label][k] = {}
            for ax, pairs in nb.items():
                s = np.array([(mu[q, j] - mu[p, j]) / h for p, q, h in pairs])
                ok = np.isfinite(s)
                if not ok.any():
                    res[label][k][ax] = dict(pairs=len(pairs), available=0)
                    continue
                s = s[ok]
                res[label][k][ax] = dict(pairs=len(pairs), available=int(ok.sum()), median=float(np.median(s)),
                                         q25=float(np.percentile(s, 25)), q75=float(np.percentile(s, 75)),
                                         frac_positive=float(np.mean(s > 0)), median_abs=float(np.median(np.abs(s))))
    return res


def retained(mu, names, P, F, ptrue, fit, level, profile, mc):
    out = {}
    for j, k in enumerate(names):
        fe = fit["features"][k]
        if "scale" not in fe:
            continue
        err = np.abs(F[:, j] - fe["bias"] - mu[ptrue, j])
        avail = np.isfinite(err)
        strata = {"all": np.ones(len(F), bool)}
        strata.update({f"level/{l}": level == l for l in LEVELS})
        strata.update({f"profile/{p}": profile == p for p in PROFILES})
        out[k] = {}
        for sname, m in strata.items():
            e = err[m & avail]
            den = max(float(np.median(e)), fe["floor"]) if e.size else float("nan")
            row = dict(n=int(m.sum()), availability=float(avail[m].mean()), median_error=float(np.median(e))
                       if e.size else None, denominator=den)
            for ax in AXES:
                num = mc["full"][k][ax].get("median_abs")
                row[f"B_{ax}"] = (num / den) if (num is not None and np.isfinite(den)) else None
            out[k][sname] = row
    return out


def jacobian(mu, names, P, fit, feats):
    """Median singular values of the scaled local Jacobian over templates with all three axes available."""
    cols = [names.index(k) for k in feats]
    s = np.array([fit["features"][k]["scale"] for k in feats])
    nb = neighbours(P)
    svals, weak, n_full = [], [], 0
    for p in range(len(P)):
        Jp = np.full((len(feats), 3), np.nan)
        for a, ax in enumerate(AXES):
            d = [((mu[q, cols] - mu[pp, cols]) / h) for pp, q, h in nb[ax] if p in (pp, q)]
            if d:
                Jp[:, a] = np.mean(d, axis=0)
        if np.isfinite(Jp).all():
            n_full += 1
            u, sv, vt = np.linalg.svd(Jp / s[:, None], full_matrices=False)
            svals.append(sv)
            weak.append(np.abs(vt[-1]))
    svals = np.array(svals)
    return dict(templates_full_rank_data=n_full, median_singular_values=np.median(svals, 0).tolist(),
                q10_smallest=float(np.percentile(svals[:, -1], 10)), median_condition=float(np.median(
                    svals[:, 0] / np.maximum(svals[:, -1], 1e-12))),
                weak_direction_mean_abs=dict(zip(AXES, np.mean(weak, 0).round(3).tolist())))


def confusable(mu, names, P, fit, sets, top=10):
    """Closest template pairs outside near tolerance under each feature set (RMS scaled difference)."""
    out = {}
    far = ((np.abs(P[:, None, 0] - P[None, :, 0]) > 0.021) | (np.abs(P[:, None, 1] - P[None, :, 1]) > 1.0001)
           | (np.abs(P[:, None, 2] - P[None, :, 2]) > 1e-6))
    iu = np.triu_indices(len(P), 1)
    dist = {}
    for sname, feats in sets.items():
        cols = [names.index(k) for k in feats]
        s = np.array([fit["features"][k]["scale"] for k in feats])
        Z = mu[:, cols] / s
        dist[sname] = np.sqrt(np.mean((Z[:, None, :] - Z[None, :, :]) ** 2, axis=2))
    base = dist["core"]
    order = [i for i in np.argsort(base[iu]) if far[iu[0][i], iu[1][i]]][:top]
    out["closest_core_pairs"] = [
        dict(p=P[iu[0][i]].tolist(), q=P[iu[1][i]].tolist(),
             **{f"rms_{k}": float(v[iu[0][i], iu[1][i]]) for k, v in dist.items()}) for i in order]
    for sname, d in dist.items():
        v = d[iu][far[iu]]
        out[f"{sname}_far_pairs_rms_lt_1"] = float(np.mean(v < 1.0))
        out[f"{sname}_far_pairs_diff_r_rms_lt_1"] = float(np.mean(
            v[(np.abs(P[iu[0], 2] - P[iu[1], 2]) > 1e-6)[far[iu]]] < 1.0))
    return out


def discrimination(mu, names, P, F, ptrue, fit, families):
    """Per-draw, per-axis truth-vs-neighbour credit (1 win, 0.5 tie/unresolved, 0 loss); NaN if no neighbour."""
    used = sorted({k for v in families.values() for k in v})
    params = dict(families=families, fallback={}, bias={k: fit["features"][k]["bias"] for k in used},
                  scale={k: fit["features"][k]["scale"] for k in used})
    rows = [dict(theta=a, eps=b, w0w1=c) for a, b, c in P]
    m = Matcher(rows, mu, names, params)
    nb = neighbours(P)
    adj = {ax: {} for ax in AXES}
    for ax, pairs in nb.items():
        for p, q, _ in pairs:
            adj[ax].setdefault(p, []).append(q)
            adj[ax].setdefault(q, []).append(p)
    credit = np.full((len(F), 3), np.nan)
    for i in range(len(F)):
        f = dict(zip(names, F[i]))
        D, J, _ = m.distances(f)
        p = ptrue[i]
        for a, ax in enumerate(AXES):
            qs = adj[ax].get(p, [])
            if not qs:
                continue
            if D is None:
                credit[i, a] = 0.5
                continue
            credit[i, a] = np.mean([1.0 if D[p] < D[q] else 0.5 if D[p] == D[q] else 0.0 for q in qs])
    return credit


def boot_mean(x, level, reps=REPS, seed=SEED):
    ok = np.isfinite(x)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(ok & (level == l)) for l in LEVELS]
    groups = [g for g in groups if g.size]
    n = sum(g.size for g in groups)
    vals = np.empty(reps)
    for r in range(reps):
        vals[r] = sum(x[g[rng.integers(0, g.size, g.size)]].sum() for g in groups) / n
    return dict(estimate=float(np.nanmean(x[ok])), lo=float(np.percentile(vals, 2.5)),
                hi=float(np.percentile(vals, 97.5)), n=int(n), reps=reps, seed=seed)


def per_feature_discrimination(mu, names, P, F, ptrue, fit):
    nb = neighbours(P)
    out = {}
    for j, k in enumerate(names):
        fe = fit["features"][k]
        if "scale" not in fe or not np.isfinite(mu[:, j]).all():
            continue
        z = (F[:, j][:, None] - fe["bias"] - mu[None, :, j]) / fe["scale"]
        out[k] = {}
        for a, ax in enumerate(AXES):
            adj = {}
            for p, q, _ in nb[ax]:
                adj.setdefault(p, []).append(q)
                adj.setdefault(q, []).append(p)
            cr = []
            for i in range(len(F)):
                qs = adj.get(ptrue[i], [])
                if not qs:
                    continue
                if not np.isfinite(F[i, j]):
                    cr.append(0.5)
                    continue
                dp = huber(z[i, ptrue[i]], 1.5)
                cr.append(np.mean([1.0 if dp < huber(z[i, q], 1.5) else 0.5 if dp == huber(z[i, q], 1.5)
                                   else 0.0 for q in qs]))
            out[k][ax] = float(np.mean(cr)) if cr else None
    return out


def mirror(refs, d, ptrue):
    names = list(refs["features"])
    tmpl = refs["mu"][:, names.index("R1")] / refs["mu"][:, names.index("R2")]
    S = d["sides"]   # R1+, R2+, R1-, R2- (outward coordinates)
    est = (S[:, 0] + S[:, 2]) / (S[:, 1] + S[:, 3])
    one = S[:, 0] / S[:, 1]
    res = est - tmpl[ptrue]
    res1 = one - tmpl[ptrue]
    out = {}
    for p in PROFILES + ("all",):
        m = np.ones(len(res), bool) if p == "all" else d["profile"] == p
        r, r1 = res[m], res1[m]
        ok, ok1 = np.isfinite(r), np.isfinite(r1)
        out[p] = dict(n=int(m.sum()), paired_available=float(ok.mean()),
                      median_abs_residual=float(np.median(np.abs(r[ok]))) if ok.any() else None,
                      pairing_error_rate=float(np.mean(np.abs(r[ok]) > 0.05)) if ok.any() else None,
                      one_sided_available=float(ok1.mean()),
                      one_sided_median_abs_residual=float(np.median(np.abs(r1[ok1]))) if ok1.any() else None)
    return out


def main(refs_path, diag_path, fit_path, out_path):
    refs, d = np.load(refs_path), np.load(diag_path)
    fit = json.loads(Path(fit_path).read_text())
    names = list(refs["features"])
    mu = refs["mu"]
    P = np.column_stack([refs["theta"], refs["eps"], refs["w0w1"]])
    ptrue = template_index(refs, d["theta"], d["eps"], d["w0w1"])
    F, level, profile = d["F"], d["level"], d["profile"]
    res = {"n": int(len(F)), "index_range": [int(d["index"].min()), int(d["index"].max()) + 1],
           "templates": int(len(P))}
    mc = matched_changes(mu, names, P)
    res["matched_changes"] = mc
    res["retained_signal"] = retained(mu, names, P, F, ptrue, fit, level, profile, mc)
    res["jacobian"] = {s: jacobian(mu, names, P, fit, f) for s, f in (
        ("core", CORE_GEOMETRY + CORE_ENERGY + WEIGHT), ("absolute", ABS_GEOMETRY + ABS_ENERGY + WEIGHT),
        ("geometry_relative", CORE_GEOMETRY), ("energy_relative", CORE_ENERGY))}
    res["confusable"] = confusable(mu, names, P, fit, {
        "core": CORE_GEOMETRY + CORE_ENERGY + WEIGHT, "geometry": CORE_GEOMETRY, "energy": CORE_ENERGY,
        "weight": WEIGHT, "absolute": ABS_GEOMETRY + ABS_ENERGY + WEIGHT})
    res["feature_discrimination"] = per_feature_discrimination(mu, names, P, F, ptrue, fit)
    credit = {s: discrimination(mu, names, P, F, ptrue, fit, fam) for s, fam in SETS.items()}
    disc = {}
    for s, c in credit.items():
        disc[s] = {}
        for a, ax in enumerate(AXES):
            row = {"all": boot_mean(c[:, a], level)}
            for p in PROFILES:
                m = profile == p
                row[p] = boot_mean(np.where(m, c[:, a], np.nan), level)
            disc[s][ax] = row
    res["discrimination"] = disc
    pairs = (("geometry_relative", "geometry_absolute"), ("energy_relative", "energy_absolute"),
             ("core", "absolute"))
    h2 = {}
    for rel, ab in pairs:
        h2[f"{rel}-minus-{ab}"] = {}
        for prof in ("miscalibrated", "mixed", "noisy-tip", "warm-broad"):
            m = profile == prof
            h2[f"{rel}-minus-{ab}"][prof] = {
                ax: boot_mean(np.where(m, credit[rel][:, a] - credit[ab][:, a], np.nan), level)
                for a, ax in enumerate(AXES)}
    res["h2_paired"] = h2
    res["mirror_diagnostic"] = mirror(refs, d, ptrue)
    Path(out_path).write_text(json.dumps(res, indent=1, sort_keys=True))
    print("feature discrimination (truth closer than same-slice neighbour; 0.5 = no information):")
    for k, v in res["feature_discrimination"].items():
        print(f"  {k:8s} " + "  ".join(f"{ax} {v[ax]:.3f}" if v[ax] is not None else f"{ax} -" for ax in AXES))
    print("set discrimination, all profiles / miscalibrated / mixed:")
    for s in SETS:
        print(f"  {s:18s} " + "  ".join(
            f"{ax} {disc[s][ax]['all']['estimate']:.3f}/{disc[s][ax]['miscalibrated']['estimate']:.3f}/"
            f"{disc[s][ax]['mixed']['estimate']:.3f}" for ax in AXES))
    print("H2 paired relative - absolute (estimate [95% CI]):")
    for k, v in h2.items():
        for prof in ("miscalibrated", "mixed"):
            print(f"  {k:40s} {prof:13s} " + "  ".join(
                f"{ax} {v[prof][ax]['estimate']:+.3f} [{v[prof][ax]['lo']:+.3f},{v[prof][ax]['hi']:+.3f}]"
                for ax in AXES))
    print("jacobian:", json.dumps(res["jacobian"]))
    print("mirror:", json.dumps(res["mirror_diagnostic"]))


if __name__ == "__main__":
    main(*sys.argv[1:5])
