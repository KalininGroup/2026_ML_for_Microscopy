"""Reconcile the original runner files and export aggregate evidence. No prediction code.

Run from the root via .venv/bin/python -m notes.phase2.analyze dev OUTPUT
or .venv/bin/python -m notes.phase2.analyze CONFIRMED_RUN_ID OUTPUT.
Requires a complete existing record. Never generates a new key or invokes a worker.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import cascade_hunters as ch
import numpy as np
from scipy.stats import binom

from evaluation.check import verify
from evaluation.protocol import BASE, FULL, cases, evaluate
from src.synthetic import FIELDS
from .provenance import CONTROL, FINAL, LEVELS, git, read, sha
from .verify import reconcile, record

SPECS = [CONTROL, *FINAL]
PROFILE = ("miscalibrated", "mixed", "noisy-tip", "warm-broad")
FREEZE = Path("evaluation/freezes/phase2.json")


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False, default=lambda x: x.tolist())
        f.write("\n")


def stratum_counts(answers, size):
    for level in LEVELS:
        for profile in PROFILE:
            assert sum(a["level"] == level and a["profile"] == profile for a in answers.values()) == size


def authenticated_holdout(r):
    """Reconstruct only a completed, already scored cohort, then match its transport digest."""
    assert r["split"] == "holdout" and r["target"] == "phase2" and r["status"] == "complete"
    freeze = read(FREEZE)
    assert freeze["frozen"] and freeze["candidates"] == SPECS and r["configs"].keys() == set(SPECS)
    assert r["revision"] == git("log", "-1", "--format=%H", "--", str(FREEZE))
    assert all(r[k] == freeze[k] for k in ("protocol", "dataset", "lock_sha256"))
    assert not git("diff", "--name-only", r["revision"], "HEAD", "--", "src", "evaluation", "configs", "approaches", "uv.lock")
    keyfile = Path("runs", r["id"], "private.json")
    for p in (keyfile, keyfile.parent):
        assert p.absolute() == p.resolve() and not (p.stat().st_mode & 0o077)
    key = read(keyfile)["key"]
    assert hashlib.sha256(key.encode()).hexdigest() == r["key_sha256"]
    verify("theory")
    answers, by_id = {}, {}
    for pid, sample, truth in cases("holdout", key):
        answers[pid] = truth
        by_id[pid] = sample
    assert len(answers) == 240
    digest = hashlib.sha256()
    for pid in sorted(answers):
        digest.update(pid.encode())
        for k in FIELDS:
            digest.update(by_id[pid][k].tobytes())
    assert digest.hexdigest() == r["inputs_sha256"]
    stratum_counts(answers, 20)
    return answers


def matrix(records, answers):
    """Validate predictions and independent hit arithmetic against the pinned scorer."""
    ids = list(answers)
    n = len(ids)
    values, widths, timing = [], {}, {}
    for spec, r in zip(SPECS, records, strict=True):
        out = r["outputs"][spec]
        path = Path("runs", r["id"], out["csv"])
        assert evaluate(path, answers, n // 3) == out["metrics"]
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == ["id", *(FULL if spec == "a2/window2" else BASE)]
            rows = {row["id"]: row for row in reader}
        values.append([[float(rows[i][k]) for k in BASE] for i in ids])
        if spec == "a2/window2":
            widths[spec] = np.array([[float(rows[i][k]) for k in FULL[3:]] for i in ids])
        timing[spec] = dict(run_id=r["id"], prediction_seconds=out["seconds"],
                            ms_per_map_including_setup=1000 * out["seconds"] / n)
    truth = np.array([[answers[i][k] for k in BASE] for i in ids], float)
    coords = np.array(values).transpose(1, 0, 2)
    vocab = {tuple(row[k] for k in BASE) for row in ch.theory_index()}
    assert len(vocab) == 86 and all(tuple(v) in vocab for v in coords.reshape(-1, 3))
    assert all(tuple(v) in vocab for v in truth)
    errs = np.abs(coords - truth[:, None, :])
    dt, de, dr = errs.transpose(2, 0, 1)
    exact = (errs < 1e-6).all(axis=2)
    near = (dt <= 0.021) & (de <= 1.0001) & (dr < 1e-6)
    nominal = (dt <= 0.02 + 1e-12) & (de <= 1 + 1e-12) & (dr < 1e-6)
    assert np.array_equal(nominal, near)
    level = np.array([answers[i]["level"] for i in ids])
    profile = np.array([answers[i]["profile"] for i in ids])
    weights = np.array([LEVELS.index(l) + 1 for l in level])
    sigma = widths["a2/window2"]
    covered = (errs[:, 2, :2] <= 2 * sigma[:, :2] + 1e-9).all(axis=1)
    ticks = weights @ near
    for j, (spec, r) in enumerate(zip(SPECS, records, strict=True)):
        m = r["outputs"][spec]["metrics"]
        assert abs(ticks[j] / (2*n) - m["overall"]) < 1e-12
        for l in LEVELS:
            mask = level == l
            assert near[mask, j].mean() == m[l]["near"] and exact[mask, j].mean() == m[l]["exact"]
            for arr, key in [(dt, "mean_dtheta"), (de, "mean_deps")]:
                assert abs(arr[mask, j].mean() - m[l][key]) < 1e-12
            assert m[l]["coverage_2sigma"] == (covered[mask].mean() if j == 2 else None)
    return dict(level=level, profile=profile, weights=weights, near=near, exact=exact,
                dt=dt, de=de, ratio=dr < 1e-6, covered=covered, sigma=sigma,
                timing=timing, ticks=ticks, distinct_triples=len(set(map(tuple, truth))))


def paired(mask, hits, i, j):
    a, b = hits[mask, i], hits[mask, j]
    return dict(gained=int((a & ~b).sum()), lost=int((b & ~a).sum()),
                neither=int((~a & ~b).sum()), both=int((a & b).sum()))


def summary(m):
    level, profile = m["level"], m["profile"]
    groups = {}
    for l in ("all", *LEVELS):
        for p in ("all", *PROFILE):
            mask = ((level == l) | (l == "all")) & ((profile == p) | (p == "all"))
            n = int(mask.sum())
            rows = {}
            for j, spec in enumerate(SPECS):
                def counts(field):
                    return int(m[field][mask, j].sum())
                def avg(field):
                    return float(m[field][mask, j].mean())
                row = dict(n=n, near_n=counts("near"), exact_n=counts("exact"), ratio_n=counts("ratio"),
                           near=avg("near"), exact=avg("exact"), ratio_accuracy=avg("ratio"),
                           theta_mae_deg=avg("dt"), eps_mae=avg("de"),
                           coverage_2sigma=None, near_vs_baseline=paired(mask, m["near"], j, 0),
                           exact_vs_baseline=paired(mask, m["exact"], j, 0))
                if l == "all":
                    row["weighted_near"] = sum(
                        w * float(m["near"][mask & (level == name), j].mean())
                        for w, name in enumerate(LEVELS, 1)
                    ) / 6
                if j == 2:
                    row.update(coverage_2sigma=float(m["covered"][mask].mean()),
                               covered_n=int(m["covered"][mask].sum()),
                               mean_full_width_theta_deg=4*m["sigma"][mask, 0].mean(),
                               mean_full_width_eps=4*m["sigma"][mask, 1].mean())
                rows[spec] = row
            groups[l + "/" + p] = rows
    return dict(n=len(level), distinct_triples=m["distinct_triples"], timing=m["timing"], groups=groups)


def intervals(x, tail=0.025):
    return np.quantile(x, [tail, 1-tail], axis=0, method="linear").tolist()


def bootstrap(m, plan, by_cell=False):
    """One shared draw of indices for every method and statistic in a replicate."""
    rng = np.random.default_rng(plan["seed"])
    reps = plan["replicates"]
    w = np.zeros((reps, len(SPECS)), dtype=np.int64)
    e = np.zeros_like(w)
    for weight, lvl in enumerate(LEVELS, 1):
        for p in PROFILE if by_cell else (None,):
            pool = np.flatnonzero((m["level"] == lvl) & ((p is None) | (m["profile"] == p)))
            assert len(pool) == (20 if by_cell else 80)
            draw = rng.choice(pool, (reps, len(pool)), replace=True)
            w += weight * m["near"][draw].sum(axis=1)
            e += m["exact"][draw].sum(axis=1)
    return w, e


def exact_p(counts, diff):
    """Absolute weighted signed-tail probability conditional on discordances."""
    pmf = np.array([1.])
    total = 0
    for weight, k in enumerate(counts, 1):
        k = int(k)
        total += weight*k
        mass = np.zeros(weight*k+1)
        mass[::weight] = binom.pmf(np.arange(k+1), k, 0.5)
        pmf = np.convolve(pmf, mass)
    assert abs(pmf.sum() - 1) < 1e-12
    return float(pmf[abs(2*np.arange(total+1)-total) >= abs(diff)].sum() / pmf.sum())


def holm(p):
    order = np.argsort(p, kind="stable")
    adjusted = np.zeros(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(np.array(p)[order] * np.arange(len(p), 0, -1)))
    return adjusted


def select(qualified, m, denominator):
    if not qualified:
        return [CONTROL]
    best = max(m["ticks"][j] for j in qualified)
    tied = [j for j in qualified if (best - m["ticks"][j]) / denominator < 0.02]
    def rank(j):
        return (-int(m["exact"][:, j].sum()), -int(m["ratio"][:, j].sum()),
                round(100 * m["dt"][:, j].sum()), round(m["de"][:, j].sum()),
                m["timing"][SPECS[j]]["prediction_seconds"], SPECS[j])
    return [SPECS[j] for j in sorted(tied, key=rank)]


def confirmation(m, freeze):
    n = len(m["near"])
    assert n == 240
    denom = 2*n
    w, e = bootstrap(m, freeze["resampling"])
    fixed, _ = bootstrap(m, freeze["resampling"], True)
    checks = []
    mask = np.ones(n, bool)
    for lhs, rhs, threshold in freeze["contrasts"]:
        i, j = SPECS.index(lhs), SPECS.index(rhs)
        ticks = int(m["ticks"][i] - m["ticks"][j])
        nes = m["near"][:, i] != m["near"][:, j]
        discord = [int(nes[m["level"] == l].sum()) for l in LEVELS]
        draws = (w[:, i]-w[:, j])/denom
        ci = intervals(draws, .005)
        checks.append(dict(lhs=lhs, rhs=rhs, practical_min=threshold, ticks=ticks, delta=ticks/denom,
                           ci95=intervals(draws), ci99=ci, fixed_mix_ci95=intervals((fixed[:, i]-fixed[:, j])/denom),
                           p_exchange=exact_p(discord, ticks), discord_by_level=discord,
                           near=paired(mask, m["near"], i, j), exact=paired(mask, m["exact"], i, j),
                           exact_delta=(m["exact"][:, i].sum()-m["exact"][:, j].sum())/n,
                           exact_ci95=intervals((e[:, i]-e[:, j])/n)))
    qualified = []
    for c, p in zip(checks, holm([c["p_exchange"] for c in checks]), strict=True):
        lo, hi = c["ci99"]
        c["p_holm"] = float(p)
        direction = 1 if lo > 0 else -1 if hi < 0 else 0
        c["resolved_direction"] = direction if p <= .05 else 0
        c["point_meets_magnitude"] = abs(c["delta"]) >= c["practical_min"]
        if c["rhs"] == CONTROL and c["resolved_direction"] == 1 and c["delta"] >= c["practical_min"]:
            qualified.append(SPECS.index(c["lhs"]))
    ranked = select(qualified, m, denom)
    stats = {}
    for j, spec in enumerate(SPECS):
        stats[spec] = dict(ticks=int(m["ticks"][j]), weighted_ci95=intervals(w[:, j]/denom),
                           exact_ci95=intervals(e[:, j]/n))
        if m["near"][:, j].all():
            stats[spec]["pooled_miss_upper95_if_zero"] = 1 - .05**(1/n)
    pairs = [dict(lhs=first, rhs=second, near=paired(mask, m["near"], i, j),
                  exact=paired(mask, m["exact"], i, j))
             for i, first in enumerate(SPECS) for j, second in enumerate(SPECS[:i])]
    sigma = m["sigma"][:, 0]
    risk = []
    for idx in np.array_split(np.argsort(sigma, kind="stable"), 3):
        risk.append(dict(n=len(idx), min_sigma=sigma[idx].min(), max_sigma=sigma[idx].max(),
                         near_misses=int((~m["near"][idx, 2]).sum()),
                         exact_misses=int((~m["exact"][idx, 2]).sum()),
                         covered_n=int(m["covered"][idx].sum())))
    return dict(contrasts=checks, methods=stats, descriptive_pairs=pairs, a2_theta_sigma_tertiles=risk,
                qualifying=[SPECS[j] for j in qualified], practical_tie_order=ranked, recommendation=ranked[0],
                all_miss_near=int((~m["near"].any(axis=1)).sum()),
                all_miss_exact=int((~m["exact"].any(axis=1)).sum()))


def reviewed(r):
    """Keep all official aggregates, with no labeled cases, guesses or key material."""
    out = r.copy()
    if r["split"] == "tune":
        out.update(interpretation="Exact reproduction of the Phase 1 aggregate metrics and prediction digest.",
                   limitations="Same fixed 60 tuning observations. No new evidence for selection.")
    elif r["split"] == "dev":
        out.update(interpretation="External diagnostic against the verified official baseline.",
                   limitations="Known development population. No selection, debugging or optimization.")
    else:
        out.update(interpretation="Single locked five-method comparison. See notes/phase2/report.md for decisions.",
                   limitations="New simulator realizations only. One cohort, known grid, no experimental validation.")
    return out


def export_dev(folder):
    archive, tune, base, dev = reconcile()
    save(folder / "tuning.json", dict(historical=archive, replays=list(map(reviewed, tune))))
    verify("theory")
    verify("pseudo/dev")
    answers = ch.dev_answers()
    # The official set is balanced by difficulty only, unlike the synthetic cohorts.
    assert len(answers) == 60 and {a["profile"] for a in answers.values()} == set(PROFILE)
    assert all(sum(a["level"] == l for a in answers.values()) == 20 for l in LEVELS)
    for r in base:
        path = Path("runs", r["id"], r["outputs"][CONTROL]["csv"])
        assert evaluate(path, answers, 20) == r["outputs"][CONTROL]["metrics"]
    m = matrix([base[0], *dev], answers)
    data = summary(m)
    data["records"] = list(map(reviewed, base + dev))
    data["timing"][CONTROL]["repeat_prediction_seconds"] = base[1]["outputs"][CONTROL]["seconds"]
    save(folder / "development.json", data)


def export_cohort(folder, run_id):
    if not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{32}", run_id):
        raise ValueError("Expected an existing complete runner ID")
    r = record(Path("runs", run_id))
    answers = authenticated_holdout(r)
    m = matrix([r] * len(SPECS), answers)
    save(folder / "holdout.json", dict(summary(m), record=reviewed(r),
                                      analysis=confirmation(m, read(FREEZE))))


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("population")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    assert args.output.absolute() == args.output.resolve()
    args.output.mkdir(exist_ok=True, parents=True)
    print(datetime.now(timezone.utc).isoformat(), git("rev-parse", "HEAD"))
    if args.population == "dev":
        export_dev(args.output)
    else:
        export_cohort(args.output, args.population)


if __name__ == "__main__":
    main()
