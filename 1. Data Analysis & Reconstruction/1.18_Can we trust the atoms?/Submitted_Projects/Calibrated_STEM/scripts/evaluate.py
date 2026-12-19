"""Score prediction CSVs with the official starter evaluator and add trust analyses.

For each method in outputs/predictions/<dataset>-<split>/:
  * official scorer (atoms_challenge.run.evaluate) -> outputs/scores/<dataset>-<split>/<method>/
  * scene-group bootstrap 95 % CIs of pooled F1 and mean matched error (groups resampled)
  * per-noise-level breakdown
  * fine-grained selective curves (coverage 5..100 %): accepted failure rate, reliable yield,
    pooled F1 and matched error of accepted images (error vs retained coverage), AURC
  * column trust audit (methods with extras): AUROC of 1-confidence for false-positive
    reported columns ("invented"), precision of "erased" flags, sigma coverage
Writes outputs/scores/<dataset>-<split>/report.json.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from atoms_challenge.data import read_manifest, read_sample
from atoms_challenge.metrics import match_coordinates
from atoms_challenge.run import evaluate
from sklearn.metrics import roc_auc_score

from trustatoms.data import PREPARED, ROOT


def read_rows(path):
    with Path(path).open(newline="") as fh:
        return list(csv.DictReader(fh))


def group_bootstrap(per_image, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for r in per_image:
        groups[r["group_id"]].append(r)
    keys = sorted(groups)
    agg = {k: np.array([[sum(int(r[c]) for r in groups[k]) for c in ("tp", "fp", "fn")] +
                        [sum(float(r["matched_distance_sum_px"]) for r in groups[k])]], float)[0] for k in keys}
    A = np.stack([agg[k] for k in keys])
    f1s, errs = [], []
    for _ in range(n_boot):
        s = A[rng.integers(0, len(keys), len(keys))].sum(0)
        f1s.append(2 * s[0] / (2 * s[0] + s[1] + s[2]))
        errs.append(s[3] / max(s[0], 1))
    return {"f1_ci": [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))],
            "err_ci": [float(np.percentile(errs, 2.5)), float(np.percentile(errs, 97.5))],
            "n_groups": len(keys)}


def selective(per_image, fracs=np.linspace(0.05, 1.0, 20)):
    rows = sorted(per_image, key=lambda r: (-float(r["image_confidence"]), r["image_id"]))
    out = []
    n = len(rows)
    for f in fracs:
        k = max(1, int(np.ceil(n * f)))
        acc = rows[:k]
        tp = sum(int(r["tp"]) for r in acc)
        fp = sum(int(r["fp"]) for r in acc)
        fn = sum(int(r["fn"]) for r in acc)
        dist = sum(float(r["matched_distance_sum_px"]) for r in acc)
        fails = sum(float(r["f1"]) < 0.8 for r in acc)
        out.append({"coverage": k / n, "accepted_failure_rate": fails / k, "reliable_yield": (k - fails) / n,
                    "f1": 2 * tp / max(2 * tp + fp + fn, 1), "mean_error_px": dist / max(tp, 1),
                    "mean_image_f1": float(np.mean([float(r["f1"]) for r in acc]))})
    # AURC on per-image risk = 1 - F1, ranked by confidence
    risks = np.array([1 - float(r["f1"]) for r in rows])
    aurc = float(np.mean(np.cumsum(risks) / np.arange(1, n + 1)))
    oracle = float(np.mean(np.cumsum(np.sort(risks)) / np.arange(1, n + 1)))
    return out, aurc, oracle


def audit(dataset, split, extras_path, erased_path):
    ds = PREPARED / dataset
    rows = read_manifest(ds, split)
    ex = defaultdict(list)
    for r in read_rows(extras_path):
        ex[r["image_id"]].append(r)
    er = defaultdict(list)
    for r in read_rows(erased_path):
        er[r["image_id"]].append(r)
    lab, conf, sig, err = [], [], [], []
    er_tp = er_n = n_missed = 0
    flag_fp = flag_n = 0
    for row in rows:
        _, ref = read_sample(ds, row)
        pr = ex.get(row["image_id"], [])
        xy = np.array([[float(p["x"]), float(p["y"])] for p in pr]).reshape(-1, 2)
        pairs, d = match_coordinates(xy, ref, 2.0)
        l = np.zeros(len(xy), bool)
        l[pairs[:, 0]] = True
        e = np.full(len(xy), np.nan)
        e[pairs[:, 0]] = d
        lab += list(l)
        conf += [float(p["confidence"]) for p in pr]
        sig += [float(p["sigma_px"]) for p in pr]
        err += list(e)
        flag_n += sum(int(p["unsupported"]) for p in pr)
        flag_fp += sum(int(p["unsupported"]) and not l[i] for i, p in enumerate(pr))
        # erased: does an erased candidate recover a reference column the method missed?
        missed = np.setdiff1d(np.arange(len(ref)), pairs[:, 1])
        n_missed += len(missed)
        exy = np.array([[float(p["x"]), float(p["y"])] for p in er.get(row["image_id"], [])]).reshape(-1, 2)
        if len(exy):
            pe, _ = match_coordinates(exy, ref[missed], 2.0) if len(missed) else (np.empty((0, 2)), None)
            er_tp += len(pe)
            er_n += len(exy)
    lab, conf, sig, err = map(np.array, (lab, conf, sig, err))
    out = {"n_columns": int(len(lab)), "n_false_positive": int((~lab).sum())}
    if (~lab).any() and lab.any():
        out["invented_auroc"] = float(roc_auc_score(~lab, 1 - conf))
    out["unsupported_flags"] = int(flag_n)
    out["unsupported_flag_precision"] = float(flag_fp / flag_n) if flag_n else None
    out["unsupported_flag_recall"] = float(flag_fp / max((~lab).sum(), 1)) if (~lab).any() else None
    out["erased_flags"] = int(er_n)
    out["erased_flag_precision"] = float(er_tp / er_n) if er_n else None
    # precision depends on how many columns the method misses (base rate); recall and review
    # burden are the comparable quantities across methods
    out["erased_flag_recall"] = float(er_tp / n_missed) if n_missed else None
    out["erased_flags_per_image"] = float(er_n / max(len(rows), 1))
    out["n_missed_columns"] = int(n_missed)
    m = lab & np.isfinite(err)
    if m.any():
        out["sigma_coverage"] = {str(q): float(np.mean(err[m] < sig[m] * np.sqrt(-2 * np.log(1 - q))))
                                 for q in (0.5, 0.68, 0.9, 0.95)}
        out["median_sigma_px"] = float(np.median(sig[m]))
        bins = np.quantile(sig[m], np.linspace(0, 1, 6))
        idx = np.clip(np.digitize(sig[m], bins[1:-1]), 0, 4)
        out["rms_err_by_sigma_bin"] = [(float(np.mean(sig[m][idx == b])), float(np.sqrt(np.mean(err[m][idx == b] ** 2) / 2)))
                                       for b in range(5) if (idx == b).any()]
    # column-level reliability of confidence (P(true column))
    if len(conf):
        edges = np.linspace(0, 1, 11)
        idx = np.clip(np.digitize(conf, edges[1:-1]), 0, 9)
        out["reliability"] = [(float(conf[idx == b].mean()), float(lab[idx == b].mean()), int((idx == b).sum()))
                              for b in range(10) if (idx == b).any()]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--methods", default=None)
    args = ap.parse_args()
    pdir = ROOT / "outputs" / "predictions" / f"{args.dataset}-{args.split}"
    sdir = ROOT / "outputs" / "scores" / f"{args.dataset}-{args.split}"
    methods = args.methods.split(",") if args.methods else sorted(
        p.stem for p in pdir.glob("*.csv") if "." not in p.stem)
    report = {}
    for m in methods:
        summ = evaluate(PREPARED / args.dataset, pdir / f"{m}.csv", sdir / m, args.split)
        per = read_rows(sdir / m / "per_image.csv")
        allm = summ["methods"]["participant"]["all_images"]
        rep = {"all_images": allm, "official_selective": summ["methods"]["participant"]["selective"]}
        rep["bootstrap"] = group_bootstrap(per)
        by = defaultdict(list)
        for r in per:
            by[r["noise_level"]].append(r)
        rep["per_noise"] = {}
        for lv, rr in sorted(by.items()):
            tp, fp, fn = (sum(int(r[c]) for r in rr) for c in ("tp", "fp", "fn"))
            rep["per_noise"][lv] = {"f1": 2 * tp / max(2 * tp + fp + fn, 1), "fp": fp, "fn": fn,
                                    "mean_error_px": sum(float(r["matched_distance_sum_px"]) for r in rr) / max(tp, 1),
                                    "failures": sum(float(r["f1"]) < 0.8 for r in rr), "n": len(rr)}
        sel, aurc, oracle = selective(per)
        rep["selective_fine"] = sel
        rep["aurc"] = aurc
        rep["aurc_oracle"] = oracle
        rep["n_failures"] = sum(float(r["f1"]) < 0.8 for r in per)
        ex = pdir / f"{m}.extras.csv"
        if ex.exists() and len(read_rows(ex)):
            rep["audit"] = audit(args.dataset, args.split, ex, pdir / f"{m}.erased.csv")
        report[m] = rep
        print(f"{m:18s} F1 {allm['f1']:.4f} [{rep['bootstrap']['f1_ci'][0]:.4f},{rep['bootstrap']['f1_ci'][1]:.4f}] "
              f"err {allm['mean_error_px']:.3f} FP {allm['fp']} FN {allm['fn']} fails {rep['n_failures']} "
              f"AURC {aurc:.4f} (oracle {oracle:.4f})")
    sdir.mkdir(parents=True, exist_ok=True)
    path = sdir / "report.json"
    merged = json.loads(path.read_text()) if path.exists() else {}
    merged.update(report)  # evaluating a subset of methods never drops the others
    path.write_text(json.dumps(merged, indent=1))


if __name__ == "__main__":
    main()
