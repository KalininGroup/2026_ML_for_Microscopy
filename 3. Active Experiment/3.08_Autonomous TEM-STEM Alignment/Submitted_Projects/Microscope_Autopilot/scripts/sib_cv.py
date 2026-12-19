"""Cross-validate the challenge-5 rules on the 30 labelled dev series (WP06).

Two numbers, both honest:
  - LOO with the FIXED physics thresholds (they were designed by reading all 30 dev
    cases, so this is an upper bound).
  - LOO where the 7 thresholds are re-fitted by grid search on the other 29 cases
    each fold (the generalization estimate).

Also writes predictions for all 90 cases with the fixed thresholds.

    .venv\\Scripts\\python.exe scripts\\sib_cv.py <data_dir> <predictions.csv>
"""

import csv
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submissions"))
import sib_rules  # noqa: E402

ORIGINS = ("sample", "instrument", "beam")


def macro_f1(pairs):
    out = []
    for o in ORIGINS:
        tp = sum(t == o and p == o for t, p in pairs)
        fp = sum(t != o and p == o for t, p in pairs)
        fn = sum(t == o and p != o for t, p in pairs)
        out.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return 100 * sum(out) / len(out)


def classify_with(x, specimen, dose, th):
    if x["drift"] >= th["DRIFT_PX"]:
        return "instrument"
    if x["hot_fixed"] >= th["HOT_PX"]:
        return "instrument"
    if specimen == "mof":
        return "beam"
    if specimen == "bio":
        if dose >= th["BIO_BEAM_DOSE"]:
            return "beam"
        if x["late_aniso"] >= th["LATE_ANISO"] or x["late_sharp"] >= th["LATE_SHARP"]:
            return "instrument"
        return "sample"
    if x["spec_drop"] >= th["SPEC_DROP"]:
        return "instrument"
    if specimen == "gr" and dose >= th["GR_BEAM_DOSE"]:
        return "beam"
    return "sample"


FIXED = dict(DRIFT_PX=sib_rules.DRIFT_PX, HOT_PX=sib_rules.HOT_PX, SPEC_DROP=sib_rules.SPEC_DROP,
             GR_BEAM_DOSE=sib_rules.GR_BEAM_DOSE, BIO_BEAM_DOSE=sib_rules.BIO_BEAM_DOSE,
             LATE_ANISO=sib_rules.LATE_ANISO, LATE_SHARP=sib_rules.LATE_SHARP)

GRID = dict(
    DRIFT_PX=[1.0, 1.5, 2.0], HOT_PX=[3, 5, 8], SPEC_DROP=[0.05, 0.07, 0.10],
    GR_BEAM_DOSE=[500.0, 1000.0, 2000.0], BIO_BEAM_DOSE=[0.9, 1.2, 1.6],
    LATE_ANISO=[0.10, 0.15, 0.20], LATE_SHARP=[0.20, 0.25, 0.30],
)


def main(data_dir, out_csv):
    data = Path(data_dir)
    cases = list(csv.DictReader(open(data / "cases.csv")))
    labels = {r["case"]: r["origin"] for r in csv.DictReader(open(data / "dev_labels.csv"))}
    dev = []
    for c in cases:
        if c["split"] != "dev":
            continue
        d = np.load(data / c["file"])
        dev.append((c["case"], c["specimen"], float(c["dose_e_per_A2_per_s"]),
                    labels[c["case"]], sib_rules.features(d["frames"], d["stage_nm"], float(c["pixel_A"]))))

    fixed_pairs = [(t, classify_with(x, s, dose, FIXED)) for _, s, dose, t, x in dev]
    print(f"LOO fixed thresholds:      macro-F1 {macro_f1(fixed_pairs):.1f} "
          f"(contested {macro_f1([(t, p) for (t, p), (cid, s, *_r) in zip(fixed_pairs, dev) if s in ('gr', 'bio')]):.1f})")

    keys = list(GRID)
    preds = []
    for i in range(len(dev)):
        train = [d for j, d in enumerate(dev) if j != i]
        best, best_f1 = None, -1.0
        for combo in itertools.product(*[GRID[k] for k in keys]):
            th = dict(zip(keys, combo))
            f1 = macro_f1([(t, classify_with(x, s, dose, th)) for _, s, dose, t, x in train])
            if f1 > best_f1:
                best, best_f1 = th, f1
        _, s, dose, t, x = dev[i]
        preds.append((t, classify_with(x, s, dose, best), s))
    print(f"LOO refit thresholds:      macro-F1 {macro_f1([(t, p) for t, p, _ in preds]):.1f} "
          f"(contested {macro_f1([(t, p) for t, p, s in preds if s in ('gr', 'bio')]):.1f})")

    # predictions for all 90 cases with the fixed thresholds
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "origin"])
        for c in cases:
            d = np.load(data / c["file"])
            x = sib_rules.features(d["frames"], d["stage_nm"], float(c["pixel_A"]))
            w.writerow([c["case"], classify_with(x, c["specimen"], float(c["dose_e_per_A2_per_s"]), FIXED)])
    print(f"wrote {len(cases)} predictions to {out_csv}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
