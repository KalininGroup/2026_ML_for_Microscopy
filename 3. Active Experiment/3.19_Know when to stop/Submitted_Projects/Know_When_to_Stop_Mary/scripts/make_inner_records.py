"""Step 2: inner records (train on one specimen, check on another; no held-out data).

All 6 ordered specimen pairs x {BSE, SE}, 3-member ensembles. Resumable:
pairs already in inner_records.csv are skipped. Prints the summary used to
justify the decision rule on training specimens only.

    python scripts/make_inner_records.py
    python scripts/make_inner_records.py --summary-only
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stop_policy import config as C  # noqa: E402
from stop_policy.evaluate import inner_summary  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", help="folder for models and outputs (default: config.work_dir())")
    ap.add_argument("--data", default=str(C.data_dir()))
    ap.add_argument("--summary-only", action="store_true", help="only summarise an existing CSV (no torch needed)")
    a = ap.parse_args()
    if a.dir:
        os.environ["STOP_POLICY_DIR"] = a.dir
    path = C.work_dir() / "inner_records.csv"

    if a.summary_only:
        from stop_policy.records_io import read_records
        rows = read_records(path)
    else:
        from reliable_sem.core import Dataset

        from stop_policy.predict import inner_records
        rows = inner_records(Dataset(a.data), path, C.get_device())
        print(f"saved {len(rows)} inner records to {path}")

    s = inner_summary(rows)
    print(f"\n=== INNER SUMMARY ({s['n']} region x pair rows, plain means) ===")
    print("mean error (pp):", ", ".join(f"{k} {v:.2f}" for k, v in s["mean_err"].items()))
    print(f"corr(disagreement, bse_low error) = {s['corr_disagree_vs_err_bse_low']:.2f} | "
          f"corr(disagreement, average error) = {s['corr_disagree_vs_err_avg']:.2f}")
    for c in s["curve"]:
        mae = "n/a" if c["mae"] is None else f"{c['mae']:.2f}"
        print(f"  T={str(c['T']):>4s}: coverage {c['coverage']:.0%} | MAE {mae} | wrong stops {c['wrong_stops']}")


if __name__ == "__main__":
    main()
