"""Turn a planted truth_<tag>.csv into a key.csv of the real release's format.

This lets the evaluation comparator (src/evaluate_key.py) be exercised, and be
seen to fail on a shuffled key, before it is pointed at the real key.csv.

    python3 -P src/make_synth_key.py --truth data/planted/truth_recov.csv \
        --out results/planted_recov_key.csv
"""
from __future__ import annotations

import argparse
import csv


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    per: dict[str, dict[str, str]] = {}
    for r in csv.DictReader(open(a.truth)):
        per.setdefault(r["image_id"], {})[r["slot"]] = r["role"]
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["image_id", "A", "B", "C", "D"])
        w.writeheader()
        for iid in sorted(per):
            row = {"image_id": iid}
            row.update({s: per[iid].get(s, "") for s in "ABCD"})
            w.writerow(row)
    print(f"wrote {a.out} rows={len(per)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
