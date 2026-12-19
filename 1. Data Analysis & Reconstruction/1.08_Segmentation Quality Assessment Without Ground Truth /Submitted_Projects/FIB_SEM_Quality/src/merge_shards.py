"""Concatenate shard score CSVs into one, sorted by image_id and slot.

    python3 -P src/merge_shards.py --out all.csv shard0.csv shard1.csv ...

Checks that no (image_id, slot) appears twice and reports the totals, so a
lost or duplicated shard cannot pass unnoticed.
"""
from __future__ import annotations

import argparse
import csv


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("shards", nargs="+")
    a = ap.parse_args()
    rows, seen, fields = [], set(), None
    for p in a.shards:
        rs = list(csv.DictReader(open(p)))
        fields = fields or list(rs[0])
        for r in rs:
            k = (r["image_id"], r["slot"])
            if k in seen:
                raise SystemExit(f"duplicate row {k} in {p}")
            seen.add(k)
            rows.append(r)
        print(f"{p}: {len(rs)} rows")
    rows.sort(key=lambda r: (r["image_id"], r["slot"]))
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    imgs = {r["image_id"] for r in rows}
    print(f"wrote {a.out}: {len(rows)} rows, {len(imgs)} images, "
          f"{len(rows)/max(len(imgs),1):.2f} candidates per image")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
