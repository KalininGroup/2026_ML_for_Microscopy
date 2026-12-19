"""Leave-one-acquisition-session-out split: a harder generalisation test than the 5-fold split.

    python -m pdafas.session_folds --data ~/SEM-FASTGym/data/sem_fastgym_v1 --out configs/folds_sessions.json

SEM-FASTGym V1.0 does not label the specimen of each volume, but it records the acquisition
date. Each fold here holds out every volume acquired on one date and trains on the other dates,
so no volume acquired on the test date is ever in training. The dataset does not say whether
volumes from one date share a specimen or beam settings; the date is the only grouping it gives,
so this is the closest available proxy for "a specimen the model has not seen".
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="configs/folds_sessions.json")
    a = ap.parse_args(argv)
    by_date = defaultdict(list)
    with open(Path(a.data).expanduser() / "volumes.csv") as fh:
        for r in csv.DictReader(fh):
            by_date[r["acquired_date"]].append(r["volume_id"])
    vols = sorted(v for vs in by_date.values() for v in vs)
    folds = [{"fold": i, "acquired_date": d, "val": sorted(vs), "train": [v for v in vols if v not in vs]}
             for i, (d, vs) in enumerate(sorted(by_date.items()))]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"split_protocol": "leave one acquisition date out (whole sessions held out)",
                               "n_folds": len(folds), "folds": folds}, indent=2))
    for f in folds:
        print(f"fold {f['fold']}: {f['acquired_date']}  test {len(f['val'])} volumes, train {len(f['train'])}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
