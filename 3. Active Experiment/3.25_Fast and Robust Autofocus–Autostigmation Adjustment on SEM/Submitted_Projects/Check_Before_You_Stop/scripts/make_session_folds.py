"""Write configs/folds_session.json (leave-one-session-out) from a volume->session CSV.

Usage:
    python scripts/make_session_folds.py sessions.csv
sessions.csv has two columns: volume_id,session   (e.g. vol_01,2026-03-29)
Expected session sizes from the preprint (Table 5): 7, 6, 2, 2, 7, 7, 9.
"""
import csv, json, sys
from pathlib import Path

rows = list(csv.DictReader(open(sys.argv[1], newline="")))
by = {}
for r in rows:
    by.setdefault(r["session"].strip(), []).append(r["volume_id"].strip())
all_vols = sorted(v for vs in by.values() for v in vs)
assert len(all_vols) == 40 and len(set(all_vols)) == 40, "need all 40 volumes exactly once"
folds = []
for k, (sess, vols) in enumerate(sorted(by.items())):
    folds.append({"fold": k, "session": sess, "val": sorted(vols),
                  "train": sorted(v for v in all_vols if v not in vols)})
    print(f"fold {k}: {sess}  {len(vols)} volumes")
out = {"dataset": "SEM-FASTGym V1.0", "n_folds": len(folds),
       "split_protocol": "leave-one-session-out (Zhang et al., in preparation, SI Table 5)",
       "folds": folds}
Path("configs/folds_session.json").write_text(json.dumps(out, indent=2) + "\n")
print("wrote configs/folds_session.json")
