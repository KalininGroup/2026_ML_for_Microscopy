"""Build references/dev_extra_cases.csv: dev exact cases passing Zahl's quality filter (same logic as
run_eval --quality), minus the cases already run. DEV split only; test rows are never read into output."""
import csv, json, sys
from pathlib import Path
ALREADY = {"H2Pc-78", "H2Pc-82", "TOAT-Cl-2Br-412", "TOAT-Cl-2Br-415", "TOAT_exp-182", "TOAT_exp-183"}
scores = Path("data/raw/HRAFM-exp-images/afm-scores.json")
verdict = {}
for k, v in json.loads(scores.read_text()).items():
    folder, fname = k.split("/", 1)
    scan = "".join(ch for ch in fname.split("-Xp-")[0][-4:] if ch.isdigit())
    if scan:
        verdict[(folder, int(scan))] = v.get("verdict")
src = Path("references/benchmark_cases.csv")
rd = csv.DictReader(open(src))
rows = [r for r in rd if r["split"] == "dev" and r["ref_kind"] == "exact"
        and verdict.get((r["folder"], int(r["scan"]))) in ("good", None) and r["case_id"] not in ALREADY]
with open("references/dev_extra_cases.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rd.fieldnames); w.writeheader(); w.writerows(rows)
print(len(rows), "cases"); [print(r["case_id"], r["folder"]) for r in rows]
