"""Compare a reproduction of w04 (new --out folder) with the shipped outputs/wei_eval.
Byte-compares every CSV (predictions, per-image official evaluation, view cache) and compares wei_results.json
with run-specific fields removed (runtime, detection seconds, python version).
Usage: python -I -B scripts/w05_compare.py <reproduced wei_eval dir> [<reference dir, default outputs/wei_eval>]"""
import hashlib, json, sys
from pathlib import Path
W = Path(__file__).resolve().parents[1]
new = Path(sys.argv[1]).resolve()
ref = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else W / "outputs/wei_eval"
h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
ref_csv = sorted(p.relative_to(ref).as_posix() for p in ref.rglob("*.csv"))
new_csv = sorted(p.relative_to(new).as_posix() for p in new.rglob("*.csv"))
diff = [r for r in ref_csv if r not in new_csv or h(ref / r) != h(new / r)]
VOLATILE = ("runtime_s", "python", "detection")
def strip(d):
    return {k: v for k, v in d.items() if k not in VOLATILE}
a = strip(json.loads((ref / "wei_results.json").read_text()))
b = strip(json.loads((new / "wei_results.json").read_text()))
json_diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
res = {"reference": str(ref), "reproduction": str(new), "csv_files_compared": len(ref_csv),
       "csv_missing_or_different": diff, "csv_extra_in_reproduction": sorted(set(new_csv) - set(ref_csv)),
       "results_json_keys_different": json_diff,
       "verdict": "IDENTICAL" if not diff and not json_diff and set(new_csv) == set(ref_csv) else "DIFFERENT"}
print(json.dumps(res, indent=1))
sys.exit(0 if res["verdict"] == "IDENTICAL" else 1)
