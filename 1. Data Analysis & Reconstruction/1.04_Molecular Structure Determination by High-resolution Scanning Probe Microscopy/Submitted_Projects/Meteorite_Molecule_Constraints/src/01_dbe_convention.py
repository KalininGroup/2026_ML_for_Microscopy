"""Diagnose the DBE convention used in the published DBE tables.

The published rows include odd-H / zero-N species (e.g. C16H13, DBE 10) for
which the neutral rings-plus-pi formula gives a half-integer. Either the rows
are protonated/deprotonated ions, or the DBE is floored, or both. We do not
guess: we measure the offset distribution and report it.
"""
import os, sys, json, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from formula_db import load_dbe_table, dbe_neutral, RES

out = {}
for frac in ("Acetone", "Chloroform"):
    rows, header = load_dbe_table(frac)
    off = collections.Counter()
    off_by_parity = {"even_H": collections.Counter(),
                     "odd_H": collections.Counter()}
    for r in rows:
        d = r["DBE_file"] - dbe_neutral(r["C"], r["H"], r["N"])
        off[d] += 1
        off_by_parity["odd_H" if (r["H"] - r["N"]) % 2 else "even_H"][d] += 1
    out[frac] = {
        "header": header,
        "n_rows": len(rows),
        "offset_counts": {str(k): v for k, v in sorted(off.items())},
        "offset_by_H_N_parity": {
            k: {str(a): b for a, b in sorted(v.items())}
            for k, v in off_by_parity.items()},
        "n_odd_HN": sum(off_by_parity["odd_H"].values()),
        "n_even_HN": sum(off_by_parity["even_H"].values()),
        "C_range": [min(r["C"] for r in rows), max(r["C"] for r in rows)],
        "DBE_range": [min(r["DBE_file"] for r in rows),
                      max(r["DBE_file"] for r in rows)],
    }

os.makedirs(RES, exist_ok=True)
p = os.path.join(RES, "01_dbe_convention.json")
with open(p, "w") as fh:
    json.dump(out, fh, indent=2)
for frac in out:
    o = out[frac]
    print("%s: n=%d rows; DBE(file)-DBE(neutral) counts: %s" %
          (frac, o["n_rows"], o["offset_counts"]))
    print("   rows with odd (H-N): %d, even: %d" % (o["n_odd_HN"], o["n_even_HN"]))
print("wrote", p)
