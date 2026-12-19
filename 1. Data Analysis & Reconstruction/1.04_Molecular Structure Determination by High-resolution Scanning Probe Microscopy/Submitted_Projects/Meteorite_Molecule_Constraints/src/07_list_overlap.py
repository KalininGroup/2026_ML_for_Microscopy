"""How much do the two published formula lists overlap?

The AFM maps are of the acetone fraction, but the richest formula list
(C,H,N,O,S,Na,Mg,Fe) is the combined positive-ESI list. If the two describe
largely different populations, that is a caveat on the whole constrained
assignment, so we measure it rather than assume it away.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from formula_db import load_dbe_table, load_combined_csv, RES

ace, _ = load_dbe_table("Acetone")
comb = load_combined_csv("Murchison_combined_formulas_final.csv")
A = set((r["C"], r["H"], r["N"], r["O"]) for r in ace)
C = set((r["C"], r["H"], r["N"], r["O"]) for r in comb
        if r["S"] == r["Na"] == r["Mg"] == r["Fe"] == 0)
d = {"n_acetone_rows": len(ace), "n_acetone_unique_CHNO": len(A),
     "n_combined_rows": len(comb), "n_combined_CHNO_only_unique": len(C),
     "n_overlap": len(A & C), "frac_acetone_in_combined": round(len(A & C) / len(A), 4)}
with open(os.path.join(RES, "05_list_overlap.json"), "w") as fh:
    json.dump(d, fh, indent=2)
print(d)
