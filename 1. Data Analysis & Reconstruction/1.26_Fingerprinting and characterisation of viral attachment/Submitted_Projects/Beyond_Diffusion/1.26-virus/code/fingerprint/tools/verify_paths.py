"""Verify that every table/figure path referenced by ALL_MODELS_comparison.csv
exists on disk. Read-only; no refitting."""
from pathlib import Path
import pandas as pd

OUT = Path(r"C:\PROJECT_ROOT\cleaned_data\feature_clustering_full_primary_v1")
cands = [p for p in [OUT / "clustering" / "ALL_MODELS_comparison.csv",
                     OUT / "clustering" / "ALL_MODELS_comparison_refreshed.csv"]
         if p.exists()]
table = max(cands, key=lambda p: p.stat().st_mtime)
print("table:", table.name)
A = pd.read_csv(table)
cols = [c for c in A.columns if c.startswith(("tab_", "fig_"))]

rows = []
for c in cols:
    vals = A[c].astype(str)
    blank = vals.isin(["", "nan", "None"])
    exists = vals.map(lambda v: (OUT / v).exists())
    for an, g in A.assign(_e=exists, _b=blank).groupby("analysis"):
        rows.append({"artefact": c, "analysis": an, "n": len(g),
                     "present": int(g._e.sum()), "blank": int(g._b.sum()),
                     "missing": int((~g._e & ~g._b).sum())})
R = pd.DataFrame(rows)
piv = R.pivot_table(index="artefact", columns="analysis",
                    values=["present", "n", "missing"], aggfunc="sum")
print(piv.to_string())
tot_missing = int(R.missing.sum())
print(f"\nTOTAL referenced paths: {len(A) * len(cols)}")
print(f"TOTAL missing on disk : {tot_missing}")
if tot_missing:
    for c in cols:
        v = A[c].astype(str)
        bad = A.loc[~v.map(lambda x: (OUT / x).exists()) & ~v.isin(["", "nan", "None"]), "model_id"]
        if len(bad):
            print(f"  {c}: {len(bad)} missing, e.g. {list(bad[:5])}")
R.to_csv(OUT / "logs" / "path_verification.csv", index=False)
print("\nwrote logs/path_verification.csv")
