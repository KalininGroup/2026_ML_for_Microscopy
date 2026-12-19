"""Dump the verified stage-1 numbers in a compact form for writing report 1."""
import pandas as pd
from pathlib import Path

pd.set_option("display.width", 200)
OUT = Path(r"C:\PROJECT_ROOT\cleaned_data\feature_clustering_v1")
R = OUT / "review"

V = pd.read_csv(R / "verification_checks.csv")
print(f"=== verification_checks.csv: {len(V)} checks, "
      f"{int(V.ok.sum())} matched, {int((~V.ok.astype(bool)).sum())} mismatched ===")
print(V.columns.tolist())
for sec, g in V.groupby(V["name"].str.split(".").str[0], sort=False):
    print(f"\n--- {sec} ({len(g)}) ---")
    for t in g.itertuples():
        print(f"  {t.name:58s} reported={str(t.reported)[:22]:24s} "
              f"observed={str(t.observed)[:22]:24s} ok={t.ok}")
