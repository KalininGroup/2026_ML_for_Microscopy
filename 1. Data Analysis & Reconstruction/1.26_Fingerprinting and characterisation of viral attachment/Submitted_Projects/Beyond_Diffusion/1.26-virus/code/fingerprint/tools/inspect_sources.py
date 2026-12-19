"""One-off inventory of the source tables needed for the D1/D2 investigation."""
from pathlib import Path
import pandas as pd

H = Path(r"C:\PROJECT_ROOT\SARS2_surface_dynamics_hackathon")
C = Path(r"C:\PROJECT_ROOT\cleaned_data")

def show(name, df, n=0):
    print(f"\n=== {name}: {df.shape}")
    print(list(df.columns))
    if n:
        print(df.head(n).to_string())

T = pd.read_parquet(H / "tables" / "tracks_all.parquet")
show("original tracks_all", T)
print("qc_pass:", T.qc_pass.value_counts().to_dict() if "qc_pass" in T else "n/a")

S = pd.read_parquet(H / "tables" / "segments_all.parquet")
show("original segments_all", S)

sp = H / "wells" / "Calu3_D2_W2_Wuhan" / "spots" / "Calu3_D2_W2_t0_m09.parquet"
SP = pd.read_parquet(sp)
show("original spots (one movie)", SP, 3)
print(SP.describe().to_string())

TQ = pd.read_parquet(C / "qc" / "trajectory_qc.parquet")
show("cleaned trajectory_qc", TQ)

print("\n=== exclusion_reasons.csv")
print(pd.read_csv(C / "qc" / "exclusion_reasons.csv").to_string())

print("\n=== retention_by_movie.csv (head)")
RM = pd.read_csv(C / "qc" / "retention_by_movie.csv")
print(list(RM.columns))
print(RM.head(3).to_string())

CS = pd.read_parquet(C / "spots" / "Calu3_D2_W2_t0_m09.parquet")
show("cleaned spots (same movie)", CS, 2)
