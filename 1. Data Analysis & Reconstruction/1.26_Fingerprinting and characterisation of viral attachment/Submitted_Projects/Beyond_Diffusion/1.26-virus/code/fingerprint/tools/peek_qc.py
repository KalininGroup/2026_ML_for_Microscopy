import pandas as pd
from pathlib import Path

OUT = Path(r"C:\PROJECT_ROOT\cleaned_data\feature_clustering_v1")
q = pd.read_csv(OUT / "pca" / "qc_association.csv")
q = q[q.tag.str.endswith("canonical")]
for v in ["duration_s", "n_spots", "frame_interval_s", "gap_fraction",
          "n_segments_global", "meta_mean_x", "meta_bad_window_fraction",
          "meta_max_consec_missing", "meta_start_frame"]:
    s = q[(q.qc_variable == v) & (q.component.isin(["PC1", "PC2", "PC3"]))]
    s = s.reindex(s.spearman_rho.abs().sort_values(ascending=False).index).head(4)
    print(v)
    for t in s.itertuples():
        print(f"   {t.tag:34s} {t.component} rho={t.spearman_rho:+.3f}")
