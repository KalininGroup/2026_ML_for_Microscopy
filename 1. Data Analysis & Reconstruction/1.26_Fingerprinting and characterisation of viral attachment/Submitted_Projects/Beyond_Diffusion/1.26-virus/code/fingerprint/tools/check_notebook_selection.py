"""Spot-check that the explorer notebook actually resolves a model and loads
its saved tables (not just that the cells run without raising)."""
import json, io, contextlib
from pathlib import Path
import matplotlib
matplotlib.use("Agg")

NB = Path(r"C:\PROJECT_ROOT\cleaned_data\feature_clustering_full_primary_v1\reports\viral_fingerprint_full_results_explorer.ipynb")
nb = json.loads(NB.read_text(encoding="utf-8"))
ns = {"__name__": "__main__"}
buf = io.StringIO()
with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), "<cell>", "exec"), ns)

print("analysis   :", ns["w_analysis"].value)
print("algorithm  :", ns["w_algo"].value)
print("rep        :", ns["w_rep"].value)
print("model      :", ns["w_cfg"].value)
print("n configs in cfg dropdown:", len(ns["w_cfg"].options))
lab = ns["labels_of"](ns["w_cfg"].value)
print("labels     :", lab.shape, "clusters:", sorted(lab.unique()))
row = ns["ALL"][ns["ALL"].model_id == ns["w_cfg"].value].iloc[0]
print("silhouette :", row.silhouette, "| status:", row.screening_status)
OUT = ns["OUT"]
for col in ("tab_labels", "tab_prevalence", "tab_well_vectors", "tab_d1_d2"):
    p = OUT / str(row[col])
    print(f"{col:18s} exists={p.exists()}  {row[col]}")
figs = [c for c in ns["ALL"].columns if c.startswith("fig_")]
missing = [c for c in figs if not (OUT / str(row[c])).exists()]
print(f"figures: {len(figs)} referenced, missing for this model: {missing}")
