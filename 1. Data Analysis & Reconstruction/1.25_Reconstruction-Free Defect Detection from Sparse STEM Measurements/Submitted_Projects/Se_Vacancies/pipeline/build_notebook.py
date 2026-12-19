from pathlib import Path
import nbformat

# --- settings ---
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "wse2_sparse_defects.ipynb"

cells = []
cells.append(nbformat.v4.new_markdown_cell(
"""# Reconstruction-free defect detection in sparse STEM of WSe$_2$ (Challenge 1.25)

Question: can we find point defects directly from a sparse set of measured pixels, or do we need to reconstruct the image first?
Both pipelines get **identical measured pixels**, identical candidate sites, identical classifier and identical threshold rule; only the input to the features differs.

* Data: EMSeek WSe$_2$ (Chen, Yuan, You, *Sci. Adv.* 2026; CC BY 4.0), 107 HAADF frames, pinned revision `8f4a987`.
* Split: frames 1-35 train (all frames any earlier version of this project touched), **frames 36-107 held out** (72 frames, 10 000+ defects, never looked at before final scoring).
* Sampling: random pixels in each 8x8 block (1.6, 4.7, 9.4, 20.3 %), and row-skip raster scans (4.8, 9.1, 20.0 %).

Set `RERUN = True` to regenerate everything from the raw data (about 1 h on 2 CPU cores). Otherwise the saved results are loaded."""))
cells.append(nbformat.v4.new_code_cell(
"""import json, os, subprocess, sys
from pathlib import Path
from IPython.display import Image, display
RERUN = False
if RERUN:
    subprocess.run([sys.executable, "run_all.py"], check=True)
res = json.loads(Path("work/results/summary_ci.json").read_text())
print("%-10s %-17s %6s %6s %6s %8s %7s %7s" % ("mask", "method", "P", "R", "F1", "err(pm)", "R_VSe", "R_VSe2"))
for r in res:
    print("%-10s %-17s %6.3f %6.3f %6.3f %8.1f %7.2f %7.2f" % (r["mask"], r["method"], r["precision"], r["recall"], r["f1"],
          r["loc_err_px"] * 20.52, r["recall_blue"], r["recall_green"]))"""))
cells.append(nbformat.v4.new_markdown_cell(
"""## Detection quality vs measured fraction
Solid = learned per-site classifier, dotted = single threshold on the deficit score (the earlier detector). Blue = direct from measured pixels, orange = harmonic reconstruction first. Open markers = row-skip scans."""))
cells.append(nbformat.v4.new_code_cell('display(Image("figures/f1_metrics_vs_budget.png"))'))
cells.append(nbformat.v4.new_code_cell(
"""pairs = json.loads(Path("work/results/paired.json").read_text())
for p in pairs:
    print("%-10s %-16s vs %-16s  dF1 = %+.3f  95%% CI [%+.3f, %+.3f]" % (p["mask"], p["a"], p["b"], p["mean"], p["ci"][0], p["ci"][1]))"""))
cells.append(nbformat.v4.new_markdown_cell(
"""## What the defects are (physics check on full frames, analysis only)
The lattice FFT gives the pixel size from the known WSe$_2$ lattice constant (3.282 Å). Each labelled defect is assigned to its nearest lattice column, and its HAADF intensity is compared with intact columns of the same sublattice."""))
cells.append(nbformat.v4.new_code_cell('display(Image("figures/f2_defect_identity.png"))'))
cells.append(nbformat.v4.new_markdown_cell("## A held-out frame: successes and failures"))
cells.append(nbformat.v4.new_code_cell('display(Image(sorted(Path("figures").glob("f3_example_*.png"))[0]))'))
cells.append(nbformat.v4.new_code_cell('display(Image("figures/f4_failures.png"))'))
nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = dict(name="python3", display_name="Python 3", language="python")
nbformat.write(nb, OUT)
print("wrote", OUT)
