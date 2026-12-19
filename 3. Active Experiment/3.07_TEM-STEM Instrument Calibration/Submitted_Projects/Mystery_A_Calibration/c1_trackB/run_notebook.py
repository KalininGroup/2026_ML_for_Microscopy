"""Build and execute the Track B notebook (python c1_trackB/run_notebook.py, from the repo root,
with PYTHONPATH/TEMVIEW_ROOT set as in the README; the twin step needs them)."""
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
from nbconvert.preprocessors import ExecutePreprocessor

P = "c1_trackB/trackB.ipynb"
cells = [
    new_markdown_cell("# 3.7 Track B: fitting the TEM-view twin to a real Titan (300 kV) diffraction session\n"
                      "Data: Si single crystal (SAED, [011]) and MnTe polycrystal, FEI Titan, 300 kV, nominal camera length 478 mm, "
                      "Ceta binned 8x (512 px, Velox calibration 0.0090095 1/A per px), 2 frames each, 52.6 ms. "
                      "A diffraction pattern constrains only `camLCal`, `ellip`, `ellipAng`; the other 8 profile parameters are preset values, not fitted."),
    new_markdown_cell("## 1. Read the Velox EMD files"),
    new_code_cell("!python c1_trackB/load_emd.py"),
    new_markdown_cell("## 2-3a. Si: Friedel centre, zone-axis indexing, direct fit in the twin's distortion convention (sim.js resampleDiff)"),
    new_code_cell("!python c1_trackB/si_fit.py"),
    new_markdown_cell("## 3b. Same fit applied to twin-rendered Si [011] patterns with known profiles (round trip)"),
    new_code_cell("!python c1_trackB/twin_check.py"),
    new_markdown_cell("## 4. Does the Si calibration transfer to MnTe (NiAs type, a 4.148, c 6.711 A)?"),
    new_code_cell("!python c1_trackB/mnte_check.py"),
    new_markdown_cell("## 5. What the twin cannot reproduce (real vs twin Si [011] at the fitted profile)"),
    new_code_cell("!python c1_trackB/compare.py"),
    new_code_cell("from IPython.display import Image\nImage('c1_trackB/fig_compare.png')"),
    new_markdown_cell("## 6. Profile and uncertainty budget"),
    new_code_cell("!python c1_trackB/make_profile.py\nimport json; print(json.dumps(json.load(open('c1_trackB/trackB.profile.json')), indent=1))"),
]
nb = new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": "."}})
nbformat.write(nb, P)
print("executed", sum(len(c.get("outputs", [])) for c in nb.cells if c.cell_type == "code"), "outputs")
