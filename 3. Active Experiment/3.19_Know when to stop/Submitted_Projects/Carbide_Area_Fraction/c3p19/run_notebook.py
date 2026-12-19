"""Execute the 3.19 notebook in place (python c3p19/run_notebook.py)."""
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor
p = "c3p19/3_19_know_when_to_stop.ipynb"
nb = nbformat.read(p, as_version=4)
ExecutePreprocessor(timeout=1500, kernel_name="python3").preprocess(nb, {"metadata": {"path": "."}})
nbformat.write(nb, p); print("executed", sum(len(c.get("outputs", [])) for c in nb.cells if c.cell_type == "code"), "outputs")
