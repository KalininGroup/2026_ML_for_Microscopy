"""Create and execute the notebook using the same entry scripts."""
import asyncio
import os
from pathlib import Path

root = Path(__file__).resolve().parent
(root / ".runtime" / "ipython").mkdir(parents=True, exist_ok=True)
(root / ".runtime" / "jupyter").mkdir(parents=True, exist_ok=True)
os.environ["IPYTHONDIR"] = str(root / ".runtime" / "ipython")
os.environ["JUPYTER_RUNTIME_DIR"] = str(root / ".runtime" / "jupyter")
if os.name == "nt":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
import nbformat
from nbclient import NotebookClient

os.chdir(root)
notebook = nbformat.v4.new_notebook()
notebook.cells = [
    nbformat.v4.new_markdown_cell("# Challenge 1.25 — engineering harness\n\n**SYNTHETIC ONLY. No challenge performance claim.** Official WSe2 annotations are audited separately; parent acquisition mapping and predefined masks remain unresolved. No tiling or data splitting is performed. This notebook uses the same scripts as run.ps1. The direct detector uses measured-pixel neighbourhood contrast; the comparator uses nearest-neighbour reconstruction followed by dense local contrast. Both receive identical saved measurements. These are distinct simple baselines, not FSHNet reproductions. Threshold 0.22, NMS radius 8 px, matching tolerance 5 px are provisional synthetic settings. No training or threshold selection uses WSe2 labels."),
    nbformat.v4.new_code_cell("%run audit_data.py"),
    nbformat.v4.new_code_cell("%run baseline.py"),
    nbformat.v4.new_code_cell("%run baseline.py --sweep"),
    nbformat.v4.new_code_cell("import csv\nfrom IPython.display import Image, display\nwith open('results/synthetic_sweep/metrics.csv') as handle:\n    for row in csv.DictReader(handle):\n        print(row['fraction'], row['method'], 'precision', row['precision'], 'recall', row['recall'], 'error px', row['localization_error_px'])\nfor fraction in [0.01, 0.1]:\n    display(Image(filename=f'results/synthetic_sweep/cases_{fraction}.png'))"),
    nbformat.v4.new_markdown_cell("## Limits and next steps\n\nGreen circles show synthetic truth; red crosses show predictions. Missing circles and unmatched crosses expose failure cases at low budgets. Candidate centers for the direct baseline must be observed pixels, creating a localization floor; reconstruction can propose unobserved centers. Timings include tree construction, reconstruction where applicable, scoring and NMS; exclude metrics, plotting and disk IO. Single-run timings are smoke checks, not a real-time claim. Physical calibration and class semantics need confirmation before WSe2 scoring. Obtain predefined masks and parent/sequence metadata, assign groups to official splits before tiling, fit any detector/threshold on development groups only, then evaluate the same held-out groups at matched budgets with repeated masks and runtime replicates.")
]
notebook.metadata.kernelspec = dict(name="python3", display_name="Python 3", language="python")
client = NotebookClient(notebook, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(root)}})
client.execute()
nbformat.write(notebook, root / "baseline.ipynb")
print("Executed baseline.ipynb successfully")
