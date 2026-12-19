"""Execute the real-data notebook; all outputs stay within this project."""
import asyncio
import os
from pathlib import Path

root = Path(__file__).resolve().parent
for directory in [root / ".runtime" / "ipython", root / ".runtime" / "jupyter"]:
    directory.mkdir(parents=True, exist_ok=True)
os.environ["IPYTHONDIR"] = str(root / ".runtime" / "ipython")
os.environ["JUPYTER_RUNTIME_DIR"] = str(root / ".runtime" / "jupyter")
if os.name == "nt":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
import nbformat
from nbclient import NotebookClient

os.chdir(root)
notebook = nbformat.v4.new_notebook()
notebook.metadata.kernelspec = dict(name="python3", display_name="Python 3", language="python")
notebook.cells = [
    nbformat.v4.new_markdown_cell("# WSe2 matched baseline diagnostic\n\n**Real images, provisional sampling masks, no official held-out split.** Frames 1, 2 and 3 are original EMSeek filenames, not invented acquisition identifiers. No training, threshold tuning, tiling, or cropping is used for inference. These frames are now diagnostic data and should not later be described as untouched test data. The fixed bright-contrast detector and threshold come from the synthetic harness; their transfer can fail. The score is localization of all supplied class-0 boxes. Both RGB palette categories occur in these boxes, and their biological meanings remain unverified. This notebook makes no defect-subtype or challenge-performance claim."),
    nbformat.v4.new_markdown_cell("## Sampling and sources\n\nThe official Challenge 1.25 README links EMSeek and FSHNet but supplies no masks or split manifest. FSHNet samples a fixed count per 8x8 block, with four observations and added Poisson noise in its demo. Here only that geometry is independently implemented: a single saved mask per budget, raw uint8/255 intensity, no extra noise, and seeded nested masks with k=1,3,6,13 of 64 pixels. These are **not official challenge masks** or a FSHNet reproduction. Source snapshots and unsuccessful split searches are documented in research/search-findings.md. If files are missing, run fetch_data.ps1 -RealSweep before running this notebook."),
    nbformat.v4.new_code_cell("%run audit_data.py\n%run prepare_real_masks.py"),
    nbformat.v4.new_code_cell("import subprocess\ncompleted = subprocess.run(['pwsh', '-NoProfile', '-File', 'run.ps1', '-Real', '-Sweep'], capture_output=True, text=True)\nprint(completed.stdout)\nprint(completed.stderr)\ncompleted.check_returncode()"),
    nbformat.v4.new_code_cell("%run summarize_real.py"),
    nbformat.v4.new_code_cell("from IPython.display import Image, display\nfor count in [1, 6]:\n    display(Image(filename=f'results/real_diagnostic_sweep/cases_image1_k{count}.png'))"),
    nbformat.v4.new_markdown_cell("## Interpretation\n\nGreen circles are supplied box centers; red crosses are predictions. Misses and false positives expose the failure of simple bright local contrast to transfer to this task. Low precision/recall must not be described as successful defect detection. A 5 px match tolerance and 8 px NMS radius are provisional; annotation colors and physical length units remain unverified. YOLO centers are transformed to array-center coordinates as center*size - 0.5, and checked one-to-one against foreground-union bounding rectangles; touching cross-color regions may share a box. Timings include tree construction, local scoring, NMS and reconstruction when used; they exclude metrics, IO and plotting. Means span three frames, not repeated timing trials. The two pipelines use different feature calculations; this does not isolate the causal effect of reconstruction. Parent/sequence metadata are null. No generalization, real-time, dose or minimum-budget conclusion is supported. Next: establish mask/split provenance and target semantics before development or held-out scoring.")
]
client = NotebookClient(notebook, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(root)}})
client.execute()
nbformat.write(notebook, root / "real_baseline.ipynb")
print("Executed real_baseline.ipynb successfully")
