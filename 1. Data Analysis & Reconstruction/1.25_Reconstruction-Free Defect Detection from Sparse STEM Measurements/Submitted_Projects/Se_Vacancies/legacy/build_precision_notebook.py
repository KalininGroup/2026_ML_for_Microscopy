"""Execute the expanded-study notebook, testing the user-facing entry point."""
import asyncio
import os
from pathlib import Path

root=Path(__file__).resolve().parent
for directory in [root/".runtime"/"ipython",root/".runtime"/"jupyter"]:
    directory.mkdir(parents=True,exist_ok=True)
os.environ["IPYTHONDIR"]=str(root/".runtime"/"ipython")
os.environ["JUPYTER_RUNTIME_DIR"]=str(root/".runtime"/"jupyter")
if os.name=="nt":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
import nbformat
from nbclient import NotebookClient

os.chdir(root)
n=nbformat.v4.new_notebook()
n.metadata.kernelspec=dict(name="python3",display_name="Python 3",language="python")
n.cells=[
    nbformat.v4.new_markdown_cell("# Expanded WSe2 precision study\n\n**Provisional diagnostics, no official split or independent-acquisition claim.** Development source frames 1-3 calibrate thresholds; additional source frames 6-25 are scored only after configuration and calibration hashes are frozen. All 25 inspected image files are byte-distinct; distinct files do not establish independent acquisition sequences. No tiling, invented acquisition IDs, external weights or reference source imports. Exact RGB chemical subtype names remain unresolved; both non-background classes are author-described defect-related classes. Report PDFs and styled HTML use Times New Roman, 12 pt."),
    nbformat.v4.new_code_cell("import json\nfrom pathlib import Path\nfrom IPython.display import HTML, display\ndisplay(HTML('<style>.jp-RenderedHTMLCommon,.text_cell_render{font-family:Times New Roman;font-size:12pt}</style>'))\nprint(Path('precision_calibration.json').read_text())"),
    nbformat.v4.new_markdown_cell("## Reproduce inference\n\nThe direct method now proposes centers at peaks of its predicted periodic lattice, suppressing off-site responses. Harmonic reconstruction completes measured residuals around the same periodic background, preserving measured values after every update. It reconstructs actual intensity; the direct method does not. All methods share observations, physical background and lattice-site readout, except the explicitly retained earlier direct baseline. F0.5-focused thresholds are fit separately by the same development-only rule; common-threshold results isolate gating from calibration. Low-budget recall constraints can fail and are reported. Set rerun_full=True to regenerate all sweeps; otherwise the executed smoke check uses run.ps1 and the saved full sweeps are independently verified."),
    nbformat.v4.new_code_cell("import subprocess\nrerun_full = False\ncommands = [['pwsh','-NoProfile','-File','run.ps1','-Precision']]\nif rerun_full:\n    commands = [['pwsh','-NoProfile','-File','run.ps1','-Precision','-Sweep']]\nfor command in commands:\n    result=subprocess.run(command,capture_output=True,text=True)\n    print(result.stdout)\n    result.check_returncode()\nif rerun_full:\n    subprocess.run(['.venv/Scripts/python.exe','calibrate_precision.py'],check=True)\n    subprocess.run(['pwsh','-NoProfile','-File','run.ps1','-Precision','-Expanded'],check=True)"),
    nbformat.v4.new_markdown_cell("## Score and verify\n\nReference pixels outside the mask are used only for post-inference reconstruction RMSE/PSNR. Labels are used only for development calibration and final scoring, never for candidate inference. The randomization control changes every unobserved input pixel and must leave all four methods' candidate coordinates and scores bitwise identical. Independent bipartite matching checks reported true-positive cardinalities. Precision is undefined when a method makes no predictions; it is never counted as perfect precision."),
    nbformat.v4.new_code_cell("%run precision_detector.py --input-control\n%run score_precision.py\n%run score_precision.py --expanded\n%run summarize_precision.py\n%run verify_precision.py\n%run plot_precision_cases.py\n%run build_precision_report.py"),
    nbformat.v4.new_code_cell("from IPython.display import Image as NotebookImage, display\ndisplay(NotebookImage(filename='results/precision_comparison/expanded_budget_comparison.png'))\ndisplay(NotebookImage(filename='results/precision_comparison/reconstruction_rmse.png'))\nfor filename in ['fixed_crop_frame6_k1.png','fixed_crop_frame6_k13.png','fixed_crop_frame25_k13.png']:\n    display(NotebookImage(filename='results/precision_comparison/'+filename))"),
    nbformat.v4.new_markdown_cell("## Interpretation\n\nReport precision with recall, misses, false positives and matched-point error. A precision increase can hide a recall loss. Harmonic reconstruction can be stronger than direct inference; no result establishes that reconstruction is unnecessary. Dense FFT/model/score arrays are used, so fully sparse computational complexity is not claimed. Masks, physical calibration, subtype names and experimental grouping remain provisional. Single-run CPU times under variable host load are not real-time evidence. Exact settings, calibration search, common-threshold tables and source attribution remain available. Public repository upload is explicitly authorized; no participant outreach or challenge submission is performed.")]
NotebookClient(n,timeout=1800,kernel_name="python3",resources={"metadata":{"path":str(root)}}).execute()
nbformat.write(n,root/"precision_project.ipynb")
print("Executed precision_project.ipynb successfully")
