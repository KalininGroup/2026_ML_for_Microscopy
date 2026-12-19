"""Build and execute the final notebook against the user-facing entry point."""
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
    nbformat.v4.new_markdown_cell("# Sparse WSe2 lattice-deficit detection\n\n**Completed local provisional study. No official held-out claim.** The authors' [Zenodo record](https://zenodo.org/records/18340509) confirms two defect-related non-background mask classes. Their chemical subtype names remain unresolved. All supplied class-0 boxes are evaluated; touching foreground components can share one box. Five whole source frames are used: 1-3 development, 4-5 additional diagnostics with unknown acquisition relationships. No tiling or invented acquisition IDs. Dataset revision: 8f4a987c78af743098459e5d467f2c1b5f5c11b3. The original bright-contrast and synthetic results remain in separate folders."),
    nbformat.v4.new_markdown_cell("## Failure diagnosis\n\nBright lattice peaks were mistaken for defects. Only 1 of 447 annotated development centers exceeds the old +0.22 full-image contrast threshold. Full-image diagnostic plots use labels only for explanation; inference receives measured values and coordinates. The detector was designed after viewing this development evidence, so those frames are not untouched test data. Blue/green subtype identities are not inferred from their brightness."),
    nbformat.v4.new_code_cell("%run diagnose_labels.py\nfrom IPython.display import Image, display\ndisplay(Image(filename='results/label_diagnosis/centered_patch_means.png'))"),
    nbformat.v4.new_markdown_cell("## Reproduce the detector\n\nA sparse measurement-map FFT identifies six Bragg frequency pairs. Local demodulation fits a spatially varying periodic nuisance background from measured pixels only. Direct inference filters observed deficits into a defect-score map, without completing the actual intensity image. The comparator first fills actual intensity by nearest interpolation, then applies the shared background/uncertainty/threshold/NMS. Shared background-fit cost is charged to both. Dense numerical arrays are used; this is not a fully sparse-complexity claim. Scores are heuristic, not calibrated probabilities. Configuration is frozen in lattice_config.json. Masks are provisional seeded k/64 masks with k=1,3,6,13, not official challenge masks. A 12 px candidate border is excluded while all supplied targets stay in recall denominators."),
    nbformat.v4.new_code_cell("import subprocess\n# The saved full sweeps were executed through run.ps1. Set True to regenerate them.\nrerun_full_sweeps = False\ncommands = [['pwsh', '-NoProfile', '-File', 'run.ps1', '-Lattice']]\nif rerun_full_sweeps:\n    commands = [['pwsh', '-NoProfile', '-File', 'run.ps1', '-Lattice', '-Sweep'], ['pwsh', '-NoProfile', '-File', 'run.ps1', '-Lattice', '-Additional']]\nfor command in commands:\n    completed = subprocess.run(command, capture_output=True, text=True)\n    print(completed.stdout)\n    completed.check_returncode()"),
    nbformat.v4.new_markdown_cell("## Controls\n\nRandomizing every unobserved input pixel must leave predictions and scores bitwise identical. Removing Bragg terms is a development-frame ablation that checks whether the periodic model, rather than merely detecting dark regions, matters. These controls do not establish independent-acquisition generalization."),
    nbformat.v4.new_code_cell("%run lattice_detector.py --input-control\n%run lattice_detector.py --no-lattice\n%run summarize_lattice.py\n%run verify_lattice.py"),
    nbformat.v4.new_code_cell("from IPython.display import Image as NotebookImage, display\ndisplay(NotebookImage(filename='results/lattice_comparison/budget_comparison.png'))\nfor count in [1, 13]:\n    display(NotebookImage(filename=f'results/lattice_additional/cases_image4_k{count}.png'))"),
    nbformat.v4.new_markdown_cell("## Conclusions and remaining limits\n\nRead precision, recall, false positives, misses and matched localization error together. Sparse direct scoring can trade lower recall for higher precision; neither method establishes reliable detection at the lowest budget. Development and additional diagnostics remain separate. Parent/sequence metadata and official masks/splits were not found in checked official sources. No subtype, physical-unit, independence, real-time or minimum-budget claim is supported. Nearest interpolation is a simple comparator, not FSHNet or the strongest reconstruction method. No source/weights from the TEM course project or reference repositories are imported. No publication, outreach or submission. See results/lattice_comparison/report.md and research/label-verification.md; summary and captioned demo are generated under deliverables/."),
]
client = NotebookClient(notebook, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(root)}})
client.execute()
nbformat.write(notebook, root / "project.ipynb")
print("Executed project.ipynb successfully")
