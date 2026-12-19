"""Execute the recall notebook through the same PowerShell entry point as the user."""
import asyncio
import os
from pathlib import Path
import nbformat
from nbclient import NotebookClient

root=Path(__file__).resolve().parent
for name in ['ipython','jupyter']:
    (root/'.runtime'/name).mkdir(parents=True,exist_ok=True)
os.environ['IPYTHONDIR']=str(root/'.runtime/ipython')
os.environ['JUPYTER_RUNTIME_DIR']=str(root/'.runtime/jupyter')
if os.name=='nt': asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
os.chdir(root)
n=nbformat.v4.new_notebook()
n.metadata.kernelspec=dict(name='python3',display_name='Python 3',language='python')
n.cells=[
nbformat.v4.new_markdown_cell('# Provisional WSe2 recall comparison\n\nRetain the current direct detector and add conservative multiscale sparse candidates. Development frames 1-3 select the rescue rule. Previous diagnostics 6-25 and fresh diagnostics 26-35 are evaluated separately after freezing. File numbers are source identifiers, not acquisition IDs. Official masks and experimental grouping remain unresolved. Reports use Times New Roman 12 pt.'),
nbformat.v4.new_code_cell("from IPython.display import HTML, display\ndisplay(HTML('<style>.jp-RenderedHTMLCommon,.text_cell_render{font-family:Times New Roman;font-size:12pt}</style>'))\nimport subprocess\nimport json\nfrom pathlib import Path\nrerun_full=False\nif rerun_full or not Path('recall_calibration.json').exists():\n    subprocess.run(['pwsh','-NoProfile','-File','run.ps1','-Recall','-Sweep'],check=True)\n    subprocess.run(['.venv/Scripts/python.exe','calibrate_recall.py'],check=True)\n    for flag in ['-Expanded','-Fresh']:\n        subprocess.run(['pwsh','-NoProfile','-File','run.ps1','-Recall',flag],check=True)\nelse:\n    subprocess.run(['pwsh','-NoProfile','-File','run.ps1','-Recall'],check=True)\nprint(Path('recall_calibration.json').read_text())"),
nbformat.v4.new_markdown_cell('## Controls and matched evaluation\n\nAll methods receive identical measured coordinates and values at 20.3125%. The rescue preserves the exact current prediction list. Harmonic residual completion reconstructs actual intensity and restores measurements after each update. Detection uses a shared periodic background and lattice sites. Labels are opened only for development calibration and post-inference scoring. The following cells recompute the unmeasured-pixel control, independent graph matching, source hashes and summaries.'),
nbformat.v4.new_code_cell("%run recall_features.py --input-control\n%run evaluate_recall.py\n%run verify_recall.py\n%run build_recall_report.py"),
nbformat.v4.new_code_cell("summary=json.loads(Path('results/recall_comparison/summary.json').read_text())\nfor row in summary:\n    print(row)\nprint(Path('results/recall_comparison/verification.json').read_text())"),
nbformat.v4.new_markdown_cell('## Limits and publication\n\nInspect aggregate precision together with recall; keeping predictions cannot guarantee precision. Development selection over 280 rules can overfit. No diagnostic retuning is performed. Both non-background segmentation colors are author-described defect-related classes; chemical subtype names are unresolved. Supplied class-0 box centers are the target. Source files may share acquisitions. Dense arrays are used, and timing totals differ when cached comparators are reused; no computational speedup is claimed. This notebook is executed locally; the public copy clears all outputs and attachments. Raw/derived images, masks and result arrays remain local. No outreach or challenge submission.')]
NotebookClient(n,timeout=1800,kernel_name='python3',resources={'metadata':{'path':str(root)}}).execute()
nbformat.write(n,root/'recall_project.ipynb')
print('Executed recall_project.ipynb successfully')
