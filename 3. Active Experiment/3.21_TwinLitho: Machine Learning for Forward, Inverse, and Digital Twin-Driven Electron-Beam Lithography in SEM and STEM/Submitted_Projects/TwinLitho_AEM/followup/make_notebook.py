from pathlib import Path
import nbformat as n
import sys
here=Path(__file__).parent
wp=sys.argv[1]
one=wp=='wp1'
name='wp1_dose_control' if one else 'wp2_out_of_range'
title='Dose-matched inverse lithography' if one else 'Robustness outside the training ranges'
detail="""Nominal process. The three stored validation pilot rows per variant are reused. The full validation grid determines exposure and iteration count by highest mean matched IoU, breaking ties by fewer steps then lower exposure. The linear dose penalty is constant under equality and set to zero. The same 35-step prefix is saved from each 200-step trajectory. The Selected U-Net is one of the 64 variants. Benchmark plans come from plans.npz. The adaptive dot demonstration is excluded.

On held-out and fresh sets separately, support requires a mean advantage of at least 0.05 and at least 75% strict paired wins. A gap at most 0.02 refutes the claim. Other results remain unresolved. The fresh Wilcoxon test uses two-sided paired differences, excluding zeros. Bowties are descriptive.""" if one else """The original 12 held-out and 48 fresh masks are evaluated separately. The public shift is an in-range reference, excluded from the decision. All eight single shifts and 16 joint draws have equal weight. The decision requires mean fresh IoU at least 0.05 above budget-matched robust physics. The 25 scores per layout share the same plans. Treat them as repeated measurements.

The robust optimizer uses the WP1 validation-selected target exposure and number of steps. Its expected gradient averages eight fixed training-distribution draws. No evaluation condition enters planning."""
nb=n.v4.new_notebook()
md=n.v4.new_markdown_cell;code=n.v4.new_code_cell
nb.metadata.kernelspec=dict(name='python3',language='python',display_name='Python 3')
nb.cells=[md('# '+title+'\n**Post-submission · unpublished**\n\n'+detail),md('### Inspect the saved run\nThe notebook reads the saved results by default. Keep recomputation disabled to avoid evaluating a test split twice. Use a separate working copy for independent reproduction.'),code("""from pathlib import Path
from IPython.display import Image, display
import csv, subprocess, sys
base = Path.cwd()
if (base / 'followup').is_dir():
    base = base / 'followup'
wp = '"""+wp+"""'
folder = base / wp
recompute = False
if recompute:
    subprocess.run([sys.executable, '-B', str(base / ('run_' + wp + '.py'))], check=True)
    subprocess.run([sys.executable, '-B', str(base / ('analyze_' + wp + '.py'))], check=True)
with (folder / 'decisions.csv').open() as f:
    for row in csv.DictReader(f):
        print(' | '.join(f'{k} = {v}' for k,v in row.items() if v))
"""),code("display(Image(filename=str(folder / '"+('iou_vs_dose' if one else 'iou_by_condition')+".png'), width=960))"),md('### Reproducible source\nAll method variants and per-layout metrics are in scores.csv. Means and missing outcomes are in summary.csv.'),code("from IPython.display import Code\nfor filename in ['physics.py', 'run_' + wp + '.py', 'analyze_' + wp + '.py']:\n    display(Code(filename=str(base / filename), language='python'))")]
n.write(nb,here/(name+'.ipynb'))
