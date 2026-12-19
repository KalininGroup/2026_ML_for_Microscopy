import nbformat as nb
book=nb.v4.new_notebook(metadata={'kernelspec':dict(name='python3',display_name='Python 3',language='python')})
def m(s):book.cells.append(nb.v4.new_markdown_cell(s))
def c(s):book.cells.append(nb.v4.new_code_cell(s))
m("""# DAER-SEM • Know when to stop
**Private review | Microscopy Hackathon 3 • Challenge 3.19**  
Can the original measurement survive a change in the analysis scale? Test the readout on one BSE image before paying for another one.

Extract the accompanying project ZIP first. Install the pinned requirements in Python 3.11 and use this folder as the working directory. Run all cells on CPU. No network, GPU, synthetic examples or remote service is required. A fresh output directory is created for every run. References and licensing appear in README.md.""")
c("""from pathlib import Path
import os, sys, subprocess, shutil, tempfile, json
from IPython.display import display, Image
import pandas as pd
root = Path.cwd()
assert (root/'protocol.json').is_file(), 'Open the notebook inside the extracted project.'
run = Path(tempfile.mkdtemp(prefix='daer_run_', dir=root))
for name in ['protocol.json','evidence.py','replay.py','score.py','mechanism.py','figures.py','checks.py']:
    shutil.copy2(root/name,run/name)
for name in ['official','data','history']:
    shutil.copytree(root/name,run/name)
(run/'logs').mkdir()
shutil.copy2(root/'logs/freeze.sha256', run/'logs/freeze.sha256')
def execute(name):
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1', MPLBACKEND='Agg')
    r = subprocess.run([sys.executable,name+'.py'],cwd=run,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (run/'logs'/(name+'.txt')).write_text(r.stdout)
    if r.returncode: raise RuntimeError(r.stdout)
    print(name, 'completed')
def table(name): return pd.read_csv(run/'results'/(name+'.csv'))
print(json.loads((run/'protocol.json').read_text())['primary'])""")
m("""## 1 • Freeze and replay
Hold out a whole specimen. The two remaining specimens exchange fit and validation roles for the high-dwell license. No reference or previous result enters the held-out policy. The deployed unit of decision is one ROI. Batch arms are controls only. A later high-view acquisition cannot change an earlier sealed decision.""")
c("""execute('replay')
display(pd.read_json(run/'results/licenses.json').T)
print(len(json.loads((run/'results/trajectories.json').read_text())), 'paths including paid controls')""")
m("""## 2 • Evaluate only after recording actions
Use macro averages across specimens. Undefined conditional metrics stay missing. Compare the unchanged LR measurement, historical choices with LR values, historical v4.5 and official controls. The empirical score has units of area change, with no confidence guarantee.""")
c("""execute('score')
execute('checks')
display(table('comparison')[['policy','mae','hit','correct','wrong','coverage','accepted_mae','conditional_wrong','views','cost']].round(3))
print((run/'results/tests.json').read_text())""")
m("""## 3 • Try to disprove the explanation
The extra factorial check was specified after scoring. It changes the stress operator only for diagnosis. It does not select a predictor or a gate.""")
c("""execute('mechanism')
display(table('inner_checks').groupby('test').sum(numeric_only=True))
display(table('mechanism').pivot(index='roi',columns=['anchor_lock','matched_support'],values='directional').round(2))
display(table('specimen').query("policy=='Directional'").T)
display(table('increments').query("policy=='HighAll'")[['roi','low_error','final_error','rescue','damage']].round(3))""")
m("""## 4 • Inspect all outcomes
Change the ROI string to inspect a different recorded field. Orange and blue on the error panel indicate false positives and false negatives. The two masks on the stress panel come from the same observation.""")
c("""execute('figures')
for plot in ['error_cost_coverage','stress_test','Q980_0h_WC_Overview_Nital']:
    display(Image(filename=str(run/'figures'/(plot+'.png')),width=890))
print('New results folder:',run.name)""")
m("""The primary and control arms were fixed before evaluation. The experiment reuses three historical specimens. A zero error count does not establish calibrated reliability. See the enclosed two-page report and README for the original hypotheses, counterexamples, references and scope.""")
nb.write(book,'DAER_SEM.ipynb')
