"""Build and execute the paired review notebook."""
from pathlib import Path
import os,sys,io,json,base64,html
import nbformat as nb
from nbclient import NotebookClient
here=Path(__file__).resolve().parent
os.chdir(here)
runtime=here.parent/'nb-runtime'
runtime.mkdir(exist_ok=True)
os.environ.update(JUPYTER_RUNTIME_DIR=str(runtime),IPYTHONDIR=str(runtime/'ipython'),MPLCONFIGDIR=str(runtime/'mpl'),
  JUPYTER_CONFIG_DIR=str(runtime/'config'),JUPYTER_DATA_DIR=str(runtime/'data'),JUPYTER_PLATFORM_DIRS='1',
  PATH=str(Path(sys.executable).parent)+os.pathsep+os.environ.get('PATH',''))
book=nb.v4.new_notebook()
book.metadata.kernelspec=dict(name='python3',language='python',display_name='Python 3')
def md(s):book.cells.append(nb.v4.new_markdown_cell(s.strip()))
def py(s):book.cells.append(nb.v4.new_code_cell(s.strip()))
md("""# Can a microscope operator tell which spacings to recheck?
**Same Sites · 1.18 · 15 December 2026**

A detector reports two columns. Smoothing changes their separation. If the separation shrinks, did the estimate get worse? We scored this against reference coordinates. We also tested a separate warning for a lost endpoint.

Open [the viewer](Inspect%20pairs.html) to inspect the actual pairs. See [the protocol](Protocol.md) for all thresholds chosen before this comparison. The earlier team had already used these data. These are exploratory tests. The cells below reconstruct the headline comparisons from the individual fields.""")
py("""from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
root = Path('outputs')
def load(name):
    return pd.concat([pd.read_csv(root / (prefix + name + '.csv')) for prefix in ('','external-')], ignore_index=True)
m = json.loads((root / 'metrics.json').read_text(encoding='utf8'))
f = load('fields')
assert not f.duplicated(['dataset','detector','image']).any()
assert len(f) == 2 * 6127
w = f.query("dataset == 'wei' and detector == 'unet'")
assert (len(w),w.group.nunique()) == (94,64)
f.groupby(['dataset','detector'])[['n','contract','absolute','k','weighted','exclusive','lost','reachable']].sum().astype(int)""")
md("""## 1   Which comparison answers which question?

The primary comparison gives each active group of identical reference labels one vote. The pooled rate gives each inspection one vote. A group can supply many inspections. P uses a one-pixel link between raw and smoothed points. The assignment to reference coordinates uses a two-pixel radius. A useful warning requires the same reference pair and at least 0.5 px more absolute error.

The control called *expected* gives the exact mean for a uniform sample from all eligible changes, matched to the number of contractions in each field. *Shuffle* is one seeded draw. *Rawshort* also allows unlinked pairs.""")
py("""methods = ['contract','absolute','short','rawshort','weak','shuffle','expected']
g = w.groupby('group')[['n']+methods].sum().query('n > 0')
rates = 100*g[methods].div(g.n,axis=0)
r = pd.DataFrame({'group %':rates.mean(),'pooled %':100*w[methods].sum()/w.n.sum(),'hits or expectation':w[methods].sum()})
def delta(x):
    return x.iloc[0] - x.iloc[1:].max()
p = m['wei']['unet']['P']
assert len(g)==55 and w.n.sum()==992 and w.contract.sum()==40
assert np.allclose([delta(r[c]) for c in ('group %','pooled %')],[p['effect'],p['pooled_effect']])
print(f"Group advantage {p['effect']:+.3f} pp. Whole-group interval [{p['lower']:.2f}, {p['upper']:.2f}].")
print(f"Maximum attainable advantage {p['headroom']:.2f} pp. Required 10 pp.")
r.round(3)""")
md("""## 2   What happened to the 992 inspections?

This breakdown came after scoring. It attributes each failure to the first failed condition. Missing a label can reflect annotation coverage, a position error or a spurious detection. The labels alone cannot distinguish them.""")
py("""b = pd.read_csv('breakdown.csv').query("set == 'wei' and tag == 'unet' and method == 'contract'").iloc[0]
cats = ['raw_unmatched','not_neighbors','disappeared','other_link','small_change','improved','worse']
assert b[cats].sum()==992 and b.worse==40 and b.improved==87
print(b[cats].to_string())
print('Among all raw pairs with D > 4 px, only',int(w.certificate_applicable.sum()),'of',int(w.impossible.sum()),'matched reference neighbours.')""")
py("""ink='#142f3e'
teal='#076b67'
rust='#ad4428'
fig=plt.figure(figsize=(10.8,5.55),facecolor='#faf9f4')
fig.text(.045,.91,'Where the 992 contraction warnings went',fontsize=20,color=ink,weight='bold')
fig.text(.045,.848,'94 Wei fields    /    ParticleLocSeg U-Net    /    error changes measured against reference spacings',fontsize=10.4,color=ink)
ax=fig.add_axes([.045,.56,.915,.15],facecolor='none')
ax.axis('off')
ax.set_xlim(0,992)
ax.set_ylim(0,1)
ax.barh(.5,836,.85,color='#47677a')
ax.barh(.5,156,.85,left=836,color=teal)
ax.text(14,.5,'836 could not be scored as the same pair',va='center',color='white',weight='bold',size=12)
ax.text(914,.5,'156 retained',va='center',ha='center',color='white',weight='bold',size=11)
fig.text(.045,.755,'First check    /    Did both detections trace to the same reference pair after smoothing?',color=ink,size=11,weight='bold')
fig.text(.045,.509,'747 lacked a raw match at one or both ends.  79 were not neighbours.  10 lost a matched endpoint.',color=ink,size=10)
fig.text(.045,.387,'Second check    /    Among the 156 retained pairs, how did absolute error change?',color=ink,size=11,weight='bold')
ax2=fig.add_axes([.045,.204,.915,.15],facecolor='none')
ax2.axis('off')
ax2.set_xlim(0,156)
ax2.set_ylim(0,1)
x=0
for count,lab,col in [(int(b.improved),'improved',teal),(int(b.small_change),'small change','#526875'),(int(b.worse),'worsened',rust)]:
    ax2.barh(.5,count,.85,left=x,color=col)
    ax2.text(x+count/2,.5,f'{count} {lab}',va='center',ha='center',color='white',weight='bold',size=10.4)
    x+=count
fig.text(.045,.128,'Improvement and worsening each require at least 0.5 px. The two bars use different denominators.',size=10,color=ink)
fig.text(.045,.055,'At the same workload, ranking by absolute change found 57 worsened pairs. Contraction found 40.',size=10.7,color=rust,weight='bold')
fig.savefig('Warnings.png',dpi=150)
plt.show()""")
md("""## 3   Could the operator find lost measurements?

Q gives each method up to ten checks per field. *Weighted* combines endpoint confidence with the travel required to match both endpoints to distinct filtered detections. *Exclusive* uses that travel alone. *Four* checks whether either nearest distance exceeds four pixels, then uses confidence. Each method pays the same cost for an invalid pair. The denominator for the effect is the number of fields.""")
py("""qmethods=['weighted','exclusive','nearest','low','high','four','random']
q = m['wei']['unet']['Q']
hits=w[qmethods].sum().astype(int)
assert np.isclose(delta(hits)/len(w),q['effect'])
print('Total losses, representable losses, best possible at budget:',*w[['lost','reachable','q_ceiling']].sum().astype(int))
print(f"Extra hits per field {q['effect']:+.3f}. Whole-group interval [{q['lower']:.3f}, {q['upper']:.3f}]. Required +0.25.")
hits.to_frame('losses found')""")
md("""## 4   How much depends on the reference?

The length shifts below are hypothetical. They leave the pair assignments fixed. The origin checks move the Sm-BFO coordinates before assignment. These tests are separate. The external sample contains five concentration groups from one library, with fitted reference positions. No independent specimen-level confirmation follows.""")
py("""s = load('stress').query("detector == 'unet'")
z = s[s['subset'].str.startswith(('label_length','origin','sm_'))]
assert z.query("subset == 'sm_7'").harms.sum()==41
z[['dataset','subset','fields','flags','harms','p_hits','p_effect','q_hits','q_effect']].round(3)""")
md("""**Decision.** Neither method met its stated target. P lacked enough events and even a perfect ranker could not clear the equal-group margin at this budget. Q had enough opportunity and missed. The defensible use is to show a measurement and its limitations. Retain the original data. Use independent evidence to decide which spacing to report.

Full reproduction instructions and source attribution appear in [the guide](README.md).""")
NotebookClient(book,timeout=140,kernel_name='python3',allow_errors=False).execute()
nb.validate(book)
nb.write(book,'Pair review.ipynb')
print(len(book.cells), 'cells',[(c.execution_count,len(c.outputs))for c in book.cells if c.cell_type=='code'])
