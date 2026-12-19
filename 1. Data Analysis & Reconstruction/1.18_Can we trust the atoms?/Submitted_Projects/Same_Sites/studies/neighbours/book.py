"""Write and execute the audit notebook using nbclient. Uses only committed tables."""
from pathlib import Path
import os,sys,io,json,base64,html
import asyncio
if sys.platform=='win32' and hasattr(asyncio,'WindowsSelectorEventLoopPolicy'):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
import nbformat as nb
from nbclient import NotebookClient
here=Path(__file__).resolve().parent
os.chdir(here)
runtime=Path(os.environ.get("EDGE_NOTEBOOK_RUNTIME",here.parent/'.local/nb-runtime')).resolve()
runtime.mkdir(exist_ok=True,parents=True)
os.environ.update(JUPYTER_RUNTIME_DIR=str(runtime),IPYTHONDIR=str(runtime/'ipython'),MPLCONFIGDIR=str(runtime/'mpl'),
  JUPYTER_CONFIG_DIR=str(runtime/'config'),JUPYTER_DATA_DIR=str(runtime/'data'),JUPYTER_PLATFORM_DIRS='1',
  PATH=str(Path(sys.executable).parent)+os.pathsep+os.environ.get('PATH',''))
book=nb.v4.new_notebook()
book.metadata.kernelspec=dict(name='python3',language='python',display_name='Python 3')
def md(s):book.cells.append(nb.v4.new_markdown_cell(s.strip()))
def py(s):book.cells.append(nb.v4.new_code_cell(s.strip()))
md("""# Which neighbour changed?
Same Sites · Challenge 1.18 · 15 December 2026

This notebook checks the audit independently from the pair and field tables. To reproduce the actual ranks and assignments follow [the replay guide](README.md). The earlier [identity study](../identity/Identity.ipynb) includes full-image detection, localization and coverage. None of those predictions changes here. Open [the local viewer](Inspect.html) to see one example of every outcome observed in each Wei field.

## 1. Account for all 11,162 returns

The original pixel model kept the upper half of the linked pairs in each field, rounding up. A usable return needs a match to two reference neighbours, both assignments preserved and a spacing error no larger than half a native pixel. First count the failures among these exact returns.""")
py("""from pathlib import Path
import json
import numpy as np
import pandas as pd
p=Path('results')
read=lambda key:json.loads((p/(key+'.json')).read_text(encoding='utf8'))
cases=pd.read_csv(p/'wei-unet-pairs.csv')
old=cases.loc[cases.pixels==1].copy()
assert not cases.duplicated(['id','edge']).any()
assert len(cases)==22284 and len(old)==11162
assert old.groupby('id').size().equals((cases.groupby('id').size()+1)//2)
counts=old.reason.value_counts()
assert counts.get('usable')==4593
assert counts.reindex(['ordering','missing_competitor'],fill_value=0).sum()==2266
display(counts.to_frame('Selected pairs'))""")
md("""## 2. Repeat the nearest-neighbour test

If an edge appears after deleting all unmatched reference sites, the full-graph rejection needs a missing competitor. Otherwise a closer matched rival is present at both ends. Two reference distances within 10% can still denote distinct structural targets. [The derivation](Geometry.md) explains the margin and an example where a missing site defeats it.""")
py("""bad=old.loc[old.reason.isin(['ordering','missing_competitor'])]
assert len(bad)==2266
assert not ((bad.reason=='ordering')&(bad.raw_gap>8.000001)).any()
audit=read('attribution')
for name in ['near10','ordering','missing_competitor','near10_ordering']:
    s=audit[name]
    print(f"{name:22s} {s['count']:5d} / {s['den']}   {s['pooled']:.2%}   grouped interval {s['interval'][0]:.2%} to {s['interval'][1]:.2%}")
tab=pd.read_csv(p/'stages.csv')
display(tab.query("dataset=='wei' and tag=='unet'")[['method','accepted','no_reference','shared_only','alternative','missing_competitor','ordering','identity','spacing','usable']])""")
md("""## 3. Check equal workloads and repeated labels

All methods have the same acceptance count per field. Sum each method's usable returns within a label group, divide by the number of returns there and average over active groups. The strongest comparator is reselected inside every bootstrap sample. A fixed detector and one setting do not validate reliability on a new specimen.""")
py("""r=pd.read_csv(p/'retained.csv')
metrics=read('metrics')
result=[]
for (ds,tag),f in r.groupby(['dataset','tag']):
    s=metrics[ds+'/'+tag]
    names=list(s['hits'])
    assert (f.accepted==(f.n+1)//2).all()
    g=f.groupby('group')[names+['accepted']].sum()
    assert len(g)==s['total_groups']
    rates=g[names].div(g.accepted.replace(0,np.nan),axis=0).mean()*100
    assert np.allclose(rates,[s['group_pct'][m]for m in names])
    best=rates.drop('combined').max()
    assert np.isclose(rates.combined-best,s['effect_pp'])
    result.append([ds,tag,len(f),len(g),rates.combined,s['best'],best,s['effect_pp']])
print('Mutual-margin development screen',read('development')['eligible'])
display(pd.DataFrame(result,columns=['Cohort','Detector','Images','Groups','Combined %','Rival','Rival %','Difference (pp)']).round(3))
w=metrics['wei/unet']
print('Wei primary 95% resampling interval (pp)',np.round(w['interval'],3))
print('Omitting Wei 0265 and 0269 (pp)',round(w['omit_two']['effect_pp'],3))""")
md("""## 4. Check a decision against the source coordinates

The figure uses raw image windows from the gallery and the corresponding reference coordinates. Every example is the lower middle selected record in the first eligible field for that outcome. These are cases for inspection, not an independent test.""")
py("""from IPython.display import Image, display
display(Image(filename='Examples.png'))""")
md("""The strongest useful rule must beat practical alternatives at equal workload. See the [outcome and transfer tests](README.md), [fixed protocol](Protocol.md) and [input provenance](../identity/Data.md). The 94 Wei fields are grouped by repeated labels. Neither those groups nor the two detectors are independent replications of the specimens.""")
async def execute():
    await NotebookClient(book,timeout=140,kernel_name='python3',allow_errors=False).async_execute()
asyncio.run(execute())
nb.validate(book)
nb.write(book,'Neighbours.ipynb')
print(len(book.cells), 'cells',[(c.execution_count,len(c.outputs))for c in book.cells if c.cell_type=='code'])