"""Rebuild and execute the reporting notebook. Numerical analysis is a separate command."""
from pathlib import Path
import os,sys,asyncio
if sys.platform=='win32'and hasattr(asyncio,'WindowsSelectorEventLoopPolicy'):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
import nbformat as nb
from nbclient import NotebookClient
here=Path(__file__).parent.resolve()
os.chdir(here)
runtime=Path(os.environ.get("CELL_RUNTIME",here.parent/'.local/cell-nb')).resolve()
runtime.mkdir(exist_ok=True,parents=True)
os.environ.update(JUPYTER_RUNTIME_DIR=str(runtime),IPYTHONDIR=str(runtime/'ipython'),MPLCONFIGDIR=str(runtime/'mpl'),
  JUPYTER_CONFIG_DIR=str(runtime/'config'),JUPYTER_DATA_DIR=str(runtime/'data'),JUPYTER_PLATFORM_DIRS='1',
  PATH=str(Path(sys.executable).parent)+os.pathsep+os.environ.get('PATH',''))
book=nb.v4.new_notebook()
book.metadata.kernelspec=dict(name='python3',language='python',display_name='Python 3')
def md(s):book.cells.append(nb.v4.new_markdown_cell(s.strip()))
def py(s):book.cells.append(nb.v4.new_code_cell(s.strip()))
md("""# One centre, four corners
Same Sites · Challenge 1.18 · 15 December 2026

A nearest neighbour can change after filtering. Does that necessarily invalidate a displacement measured from four sites? We use the fitted cell layout of [Ghosh et al.](https://doi.org/10.5281/zenodo.4555979). This notebook reads the scored rows. See [the protocol](Protocol.md) and [full replay](README.md) to reproduce them. For the organizer’s full-field detection and confidence comparison, see [the earlier notebook](../identity/Identity.ipynb).

## Which cells had an answer?

The reference identifies the centre to query. An algorithm then has to locate the four correct corners in raw detections, keep each identity across smoothing and estimate a vector to within 10 pm. We count a missing point or link as unavailable in the total yield. The 10 pm tolerance is a study choice. The fitted coordinates come from the same images.""")
py("""from pathlib import Path
import pandas as pd
import numpy as np
import json
p=Path('results')
meta=json.loads(Path('cells.json').read_bytes())
r=pd.read_csv(p/'cells.csv')
summary=json.loads((p/'analysis.json').read_bytes())
assert len(r)==11230 and not r.duplicated(['tag','image','cell']).any()
assert all(x['Pxy_max_abs_residual']==0 for x in meta)
print('Scale (pm/px) and counts of complete cells per field')
display(r.query("tag=='unet'").groupby(['image','scale']).size().to_frame('complete cells'))
display(pd.crosstab(r.tag,r.phase,margins=True))""")
md("""## Did the same five sites survive?

Only rows marked exact keep the centre, all four corners and the identity of each linked point. The displayed displacement is the centre minus the corner mean in x,y order. The source Pxy points in the opposite direction in row,column order. Its sign matters for physical interpretation. This calculation measures agreement with fitted geometry. It does not infer a polarization.""")
py("""e=np.hypot(r.smooth_x-r.ref_x,r.smooth_y-r.ref_y)
assert np.allclose(e,r.smooth_err,equal_nan=True)
ok=r.exact.eq(1)&e.le(10)
assert (ok==r.phase.eq('usable')).all()
z=r.loc[r.exact.eq(1)].copy()
z['within_10_pm']=z.smooth_err.le(10)
display(pd.crosstab([z.tag,z.strict_switch],z.within_10_pm))
print('A switch means a different corner became closer among the same four after smoothing.')
display(z.groupby('tag')[['raw_err','smooth_err']].median().rename(columns=lambda x:x+' (pm)'))""")
md("""## Does a ranking improve which linked cells to keep?

All rankings use the same linked pool at half coverage per field. For each of five compositions sum successes and returns, then average the resulting rates. Fields without linked proposals have no returns. Use the total-yield table above to see those losses.""")
py("""q=r.query('candidate==1').copy()
q['budget']=(q.groupby(['tag','image']).cell.transform('size')+1)//2
q['success']=q.phase.eq('usable')
rates={}
for col in q.columns:
    if col.startswith('rank_'):
        keep=q.loc[q[col]<=q.budget]
        rates[col[5:]]=keep.groupby(['tag','group']).success.mean()*100
rates=pd.DataFrame(rates)
display(rates.round(2))
for tag in rates.index.get_level_values(0).unique():
    avg=rates.loc[tag].mean()
    s=summary[tag]['primary']
    for model,rate in avg.items():
        assert abs(s['means'][model]-rate)<1e-8
    print(tag, 'active groups',s['active'],'best alternative',s['best'],'change in percentage points',round(s['delta'],3))
    print('Leave one composition out', {k:round(v,2)for k,v in s['leave_one_out'].items()})""")
md("""## Same pair, different question

Revisit the old pixel-model selections. Membership in an annotated cell does not establish that the pair is the nearest or that it measures a particular physical bond. A zero in this table can also mean that a cell crosses the boundary of the analysis window.""")
py("""for tag in ('unet','starter'):
    a=pd.read_csv(p/(tag+'-arms.csv'))
    print(tag,len(a),'historical selections')
    display(pd.crosstab(a.strict,a.in_cell,margins=True))
    print('Non-nearest, in a retained cell, same sites within the original length tolerance',len(a.query('strict==0 and in_cell==1 and within_half==1')))""")
md("""## How much does a directional template cover?

This alternative uses all eligible cells per read. An unanswered request counts as zero. Each rate first averages windows within composition. Compare these numbers only with the four-nearest method on the same denominator. The flip contrast asks about a change of nearest site relative to the reference, not a change across reads.""")
py("""secondary=json.loads((p/'per-read.json').read_bytes())
audit=pd.read_csv(p/'per-read.csv')
table=[]
for method,info in secondary.items():
    c=info['primary']
    tag,version=method.split('_')
    z0=audit[(audit.tag==tag)&(audit.readout==version)].copy()
    assert len(z0)==5615
    z0['nn_ok']=z0.kind.isin(['pass','flip']) & z0.nn_error.le(10)
    z0['indexed_ok']=z0.template_match.eq(1)&z0.template_error.le(10)
    rates0=z0.groupby(['group','image'])[['nn_ok','indexed_ok','template_answer']].mean().groupby('group').mean().mean()*100
    assert np.isclose(rates0['nn_ok'],c['nn_pct'])and np.isclose(rates0.indexed_ok,c['indexed_pct'])
    table.append([method,c['nn_pct'],c['indexed_pct'],rates0.template_answer,len(c['active']),c['D'],c['veto']])
display(pd.DataFrame(table,columns=['Read','Four nearest %','Directional %','Directional answered %','Active groups','Excess harm (pp)','Control veto']).round(2))""")
md("""## Inspect the geometry

The two cases below come from the full-cell table. Each is the lower middle qualifying example in the recorded order. The plot uses the displacement error relative to fitted sites, with the two coordinate axes measured in pm.""")
py("""from IPython.display import Image, display
display(Image(filename='Cells.png'))""")
md("""The 13 windows reuse a single composition library. Each cell can share corners with its neighbours. We cannot use 5,615 cells as independent evidence of transfer to other specimens. See [the local viewer](Inspect.html) to inspect each decision and [the review record](reviews/Decision.md) for the competing designs.""")
async def execute():
    await NotebookClient(book,timeout=140,kernel_name='python3',allow_errors=False).async_execute()
asyncio.run(execute())
nb.validate(book);nb.write(book,'Displacement.ipynb')
print(len(book.cells),'cells',[(c.execution_count,len(c.outputs))for c in book.cells if c.cell_type=='code'])
