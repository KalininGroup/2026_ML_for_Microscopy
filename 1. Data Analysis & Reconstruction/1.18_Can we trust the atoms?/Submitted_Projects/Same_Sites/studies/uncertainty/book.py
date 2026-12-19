"""Rebuild and execute the reporting notebook. Numerical analysis is a separate command."""
from pathlib import Path
import os,sys,asyncio
if sys.platform=='win32'and hasattr(asyncio,'WindowsSelectorEventLoopPolicy'):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
import nbformat as nb
from nbclient import NotebookClient
here=Path(__file__).parent.resolve()
os.chdir(here)
runtime=Path(os.environ.get("PM_RUNTIME",here.parent/'.local/pm-nb')).resolve()
runtime.mkdir(exist_ok=True,parents=True)
os.environ.update(JUPYTER_RUNTIME_DIR=str(runtime),IPYTHONDIR=str(runtime/'ipython'),MPLCONFIGDIR=str(runtime/'mpl'),
  JUPYTER_CONFIG_DIR=str(runtime/'config'),JUPYTER_DATA_DIR=str(runtime/'data'),JUPYTER_PLATFORM_DIRS='1',
  PATH=str(Path(sys.executable).parent)+os.pathsep+os.environ.get('PATH',''))
book=nb.v4.new_notebook()
book.metadata.kernelspec=dict(name='python3',language='python',display_name='Python 3')
def md(s):book.cells.append(nb.v4.new_markdown_cell(s.strip()))
def py(s):book.cells.append(nb.v4.new_code_cell(s.strip()))
md("""# Can a 90% radius travel to a new material?

Measure the smoothed centre relative to four smoothed corners. We predict the distance from that vector to a fitted reference before using the reference for scoring. The radius is a one-sided empirical bound. This notebook reads frozen predictions. See [the protocol](Protocol.md) and [the replay commands](README.md) to retrain and test from source.""")
py("""from pathlib import Path
import pandas as pd, numpy as np, json
from IPython.display import display,Image
root=Path.cwd()
p=root/'results'
x=pd.read_csv(p/'unet.csv')
assert len(x)==4979*12
x['loss']=abs(x.estimate-x.error)
x['covered']=x.error<=x.upper
x['pass50']=x.usable.where(x.keep==1)
assert (x.usable==((x.exact==1)&(x.error<=10))).all()
groups=x.groupby(['method','group'])[['loss','covered','pass50','upper']].mean()
summary=groups.groupby(level=0).mean()
display(summary.sort_values('loss').round(4))
display(groups.loc['full'].round(4))
print('Relative MAE reduction vs direct centroid discrepancy %.2f%%' % (100*(1-summary.loc['full','loss']/summary.loc['centroid','loss'])))""")
md("""The U-Net forecast improved on a detector-only baseline. The unsigned ablation still did well. The simple intensity centroid was closer to the same-image labels than the detector in all five compositions. Predicting agreement with those labels cannot separate detector bias from a reference fit that follows the same pixels.""")
py("""q=x.loc[x.method=='full'].copy()
q['band']=np.select([q.upper<=10,q.estimate<=10],['Below','Review'],default='High')
display(q.groupby('band').agg(n=('cell','size'),usable=('usable','sum'),fraction=('usable','mean')).round(4))
display(q.loc[q.band=='Below'].groupby('group').usable.agg(['count','sum','mean']).round(4))
offset=pd.read_csv(p/'offset.csv')
display(offset.groupby(['detector','read']).fraction.agg(['count','min','median','max']).round(4))
alt=pd.read_csv(p/'starter.csv')
display(alt.assign(loss=(alt.estimate-alt.error).abs()).groupby(['method','group']).loss.mean().groupby(level=0).mean().round(4))""")
md("""## Repeatability on SrTiO₃

We froze the forecasts for five single frames before fitting two ten-frame averages. Both came from the same 25-frame acquisition. The two averages disagreed by more than 5 pm at the 90th percentile. A nearly zero reference vector also makes the measured vector length a strong comparator. The counts below are descriptive.""")
py("""t=root/'transfer'
r=json.loads((t/'reference.json').read_bytes())
print({k:v for k,v in r.items() if k!='shifts'})
assert not r['passed'] and not r['non_null']
for ref in ['A','B']:
    z=pd.read_csv(t/(ref+'_unet.csv'))
    print('Reference',ref,'queries',len(z))
    for arm in ['full','amplitude','readout']:
        mae=abs(z[arm+'_pm']-z.smooth_err).mean()
        coverage=(z.smooth_err<=z[arm+'_upper']).mean()
        print(arm,'MAE %.3f pm, coverage %.2f%%'%(mae,coverage*100))
    display(z.assign(covered=z.smooth_err<=z.upper).groupby('image').covered.agg(['size','mean']).round(3))
display(Image(filename='Coverage.png'))""")
md("""Use the [interactive map](Map.html) locally to probe where the forecast fails. No band approves a cell. A new accuracy study needs independently measured, nonzero displacements with quantified reference uncertainty on several specimens.""")
async def execute():
    await NotebookClient(book,timeout=140,kernel_name='python3',allow_errors=False).async_execute()
asyncio.run(execute())
nb.validate(book);nb.write(book,'Uncertainty.ipynb')
print(len(book.cells),'cells',[(c.execution_count,len(c.outputs))for c in book.cells if c.cell_type=='code'])
