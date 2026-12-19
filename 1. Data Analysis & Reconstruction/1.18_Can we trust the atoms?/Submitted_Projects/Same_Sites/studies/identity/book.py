"""Build and execute the identity notebook."""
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
md("""# Are these still the same two columns?
**Same Sites · Challenge 1.18 · 15 December 2026**

Inspect the [decision and limits](Report.md), the [frozen protocol](Protocol.md) and the [data notes](Data.md). This notebook reads the scored results. Run the separate reproduction script to recompute the models. All image and spacing decisions use archived detector observations.

## 1   Detection and localization at full coverage
The original scorer uses two pixels for one-to-one matching. A successful image has F1 of at least 0.80. These historical figures include every image. Selecting pairs changes no detections. Check the extra columns, missing columns and mean matched error side by side.""")
py("""from pathlib import Path
import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt
p = Path('outputs')
history = Path('history')
prior = pd.read_csv(history/'summary.csv')
keep = ['dataset','detector','n']
display(prior[keep+[r+'_'+k for r in ('raw','smooth') for k in ('fp','fn','f1','mean_error_px')]].round(4))
coverage = pd.read_csv(history/'coverage.csv')
coverage.query("dataset in ('experimental','wei') and method=='starter' and readout=='smooth'")[['dataset','detector','method','accepted_images','total_images','coverage','accepted_failure_rate','reliable_yield','f1']].round(4)""")
md("""## 2   What happened to the pairs?
First ask whether a raw pair can even be linked to two filtered detections. A second question is whether the references support those two assignments. The last question concerns the spacing error. A detection without reference support may reflect incomplete annotation. Fitted reference coordinates have uncertainty.

The data tables retain the different denominators. A pair with labels that are not nearest neighbours fails the strict target. We also evaluate a target that drops this requirement.""")
py("""counts = pd.read_csv(p/'counts.csv')
curve = pd.read_csv(p/'curves.csv')
fields = pd.read_csv(p/'field-results.csv')
rates = pd.read_csv(p/'group-rates.csv')
metrics = json.loads((p/'metrics.json').read_text(encoding='utf-8'))
assert len(counts) == 2*(4848+10+94+10+13)
assert len(fields) == len(counts)
totals = counts.groupby(['ds','tag'])[['raw_support','raw_proposals','linked','agreements','lost']].sum()
display(totals)
w = fields.query("dataset=='wei' and tag=='unet'")
assert len(w)==94 and w.group.nunique()==64
primary = metrics['wei/unet']['primary']
methods = list(primary['hits'])
c = curve.query("dataset=='wei' and tag=='unet' and budget_pct==50")
assert c.accepted.nunique()==1
c[['method','linked','accepted','raw_two','adjacent','same','identity','usable','mae_same_pairs','pooled_pct']].round(3)""")
md("""## 3   Recompute the main comparison from individual fields
Pool successes and returned pairs within each group. Give each active group one vote. Pool all fields separately to see what the operator would have experienced over the entire workload. Inspect the 100% row. All methods must agree there.""")
py("""active=w.groupby('group',sort=True)[['accepted']+[k+'_usable' for k in methods]].sum().query('accepted > 0')
equal=active.iloc[:,1:].div(active.accepted,axis=0).mean()*100
pooled=active.iloc[:,1:].sum()*100/active.accepted.sum()
r=pd.DataFrame({'method':methods,'equal group %':equal.values,'all checks %':pooled.values})
assert np.allclose(equal.values,[primary['group_pct'][k] for k in methods])
d=equal['pixels_usable']-equal['geometry_usable']
best_gap=equal['pixels_usable']-equal.drop('pixels_usable').max()
assert np.isclose(d,primary['gain_by_rival_pp']['geometry'])
assert np.isclose(best_gap,primary['effect_pp'])
assert np.isclose(d,0.27141293048)
print(f"Pixels minus geometry {d:+.3f} pp. Whole-group interval {np.round(primary['against_each']['geometry'],3)}")
print(f"Pixels minus best rival {best_gap:+.3f} pp. Whole-group interval {np.round(primary['interval'],3)}")
display(r.round(3))
rates.query("dataset=='wei' and tag=='unet'").round(3)""")
md("""## 4   Where the usable pairs went

We keep each proposed pair in the denominator after accepting it. The categorical counts below use the first failed condition. Missing labels, suppressing a real peak and detecting an extra peak can all lead to a missing assignment.""")
py("""def losses(r):
    return [int(r.accepted-r.raw_two),int(r.raw_two-r.adjacent),int(r.adjacent-r.identity),int(r.identity-r.usable),int(r.usable)]
fifty = c.set_index('method').loc['pixels']
all_pairs = curve.query("dataset=='wei' and tag=='unet' and method=='pixels' and budget_pct==100").iloc[0]
rows=pd.DataFrame([losses(fifty),losses(all_pairs)],index=['Selected','All linked'],columns=['No raw match','Wrong neighbours','Identity changed','Over tolerance','Usable'])
assert rows.loc['Selected'].sum()==11162 and rows.loc['All linked'].sum()==22284
display(rows)
print('Fields without any original measurable reference pair:',int((counts.query("ds=='wei' and tag=='unet'").raw_support==0).sum()))
print('Accepted and usable divided by original reference support:',round(100*fifty.usable/totals.loc[('wei','unet'),'raw_support'],2),'%')""")
py("""fig=plt.figure(figsize=(11.6,6.6),facecolor='#f8f7f1')
ink='#132f43'
green='#036a63'
rust='#af4628'
def label(x,y,t,size=11,bold=False,col=ink):
    fig.text(x,y,t,fontsize=size,weight='bold' if bold else 'normal',color=col)
label(.04,.933,'How well did the rankings select usable spacings?',19,True)
label(.04,.876,'Wei   /   94 fields   /   64 label groups   /   U-Net   /   top half of linked pairs retained within each field',11)
label(.04,.786,'Usable spacings per 100 accepted pairs',12,True)
label(.04,.742,'Each label group has equal weight.',10)
ax=fig.add_axes([.04,.286,.44,.426],facecolor='none')
ax.set_xlim(0,39)
ax.set_ylim(-.45,3.55)
ax.axis('off')
for i,(k,title,col) in enumerate([('all_conf','Detector confidence',ink),('pixels','Geometry and pixels',green),('geometry','Geometry',ink),('uniform','Uniform expectation','#536b7d')]):
    v=100*(active[k+'_usable']/active.accepted).mean()
    ax.barh(3-i,v,height=.36,color=col)
    ax.text(0,3.28-i,title,fontsize=10,color=ink)
    ax.text(v+.7,3-i,f'{v:.2f}',va='center',color=col,weight='bold',size=11)
label(.54,.786,'How the 11,162 selections scored',12,True)
label(.54,.742,'Geometry and pixels, counted once per pair.',10)
for j,((title,val),msg) in enumerate(zip(rows.loc['Selected'].items(),['Lacked a raw endpoint match','Matched sites were not neighbours','Did not keep the same two sites','Spacing error above 0.5 px','Met every requirement'])):
    y=.64-j*.079
    label(.54,y,f'{val:,}',14,True,col=green if j==4 else ink)
    label(.62,y,msg,10.2,bold=j==4)
label(.04,.197,'Gain over geometry',11,True)
label(.04,.13,f"{(equal['pixels_usable']-equal['geometry_usable']):+.2f} percentage points    /    95% resampling interval from {primary['against_each']['geometry'][0]:+.2f} to {primary['against_each']['geometry'][1]:+.2f}",14,True,col=rust)
label(.04,.052,'The target was +3 points. The reference coordinates are approximate. These fields were used in earlier experiments.',10)
fig.savefig('Identity.png',dpi=145)
plt.show()""")
md("""## 5   Challenge the interpretation
A positive effect on synthetic data can disappear on real images. The mirror test asks whether the detection positions resemble a repeating lattice more than displaced points do. The predeclared controls failed to qualify, so the geometry does not tell us how many unmatched detections are physically real.""")
py("""displays=[]
for key,entry in metrics.items():
    comp=entry['primary']
    displays.append({'cohort':key,'linked':comp['candidates'],'returned':comp['accepted'],'pixel %':comp['group_pct']['pixels'],
        'geometry %':comp['group_pct']['geometry'],'delta pp':comp['gain_by_rival_pp']['geometry'],'best control':comp['best']})
display(pd.DataFrame(displays).round(3))
screen=pd.read_csv(p/'mirror-screen.csv')
display(screen.query("null == 'disc'")[['ds','tag','mode','groups','enough_counts','eligible']])
slices=pd.read_csv(p/'slices.csv')
display(slices[(slices.dataset=='wei')&(slices.tag=='unet')&slices.subset.str.startswith('drop')][['subset','fields','active_groups','minus_geometry','lo_geo','hi_geo']].round(3))""")
md("""The extra pixel features did not clear the prespecified margin or the interval criterion. Keep detector confidence as a simple comparator. Before making a physical claim, test on independent specimens with documented annotation coverage and precision. This is a retrospective measurement audit. The 1.18 frame-level scorer is unchanged.""")
NotebookClient(book,timeout=140,kernel_name='python3',allow_errors=False).execute()
nb.validate(book)
nb.write(book,'Identity.ipynb')
print(len(book.cells), 'cells',[(c.execution_count,len(c.outputs))for c in book.cells if c.cell_type=='code'])
