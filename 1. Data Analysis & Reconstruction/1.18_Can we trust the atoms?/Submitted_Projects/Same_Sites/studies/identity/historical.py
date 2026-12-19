"""Compare to historic scorer totals and include the existing benchmark curves once."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from common import *
old=root.parents[1]/'Pair-118'
d=old/'study/outputs'
prev=old/'evidence/Learned/results'
path=root/'history'
path.mkdir(exist_ok=True)
fields=['dataset','detector','image','group','raw_support','lost','raw_proposals','valid_proposals','reachable','linked','agreements']
writecsv(path/'all-fields.csv',[{k:r[k]for k in fields}for f in ('fields.csv','external-fields.csv')for r in csvrows(d/f)])
for n in ('coverage','summary'):
 rows=[]
 for ds in ['synthetic','experimental','wei','blur']:
    f=prev/ds/(n+'.csv')
    for row in csvrows(f):rows.append(dict(dataset=ds,**row))
 writecsv(path/(n+'.csv'),rows)
print('Prior counts and frame-level metrics',len(csvrows(path/'all-fields.csv')))
