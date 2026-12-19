"""Additional paired report, in execution order. Integrated sessions are not merged."""
import json,csv
from pathlib import Path
import numpy as np
rows=list(csv.DictReader(open('results/per_seed_results.csv')))
def put(name,data):
    if data:
        with open('results/'+name+'.csv','w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]))
            w.writeheader();w.writerows(data)
detail=[]
for k in 'haf':
    for n in range(41,61):
        case=[r for r in rows if r['session'] in ['reg_'+k+'0','reg_'+k+'1'] and int(r['seed'])==n]
        if len(case)!=2:continue
        a,b=sorted(case,key=lambda r:r['session'])
        entry=dict(task=a['task'],seed=n)
        for field in ['seconds','clean','official','abs_residual','acquisitions','stage_moves','start']:
            if not a[field]:continue
            val=lambda x:float(x=='True') if x in ['True','False'] else float(x)
            entry[field+'_diff']=val(b[field])-val(a[field])
        if 'start_diff' not in entry:entry['start_diff']=None
        detail.append(entry)
put('regression_pairs',detail)
deltas=[]
for name in ['only_h','only_a','only_f','group_4']:
    for r in rows:
        if r['session']!=name:continue
        b=next(x for x in rows if x['session']=='diag_order' and x['task']==r['task'] and x['seed']==r['seed'])
        deltas.append(dict(session=name,task=r['task'],seed=r['seed'],baseline_clean=b['clean'],candidate_clean=r['clean'],
          baseline_end=b['end'],candidate_end=r['end'],change_abs_residual=float(r['abs_residual'])-float(b['abs_residual']),
          unit=r['unit'],change_s=float(r['seconds'])-float(b['seconds'])))
put('state_comparison',deltas)
