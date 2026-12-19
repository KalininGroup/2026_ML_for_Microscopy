"""Descriptive context from previously seen runs. Same initial strata in all four arms."""
import numpy as np, csv, sys
from pathlib import Path
from statistics import fmean
from collections import defaultdict
wd=Path(__file__).resolve().parent
def calc(project,output):
    names=('multi','multiH','search','hybrid')
    out=[]
    with (project/'control-study/volumes.csv').open(encoding='utf-8-sig',newline='')as f:roster=list(csv.DictReader(f))
    for record in roster:
        v=record['volume_id'];date=record['acquired_date'];h=int(record['grid_size'])//2
        with np.load(project/'margin-study/results/episodes'/(v+'.npz'),allow_pickle=False)as data:
            st=data['starts'].astype(int)
            assert len(st)==(2*h+1)**3 and str(data['date'])==date
            results=data['results'][data['budgets'].tolist().index(25)]
            arms=data['arms'].tolist();codes=data['reasons'].tolist()
            y=[results[arms.index(name)]for name in names]
        distance=h-abs(st[:,0])
        radius=np.max(abs(st),axis=1)
        masks={'all':radius<=h,'interior':radius<=h-2,'outer':radius>h-2,
               'focus_face':distance==0,'other_outer':(distance>0)&(radius>h-2),
               'focus_nonface':distance>0,'lateral_inward_face':(distance==0)&(np.max(abs(st[:,1:]),axis=1)<h),
               'paired_shell':(distance==1)&(np.max(abs(st[:,1:]),axis=1)<h)}
        masks.update({'focus_depth_'+str(k):distance==k for k in range(h+1)})
        for key,mask in masks.items():
            row=dict(date=date,volume=v,stratum=key,n=int(mask.sum()))
            score=[]
            for tag,arr in zip(names,y):
                a=arr[mask];stop=a[:,5]
                legal=~np.isin(stop,[codes.index('exit'),codes.index('truncated')])
                hit=legal&(a[:,:3]==0).all(axis=1)
                row[tag+'_pp']=100*float(hit.mean())
                row[tag+'_exit_pp']=100*float((stop==codes.index('exit')).mean())
                row[tag+'_cost']=float(a[:,3].mean())
                row[tag+'_exact_guard_pp']=100*float((hit&(stop==codes.index('guard'))).mean())
                score.append(hit.astype(int))
            u,uh,c,ch=score
            row.update(unit_gain_pp=float((uh-u).mean()*100),coarse_gain_pp=float((ch-c).mean()*100),
                       interaction_pp=float((uh-u-ch+c).mean()*100),candidate_vs_selected_pp=float((uh-c).mean()*100))
            out.append(row)
    keys=list(out[0])[4:];groups=[]
    for name in sorted(set(r['stratum']for r in out)):
        sub=[r for r in out if r['stratum']==name]
        daily=[]
        for d in sorted(set(r['date']for r in sub)):
            t=[r for r in sub if r['date']==d]
            daily.append(dict(stratum=name,group=d,n=sum(r['n']for r in t),volumes=len(t),**{k:fmean(r[k] for r in t)for k in keys}))
        groups.extend(daily)
        for tag,rows in [('equal_volume',sub),('equal_date',daily)]:
            groups.append(dict(stratum=name,group=tag,n=sum(r['n']for r in sub),volumes=len(sub),**{k:fmean(r[k]for r in rows) for k in keys}))
    summary={r['stratum']:r for r in groups if r['group']=='equal_volume'}
    assert summary['focus_face']['n']==5808 and summary['paired_shell']['n']==3424
    assert summary['interior']['n']==4162 and summary['all']['n']==25346
    assert abs(summary['all']['interaction_pp']-15.593339060821557)<1e-8
    for name,rows in [('strata_volume',out),('strata',groups)]:
        with (output/(name+'.csv')).open('w',newline='')as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    import os
    target=wd/'results'
    assert (target/'verification.json').is_file()
    calc(Path(os.environ['TRAVEL_ROOT']),target)

