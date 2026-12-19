"""Verify every terminal state and summarize paired volume-level results."""
from signals import WORK,FOLDS,DATES,VOLS,np,HERE,json
import pandas as pd
from itertools import product
from replay import decode
PLAN=json.loads((HERE/'plan.json').read_text())
def per_volume(v):
    raw=pd.read_csv(WORK/'runs'/(v+'.csv.gz'),keep_default_na=False)
    fold=next(f['fold'] for f in FOLDS if v in f['val'])
    for k in ('z','x','y'):
        raw['end_'+k]=raw[k]
    # Check every path by coordinate summation independently of the replay class.
    starts=raw[['z','x','y']].to_numpy()
    h=int(starts.max())
    assert len(raw)==(2*h+1)**3*len(PLAN['caps'])*(len(PLAN['arms'])-1+PLAN['random_repeats'])
    assert not raw.duplicated(['cap','arm','rep','z','x','y']).any()
    assert set(raw.arm)==set(PLAN['arms']) and set(raw.cap)==set(PLAN['caps'])
    assert (raw.requests<=raw.cap).all()
    lut=np.array(list(product(range(-2,3),repeat=3)),dtype='int16')
    ends=np.empty(starts.shape,dtype=int)
    maxstep=max(PLAN['caps'])-1
    for start in range(0,len(raw),5000):
        batch=raw.iloc[start:start+5000]
        paths=np.frombuffer(b''.join(bytes.fromhex(t).ljust(maxstep,b'\x3e') for t in batch.path),dtype=np.uint8).reshape((-1,maxstep))
        moves=lut[paths]
        assert np.all(((paths!=62).sum(axis=1)+1)==batch.requests.to_numpy())
        pos=starts[start:start+len(batch),None,:]+moves.cumsum(axis=1)
        extent=np.abs(pos).max(axis=2)
        assert np.all(((extent>h+2).any(axis=1))==(batch.outcome=='left_area').to_numpy())
        assert np.array_equal(np.abs(moves).sum(axis=1),batch[['travel_z','travel_x','travel_y']].to_numpy())
        assert np.array_equal(((np.abs(moves)>0).sum(axis=2)>1).sum(axis=1),batch.joint_commands.to_numpy())
        assert np.all(batch.loc[batch.arm.str.endswith('_axis'),'joint_commands']==0)
        valid=paths!=62
        assert np.array_equal(((extent>h)&(extent<=h+2)&valid).sum(axis=1),batch.synthetic.to_numpy())
        ends[start:start+len(batch)]=pos[:,-1,:]
    assert np.array_equal(np.abs(ends).sum(axis=1),raw.final_error)
    raw['exact']=(raw.outcome=='success')
    assert np.array_equal(raw.exact,raw.final_error==0)
    raw['near']=(np.abs(ends).max(axis=1)<=1)&(raw.outcome!='left_area')
    raw['exit']=raw.outcome=='left_area'
    raw['wrong']=raw.outcome=='wrong_stop'
    raw['edge']=raw.synthetic>0
    raw['penalized']=np.where(raw.exact,raw.requests,raw.cap)
    raw['joint']=raw.joint_commands>0
    raw['strict']=raw.exact & ~raw.edge
    cols=['exact','near','strict','exit','wrong','edge','penalized','requests','acquired','travel_z','travel_x','travel_y','joint','joint_commands','final_error']
    severe=np.max(np.abs(starts[:,1:]),axis=1)>=3
    summary=[]
    for group,df in [('all',raw),('strong',raw[severe]),('other',raw[~severe]),('interior',raw[np.max(abs(starts),axis=1)<h]),('face',raw[np.max(abs(starts),axis=1)==h])]:
        a=df.groupby(['arm','cap'])[cols].mean().reset_index()
        a['group']=group;a['volume']=v;a['date']=DATES[v];a['fold']=fold
        summary.append(a)
    return pd.concat(summary,ignore_index=True),len(raw)

def comparison(df,candidate,base):
    a=df.pivot(index=['volume','date','fold'],columns='arm',values='exact')
    d=(a[candidate]-a[base])*100
    dates=d.groupby('date').mean()
    flips=np.array(list(product([-1,1],repeat=7)))
    assert len(dates)==7
    p=float(np.mean(np.abs(flips@dates.values/7)>=abs(dates.mean())-1e-10))
    loo=[d[d.index.get_level_values('date')!=k].mean() for k in dates.index]
    return dict(candidate=candidate,baseline=base,pp=float(d.mean()),folds_positive=int((d.groupby('fold').mean()>0).sum()),
                dates_positive=int((dates>0).sum()),volume_wins=int((d>0).sum()),dates=dates.to_dict(),
                drop_min=float(min(loo)),drop_max=float(max(loo)),session_mean=float(dates.mean()),descriptive_flip_p=p)
def main():
    from lock import verify
    verify()
    from concurrent.futures import ProcessPoolExecutor
    import os
    with ProcessPoolExecutor(int(os.environ.get('WORKERS','4')))as pool:
        results=list(pool.map(per_volume,VOLS))
    v=pd.concat([x[0] for x in results],ignore_index=True)
    (WORK/'reports').mkdir(exist_ok=True)
    root=WORK/'reports'
    v.to_csv(root/'volumes.csv',index=False)
    total=v.drop(columns=['fold','date','volume']).groupby(['group','cap','arm']).mean().reset_index()
    total.to_csv(root/'summary.csv',index=False)
    p=v[(v.cap==25)&(v.group=='all')]
    selected=[]
    for f in FOLDS:
        s=p[p.volume.isin(f['train'])].groupby('arm').exact.mean()
        baseline=sorted(PLAN['classical'],key=lambda name:(-s[name],name))[0]
        r=p[(p.arm==baseline)&p.volume.isin(f['val'])].copy()
        r['source']=baseline
        r['arm']='selected'
        selected.append(r)
    pd.concat(selected).to_csv(root/'selection.csv',index=False)
    p=pd.concat([p]+selected)
    scores=p.groupby('arm').exact.mean()
    best=sorted(PLAN['classical'],key=lambda name:(-scores[name],name))[0]
    comparisons=[comparison(p,'learned',a) for a in PLAN['arms']+['selected'] if a!='learned']
    d={c['baseline']:c for c in comparisons}
    sel=d['quadratic']
    interior=v[(v.cap==25)&(v.group=='interior')].groupby('arm').exact.mean()
    strict=p.groupby('arm').strict.mean()
    checks={'5pp':sel['pp']>=5,'four_folds':sel['folds_positive']>=4,
            'six_dates':sel['dates_positive']>=6,'delete_one':sel['drop_min']>0,
            'random_signs':d['random']['pp']>=2.5,'directional':d['scalar']['pp']>=2,
            'interior':bool(interior['learned']>interior['quadratic']),
            'recorded_only_success':bool(strict['learned']>strict['quadratic']),
            'date_refit':bool(scores['date']>scores['quadratic']),
            'seed_stability':bool(min(scores['seed2'],scores['seed3'])>scores['quadratic']),
            'selected':bool(scores['learned']>scores['selected']),
            'envelope':d[best]['pp']>=5}
    result=dict(n_runs=sum(x[1] for x in results),reference='quadratic',envelope=best,checks=checks,
                advance=bool(all(checks.values())),comparisons=comparisons,
                held_date=comparison(p,'date','quadratic'))
    (root/'decision.json').write_text(json.dumps(result,indent=2))
    print(total.loc[(total.group=='all')&(total.cap==25),['arm','exact','requests','exit']].to_string(index=False))
    print(best,checks)
if __name__=='__main__':main()

