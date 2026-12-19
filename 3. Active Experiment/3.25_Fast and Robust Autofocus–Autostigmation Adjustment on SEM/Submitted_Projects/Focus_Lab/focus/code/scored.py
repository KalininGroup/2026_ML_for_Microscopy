from branch_run import *
from audit_stop import metrics
import pandas as pd
def audit(v):
    ref=pd.read_csv(OUT/'clean'/(v+'.csv.gz'),keep_default_na=False).query("cap==25 and rule in ['agreement','jump2','angle']")
    archived={k:d.reset_index(drop=True)for k,d in ref.groupby(['split','seed','rule'])}
    df=pd.read_csv(B/(v+'.csv.gz'),keep_default_na=False)
    starts=np.array(cases(v));h=starts.max()
    rows=[];contrasts=[];n=0;matches=0
    cols=['exact','strict','exit','requests','travel','double','success_at_20']
    for (s,k),g in df.groupby(['split','seed']):
        assert len(g)==8*len(starts)
        base=archived[s,k,'agreement']
        for fixed in (0,1):
            branches=[g[(g.fixed==fixed)&(g['mask']==m)].reset_index(drop=True)for m in range(4)]
            d=branches[0]
            for z in branches:
                assert d[['z','x','y','spent','dx','dy','match']].equals(z[['z','x','y','spent','dx','dy','match']])
            keep=d.match.to_numpy();ix=np.arange(len(d))
            for col in ('outcome','requests','synthetic','error','path'):
                mat=np.stack([z[col] for z in branches],axis=1)
                assert np.array_equal(mat[ix,keep],base[col]),(v,s,k,col)
                assert np.array_equal(mat[:,0],archived[s,325,'angle'][col])
                if not fixed:assert np.array_equal(mat[:,3],archived[s,k,'jump2'][col])
            matches+=len(d)*(2 if not fixed else 3)
            # The shared scorer also records a trained early stop, absent in these arms.
            values=np.stack([metrics(z.assign(stopped=0),base,starts,h,25)[cols].to_numpy(dtype=float)for z in branches],axis=1)
            n+=4*len(d)
            observed=values[ix,keep]
            unconditional=values[:,3]
            if s=='date'and fixed==0:
                bins=[[j for j in d.groupby(axis.abs()).indices.values()] for axis in (d.dx,d.dy)]
                for draw in range(20):
                    rng=np.random.default_rng([24071,VOLS.index(v),k,draw])
                    sham=np.zeros(len(d),dtype=int)
                    for bit,classes in zip((1,2),bins):
                        for j in classes:
                            sham[j]|=keep[rng.permutation(j)]&bit
                            assert (sham[j]&bit).sum()==(keep[j]&bit).sum()
                    out=values[ix,sham]
                    contrasts.append(dict(volume=v,date=DATES[v],seed=k,draw=draw,exact=out[:,0].mean(),strict=out[:,1].mean(),chosen=observed[:,0].mean(),chosen_strict=observed[:,1].mean(),requests=out[:,3].mean()))
            # Exact expectation under random within-stratum reassignment (without replacement).
            for stratum,features in [('magnitude',[d.dx.abs(),d.dy.abs()]),('signed',[d.dx,d.dy]),('time',[d.dx.abs(),d.dy.abs(),d.spent])]:
                shuffled=np.empty_like(observed)
                support=np.zeros(len(d),bool);vary=np.zeros(len(d),bool)
                for label,j in d.groupby(features).indices.items():
                    p=np.bincount(keep[j],minlength=4)/len(j)
                    shuffled[j]=np.einsum('abc,b->ac',values[j],p)
                    if sum(p>0)>1:support[j]=True
                    vary[j]=np.ptp(values[j][:,p>0,0],axis=1)>0
                t=dict(volume=v,date=DATES[v],split=s,seed=k,fixed=fixed,stratum=stratum,n=len(d),eligible=int(d.ready.sum()),support=int(support.sum()),variable=int(vary.sum()))
                for name,val in [('chosen',observed),('matched',shuffled),('jump',unconditional),('delta',observed-shuffled),('over_jump',observed-unconditional)]:
                    t.update({name+'_'+col:f for col,f in zip(cols,val.mean(0))})
                t.update(supported_gain=float((observed[support,0]-shuffled[support,0]).sum()),
                         supported_strict=float((observed[support,1]-shuffled[support,1]).sum()))
                rows.append(t)
    with (B/(v+'.draws.json')).open('x')as f:json.dump(contrasts,f,default=lambda x:x.item())
    return rows,n,matches
def summarize():
    with ProcessPoolExecutor(5)as pool:res=list(pool.map(audit,VOLS))
    raw=pd.DataFrame([r for part,n,m in res for r in part])
    raw.to_csv(A/'per_volume_seed.csv',index=False)
    by=raw.groupby(['split','fixed','stratum','date','volume'],as_index=False).mean(numeric_only=True)
    by.groupby(['split','fixed','stratum']).mean(numeric_only=True).to_csv(A/'overall.csv')
    by.groupby(['split','fixed','stratum','date']).mean(numeric_only=True).to_csv(A/'dates.csv')
    a=by.query("split=='date' and fixed==0 and stratum=='magnitude'")
    days=a.groupby('date')[['delta_exact','over_jump_exact']].mean()
    others=a[~a.volume.isin(['vol_14','vol_35'])]
    loo={d:a[a.date!=d][['delta_exact','over_jump_exact']].mean().to_dict() for d in days.index}
    checks={'mean':min(a.delta_exact.mean(),a.over_jump_exact.mean())>1e-12,
            'four_dates':int(((days.delta_exact>1e-12)&(days.over_jump_exact>1e-12)).sum())>=4,
            'outside':min(others.delta_exact.mean(),others.over_jump_exact.mean())>1e-12,
            'strict':min(a.delta_strict.mean(),a.over_jump_strict.mean())>1e-12,
            'exits':a.over_jump_exit.mean()<=1e-12,
            'omit_one':min(min(x.values())for x in loo.values())>1e-12}
    result=dict(passed=bool(all(checks.values())),checks={k:bool(v)for k,v in checks.items()},dates=days.to_dict(),leave_one_out=loo,
        outside=others[['delta_exact','over_jump_exact']].mean().to_dict(),logical_paths=sum(n for _,n,_ in res),parity=sum(m for _,_,m in res))
    sh=pd.DataFrame([x for v in VOLS for x in json.loads((B/(v+'.draws.json')).read_text())])
    assert len(sh)==2400
    sh.to_csv(A/'shuffle_results.csv',index=False)
    draw=sh.groupby('draw').mean(numeric_only=True)
    day=sh.groupby('date').mean(numeric_only=True)
    hits=(draw.chosen>draw.exact+1e-12)&(draw.chosen_strict>draw.strict+1e-12)
    wins=(day.chosen>day.exact+1e-12)&(day.chosen_strict>day.strict+1e-12)
    result.update(draw_wins=int(hits.sum()),day_wins=int(wins.sum()),secondary_pass=bool(hits.all()and wins.sum()>=6))
    print(result,flush=True)
    (A/'decision.json').write_text(json.dumps(result,indent=2))
