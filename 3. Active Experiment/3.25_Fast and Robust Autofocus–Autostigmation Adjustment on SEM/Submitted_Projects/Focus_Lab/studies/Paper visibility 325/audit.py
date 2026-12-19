"""Supplementary reporting of frozen tests, no model fitting or re-selection."""
from locations import *
import pandas as pd
def diagnostics():
    cur=pd.read_csv(D/'curvature.csv')
    peaks=pd.read_csv(D/'local_peaks.csv')
    depths=pd.read_csv(D/'depth.csv')
    assert len(cur)==len(peaks)==600 and len(depths)==100
    cr=cur.merge(peaks,on=['site','window','flat','source'],validate='one_to_one').merge(depths,on=['site','window'],validate='many_to_one')
    cr['interpretable']=(cr.small>0)&(cr.condition<=100)&(cr.r2>.8)
    cr.to_csv(D/'mechanisms.csv',index=False)
    full=cr[cr.window=='full']
    table=full[full.source.eq('frame')&full.flat.eq(0)].set_index('site')[['span','median','ratio','max_z','margin','peak_rate','pair_rate','centre_top','interpretable']].copy()
    for name in ['clean','quantized','frame']:
        for flat in [0,1]:
            q=full[(full.source==name)&(full.flat==flat)].set_index('site')
            table[name+str(flat)]=q.margin
    table.to_csv(D/'mechanisms_full.csv')
    print(table.round(4).to_string())
    print(cr.groupby(['source','flat',cr.window=='full'])[['interpretable','centre_top']].sum())
    print('Nominal maxima native noisy, tiles only')
    g=cr[(cr.window!='full')&(cr.source=='frame')&(cr.flat==0)]
    print(g.groupby('site')[['centre_top','interpretable','peak_rate']].sum())
def policy_audit():
    df=pd.read_csv(D/'verified.csv',dtype={'window':str})
    assert sorted(set(zip(df.field,df.site)))==sorted((STUBS[i][0],j)for i,j in sites())
    assert (df.total<=25).all() and (df.total>=3).all()
    df['focus']=(df.zerr==0).astype(int);df['stig']=(df.stigerr==0).astype(int)
    assert (df.exact==df.focus*df.stig).all()
    groups=[];cost=[]
    for p in (D/'records').glob('*.csv.gz'):
        meta=json.loads(p.with_suffix('').with_suffix('.meta').read_text())
        info=pd.read_csv(p,dtype={'key':str})
        group=info[info['mode']=='narrow']
        vals=1e6*(group.wd-meta['wd'])
        assert vals.std()<1e-5
        cost.append(dict(field=meta['field'],site=meta['site'],delta_um=vals.mean(),unique_images=len(info.drop_duplicates(['j','i','mode','z','x','y'])),features=len(info)))
    pd.DataFrame(cost).sort_values(['field','site']).to_csv(D/'field_checks.csv',index=False)
    for paper,name in [(True,'paper'),(False,'other')]:
        g=df[df.field.eq('paper').eq(paper)]
        ix=['field','site','start']
        tile=g[g.arm.str.startswith('tile')]
        T=tile.pivot(index=ix,columns='arm',values='exact')
        assert T.shape==(64 if paper else 56,9) and not T.isna().any().any()
        q=g[~g.arm.str.startswith('tile')]
        stats=q.groupby('arm').agg(n=('exact','size'),exact=('exact','sum'),focus=('focus','sum'),stig=('stig','sum'),visited=('visited','sum'),requests=('total','mean'),travel=('travel','mean'))
        print(name,stats.round(3).to_string())
        stats.to_csv(D/(name+'_arms.csv'))
        B=q.pivot(index=ix,columns='arm',values='exact')
        B['uniform']=T.mean(axis=1);B['oracle']=T.max(axis=1)
        B.to_csv(D/(name+'_paired.csv'))
        print('Uniform mean, any tile, any inc full',T.to_numpy().mean(),T.max(axis=1).sum(),B.max(axis=1).sum())
        a=q[q.arm=='auto']
        print('Unique choices per site',a.groupby(['field','site']).window.nunique().tolist())
        x=B.auto-B.full;h=x.groupby(level=[0,1]).mean()
        print('vs full wins and losses',int((x>0).sum()),int((x<0).sum()),'fields',h.tolist())
        if paper:
            stages=dict(gain=bool(x.mean()>=.1),fields=bool((h>0).sum()>=5),omit=bool((h.sum()-h.max())/7>0),
                        centre=bool(B.auto.sum()>B.centre.sum()),random=bool(B.auto.sum()>B.random.sum()),uniform=bool(B.auto.sum()>B.uniform.sum()))
        else:stages['others']=bool(x.mean()>=-.05)
        for key in ('full','auto'):
            method=q[q.arm==key]
            for low in (0,1):
                subset=method[method.low==low]
                groups.append(dict(dataset=name,method=key,warning=low,n=len(subset),miss=int((1-subset.exact).sum())))
    print(stages,'advance',all(stages.values()))
    write_or_update=pd.DataFrame(groups)
    write_or_update.to_csv(D/'warnings.csv',index=False)
    (D/'decision.json').write_text(json.dumps(stages,indent=2))
if __name__=='__main__':
    lockcheck()
    if (D/'curvature.csv').exists():diagnostics()
    if (D/'verified.csv').exists():policy_audit()

