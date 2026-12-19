from shared import *
import pandas as pd
def summarize(d,label,cols):
    v=d.groupby(['volume','date'])[cols].mean()
    v['gap']=v.weak-v.trace
    t=v.groupby(level=1).mean()
    print(label,len(v),len(d),v.mean().round(5).to_dict(),'positive dates',sum(t.gap>0),
        'omit date gap range',np.round([min(v.drop(day,level=1).gap.mean()for day in t.index),max(v.drop(day,level=1).gap.mean()for day in t.index)],4))
    return v.assign(condition=label).reset_index()
def summarize_frames():
    f=pd.read_csv(D/'frames.csv')
    keys=['volume','date','x','y','radius']
    scores=['weak','trace','multi','strong']
    c=f[f.z==0].set_index(keys)[scores]
    sides=f[f.z.abs()==1].set_index(keys)
    df=(np.sign(c.loc[sides.index].values-sides[scores].values)+1)/2
    t=sides[['z']].copy();t[scores]=df;t=t.reset_index()
    out=[]
    for label,q in [('all',t),('aligned',t[t.radius==0]),('one',t[t.radius==1]),('outer',t[t.radius>=2])]:
        out.append(summarize(q,label,scores))
    pd.concat(out).to_csv(D/'recorded_volume.csv',index=False)
def summarize_injection():
    f=pd.read_csv(D/'injected.csv')
    scores=['weak','trace','strong']
    f[scores]=(np.sign(f[scores])+1)/2
    out=[]
    for (t,b,s),g in f.groupby(['t','binning','sigma']):
        out.append(summarize(g,f'{t}-{b}-{s}',scores))
    pd.concat(out).to_csv(D/'injected_volume.csv',index=False)
def summarize_cue():
    f=pd.read_csv(D/'cues.csv')
    # Centred response per unit polarity, then held-field-out decoder.
    f['loo']=0.
    for mag,g in f.groupby('mag'):
        for field,h in g.groupby('field'):
            train=g[g.field!=field]
            # Vector in the direction of a requested positive correction. No intercept.
            for axis,a in h.groupby('axis'):
                tr=train[train.axis==axis]
                v=(tr[['v0','v1']].to_numpy()*(-tr.sign.to_numpy()[:,None])).mean(0)
                f.loc[a.index,'loo']=compare((a[['v0','v1']].to_numpy()@v)*(-a.sign.to_numpy()),0.)
    k=['correct','loo','weak_peak','ms_peak']
    s=f.groupby(['mag','field'])[k].mean()
    print(s.round(4));print(s.groupby(level=0).mean().round(4))
    s.to_csv(D/'cue_summary.csv')
if __name__=='__main__':
    validate()
    for f,fn in [('frames',summarize_frames),('injected',summarize_injection),('cues',summarize_cue)]:
        if (D/(f+'.csv')).exists():fn()

