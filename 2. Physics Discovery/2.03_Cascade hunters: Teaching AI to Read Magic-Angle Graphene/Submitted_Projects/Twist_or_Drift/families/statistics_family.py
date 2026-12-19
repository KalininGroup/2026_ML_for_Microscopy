"""Recompute all held-family contrasts directly from a prediction table on CPU."""
from pathlib import Path
import numpy as np
import csv,json,argparse

GUARD=1.e-10
DRAW_SEED=614034
B=20_000
BASE=['plain','randomized']


def summary(y,p,group):
    e=abs(p-y)
    f=np.bincount(group)
    active=f>0
    macro=lambda w:float((np.bincount(group,weights=w)[active]/f[active]).mean())
    item=dict(n=len(y),mae=float(e.mean()),bias=float((p-y).mean()),equal_family_mae=macro(e),
              p95=float(np.quantile(e,.95)),worst=float(e.max()))
    for t in (1,2,3):
        miss=e>(.01*t+GUARD)
        item['above_%02d'%t]=int(miss.sum())
        item['risk_%02d'%t]=float(miss.mean())
        item['equal_family_risk_%02d'%t]=macro(miss)
    return item


def contrast(y,p,q,g):
    a=abs(p-y)>.03+GUARD
    b=abs(q-y)>.03+GUARD
    wins=a&~b
    losses=b&~a
    val=a.astype(int)-b
    count=np.bincount(g)
    active=np.flatnonzero(count)
    assert count.sum()==len(y)
    net=np.bincount(g,weights=val)
    z=net[active]/count[active]
    idx=np.random.default_rng(DRAW_SEED).choice(active,(B,len(active)))
    delta=net[idx].sum(1)/count[idx].sum(1)
    lo,hi=np.quantile(delta,[.0125,.9875])
    return dict(n=len(y),gain=float(val.mean()),gains=int(wins.sum()),harm=int(losses.sum()),
                both_wrong=int((a&b).sum()),both_right=int((~a&~b).sum()),equal_family_gain=float(z.mean()),
                ci975=[float(lo),float(hi)],families=len(active),benefiting=int((z>0).sum()),
                harmed=int((z<0).sum()),tied=int((z==0).sum()),
                by_family=[dict(fold=int(k),n=int(count[k]),gain=float(net[k]/count[k])) for k in active])


def table(data):
    with open(data,newline='') as f:rows=list(csv.DictReader(f))
    assert len(rows)==3768
    cat=lambda key:np.asarray([r[key] for r in rows])
    assert len(set(cat('fov')))==1
    dy=cat('theta').astype(float)
    g=cat('fold').astype(int)
    names=list(rows[0])[list(rows[0]).index('ratio')+1:]
    P={key:cat(key).astype(float) for key in names}
    assert all(np.isfinite(v).all() and (v>=.9999).all() and (v<=1.1001).all() for v in P.values())
    original=cat('catalogue')=='original'
    shifted=cat('condition')!='unaltered'
    confirm=cat('earlier')=='confirm'
    assert (original.sum(),shifted.sum(),confirm.sum())==(2064,2512,1224)
    masks={}
    for pre,s in [('new',~original),('old',original),('reserved',confirm)]:
        masks[pre+'_control']=s&~shifted
        masks[pre+'_shift']=s&shifted
        for cond in ('smooth','outer'):
            masks[pre+'_'+cond]=s&(cat('condition')==cond)
        for mode in ('nearest','linear'):
            masks[pre+'_'+mode]=s&shifted&(cat('mode')==mode)
    assert masks['new_shift'].sum()==1136
    def assess(m):
        y,group=dy[m],g[m]
        performance={key:summary(y,p[m],group) for key,p in P.items()}
        effects={}
        pairs=[('plain','randomized'),('physical','randomized'),('full_plain','full_randomized'),
               ('masked_plain','masked_randomized'),('plain_mode','randomized_mode')]
        pairs += [('plain_s%d'%seed,'randomized_s%d'%seed) for seed in range(730801,730805)]
        for p,q in pairs:
            effects[p+'__'+q]=contrast(y,P[p][m],P[q][m],group)
        return dict(n=int(m.sum()),clipped=int((cat('clipped')[m].astype(float)>0).sum()),metrics=performance,effects=effects)
    out={key:assess(mask) for key,mask in masks.items()}
    main=out['new_shift']['effects']['plain__randomized']
    return dict(fov=int(cat('fov')[0]),primary=main,met=bool(main['gain']>=.02 and main['ci975'][0]>0),subsets=out)


def analyze(folder):
    top={}
    for f in (0,3):
        ans=table(folder/('angles_fov%d.csv'%f))
        assert ans['fov']==f
        (folder/('analysis_fov%d.json'%f)).write_text(json.dumps(ans,sort_keys=True,allow_nan=False)+'\n')
        top[str(f)]=dict(met=ans['met'],**ans['primary'])
    top.update(seed=DRAW_SEED,resamples=B,both=all(x['met'] for x in top.values()))
    (folder/'primary.json').write_text(json.dumps(top,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print('both targets',top['both'])
    for f in ('0','3'):
        print(f,top[f]['gain'],top[f]['ci975'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    analyze(p.parse_args().folder)
