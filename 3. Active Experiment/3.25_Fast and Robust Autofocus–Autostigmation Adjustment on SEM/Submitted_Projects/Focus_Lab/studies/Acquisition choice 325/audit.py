"""Independent accounting and aggregation. No simulator imports. All choices read from saved pre-outcome rows."""
import json, csv, hashlib,statistics,collections
from pathlib import Path
import numpy as np,pandas as pd
D=Path(__file__).parent
LOCK=json.loads((D/'frozen.json').read_text())
for name,d in LOCK['digests'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==d
old=json.loads((D/'preflight-frozen.json').read_text())
for x in ['arms','offsets','starts']:assert LOCK[x]==old[x]
for name in ['choice.py','analysis.py','verify.py']:
    assert old['digests'][str(D/name)]==LOCK['digests'][str(D/name)]
def trial(path):
    meta=json.loads(path.with_suffix('.meta').read_text())
    x,y=meta['dx'],meta['dy']
    assert np.hypot(x,y)>np.sqrt(2)*meta['width']*1e6
    vals=[]
    with path.open()as f:
        for i in range(8):
            init=json.loads(next(f));q=init['start']
            assert q==LOCK['starts'][meta['site']][i] and i==init['j']
            feat=init['features'];choices=init['choices']
            decide=lambda b:'gain_plain' if b else 'zoom_plain'
            assert choices['texture']==decide(feat['weak_ratio']<.5)
            assert choices['saturation']==decide(feat['clip']>=.05)
            assert choices['edges']==decide(feat['clip']>0 and feat['crest']>1 and feat['occupancy']<.1)
            assert choices['adjusted']==decide(feat['corrected']<.5)
            arms={}
            for arm in LOCK['arms']:
                r=json.loads(next(f))
                assert r['start']==q and r['j']==i and arm==r['arm']
                pos=q[:];seen=0;travel=0
                for a in bytes.fromhex(r['path']):
                    d=(a//25-2,(a//5)%5-2,a%5-2)
                    assert 0<sum(abs(j)for j in d)<=2 and sum(j!=0 for j in d)==1
                    pos=[u+v for u,v in zip(pos,d)]
                    seen=max(seen,int(not any(pos)))
                    travel+=sum(abs(j)for j in d)
                assert r['end']==pos and int(not any(pos))==r['exact']
                wide=arm.startswith(('gain','zoom','both'))
                assert r['total']==len(r['path'])//2+1+2*wide<=25
                assert r['travel']==travel
                arms[arm]=(r['exact'],seen,r['total'],travel,sum(map(abs,pos)))
            for policy,arm in {**{k:k for k in arms},**choices}.items():
                vals.append([meta['field'],meta['site'],i,policy,arm,*arms[arm]])
        assert not f.read().strip()
    return vals
def headroom(g,tag):
    a=g.pivot(index=['field','site','start'],columns='policy',values='exact')
    best=a[[x for x in LOCK['arms'] if x!='high_plain']].mean().idxmax()
    oracle=a[['zoom_plain','gain_plain']].max(axis=1)
    bysite=a[['zoom_plain','gain_plain']].groupby(level=[0,1]).mean().max(axis=1)
    bymodel=a[['zoom_plain','gain_plain']].groupby(level=0).mean().max(axis=1)
    return dict(subset=tag,best=best,rate=a[best].mean(),oracle=oracle.mean(),site_oracle=bysite.mean(),template_oracle=bymodel.mean(),
                room=oracle.mean()-a[best].mean(),room_same_pair=oracle.mean()-max(a.zoom_plain.mean(),a.gain_plain.mean()))
t=pd.DataFrame([v for p in (D/'records').glob('*.jsonl')for v in trial(p)],columns='field site start policy arm exact visited cost travel err'.split())
keys=['field','site','start','policy']
a=t.sort_values(keys).reset_index(drop=True)
b=pd.read_csv(D/'verified.csv').sort_values(keys).reset_index(drop=True)
for k in a:assert np.array_equal(a[k].values,b[k].values),k
print('Independently decoded',len(t),'policy records.')
res=pd.DataFrame([headroom(t,'all')]+[headroom(t[t.field!=k],'omit_'+k)for k in sorted(t.field.unique())])
res.to_csv(D/'headroom.csv',index=False)
print(res.round(4).to_string(index=False))
s=t[t.policy.isin(['texture','edges','saturation','adjusted'])].copy()
s['gain']=(s.arm=='gain_plain').astype(int)
cnt=s.groupby(['policy','field','site']).gain.sum().unstack(0)
cnt.to_csv(D/'changes.csv')
print('Sites choosing both actions depending on start',((cnt>0)&(cnt<8)).sum().to_dict())
print(t.groupby('policy')[['exact','visited','cost']].sum().to_string())

