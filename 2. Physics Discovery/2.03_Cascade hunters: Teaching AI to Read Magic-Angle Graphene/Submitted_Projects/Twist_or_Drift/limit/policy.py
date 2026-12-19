"""Frozen two-threshold alarm policy, calibrated on BINARY (seed 912800) only.

usage: python -I policy.py BINARY_DIR OUT_DIR [--verify] [--dev OLD_SUMMARY_JSON]

Reads BINARY_DIR/design.json and BINARY_DIR/scores.npz, recomputes the two cuts
and every receipt. numpy + stdlib, single thread, no labels at inference.
"""
import argparse,datetime,hashlib,json,math
from pathlib import Path
import numpy as np

LEVEL=(39,40)                      # primary: 97.5th family-weighted percentile of negatives
LADDER={'96':(24,25),'97':(97,100),'97.5':(39,40),'98':(49,50),'98.5':(197,200),'99':(99,100)}
OLD=(1.305545123228478,1.5865621480285261)   # previous locked 96th-percentile cuts (parity check)
FIELDS=('LMF','HF2','HF')
BOOT=dict(seed=20261218,draws=20000)

def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()

def blend(s,z):
    """Unchanged selector and target score: p=P(HF2) from the mean logits,
    y=p*score[only]+(1-p)*score[triad]."""
    x=z.mean(2)
    a=np.exp(x-x.max(2,keepdims=True))
    p=(a/a.sum(2,keepdims=True))[:,:,1]
    return p,p[:,:,None]*s[:,:,2]+(1-p[:,:,None])*s[:,:,3]

def quantile(x,g,num,den):
    """Smallest observed value whose family-equal cumulative weight reaches num/den."""
    _,idx,cnt=np.unique(g,return_inverse=True,return_counts=True)
    w=(math.lcm(*map(int,cnt))//cnt)[idx]
    order=np.argsort(x,kind='stable')
    return float(x[order[np.argmax(den*np.cumsum(w[order])>=num*w.sum())]])

def cuts(y,g,level):
    grid=np.array([[quantile(y[:,j,k],g,*level)for k in (0,2,4,6)]for j in range(3)])
    return grid,float(grid[1].max()),float(grid[[0,2]].max())

def decide(p,y,hf2,rest):
    """Inference rule for one observation: alarm iff y > (hf2 if p>=.5 else rest)."""
    return y>np.where(p>=.5,hf2,rest)[...,None]

def family_rates(alarm,g,keys):
    return np.array([alarm[g==k].mean(0)for k in keys]).reshape(len(keys),3,4,2)

def cells(u,pick=None):
    m=u.mean(0)
    out=dict(fpr={f:m[j,:,0].tolist()for j,f in enumerate(FIELDS)},tpr={f:m[j,:,1].tolist()for j,f in enumerate(FIELDS)},
             max_fpr=float(m[:,:,0].max()),min_tpr=float(m[:,:,1].min()))
    if pick is not None:
        b=u[pick].mean(1)
        hi=np.quantile(b[...,0],.975,axis=0);lo=np.quantile(b[...,1],.025,axis=0)
        out['fpr_boot_975']={f:hi[j].tolist()for j,f in enumerate(FIELDS)}
        out['tpr_boot_025']={f:lo[j].tolist()for j,f in enumerate(FIELDS)}
    return out

def compute(root,dev=None):
    d=json.loads((root/'design.json').read_text())
    assert d['seed']==912800 and d['arms']==list(FIELDS) and d['classifiers']==['frozen','mixed','only','triad']
    with np.load(root/'scores.npz',allow_pickle=False)as v:
        score,logit,origin,render,rep=v['score'],v['logit'],v['origin'],v['render'],v['rep']
    n=len(origin)
    assert score.shape==(n,3,4,8)and logit.shape==(n,3,4,3)and np.isfinite(score).all()and np.isfinite(logit).all()
    x=np.array(d['labels']);g=x[origin,1]*100+x[origin,2];keys=np.unique(g)
    assert len(keys)==12
    p,y=blend(score,logit)
    nat=render==0;uni=render==1
    grid,hf2,rest=cuts(y[nat],g[nat],LEVEL)
    _,a,b=cuts(y[nat],g[nat],LADDER['96'])
    assert (a,b)==OLD,(a,b)
    gu,_,_=cuts(y[uni],g[uni],LEVEL)
    both=np.maximum(grid,gu)
    policy=dict(name='two survey-conditioned cuts at the 97.5th family-weighted percentile of native BINARY negatives',
        level='39/40',hf2=hf2,rest=rest,selector='p=softmax(mean over the four classifiers of the 3 survey logits)[HF2]; use hf2 cut iff p>=0.5 else rest cut',
        score='y=p*score[only]+(1-p)*score[triad] (unchanged blend)',alarm='y > cut (strict)',
        calibration=sha(root/'scores.npz'),design=sha(root/'design.json'),source=d['lock'],seed=d['seed'],script=sha(__file__))
    pick=np.random.default_rng(BOOT['seed']).integers(12,size=(BOOT['draws'],12))
    alarm=decide(p,y,hf2,rest)
    rec=dict(policy=dict(hf2=hf2,rest=rest),grid={f:grid[j].tolist()for j,f in enumerate(FIELDS)},bootstrap=BOOT,
        uniform_cells_would_give=dict(hf2=float(both[1].max()),rest=float(both[[0,2]].max())),
        route_hf2_fraction={v:{f:float((p[m,j]>=.5).mean())for j,f in enumerate(FIELDS)}for v,m in (('native',nat),('uniform',uni))},
        calibration={v:cells(family_rates(alarm[m],g[m],keys),pick)for v,m in (('native',nat),('uniform',uni))})
    oof=np.zeros_like(alarm);folds=[]
    for r in range(6):
        fit=nat&(rep!=r);_,h,q=cuts(y[fit],g[fit],LEVEL);folds.append([h,q])
        oof[rep==r]=decide(p[rep==r],y[rep==r],h,q)
    rec['leave_one_rep_out']=dict(cuts=folds,**{v:cells(family_rates(oof[m],g[m],keys))for v,m in (('native',nat),('uniform',uni))})
    lad=rec['ladder']={}
    for tag,level in LADDER.items():
        _,h,q=cuts(y[nat],g[nat],level);al=decide(p,y,h,q)
        tn,tu=(cells(family_rates(al[m],g[m],keys))for m in (nat,uni))
        lad[tag]=dict(hf2=h,rest=q,native_max_fpr=tn['max_fpr'],native_min_tpr=tn['min_tpr'],uniform_max_fpr=tu['max_fpr'],uniform_min_tpr=tu['min_tpr'])
    if dev is not None:
        s=json.loads(Path(dev).read_text());assert (s['hf2'],s['rest'])==OLD
        al=decide(p,y,*OLD);gap=rec['old_rule_dev_minus_calibration']=dict(note='912820 summary minus 912800 at the old 96th-percentile cuts; development diagnostic only',summary=sha(dev))
        for tag in ('normal','high'):
            for v,m in (('native',nat),('uniform',uni)):
                c=family_rates(al[m],g[m],keys).mean(0)
                t=np.array([s[tag][v]['fields'][f]['selected']['mean']for f in FIELDS])
                gap[tag+'_'+v]=dict(fpr=(t-c)[:,:,0].tolist(),tpr=(t-c)[:,:,1].tolist(),max_fpr_gap=float((t-c)[:,:,0].max()),min_tpr_gap=float((t-c)[:,:,1].min()))
    return policy,rec

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('source',type=Path);a.add_argument('output',type=Path)
    a.add_argument('--verify',action='store_true');a.add_argument('--dev',type=Path)
    a=a.parse_args()
    policy,rec=compute(a.source,a.dev)
    if a.verify:
        old=json.loads((a.output/'policy.json').read_text());old.pop('utc')
        assert old==policy
        assert json.loads((a.output/'receipts.json').read_text())==json.loads(json.dumps(rec))
        print('verified')
    else:
        a.output.mkdir(exist_ok=True,parents=True)
        assert not (a.output/'policy.json').exists()
        (a.output/'receipts.json').write_text(json.dumps(rec,indent=1,sort_keys=True,allow_nan=False)+'\n')
        policy['utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        (a.output/'policy.json').write_text(json.dumps(policy,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(repr(policy['hf2']),repr(policy['rest']))
