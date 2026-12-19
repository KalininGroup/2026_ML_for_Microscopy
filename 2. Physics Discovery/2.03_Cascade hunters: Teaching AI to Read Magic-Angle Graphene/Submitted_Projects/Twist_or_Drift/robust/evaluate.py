"""Prespecified compound-shift contrasts and descriptive sensitivities. No refitting."""
from pathlib import Path
import numpy as np
import argparse, json
from worlds import Library, save, digest, RENDERERS, DEV, STRESS, SEED
from predict import observations

PRIMARY=('hybrid','physics')
SINGLES=('physics','pca','plain','randomized','nominal')
CUTOFF=.03


def threshold(a):
    # Tolerance protects the literal equality at grid-adjacent half steps.
    return a>CUTOFF+1.e-10


def summarize(guess,truth):
    e=np.abs(guess-truth)
    error=threshold(e[:,0])
    result=dict(n=len(error),fail=int(error.sum()),failure_rate=float(error.mean()),
             mae=e.mean(0).tolist(),angle_rmse=float(np.sqrt((e[:,0]**2).mean())),
             angle_bias=float((guess[:,0]-truth[:,0]).mean()))
    if np.max(np.abs(guess*np.array([100.,1.,10.])-np.rint(guess*np.array([100.,1.,10.]))))<1.e-6:
        result.update(exact=float(np.all(e<1.e-6,axis=1).mean()),
                      near=float(np.mean((e[:,0]<=.021)&(e[:,1]<=1.0001)&(e[:,2]<1.e-6))))
    return result


def compare(truth,obs,method,ref,level=.95):
    true=truth[:,0]
    A=threshold(np.abs(obs[method][:,0]-true))
    B=threshold(np.abs(obs[ref][:,0]-true))
    z=B.astype(int)-A.astype(int)
    families,g=np.unique(truth[:,1:],return_inverse=True,axis=0)
    g=g.reshape(-1)
    n=len(families)
    count=np.bincount(g,minlength=n)
    wins=np.bincount(g,weights=z,minlength=n)
    rates=wins/count
    rand=np.random.default_rng(482730)
    ids=rand.integers(0,n,(20000,n))
    dif=wins[ids].sum(1)/count[ids].sum(1)
    v=rates[ids].mean(1)
    q=(1.-level)*.5
    ci=np.quantile(dif,[q,1-q])
    return dict(method=method,reference=ref,n=len(true),gain=float(z.mean()),interval=ci.tolist(),level=level,
                gained=int((B&~A).sum()),lost=int((~B&A).sum()),both_failed=int((A&B).sum()),
                both_ok=int((~A&~B).sum()),families=families.tolist(),cases=count.tolist(),
                family_gain=rates.tolist(),equal_family=float(rates.mean()),
                equal_family_interval=np.quantile(v,[q,1-q]).tolist(),
                wins=int(sum(rates>0)),losses=int(sum(rates<0)),ties=int(sum(rates==0)))


def summary(truth,obs,ix,primary=False):
    tr=truth[ix]
    x={name:v[ix] for name,v in obs.items()}
    models={name:summarize(v,tr) for name,v in x.items()}
    comparisons={}
    for m,ref in [('hybrid','physics'),('hybrid','randomized'),('randomized','plain'),
                  ('hybrid','nominal'),('pca_hybrid','physics'),('physics','nominal'),('physics','pca')]:
        level=.975 if primary and (m,ref)==PRIMARY else .95
        comparisons[m+'_vs_'+ref]=compare(tr,x,m,ref,level)
    best=min(SINGLES,key=lambda k:models[k]['failure_rate'])
    result=dict(models=models,comparisons=comparisons,best_single_by_test_error=best,
                descriptive_vs_best=compare(tr,x,'hybrid',best))
    if primary:
        v=comparisons['hybrid_vs_physics']
        result['passes']=bool(v['gain']>=.02 and v['interval'][0]>0)
    return result


def score(a,fov):
    lock=a.estimate/('frozen_fov%d.json'%fov)
    records=[];active=[];tokens=[];extent=[]
    for f in observations(a.root,a.stage,fov):
        info=json.loads(f.with_suffix('.json').read_text())
        assert info['sha256']==digest(f.read_bytes()) and info['stage']==a.stage and info['seed']==SEED[a.stage]
        tokens.append(info['sha256'])
        records.extend([[info['rep']]+j for j in info['jobs']])
        extent.extend(info['extent'])
        if a.stage=='physics':
            active.extend([info['labels'][k] for k,_,_ in info['jobs']])
    if a.stage=='physics':
        truth=np.asarray(active)
    else:
        truth=Library().labels()[[r[1] for r in records]]
    assert len(records)==len(set(tuple(x) for x in records))
    if a.stage!='physics':
        states=DEV if a.stage=='dev' else STRESS
        expected={(r,k,kind,rr) for r in range(len(tokens)) for k in range(86) for kind in states for rr in RENDERERS}
        assert set(tuple(r) for r in records)==expected
    with np.load(a.estimate/('%s_fov%d.npz'%(a.stage,fov)),allow_pickle=False) as rec:
        assert rec['sha256'].tolist()==tokens and str(rec['lock'])==digest(lock.read_bytes())
        obs={k:rec[k] for k in rec.files if k not in ('sha256','lock') and not k.endswith('_confidence')}
        assert all(v.shape==truth.shape and np.isfinite(v).all() for v in obs.values())
    A=np.array([r[2] for r in records])
    R=np.array([r[3] for r in records])
    rep=np.array([r[0] for r in records])
    masks={'all':np.ones(len(A),bool)}
    if a.stage!='physics':
        masks.update(shifted=A!='unaltered',unshifted=A=='unaltered')
        for tag in ('nearest','linear'):
            masks['shifted_'+tag]=(A!='unaltered')&(R==tag)
        for k in (0,1):
            masks['shifted_noise'+str(k+1)]=(A!='unaltered')&(rep%2==k)
    for kind in sorted(set(A)):
        for how in RENDERERS:
            masks[kind+'_'+how]=(A==kind)&(R==how)
    info=dict(stage=a.stage,fov=fov,n=len(records),unique=len(np.unique(truth,axis=0)),
              any_out_of_range=int(sum(z[0]>0 for z in extent)),max_gap=float(max(z[1] for z in extent)))
    for tag,ix in masks.items():
        result=summary(truth,obs,ix,tag=='shifted' and a.stage=='test')
        info[tag]=result
        print(a.stage,fov,tag,int(ix.sum()),{k:r['fail'] for k,r in result['models'].items()
                if k in ('nominal','physics','pca','plain','randomized','hybrid')},flush=True)
    save(a.out/('%s_fov%d.json'%(a.stage,fov)),info)
    return info


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','estimate','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--stage',choices=['dev','test','physics'],required=True)
    p.add_argument('--fov',type=int,nargs='+',default=[0,3])
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    result={f:score(a,f) for f in a.fov}
    if a.stage=='test' and set(result)=={0,3}:
        save(a.out/'primary.json',dict(replicated=all(result[f]['shifted']['passes'] for f in a.fov),
            by_field={str(f):result[f]['shifted']['comparisons']['hybrid_vs_physics'] for f in a.fov}))
