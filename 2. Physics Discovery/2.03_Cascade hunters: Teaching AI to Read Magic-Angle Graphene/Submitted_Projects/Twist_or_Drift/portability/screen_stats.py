"""Recompute the screening comparison from per-spectrum decisions."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from itertools import product
FIELDS=['HF','HF2','LMF']
TAGS=['plain','proj_all','plac_all','proj_q','plac_q','constant']
ROOT=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()

def analyze(root,verify):
    panels=[json.loads((root/f'panel{i}.json').read_text())for i in range(4)]
    assert len({q['panel']for q in panels})==4
    m=[]
    for i,c in enumerate(panels):
        assert c['protocol']==sha(ROOT/'SCREENING.md') and c['model']==sha(ROOT/'portfit.py')
        assert c['seeds']==[912751,912702] and len(c['records'])==141
        for z in c['records']:
            a,e,r=z['truth']
            est=np.array([z['est'][k]['mean'] for k in TAGS[:-1]]+[[1.05,7.,.8]])
            assert np.isfinite(est).all()
            m.append((i,FIELDS.index(z['field']),round(100*a),round(10*e),round(100*r),est))
    grid=np.array([x[:-1]for x in m]);fit=np.stack([x[-1]for x in m])
    assert grid.shape==(564,5) and len(np.unique(grid,axis=0))==564
    coords=np.array(list(product([101,103,105,107],range(45,96,10),[75,85])))
    valid=np.delete(coords,25,axis=0)
    for i,j in product(range(4),range(3)):
        cut=(grid[:,0]==i)&(grid[:,1]==j)
        assert np.array_equal(grid[cut,2:],valid)
    yy=grid[:,2:]/[100.,10.,100.]
    g=grid[:,3]*100+grid[:,4]
    groups=np.unique(g)
    solver=grid[:,1];panel=grid[:,0]
    info=dict(families=groups.tolist(),maps=len(grid),primary_maps=int((solver<2).sum()),models=TAGS,
              order=FIELDS,seed=912752,draws=20000)
    def stat(x,axis=1):
        err=abs(fit[:,:,axis]-yy[:,axis,None])
        return np.stack([err[x&(g==j)].mean(0) for j in np.unique(g[x])])
    for name,x in [('joint',solver<2)]+[(s,solver==i)for i,s in enumerate(FIELDS)]:
        out={}
        for col,t in enumerate(['angle','epsilon','ratio']):
            loss=stat(x,col)
            truth=yy[x,col]
            centered=truth-truth.mean()
            slope=(centered[:,None]*(fit[x,:,col]-fit[x,:,col].mean(0))).sum(0)/(centered@centered)
            out[t]=dict(mae=loss.mean(0).tolist(),slope=slope.tolist())
            if col==1:
                tol=abs(fit[:,:,1]-yy[:,1,None])<=1+1e-12
                out[t].update(by_family=loss.tolist(),within_one=np.mean([tol[x&(g==j)].mean(0)for j in groups],0).tolist(),
                    by_panel=[stat(x&(panel==j)).mean(0).tolist()for j in range(4)],
                    by_epsilon={str(j/10):stat(x&(grid[:,3]==j)).mean(0).tolist()for j in np.unique(grid[:,3])})
        info[name]=out
    d=np.array(info['joint']['epsilon']['by_family'])
    pick=np.random.default_rng(912752).integers(len(d),size=(20000,len(d)))
    for my,i in [('plain',0),('placebo',2)]:
        delta=d[:,i]-d[:,1]
        lo,hi=np.percentile(delta[pick].mean(1),[1.25,98.75])
        info['vs_'+my]=dict(gain=float(delta.mean()),low=float(lo),high=float(hi),wins=int((delta>0).sum()))
    loss=d.mean(0);info['relative']=float(1-loss[1]/loss[0])
    info['success']=bool(len(groups)>=10 and info['relative']>=.15 and loss[1]<loss[-1]
        and min(info['vs_plain']['low'],info['vs_placebo']['low'])>0
        and all(info[s]['epsilon']['mae'][1]<=info[s]['epsilon']['mae'][0]for s in ('HF','HF2')))
    path=root/'summary.json'
    if verify:
        old=json.loads(path.read_text())
        def check(v,w):
            if isinstance(v,dict):
                assert set(v)==set(w)
                for k in v:check(v[k],w[k])
            elif isinstance(v,list) and isinstance(v[0],str):assert v==w
            elif isinstance(v,bool):assert v is w
            else:np.testing.assert_allclose(v,w,rtol=0,atol=1.e-12)
        check(old,info)
    else:path.write_text(json.dumps(info,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(info['success'],loss,info['vs_plain'],info['vs_placebo'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path);p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    analyze(a.folder,a.verify)
