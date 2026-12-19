"""How much of the tile result is ordinary interpolation error? No fitting on labels."""
import sys,argparse,json,time
from pathlib import Path
import numpy as np
from tiles import resolve,fixed,view,Library,Search,write,axes,fit_maps_multi,array_hash
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'extension'))
from analyze_real import add_grid,eligibility

def inputs(cube,quarter):
    z=Library(names=[])
    for folder,n in [(cube,48),(quarter,96)]:
        roots=sorted(folder.glob('*/finished.json'))
        assert len(roots)==n
        for path in roots:
            err=add_grid(z,path.parent,'gpu')
            assert not err and eligibility(z.items[-1])['eligible']
    labels=z.labels()
    cat=(np.rint(labels[:,0]*1e3).astype(int)%20)
    order=np.lexsort((labels[:,0],labels[:,2],labels[:,1],np.where(cat==10,0,cat)))
    assert np.array_equal(cat[order],np.repeat([10,5,15],48))
    P=labels[order]
    assert np.allclose(P.reshape(-1,4,3)[:,:,1:],P.reshape(-1,4,3)[:,0:1,1:])
    assert (np.abs(Library().labels()[:,None,0]-P[None,:,0]).min()>.004)
    Y=np.stack([view(z.cascade(j),False) for j in order])
    return P,Y

def fit(a):
    dev=list(map(int,a.devices.split(',')))
    start=time.monotonic()
    P,X=inputs(a.cube,a.quarter)
    lib=Library()
    B=np.stack([view(lib.cascade(i),False) for i in range(len(lib))])
    assert X.shape==(144,161,65) and B.shape==(86,161,65) and np.isfinite(X).all()
    bias,gate=axes('wide')
    a.out.mkdir(exist_ok=True,parents=True)
    spec=dict(target=P.tolist(),materials=lib.labels().tolist(),map_digest=array_hash(X),panels=[])
    print('validated',X.shape,'elapsed',round(time.monotonic()-start,1),flush=True)
    for j in (-1,0,1,2,3):
        file=a.out/('survey.npz' if j<0 else f'tile{j}.npz')
        V=np.arange(161) if j<0 else np.arange(40*j,40*(j+1))
        W=np.ones((1,65)) if j<0 else np.zeros((4,65))
        if j>=0:
            for i in range(4):W[i,i*16:i*16+16]=1
        S=Search(bias[V],gate,0.,9.5,11.6,1.,r_cf=(1.,))
        rec=file.with_suffix('.json')
        if rec.exists() and file.exists():
            z=json.loads(rec.read_text())
            assert z['digest']==spec['map_digest']
            spec['panels'].append(z)
            continue
        pieces=[];max_error=0.;ncheck=0
        for left in range(0,len(X),a.batch):
            Y=X[left:left+a.batch,V]
            res=fit_maps_multi(lib,S,Y,W,devices=dev,dtype=np.float64,topk=1)
            AX=res['tk_tot'][:,:,:,0].transpose(2,1,0)
            C=res['tk_cfg'][:,:,:,0,:].transpose(2,1,0,3)
            cond=fixed(Y,B[:,V],bias[V],W)
            assert np.isfinite(AX).all() and np.isfinite(cond).all()
            for h,obs in enumerate(Y):
                for i,w in enumerate(W):
                    for tab in (AX,cond):
                        k=int(tab[h,i].argmin())
                        cfg=C[h,i,k] if tab is AX else [0,len(S.maps)//2,len(S.shifts)//2]
                        score=resolve(lib,k,S,cfg,obs,w>0)
                        max_error=max(max_error,abs(score-tab[h,i,k]))
                        ncheck+=1
            assert max_error<1e-9
            pieces.append(np.stack([AX,cond]))
            print(file.name,left+len(Y),round(time.monotonic()-start,1),'CPU',ncheck,max_error,flush=True)
        a1,a2=np.concatenate(pieces,axis=1)
        np.savez_compressed(file,profiled=a1,known=a2)
        z=dict(name=file.name,checks=ncheck,max_error=float(max_error),digest=spec['map_digest'])
        write(rec,z)
        spec['panels'].append(z)
    write(a.out/'design.json',spec)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('cube','quarter','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--devices',default='0,1,2,3')
    p.add_argument('--batch',type=int,default=12)
    fit(p.parse_args())
