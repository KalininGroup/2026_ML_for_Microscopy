"""Numerical and split-integrity tests. Artificial data on the measured voltage axes."""
from geometry import *
import argparse

def verify(h,devices):
    import cupy as cp
    rng=np.random.default_rng(SEED)
    a=Alignment(h,h.A)
    n=2
    X=rng.normal(size=(n,*h.A['didv'].shape));Y=h.transform(rng.normal(size=(n,*h.X.shape)))
    W=h.masks()
    p=within(h,Y,W)
    A,I,idx,err=a.fit(X,Y,W,check=True)
    stats=[]
    for device in devices:
        with cp.cuda.Device(device):
            cp.get_default_memory_pool().set_limit(size=1050*2**20)
            xp,xi,ids,d=a.fit(X,Y,W,cp,True)
            assert np.array_equal(ids,idx) and np.array_equal(A,xp)
            for i,mask in enumerate(W):
                if i%len(devices)!=devices.index(device):continue
                Y1=Y.copy();Y1[:,~mask]=unit(rng.normal(size=Y[:,~mask].shape))
                assert np.array_equal(Y1[:,mask],Y[:,mask])
                for k,v in within(h,Y1,W).items():assert np.array_equal(v[:,h.evaluation[i]],p[k][:,h.evaluation[i]])
                A1,_,idx1,_=a.fit(X,Y1,W,cp)
                assert np.array_equal(idx1[:,i],idx[:,i]) and np.array_equal(A1[:,h.evaluation[i]],A[:,h.evaluation[i]])
            stats.append(dict(device=device,maximum=d))
            cp.get_default_memory_pool().free_all_blocks()
    for src in [load_panel(KEYS[1-KEYS.index(h.key)],PAIRS[KEYS[1-KEYS.index(h.key)]][0]),load_panel('wong2020','fig3a')]:
        test=Alignment(h,src)
        assert test.nu.min()>=nominal_nu(src).min() and test.nu.max()<=nominal_nu(src).max()
    return dict(n0=n,geometry=h.describe(W),max_error=err,devices=stats,masked_bands=len(W))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--devices',default='0,1,2,3')
    a=p.parse_args()
    res={}
    for key in KEYS:
        res[key]=verify(Field(key),list(map(int,a.devices.split(','))))
        print(key,res[key]['max_error'],res[key]['devices'])
    save(a.out/'verification.json',res)
