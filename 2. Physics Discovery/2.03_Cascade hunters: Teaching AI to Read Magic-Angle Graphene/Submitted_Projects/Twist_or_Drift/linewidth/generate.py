"""Fresh independent-instrument renders with a known narrow or broad additional width."""
from common_width import *
from device_registration import simulated,configuration

def draw(lib,j,dest):
    sp=Spectrum(j);key=sp.p['dataset']
    pair=Field(key)
    dest.mkdir(exist_ok=True,parents=True)
    lo=np.searchsorted(sp.p['bias'],sp.bias)
    hi=np.searchsorted(sp.p['gate'],sp.gate)
    ix=0 if j==0 else 1
    for start in range(0,len(lib),22):
        path=dest/('fov%d_%03d.npz'%(j,start))
        if path.is_file():
            with np.load(path,allow_pickle=False) as rec:assert rec['seed']==SEED_WIDTH and int(rec['fov'])==j
            continue
        out=[];bad=[]
        ids=np.arange(start,min(start+22,len(lib)))
        for k in ids:
            seq=[SEED_WIDTH,j,int(k)]
            param=configuration(pair,seq+[0],'independent')[ix]
            for w in (2.,8.):
                q=dict(param,sigma_E=w)
                vals,good=simulated(lib.cascade(k),sp.p,q,'nearest',seq+[1],True)
                out.append(vals[np.ix_(lo,hi)])
                bad.append(int((~good[hi]).sum()))
        x=np.stack(out)
        assert np.isfinite(x).all() and x.shape==(len(ids)*2,*sp.X.shape)
        temp=path.with_suffix('.partial')
        with temp.open('wb') as fp:
            np.savez(fp,fov=j,seed=SEED_WIDTH,signal=x,truth=np.repeat(ids,2),width=np.tile([2.,8.],len(ids)),outside=bad)
        temp.replace(path)
        print(j,len(ids),start,flush=True)

if __name__=='__main__':
    a=cli()
    lib=Library(wcrop=300.)
    assert np.allclose(lib.w[[0,-1]],[-300.,300.])
    for j in (0,3):draw(lib,j,a.out)
