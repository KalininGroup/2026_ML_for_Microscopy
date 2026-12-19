"""Full native-volume audit at 25.6 s, including a within-plane uncertainty diagnostic."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.stats import spearmanr
from fixed_routes import build, records
from gp_replay import ordered, write, predict, invert, basis, kron, split, MEV


def audit():
    cache,native,params = build()
    _,_,axes,rows = next(r for r in records(cache,native) if r[:2]==(25.6,"planes"))
    data=ordered(rows)
    coords,obs=data[::16,:2],data[:,3].reshape(64,16)
    z=native[2]
    query=np.stack(np.meshgrid(*native[:2],indexing="ij"),axis=-1).reshape(-1,2)
    xy=kron(*(basis(s,t) for s,t in zip(axes[:2],native[:2])),format="csr")
    def dense(a):
        return PchipInterpolator(axes[2],a,axis=-1)(z)
    coarse=dense(obs)
    refs=[np.load(cache/(k+".npy"),mmap_mode="r").reshape(len(query),-1)
          for k in ("FrequencyShift","energy_J")]
    results,diagnostics=[],[]
    idx=np.arange(2,200,5)
    test=split(idx)[2]
    test_idx=(idx[:,None]*len(native[1])+idx[None,:])[test]
    targets=np.stack([np.interp(axes[2],z,t) for t in refs[0][test_idx]])
    for method in ("legacy","bilinear","iso","ard","plane"):
        print(method,flush=True)
        if method=="bilinear":
            mean=xy@obs
        elif method!="legacy":
            mean,sd,_=predict(coords,obs,query,method)
            for j,height in enumerate(axes[2]):
                err=np.abs(mean[test_idx,j]-targets[:,j])
                sigma=sd[test_idx,j]
                diagnostics.append(dict(method=method,z_A=height,
                    spearman=spearmanr(sigma,err).statistic,
                    coverage=(err<=1.96*sigma).mean()))
        sums=np.zeros(3)
        near=z<=5
        for start in range(0,len(query),256):
            sl=slice(start,start+256)
            df=xy[sl]@coarse if method=="legacy" else dense(mean[sl])
            u=invert(z*1e-10,df,*params)[1]
            delta=df-refs[0][sl]
            sums += [np.sum(delta**2),np.sum(delta[:,near]**2),np.sum(((u-refs[1][sl])/MEV)**2)]
        errors=np.sqrt(sums/len(query)/[len(z),near.sum(),len(z)])
        results.append(dict(method=method,df_Hz=errors[0],near_Hz=errors[1],energy_meV=errors[2]))
    write("full25.csv",results)
    write("uncertainty.csv",diagnostics)


if __name__=="__main__":
    audit()
