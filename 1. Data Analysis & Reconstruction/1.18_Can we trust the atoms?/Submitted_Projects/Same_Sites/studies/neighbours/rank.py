"""Rank without opening reference coordinates or assignments."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from shared import *
from scipy.stats import rankdata
from methods import ranks
from features import length_swaps
def pctl(x):
    return (rankdata(x,method='average')-.5)/max(1,len(x))
def mutual(x,e):
    if not len(e):return np.empty(0)
    pitch=max(1.,float(np.median(cKDTree(x).query(x,k=2)[0][:,1])))
    third=np.minimum(4*pitch,other_distance(x,e).min(1))
    L=length(x,e)
    return (third-L)/np.maximum(L,1.)
def predict(A,B,e,l,key):
    assert (l>=0).all()
    raw=margin(A[:,:2].astype(float),e)
    smooth=margin(B[:,:2].astype(float),l)
    conf=np.minimum(A[e,2].min(1),B[l,2].min(1))
    # Positive margins represent separation from other detected points on at least one side.
    gap=np.minimum(raw,smooth)
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'little'))
    c=pctl(conf)
    perm=rng.permutation(len(e))
    L=length(A[:,:2].astype(float),e)
    move=length_swaps(L) if len(L) else np.empty(0,int)
    m=np.minimum(mutual(A[:,:2].astype(float),e),mutual(B[:,:2].astype(float),l))
    return dict(mutual=m,mutual_swap=m[move],length_only=-L,gap_swap=c+pctl(gap[move]),
                combined=c+pctl(gap),margin=pctl(gap),raw_plus=c+pctl(raw),shuffle=c+pctl(gap[perm]),
                raw_gap=pctl(raw),all_check=conf)
def seal():
    lock=check()
    assert get(out/'development.json')['lock']==lock
    assert set(p.name for p in out.iterdir())=={'development.json'}
    files={}
    for ds in cohorts:
        for tag in tags:
            ref=past(ds,tag,'ranks')
            cuts=ref['cut']
            frames=[]
            for j,(row,(A,B,e,l)) in enumerate(zip(idx(ds),predictions(ds,tag),strict=True)):
                mask=(l>=0).all(1)
                sl=slice(*cuts[j:j+2])
                assert np.array_equal(np.flatnonzero(mask),ref['k'][sl])
                scores=predict(A,B,e[mask],l[mask],'edge118/'+tag+'/'+ds+'/'+row['image_id'])
                assert all(len(v)==mask.sum()and np.all(np.isfinite(v))for v in scores.values())
                frames.append(scores)
            rank={name:ranks(np.concatenate([f[name]for f in frames]),cuts)for name in frames[0]}
            assert np.array_equal(rank.pop('all_check'),ref['all_conf'])
            name=f'{ds}/{tag}.npz'
            npz(out/name,cut=cuts,**rank)
            files[name]=H(out/name)
            print(ds,tag,cuts[-1],flush=True)
    put(out/'seal.json',dict(at=stamp(),lock=lock,files=files))
if __name__=='__main__': seal()
