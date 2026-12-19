"""Paired physical starts. One occurrence per (placement, q), including the exact target."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from motion import *
def layouts(h,kind):
    m=h-1
    if kind=='translated':
        for c in product((-1,1),repeat=3):
            ref=crop(m,Z);shift=crop(m,c)
            qs=[q for q in box(*ref) if ok(q,*shift)]
            assert len(qs)==(2*m)**3 and Z in qs
            yield c,qs,ref,shift
    elif kind=='wall':
        for axis,sgn in product(range(3),(-1,1)):
            c=displace(Z,axis,sgn)
            ref=crop(h,Z)
            a,b=map(list,ref)
            if sgn==1:a[axis]=-1
            else:b[axis]=1
            shift=tuple(a),tuple(b)
            qs=list(box(add(shift[0],(1,)*3),sub(shift[1],(1,)*3)))
            assert len(qs)==h*(2*h-1)**2 and Z in qs
            yield c,qs,ref,shift
    else:raise KeyError(kind)
def enumerate_prior(h):
    from collections import Counter
    m=h-1
    obs=Counter()
    for c,qs,ref,shift in layouts(h,'translated'):
        for q in qs:
            r=sub(q,c)
            obs[r]+=1
    assert len(obs)==(2*m+1)**3 and sum(obs.values())==8*(2*m)**3
    assert all(n==2**sum(abs(x)<m for x in r)for r,n in obs.items())
    return len(obs),sum(obs.values())
def plans(qs,bounds,jumps,seed):
    # Shuffle among donors who can take both initial images inside this window.
    eligible=[q for q in qs if valid_pair(q,*bounds)]
    rng=np.random.default_rng(seed)
    perm=rng.permutation(len(eligible)).tolist()
    draw={q:(Z,Z) for q in qs}
    for l,r in zip(perm,perm[1:]+perm[:1]):
        t=eligible[r];j=jumps[t];u=add(t,j)
        assert t!=eligible[l]
        draw[eligible[l]]=j,jumps[u] if any(j) and valid_pair(u,*bounds)else Z
    return draw
if __name__=='__main__':
    total=[sum(len(qq)for v in vols for _,qq,_,_ in layouts(half(v),kind))for kind in ('translated','wall')]
    print('matched starts',total)
    for h in (3,4,5):print('prior',h,enumerate_prior(h))
    assert total==[58048,40110]
