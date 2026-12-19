"""Property tests on invented point sets only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from shared import *
from scipy.spatial.distance import cdist
def exercise():
    rng=np.random.default_rng(128)
    for k in range(240):
        n=2+k%17
        x=rng.integers(0,7,(n,2)).astype(float) if k%2 else rng.normal(size=(n,2))
        e=np.stack(np.triu_indices(n,1),axis=1)
        full=cdist(x,x)
        chk=np.array([[min((full[a,c]for c in range(n)if c not in (i,j)),default=np.inf)for a in (i,j)]for i,j in e])
        assert np.allclose(other_distance(x,e),chk)
        assert np.allclose(margin(x,e),margin(x,e[:,::-1]))
        direction=rng.uniform(-np.pi,np.pi,n)
        rad=.08
        y=x+rng.uniform(0,rad,(n,1))*np.column_stack([np.cos(direction),np.sin(direction)])
        assert np.all(margin(y,e)[margin(x,e)>4*rad]>0)
    # A missing competitor defeats the bound even with stationary detections.
    x=np.array([[0.,0.],[8.,0.],[29.,0.]])
    pair=np.array([[0,1]])
    assert margin(x,pair)[0]>8 and margin(np.vstack((x,[4.,0.])),pair)[0]<0
    assert margin(x,np.empty((0,2),int)).size==0
    print('240 distance and perturbation fixtures, missing-column example and empty set passed')
if __name__=='__main__':exercise()

def adjudication():
    from diagnose import inspect
    from scipy.optimize import linear_sum_assignment
    rng=np.random.default_rng(576)
    for k in range(120):
        x=rng.uniform(0,7,(2+k%11,2))
        y=rng.uniform(0,7,(k%14,2))
        d=cdist(x,y)
        ii,jj=linear_sum_assignment(np.where(d<=2,d,1000))
        ok=d[ii,jj]<=2
        match=np.full(len(y),-1)
        match[jj[ok]]=ii[ok]
        e=np.stack(np.triu_indices(len(x),1),axis=1)
        arr=inspect(x,e,y,match)
        for t,(i,j) in enumerate(e):
            possible=any(a!=b for a in np.flatnonzero(d[i]<=2) for b in np.flatnonzero(d[j]<=2))
            assert possible==bool(arr['sites'][t]or arr['alternative'][t])
            if not arr['sites'][t]:continue
            u,v=arr['ids'][t]
            def near(ind):
                return any(all(np.linalg.norm(y[a]-y[b])<=np.linalg.norm(y[a]-y[c]) for c in ind if c not in (a,b))for a,b in [(u,v),(v,u)])
            adj=near(range(len(y)))
            lower=near(np.flatnonzero(match>=0))
            assert arr['hidden'][t]==(not adj and lower)
            assert arr['flip'][t]==(not lower)
    print("120 checks of pair feasibility and ordering against exhaustive searches passed")
if __name__=='__main__':adjudication()
