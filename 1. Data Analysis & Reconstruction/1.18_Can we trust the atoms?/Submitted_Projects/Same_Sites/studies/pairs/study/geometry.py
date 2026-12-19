"""Two-endpoint feasibility. No labels, scores or model fits are accessed by these functions."""
from itertools import permutations
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

def near_pairs(P):
    """Undirected union of directed all-exact-nearest edges on distinct rows."""
    P=np.asarray(P,dtype=float)
    if len(P)<2:return np.empty((0,2),dtype=np.int32)
    if len(P)<800:
        z=cdist(P,P)
        np.fill_diagonal(z,np.inf)
        m=z==z.min(1,keepdims=True)
        return np.argwhere(np.triu(m|m.T,1)).astype(np.int32)
    tree=cKDTree(P)
    d,ix=tree.query(P,k=3)
    # Include exact ties and numerically close contenders, then compare distances exactly.
    v=np.flatnonzero((d[:,2]<=d[:,1]+1e-8)|(d[:,1]==0.0))
    vertices=np.delete(np.arange(len(P)),v)
    E=np.column_stack([vertices,ix[vertices,1]])
    extra=[]
    for i in v:
        q=[j for j in tree.query_ball_point(P[i],d[i,1]+1e-8) if j!=i]
        ds=cdist(P[i:i+1],P[q])[0]
        extra.extend((i,j)for j,v0 in zip(q,ds)if v0==ds.min())
    if extra:E=np.vstack([E,extra])
    return np.unique(np.sort(E,axis=1),axis=0).astype(np.int32)

def bottleneck(A,B,E):
    """D, relaxed cutoff, and two distinct B indices realizing D if finite."""
    A,B=np.asarray(A,float),np.asarray(B,float)
    if not len(E):return np.empty(0),np.empty(0),np.empty((0,2),int)
    u,v=E.T
    unavailable=np.full((len(E),2),-1,dtype=int)
    impossible=np.full(len(E),np.inf)
    if not len(B):return impossible,impossible.copy(),unavailable
    d,j=cKDTree(B).query(A,k=2)
    near=np.maximum(d[u,0],d[v,0])
    if len(B)==1:return impossible,near,unavailable
    free=j[u,0]!=j[v,0]
    swap_left=np.maximum(d[u,1],d[v,0])
    swap_right=np.maximum(d[u,0],d[v,1])
    use_left=(~free)&(swap_left<swap_right)
    use_right=(~free)&(~use_left)
    match=np.stack([j[u,use_left.astype(int)],j[v,use_right.astype(int)]],axis=1)
    assert np.all(match[:,0]!=match[:,1])
    cutoff=np.where(free,near,np.minimum(swap_left,swap_right))
    return cutoff,near,match

def direct(a,b,Y):
    return min((max(np.linalg.norm(a-Y[i]),np.linalg.norm(b-Y[j]))for i,j in permutations(range(len(Y)),2)),default=np.inf)
def fixtures():
    import itertools
    points=np.array([[0,0],[1,0],[0,1],[1,1],[4,0],[5,0],[0,4]],float)
    count=0
    E=np.array(list(itertools.combinations(range(len(points)),2)),int)
    for size in range(5):
        for subset in itertools.combinations_with_replacement(range(len(points)),size):
            y=points[list(subset)]
            d,rel,q=bottleneck(points,y,E)
            truth=np.array([direct(points[i],points[j],y)for i,j in E])
            assert np.allclose(d,truth) and np.all(d>=rel)
            if len(y)>=2:
                got=np.linalg.norm(points[E]-y[q],axis=2).max(1)
                assert np.allclose(got,d)
            count+=len(E)
    r=2.
    # A and B have identical predicted point lists in both worlds.
    raw=np.array([[4.,4.],[14.,4.]])
    smooth=np.array([[6.,4.],[14.,4.]])
    states=[]
    for ref in (np.array([[5.,4.],[14.,4.]]),np.array([[3.,4.],[14.,4.]])):
        states.append([bool(direct(*ref,x)<=r) for x in (raw,smooth)])
    assert states==[[True,True],[True,False]]
    assert direct(*raw,smooth)<=2*r
    one=np.array([[0.,0.],[8.,0.]])
    c=np.array([[4.,0.],[19.,0.]])
    d,rel,j=bottleneck(one,c,np.array([[0,1]]))
    assert rel[0]==4 and d[0]==11
    assert direct(*one,np.array([[4.,0.],[12.,0.]]))==4
    rng=np.random.default_rng(118)
    for P in [rng.integers(0,21,(850,2)),rng.normal(size=(910,2))]:
        dist=cdist(P,P)
        np.fill_diagonal(dist,np.inf)
        i,j=np.where(dist==dist.min(1,keepdims=True))
        assert np.array_equal(near_pairs(P),np.unique(np.sort(np.stack([i,j],axis=1),axis=1),axis=0))
    return dict(distinct_assignment_cases=count,two_worlds=states,one_candidate=dict(relaxed=4,distinct=11),edge_tests=2)
if __name__=='__main__':print(fixtures())
