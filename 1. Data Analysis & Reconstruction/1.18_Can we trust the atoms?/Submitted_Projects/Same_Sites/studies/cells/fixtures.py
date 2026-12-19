"""Known translations, rotations, matching failures, a cancellation and a wrong extra site."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from libcell import *
from propose import compute,nearest
from scipy.spatial.distance import cdist
def test():
    rng=np.random.default_rng(20261215)
    for k in range(120):
        x=rng.normal(size=(8+k%19,2))
        if k%2:x=np.round(x)
        d=cdist(x,x);np.fill_diagonal(d,np.inf)
        assert np.array_equal(nearest(x,np.arange(len(x)),5),np.argsort(d,kind='stable')[:,:5])
    x=np.array([[.4,-.3],[-9,-9],[9,-9],[9,9],[-9,9],[26,0],[0,26]],float)
    def det(p):return np.column_stack((p,np.ones(len(p))))
    for k in range(24):
        theta=k*np.pi/12
        R=np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
        a=x@R+47; b=a+[.35,-.3]
        p=compute(det(a),det(b))
        assert np.all(p['complete'])
        assert np.allclose(p['drift'],0.)
        assert set(p['raw'][0,1:])==set(range(1,5))
        assert np.allclose(xy_shift(a[p['raw'][0]]),x[0]@R)
        assert np.isclose(norm(xy_shift(a[p['raw'][0]]))*15.625,7.8125)
        assert np.isclose(norm(xy_shift(a[p['raw'][0]]))*31.25,15.625)
    assert np.allclose(xy_shift(x[:5]),xy_shift(x[[0,4,3,1,2]]))
    # A centroid can be unchanged even with the wrong corners.
    z=x.copy();z[1]+=[1.,0.];z[3]-=[1.,0.]
    assert np.allclose(xy_shift(z[:5]),xy_shift(x[:5]))
    bad=np.vstack((x,[[0,-11],[0,11]]))
    assert np.allclose(xy_shift(bad[[0,7,8,2,4]]),xy_shift(x[:5]))
    assert set([7,8,2,4])!=set(range(1,5))
    p=compute(det(x),det(x[1:]))
    assert not p['complete'][0] and p['filtered'][0,0]<0
    z=x.copy();z[0,0]+=.8
    p=compute(det(x),det(z))
    assert np.isclose(-p['drift'][0],.8)
    z[0,0]+=.21
    assert not compute(det(x),det(z))['complete'][0]
    print('120 dense-neighbour comparisons, 24 rotations and the missing, wrong and moved site tests passed')
if __name__=='__main__':test()

from template import layout
for theta in (0.,.31,.92,1.42):
    grid=np.array([(u,v)for u in range(-4,5)for v in range(-4,5)],float)
    grid=grid@np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])*20+300.
    seq=nearest(grid,np.arange(len(grid)),4)
    indexed,vectors,moment=layout(grid,seq,.40,True)
    assert set(indexed[40])==set(seq[40]) and (indexed[0]==-1).all()
    assert np.allclose(norm(vectors),20.) and moment>.5
    fewer=np.delete(grid,39,axis=0)
    missing=layout(fewer,nearest(fewer,np.arange(len(fewer)),4),.40,True)[0]
    assert (missing[39]==-1).all()
print('Directional template recovered a rotated square and abstained on a missing corner.')
