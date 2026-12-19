"""Deterministic software checks. No camera simulation or research data."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from readers20 import Native,observable,prescribed,read,order,near
import numpy as np
from scipy.ndimage import gaussian_filter

def field():
    i,j=np.mgrid[-66:67,-55:56]
    c=np.column_stack((8*np.sqrt(3)*i.ravel(),16*(j+(i%2)*.5).ravel()))
    angle=.037
    mat=np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
    z=np.zeros((1088,1088))
    for se in (False,True):
        xy=(c+(np.array([0.,0.]) if se else np.array([-16/np.sqrt(3),0.])))@mat+np.array([545.3,545.7])
        xy=xy[((xy>3)&(xy<1085)).all(axis=1)]
        n=np.arange(len(xy))
        scale=np.where(n%37==4,1.,2.) if se else np.full(len(xy),3.5)
        xy[:,0]+=.4*np.sin(.007*xy[:,1])+.084*np.cos(1.83*n)
        xy[:,1]+=.06*np.sin(1.3*n)
        x,y=(xy-.5).T
        ix,iy=(xy-.5).astype(int).T
        for dx in (0,1):
            for dy in (0,1):
                w=(1.-abs(x-ix-dx))*(1.-abs(y-iy-dy))
                np.add.at(z,(iy+dy,ix+dx),scale*w)
    x,y=np.ogrid[:1024,:1024]
    img=14+1000*gaussian_filter(z,2.)[32:-32,32:-32]+2*np.cos(x*1.235+y*.937)+.1*np.sin(x*.005*y)
    return img.astype(np.float32)
def packet():
    m=prescribed(1);z=np.full(m.shape,np.nan,np.float32)
    z[m]=field()[m]
    return z,m
def verify(left,right,m,z):
    assert left['status']==right['status']=='issued'
    assert np.array_equal(left['xy'],right['xy'])
    for key in ('calls','reported'):assert left[key]==right[key]
    assert np.array_equal(left['order'],right['order'])
    assert np.array_equal(np.asarray(left['ranked'])[:,:2],np.asarray(right['ranked'])[:,:2])
    assert np.allclose(left['scores'],right['scores'],atol=1.e-9,rtol=1.e-10)
    assert np.allclose(left['image'],right['image'],atol=2.e-6,rtol=2.e-7,equal_nan=True)
    for r in (left,right):
        assert r['image'][m].tobytes()==z[m].tobytes()
    return dict(score_max_abs=float(np.max(abs(left['scores']-right['scores']))),
                image_max_abs=float(np.nanmax(abs(left['image']-right['image']))))
def check(native):
    z,m=packet();flat=z.copy();flat[m]=1
    failed=z.copy();failed[m]=np.nan
    wrong=m.copy();wrong.flat[np.flatnonzero(m)[0]]=False
    counts=0
    for arm in ('direct','completed'):
        f=read(z,m,arm);g=read(z,m,arm,native)
        print(arm,verify(f,g,m,z),g['calls'],'fallback',g['fallback'])
        assert not g['fallback']
        for engine in (None,native):
            assert read(flat,m,arm,engine)['status']=='withheld'
            for a,b in ((z,wrong),(failed,m),(z.astype(float),m)):
                try:read(a,b,arm,engine)
                except ValueError:counts+=1
                else:raise AssertionError('Invalid packet accepted')
        scores=f['scores'].copy()
        scores[18]=scores[19]
        assert near(scores,order(scores),arm)
    print('PASS paired fixture, 4 flat refusals,',counts,'input errors and near-tie fallback predicate.')
if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('usage: python -IB fixture.py KERNEL_FOLDER')
    check(Native(sys.argv[1]))
