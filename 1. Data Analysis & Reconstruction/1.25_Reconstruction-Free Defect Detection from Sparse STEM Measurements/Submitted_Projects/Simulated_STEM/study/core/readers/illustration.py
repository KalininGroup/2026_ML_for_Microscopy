"""Deterministic drawing of a lattice with 97 intentionally dimmed sites."""
import numpy as np
from scipy.ndimage import gaussian_filter
def synthetic():
    rng=np.random.default_rng(950062105)
    i,j=np.mgrid[-77:78,-90:91]
    base=np.column_stack([np.sqrt(3)*8*i.ravel(),16*(j+.5*(i%2)).ravel()])
    theta=np.deg2rad(2.1)
    rot=np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
    shift=np.array([514.4,513.7])
    def centers(offset):
        a=(base+offset)@rot+shift
        a=a[np.all((a>=-16)&(a<1040),axis=1)]
        a[:,0]+=.6*np.sin(2*np.pi*a[:,1]/1024)
        return a+rng.normal(0,.11,size=a.shape)
    se=centers(0.)
    w=centers([-16/np.sqrt(3),0.])
    valid=np.flatnonzero(np.all((se>=7)&(se<1017),axis=1))
    intensity=np.full(len(se),2.1)
    intensity[rng.choice(valid,97,replace=False)]=1.05
    grid=np.zeros((1088,1088))
    for xy,amp in [(se,intensity),(w,np.full(len(w),3.4))]:
        loc=xy+31.5
        ix,iy=np.floor(loc).astype(int).T
        u,v=loc[:,0]-ix,loc[:,1]-iy
        for dx,a in [(0,1-u),(1,u)]:
            for dy,b in [(0,1-v),(1,v)]:
                np.add.at(grid,(iy+dy,ix+dx),amp*a*b)
    width=2.04
    im=gaussian_filter(grid,width)[32:-32,32:-32]*(2*np.pi*width**2)
    return rng.poisson(3.+40.*im).astype('<f4'), se[intensity==1.05]
