"""Translation-only alignment and independent peak fits. No detector, smoothing predictions or fitted BFO sites."""
import numpy as np
from scipy import ndimage as ndi, optimize, signal
from scipy.spatial import cKDTree
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from features import displacement,norm

TEST=np.arange(0,25,5)
A=np.sort(np.r_[TEST+1,TEST+3])
B=A+1
assert np.array_equal(np.sort(np.r_[TEST,A,B]),np.arange(25))

def align(target,moving):
    # Estimate the translation to apply to moving, in x,y. Search whole correlation surface.
    def band(x):
        return ndi.gaussian_filter(x,1.)-ndi.gaussian_filter(x,6.)
    c=signal.fftconvolve(band(target),band(moving)[::-1,::-1],mode='full')
    j=np.array(np.unravel_index(c.argmax(),c.shape))
    shift=j.astype(float)-np.array(moving.shape)+1
    for axis in (0,1):
        a,b,d=[c[tuple(j+np.eye(2,dtype=int)[axis]*s)] for s in (-1,0,1)]
        if a-2*b+d<0:
            shift[axis]+=.5*(a-d)/(a-2*b+d)
    return shift[::-1]

def register(stack):
    t=np.zeros((25,2)); info=[]
    def step(i,j):
        v=align(stack[i],stack[j])
        t[j]=t[i]+v
        info.append(dict(anchor=int(i),moving=int(j),dx=v[0],dy=v[1],size=norm(v)))
    step(A[0],B[0])
    for group in [A,B]:
        for i,j in zip(group[:-1],group[1:]): step(i,j)
    for j in TEST:step(A[np.argmin(abs(A-j))],j)
    def mean(group):
        return np.mean([ndi.shift(stack[j],t[j,::-1],order=3,mode='reflect') for j in group],axis=0)
    lo=np.ceil(t.max(0)+32);hi=np.floor(511+t.min(0)-32)
    return t,info,lo,hi,mean(A),mean(B)

def peaks(img):
    # Fit local circular Gaussians to the average in its native pixel grid.
    lo,hi=np.percentile(img,[1,99])
    scaled=(img-lo)/max(1e-12,hi-lo)
    filtered=ndi.gaussian_filter(scaled,1.5)
    y,x=np.nonzero((filtered==ndi.maximum_filter(filtered,13))&(filtered>.15))
    pts=[]
    yy,xx=np.mgrid[-6:7,-6:7]
    for j,i in zip(y,x):
        if not (7<=i<img.shape[1]-7 and 7<=j<img.shape[0]-7):continue
        tile=scaled[j-6:j+7,i-6:i+7]
        def err(p):
            x0,y0,height,sig,base=p
            return (base+height*np.exp(-((xx-x0)**2+(yy-y0)**2)/(2*sig**2))-tile).ravel()
        opt=optimize.least_squares(err,[0.,0.,max(.01,tile.max()-tile.min()),2.5,tile.min()],
                   bounds=([-3,-3,0,.7,-np.inf],[3,3,np.inf,5.5,np.inf]),max_nfev=50)
        dx,dy,h,s,b=opt.x
        if opt.success and h>=.1 and .71<s<5.49 and np.hypot(dx,dy)<2.9:
            pts.append([i+dx,j+dy,h])
    return np.array(pts).reshape(-1,3)

def units(pa,pb,lo,hi):
    if min(len(pa),len(pb))<6:return np.empty((0,5),int),np.empty((0,5),int),0
    a,b=pa[:,:2],pb[:,:2]
    ta,tb=map(cKDTree,[a,b])
    d,idx=tb.query(a)
    back=ta.query(b)[1]
    match=(d<=2)&(back[idx]==np.arange(len(a)))
    def geometry(tree,pts):
        dist,rows=tree.query(pts,6)
        P=pts[rows[:,:5]]
        sides=P[:,1:]-P[:,:1]
        phases=np.sort(np.arctan2(sides[:,:,1],sides[:,:,0]),axis=1)
        gaps=np.diff(phases,axis=1,append=phases[:,:1]+2*np.pi)
        ok=((P>=lo)&(P<=hi)).all((1,2))&(dist[:,1]>=12)&(dist[:,4]<=23)&(dist[:,5]>dist[:,4]+1)
        ok&=(np.abs(gaps-np.pi/2)<np.pi/5).all(1)
        return rows[:,:5],ok
    ia,ka=geometry(ta,a)
    ib,kb=geometry(tb,b)
    ok=ka&kb[idx]&match[ia].all(1)&(np.sort(idx[ia],axis=1)==np.sort(ib[idx],axis=1)).all(1)
    return ia[ok],idx[ia[ok]],int(ka.sum())

def fixture():
    # Known lattice, known shift and two independent noise draws.
    rng=np.random.default_rng(202612)
    Y,X=np.mgrid[0:256,0:256]
    z=np.zeros_like(Y,dtype=float)
    xy=[]
    for j in range(12,245,12):
        for i in range(12,245,12):
            if (i+j)%24:continue
            z[j,i]=rng.uniform(.5,1.5)
            xy.append([i,j])
    z=ndi.gaussian_filter(z,2.1)*28
    m=ndi.shift(z,(1.6,-2.3))
    v=align(z,m)
    assert np.linalg.norm(v-[2.3,-1.6])<.13,v
    pa,pb=[peaks(z+rng.normal(0,.01,z.shape)) for _ in range(2)]
    ia,ib,_=units(pa,pb,[24,24],[232,232])
    assert len(ia)>=80 and np.percentile(norm(displacement(pa[ia,:2])-displacement(pb[ib,:2])),90)<.15
    print('Synthetic translation and two independent lattice fits passed.',v,len(ia))
if __name__=='__main__':fixture()
