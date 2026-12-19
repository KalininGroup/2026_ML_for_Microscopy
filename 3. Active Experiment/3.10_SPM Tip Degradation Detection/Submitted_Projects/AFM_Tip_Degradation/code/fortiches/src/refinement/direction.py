import numpy as np
from scipy.ndimage import gaussian_filter,maximum_filter
from .geometry import overlap
from .conservative import limited

def orient(z,shift):
    if shift is None:return None
    dy,dx=shift[:2]
    if z.ndim!=2 or not np.isfinite(z).all() or not (dx or dy):
        raise ValueError('invalid double-tip data')
    a=gaussian_filter(z,.65)
    h,w=a.shape
    mid=np.median(a)
    y,x=np.where((a==maximum_filter(a,7))&(a>mid+5))
    ok=(y>=abs(dy))&(y<h-abs(dy))&(x>=abs(dx))&(x<w-abs(dx))
    y,x=y[ok],x[ok]
    if len(y)<3:return shift
    q=a[y,x]
    u=a[y+dy,x+dx]
    v=a[y-dy,x-dx]
    def loss(b,c):
        # Each peak should have a lower replica ahead or a higher parent behind.
        return min(np.mean(np.maximum(0,np.minimum(q-b-d,q-c+d))**2) for d in (1,2,3))
    r,s=overlap(a,dy,dx)
    f,g=a[r]-mid,a[s]-mid
    contrast=np.sum(f*g*(f-g),dtype=float)
    if contrast<0 and loss(v,u)<loss(u,v):
        return (-dy,-dx,*shift[2:])
    return shift

def directed(level,t,pitch):
    return orient(level[t:],limited(level,t,pitch))
